// Minimal PPM/PNG image I/O for MOSS-Image output (zero third-party dependencies).
#include "coffin/models/mossimage/mossimage_imageio.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace coffin {
namespace mossimage {

namespace {

uint32_t crc_table[256];
bool crc_ready = false;

void init_crc() {
  for (uint32_t n = 0; n < 256; ++n) {
    uint32_t c = n;
    for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    crc_table[n] = c;
  }
  crc_ready = true;
}

uint32_t crc32(const uint8_t* data, size_t len) {
  if (!crc_ready) init_crc();
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) c = crc_table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

uint32_t adler32(const uint8_t* data, size_t len) {
  uint32_t a = 1, b = 0;
  for (size_t i = 0; i < len; ++i) {
    a = (a + data[i]) % 65521u;
    b = (b + a) % 65521u;
  }
  return (b << 16) | a;
}

void put_be32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
  out.push_back(static_cast<uint8_t>(v & 0xFF));
}

uint32_t get_be32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
}

// zlib wrapper around stored (uncompressed) deflate blocks.
std::vector<uint8_t> zlib_stored(const std::vector<uint8_t>& raw) {
  std::vector<uint8_t> out;
  out.push_back(0x78);  // CMF: deflate, 32K window
  out.push_back(0x01);  // FLG: no preset, checksum ok

  size_t pos = 0;
  while (pos < raw.size()) {
    size_t len = std::min<size_t>(65535, raw.size() - pos);
    const bool final = (pos + len == raw.size());
    out.push_back(final ? 0x01 : 0x00);  // BFINAL=1, BTYPE=00
    out.push_back(static_cast<uint8_t>(len & 0xFF));
    out.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
    const uint16_t nlen = static_cast<uint16_t>(~len);
    out.push_back(static_cast<uint8_t>(nlen & 0xFF));
    out.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFF));
    out.insert(out.end(), raw.begin() + pos, raw.begin() + pos + len);
    pos += len;
  }
  if (raw.empty()) {
    out.push_back(0x01);
    out.push_back(0x00);
    out.push_back(0x00);
    out.push_back(0xFF);
    out.push_back(0xFF);
  }

  const uint32_t ad = adler32(raw.data(), raw.size());
  put_be32(out, ad);
  return out;
}

// Inverse of zlib_stored: decode stored deflate blocks, verify Adler32.
std::vector<uint8_t> zlib_decode(const std::vector<uint8_t>& z) {
  if (z.size() < 6) throw std::runtime_error("PNG: truncated zlib stream");
  size_t pos = 2;  // skip CMF/FLG
  std::vector<uint8_t> raw;
  bool final = false;
  while (!final) {
    if (pos + 1 > z.size()) throw std::runtime_error("PNG: truncated block header");
    const uint8_t b = z[pos++];
    final = (b & 0x01) != 0;
    const uint8_t btype = (b >> 1) & 0x03;
    if (btype != 0) throw std::runtime_error("PNG: only stored deflate blocks supported");
    if (pos + 4 > z.size()) throw std::runtime_error("PNG: truncated block length");
    const uint16_t len = uint16_t(z[pos]) | (uint16_t(z[pos + 1]) << 8);
    const uint16_t nlen = uint16_t(z[pos + 2]) | (uint16_t(z[pos + 3]) << 8);
    pos += 4;
    if (static_cast<uint16_t>(~len) != nlen) throw std::runtime_error("PNG: LEN/NLEN mismatch");
    if (pos + len > z.size()) throw std::runtime_error("PNG: truncated block data");
    raw.insert(raw.end(), z.begin() + pos, z.begin() + pos + len);
    pos += len;
  }
  if (pos + 4 > z.size()) throw std::runtime_error("PNG: missing Adler32 checksum");
  const uint32_t ad = get_be32(z.data() + pos);
  if (ad != adler32(raw.data(), raw.size()))
    throw std::runtime_error("PNG: Adler32 checksum mismatch");
  return raw;
}

}  // namespace
}  // namespace mossimage

using namespace mossimage;

Tensor image_to_uint8_hwc(const Tensor& chw_f32) {
  const auto& s = chw_f32.shape();
  if (s.size() != 3) throw std::runtime_error("image_to_uint8_hwc: expected [3,H,W]");
  const int64_t C = s[0], H = s[1], W = s[2];
  if (C != 3) throw std::runtime_error("image_to_uint8_hwc: expected 3 channels");
  Tensor out({H, W, 3}, DType::U8);
  const float* in = chw_f32.f32();
  uint8_t* op = out.u8();
  for (int64_t h = 0; h < H; ++h) {
    for (int64_t w = 0; w < W; ++w) {
      for (int c = 0; c < 3; ++c) {
        float v = in[c * H * W + h * W + w];
        v = std::min(1.0f, std::max(-1.0f, v));
        // Match models/mossimage/run.py: np.round (nearest), clipped to [0,255].
        const uint32_t q = static_cast<uint32_t>(std::round((v + 1.0f) * 127.5f));
        op[(h * W + w) * 3 + c] = static_cast<uint8_t>(std::min(255u, q));
      }
    }
  }
  return out;
}

bool write_ppm(const std::string& path, const Tensor& hwc_u8) {
  const auto& s = hwc_u8.shape();
  if (s.size() != 3 || s[2] != 3) throw std::runtime_error("write_ppm: expected [H,W,3]");
  const int64_t H = s[0], W = s[1];
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f << "P6\n" << W << " " << H << "\n255\n";
  f.write(reinterpret_cast<const char*>(hwc_u8.u8()), static_cast<std::streamsize>(H * W * 3));
  return f.good();
}

bool write_png(const std::string& path, const Tensor& hwc_u8) {
  const auto& s = hwc_u8.shape();
  if (s.size() != 3 || s[2] != 3) throw std::runtime_error("write_png: expected [H,W,3]");
  const int64_t H = s[0], W = s[1];

  std::vector<uint8_t> raw(static_cast<size_t>(H) * (1 + 3 * W));
  for (int64_t h = 0; h < H; ++h) {
    uint8_t* row = raw.data() + h * (1 + 3 * W);
    row[0] = 0;  // filter type 0: none
    std::memcpy(row + 1, hwc_u8.u8() + h * W * 3, static_cast<size_t>(3 * W));
  }

  std::vector<uint8_t> png;
  const uint8_t magic[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  png.insert(png.end(), magic, magic + 8);

  auto chunk = [&](const char* type, const std::vector<uint8_t>& data) {
    put_be32(png, static_cast<uint32_t>(data.size()));
    size_t type_off = png.size();
    png.insert(png.end(), type, type + 4);
    png.insert(png.end(), data.begin(), data.end());
    const uint32_t crc = crc32(png.data() + type_off, 4 + data.size());
    put_be32(png, crc);
  };

  std::vector<uint8_t> ihdr(13);
  const uint32_t w32 = static_cast<uint32_t>(W);
  const uint32_t h32 = static_cast<uint32_t>(H);
  ihdr[0] = (w32 >> 24) & 0xFF; ihdr[1] = (w32 >> 16) & 0xFF;
  ihdr[2] = (w32 >> 8) & 0xFF;  ihdr[3] = w32 & 0xFF;
  ihdr[4] = (h32 >> 24) & 0xFF; ihdr[5] = (h32 >> 16) & 0xFF;
  ihdr[6] = (h32 >> 8) & 0xFF;  ihdr[7] = h32 & 0xFF;
  ihdr[8] = 8;    // bit depth
  ihdr[9] = 2;    // color type RGB
  ihdr[10] = 0;   // compression
  ihdr[11] = 0;   // filter
  ihdr[12] = 0;   // interlace
  chunk("IHDR", ihdr);

  chunk("IDAT", zlib_stored(raw));
  chunk("IEND", {});

  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  f.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  return f.good();
}

Tensor read_png(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("read_png: cannot open " + path);
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), {});
  if (data.size() < 8) throw std::runtime_error("read_png: truncated file");
  const uint8_t magic[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  if (std::memcmp(data.data(), magic, 8) != 0) throw std::runtime_error("read_png: not a PNG");

  size_t pos = 8;
  int64_t W = 0, H = 0;
  uint8_t color_type = 0;
  std::vector<uint8_t> idat;
  while (pos + 12 <= data.size()) {
    const uint32_t len = get_be32(data.data() + pos);
    const char* type = reinterpret_cast<const char*>(data.data() + pos + 4);
    if (pos + 12 + len > data.size()) throw std::runtime_error("read_png: truncated chunk");
    const uint8_t* cdata = data.data() + pos + 8;
    if (std::memcmp(type, "IHDR", 4) == 0) {
      W = static_cast<int64_t>(get_be32(cdata));
      H = static_cast<int64_t>(get_be32(cdata + 4));
      color_type = cdata[9];
      if (color_type != 2) throw std::runtime_error("read_png: only RGB (type 2) supported");
    } else if (std::memcmp(type, "IDAT", 4) == 0) {
      idat.insert(idat.end(), cdata, cdata + len);
    } else if (std::memcmp(type, "IEND", 4) == 0) {
      break;
    }
    pos += 12 + len;
  }

  std::vector<uint8_t> raw = zlib_decode(idat);
  const int64_t stride = 3 * W;
  if (static_cast<int64_t>(raw.size()) < H * (1 + stride))
    throw std::runtime_error("read_png: decoded data too small");

  Tensor out({H, W, 3}, DType::U8);
  for (int64_t h = 0; h < H; ++h) {
    const uint8_t* row = raw.data() + h * (1 + stride);
    if (row[0] != 0) throw std::runtime_error("read_png: unsupported filter type " +
                                              std::to_string(row[0]));
    std::memcpy(out.u8() + h * stride, row + 1, static_cast<size_t>(stride));
  }
  return out;
}

}  // namespace coffin
