// PPM / PNG minimal IO (see include/coffin/qwenimage/image_io.hpp).

#include "coffin/qwenimage/image_io.hpp"

#include "qwenimage_internal.hpp"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace coffin {
namespace qwenimage {

namespace {

// ---- CRC32 ---------------------------------------------------------------

uint32_t crc_table[256];
bool crc_init = false;

void init_crc() {
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c & 1) ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
    crc_table[i] = c;
  }
  crc_init = true;
}

uint32_t crc32(const uint8_t* data, size_t n) {
  if (!crc_init) init_crc();
  uint32_t crc = 0xffffffffu;
  for (size_t i = 0; i < n; ++i) {
    crc = crc_table[(crc ^ data[i]) & 0xffu] ^ (crc >> 8);
  }
  return crc ^ 0xffffffffu;
}

// ---- Adler32 -------------------------------------------------------------

uint32_t adler32(const uint8_t* data, size_t n) {
  uint32_t a = 1, b = 0;
  for (size_t i = 0; i < n; ++i) {
    a = (a + data[i]) % 65521;
    b = (b + a) % 65521;
  }
  return (b << 16) | a;
}

// ---- PNG chunk helpers ----------------------------------------------------

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xff));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xff));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xff));
  out.push_back(static_cast<uint8_t>(v & 0xff));
}

void chunk(std::vector<uint8_t>& out, const char* type, const std::vector<uint8_t>& data) {
  std::vector<uint8_t> head(type, type + 4);
  std::vector<uint8_t> crc_buf = head;
  crc_buf.insert(crc_buf.end(), data.begin(), data.end());
  uint32_t c = crc32(crc_buf.data(), crc_buf.size());
  put_u32(out, static_cast<uint32_t>(data.size()));
  out.insert(out.end(), head.begin(), head.end());
  out.insert(out.end(), data.begin(), data.end());
  put_u32(out, c);
}

// Store a zlib stream from raw bytes (stored deflate blocks, no compression).
std::vector<uint8_t> zlib_store(const std::vector<uint8_t>& raw) {
  std::vector<uint8_t> z;
  z.push_back(0x78);
  z.push_back(0x01);
  size_t off = 0;
  while (off < raw.size()) {
    size_t len = std::min<size_t>(65535, raw.size() - off);
    uint8_t bfinal = (off + len >= raw.size()) ? 1 : 0;
    z.push_back(bfinal);
    auto put_u16_le = [&](uint16_t v) {
      z.push_back(static_cast<uint8_t>(v & 0xff));
      z.push_back(static_cast<uint8_t>((v >> 8) & 0xff));
    };
    put_u16_le(static_cast<uint16_t>(len));
    put_u16_le(static_cast<uint16_t>(~len & 0xffff));
    z.insert(z.end(), raw.begin() + off, raw.begin() + off + len);
    off += len;
  }
  uint32_t ad = adler32(raw.data(), raw.size());
  z.push_back(static_cast<uint8_t>((ad >> 24) & 0xff));
  z.push_back(static_cast<uint8_t>((ad >> 16) & 0xff));
  z.push_back(static_cast<uint8_t>((ad >> 8) & 0xff));
  z.push_back(static_cast<uint8_t>(ad & 0xff));
  return z;
}

// Inverse of zlib_store: parse stored blocks and return raw bytes.
std::vector<uint8_t> zlib_unstore(const std::vector<uint8_t>& z) {
  if (z.size() < 2) throw std::runtime_error("png: truncated zlib stream");
  size_t p = 2;  // skip zlib header
  std::vector<uint8_t> raw;
  while (p < z.size()) {
    uint8_t b = z[p++];
    if ((b & 0x06) != 0) throw std::runtime_error("png: only stored deflate blocks supported");
    uint16_t len = uint16_t(z[p]) | (uint16_t(z[p + 1]) << 8);
    p += 2;
    p += 2;  // NLEN
    size_t avail = z.size() - p;
    if (len > avail) len = static_cast<uint16_t>(avail);
    raw.insert(raw.end(), z.begin() + p, z.begin() + p + len);
    p += len;
    if (b & 1) break;
  }
  return raw;
}

}  // namespace

void write_ppm(const std::string& path, const ImageData& img) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f << "P6\n" << img.width << " " << img.height << "\n255\n";
  f.write(reinterpret_cast<const char*>(img.pixels.data()), img.pixels.size());
}

void write_png(const std::string& path, const ImageData& img) {
  int ch = img.channels;
  if (ch != 3 && ch != 4) throw std::runtime_error("png: unsupported channel count");
  int w = img.width, h = img.height;

  // Raw scanlines: filter byte 0 + pixels.
  std::vector<uint8_t> raw;
  size_t row_bytes = static_cast<size_t>(w) * ch;
  raw.reserve((h * (1 + row_bytes)));
  for (int i = 0; i < h; ++i) {
    raw.push_back(0);
    raw.insert(raw.end(), img.pixels.begin() + i * row_bytes,
               img.pixels.begin() + (i + 1) * row_bytes);
  }
  std::vector<uint8_t> z = zlib_store(raw);

  std::vector<uint8_t> out;
  const uint8_t sig[8] = {0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a};
  out.insert(out.end(), sig, sig + 8);

  std::vector<uint8_t> ihdr(13);
  auto put32 = [&](size_t off, uint32_t v) {
    ihdr[off] = static_cast<uint8_t>((v >> 24) & 0xff);
    ihdr[off + 1] = static_cast<uint8_t>((v >> 16) & 0xff);
    ihdr[off + 2] = static_cast<uint8_t>((v >> 8) & 0xff);
    ihdr[off + 3] = static_cast<uint8_t>(v & 0xff);
  };
  put32(0, static_cast<uint32_t>(w));
  put32(4, static_cast<uint32_t>(h));
  ihdr[8] = 8;             // bit depth
  ihdr[9] = ch == 4 ? 6 : 2;  // color type: RGBA / RGB
  ihdr[10] = 0;            // compression
  ihdr[11] = 0;            // filter
  ihdr[12] = 0;            // interlace
  chunk(out, "IHDR", ihdr);
  chunk(out, "IDAT", z);
  chunk(out, "IEND", {});

  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  f.write(reinterpret_cast<const char*>(out.data()), out.size());
}

void write_image(const std::string& path, const ImageData& img) {
  if (path.size() >= 4 && path.substr(path.size() - 4) == ".ppm") write_ppm(path, img);
  else write_png(path, img);
}

ImageData read_image(const std::string& path) {
  auto bytes = read_file(path);
  if (bytes.size() >= 8 && std::memcmp(bytes.data() + 1, "PNG", 3) == 0) {
    // PNG.
    size_t p = 8;
    int w = 0, h = 0, color = 0;
    std::vector<uint8_t> idat;
    while (p + 8 <= bytes.size()) {
      uint32_t len = (uint32_t(bytes[p]) << 24) | (uint32_t(bytes[p + 1]) << 16) |
                     (uint32_t(bytes[p + 2]) << 8) | bytes[p + 3];
      std::string type(bytes.begin() + p + 4, bytes.begin() + p + 8);
      const uint8_t* data = bytes.data() + p + 8;
      if (type == "IHDR") {
        w = (data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3];
        h = (data[4] << 24) | (data[5] << 16) | (data[6] << 8) | data[7];
        color = data[9];
      } else if (type == "IDAT") {
        idat.insert(idat.end(), data, data + len);
      }
      p += 8 + len + 4;
    }
    std::vector<uint8_t> raw = zlib_unstore(idat);
    int ch = (color == 6) ? 4 : 3;
    ImageData img;
    img.width = w;
    img.height = h;
    img.channels = ch;
    size_t row_bytes = static_cast<size_t>(w) * ch;
    img.pixels.resize(w * h * ch);
    for (int i = 0; i < h; ++i) {
      size_t row_off = i * (1 + row_bytes);
      if (raw[row_off] != 0)
        throw std::runtime_error("png: only filter type 0 round-trip supported");
      std::copy(raw.begin() + row_off + 1, raw.begin() + row_off + 1 + row_bytes,
                img.pixels.begin() + i * row_bytes);
    }
    return img;
  }

  // PPM P6.
  std::string text(bytes.begin(), bytes.begin() + std::min<size_t>(40, bytes.size()));
  if (text.rfind("P6", 0) != 0) throw std::runtime_error("unsupported image format: " + path);
  size_t pos = 0;
  auto next_int = [&](const std::vector<uint8_t>& b, size_t& p) {
    while (p < b.size() && (b[p] == ' ' || b[p] == '\n' || b[p] == '\r' || b[p] == '\t')) ++p;
    int v = 0;
    while (p < b.size() && std::isdigit(b[p])) { v = v * 10 + (b[p] - '0'); ++p; }
    return v;
  };
  pos = 2;
  int w = next_int(bytes, pos);
  int h = next_int(bytes, pos);
  next_int(bytes, pos);  // maxval
  while (pos < bytes.size() && bytes[pos] == '\n') ++pos;
  ImageData img;
  img.width = w;
  img.height = h;
  img.channels = 3;
  img.pixels.assign(bytes.begin() + pos, bytes.end());
  return img;
}

}  // namespace qwenimage
}  // namespace coffin
