// Coffin.cpp -- 图像解码与预处理实现（对应 Python serving 图像前端）。

#include "coffin/image_io.hpp"

#include <algorithm>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_set>

#ifdef COFFIN_HAVE_ZLIB
#include <zlib.h>
#endif

namespace coffin {

namespace {

// base64 字母表
int b64_val(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

const std::unordered_set<std::string> kImageMimes = {
    "image/png", "image/jpeg", "image/jpg", "image/webp", "image/bmp", "image/gif"};

std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

// IHDR and the pixel limit bound the output even for highly compressed input.
std::vector<unsigned char> inflate_png(const std::vector<unsigned char>& z, size_t expected) {
  if (z.size() < 6) throw std::runtime_error("png: truncated zlib stream");
#ifdef COFFIN_HAVE_ZLIB
  if (expected > std::numeric_limits<uLongf>::max() || z.size() > std::numeric_limits<uLong>::max())
    throw std::runtime_error("png: zlib stream too large");
  std::vector<unsigned char> raw(expected);
  uLongf size = static_cast<uLongf>(expected);
  if (uncompress(raw.data(), &size, z.data(), static_cast<uLong>(z.size())) != Z_OK ||
      size != expected)
    throw std::runtime_error("png: invalid zlib stream or scanline length");
#else
  // The built-in PNG writers emit stored blocks followed by an Adler-32 trailer.
  size_t p = 2;
  std::vector<unsigned char> raw;
  const size_t end = z.size() - 4;
  for (;;) {
    if (end - p < 5) throw std::runtime_error("png: truncated deflate block");
    unsigned char b = z[p++];
    if ((b & 0x06) != 0) throw std::runtime_error("png: compressed input requires a build with zlib");
    size_t len = z[p] | (z[p + 1] << 8);
    size_t nlen = z[p + 2] | (z[p + 3] << 8);
    p += 4;
    if ((len ^ nlen) != 0xffff || len > end - p || len > expected - raw.size())
      throw std::runtime_error("png: invalid stored block length");
    raw.insert(raw.end(), z.begin() + p, z.begin() + p + len);
    p += len;
    if (b & 1) break;
  }
  if (raw.size() != expected || p != end) throw std::runtime_error("png: invalid scanline length");
#endif
  return raw;
}

// PNG 解码：8-bit、filter 0/Sub/Up/Average/Paeth，灰度/RGB/RGBA/灰度alpha。
ImageData decode_png(const std::vector<unsigned char>& raw, int max_decode_pixels) {
  if (raw.size() < 8 || std::memcmp(raw.data(), "\x89PNG\r\n\x1a\n", 8) != 0) {
    throw std::runtime_error("unsupported image format: not a PNG");
  }
  size_t p = 8;
  int w = 0, h = 0, bit_depth = 0, color_type = 0;
  std::vector<unsigned char> idat;
  bool have_end = false;
  while (raw.size() - p >= 12) {
    uint32_t len = (uint32_t(raw[p]) << 24) | (uint32_t(raw[p + 1]) << 16) |
                   (uint32_t(raw[p + 2]) << 8) | raw[p + 3];
    if (len > raw.size() - p - 12) throw std::runtime_error("png: truncated chunk");
    std::string type(raw.begin() + p + 4, raw.begin() + p + 8);
    const unsigned char* data = raw.data() + p + 8;
    if (type == "IHDR") {
      if (p != 8 || len != 13 || data[0] >= 128 || data[4] >= 128)
        throw std::runtime_error("png: invalid IHDR");
      if (data[10] || data[11] || data[12])
        throw std::runtime_error("png: unsupported compression, filter or interlace method");
      w = (data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3];
      h = (data[4] << 24) | (data[5] << 16) | (data[6] << 8) | data[7];
      bit_depth = data[8];
      color_type = data[9];
    } else if (type == "IDAT") {
      idat.insert(idat.end(), data, data + len);
    } else if (type == "IEND") {
      have_end = len == 0;
      break;
    }
    p += size_t{12} + len;
  }
  if (!have_end) throw std::runtime_error("png: missing or invalid IEND");
  if (w <= 0 || h <= 0) throw std::runtime_error("png: invalid dimensions");
  if (static_cast<int64_t>(w) * h > max_decode_pixels) {
    throw std::runtime_error("image exceeds decode pixel limit");
  }
  if (bit_depth != 8) throw std::runtime_error("png: only 8-bit depth supported");

  int ch;
  switch (color_type) {
    case 0: ch = 1; break;
    case 2: ch = 3; break;
    case 4: ch = 2; break;
    case 6: ch = 4; break;
    default: throw std::runtime_error("png: unsupported color type");
  }

  const uint64_t scan_size = (uint64_t(w) * ch + 1) * h;
  if (scan_size > std::numeric_limits<size_t>::max() ||
      uint64_t(w) * h * 3 > std::numeric_limits<size_t>::max())
    throw std::runtime_error("png: image too large");
  const auto raw_scan = inflate_png(idat, static_cast<size_t>(scan_size));
  const size_t row_bytes = static_cast<size_t>(w) * ch;
  ImageData img;
  img.width = w;
  img.height = h;
  img.channels = 3;
  img.pixels.resize(static_cast<size_t>(w) * h * 3, 0);

  std::vector<unsigned char> prev(row_bytes, 0);
  std::vector<unsigned char> cur(row_bytes, 0);
  for (int y = 0; y < h; ++y) {
    size_t row_off = y * (1 + row_bytes);
    unsigned char filt = raw_scan[row_off];
    std::copy(raw_scan.begin() + row_off + 1,
              raw_scan.begin() + row_off + 1 + row_bytes, cur.begin());
    // 逆滤波（None/Sub/Up/Average/Paeth）。
    for (size_t i = 0; i < row_bytes; ++i) {
      unsigned char a = i >= static_cast<size_t>(ch) ? cur[i - ch] : 0;
      unsigned char b = prev[i];
      unsigned char c = i >= static_cast<size_t>(ch) ? prev[i - ch] : 0;
      int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
      unsigned char pred = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c);
      unsigned char v = cur[i];
      if (filt == 0) {
        cur[i] = v;
      } else if (filt == 1) {
        cur[i] = static_cast<unsigned char>(v + a);
      } else if (filt == 2) {
        cur[i] = static_cast<unsigned char>(v + b);
      } else if (filt == 3) {
        cur[i] = static_cast<unsigned char>(v + ((a + b) >> 1));
      } else if (filt == 4) {
        cur[i] = static_cast<unsigned char>(v + pred);
      } else {
        throw std::runtime_error("png: unsupported filter type");
      }
    }
    for (int x = 0; x < w; ++x) {
      unsigned char r = 0, g = 0, b = 0;
      const size_t offset = static_cast<size_t>(x) * ch;
      if (ch <= 2) {
        r = g = b = cur[offset];
      } else {
        r = cur[offset]; g = cur[offset + 1]; b = cur[offset + 2];
      }
      size_t dst = (static_cast<size_t>(y) * w + x) * 3;
      img.pixels[dst] = r;
      img.pixels[dst + 1] = g;
      img.pixels[dst + 2] = b;
    }
    prev.swap(cur);
  }
  return img;
}

ImageData decode_ppm(const std::vector<unsigned char>& raw, int max_decode_pixels) {
  size_t p = 0;
  auto skip_ws_comments = [&]() {
    while (p < raw.size()) {
      while (p < raw.size() && (raw[p] == ' ' || raw[p] == '\n' || raw[p] == '\r' ||
                                raw[p] == '\t')) ++p;
      if (p < raw.size() && raw[p] == '#') {
        while (p < raw.size() && raw[p] != '\n') ++p;
      } else break;
    }
  };
  skip_ws_comments();
  if (p + 2 > raw.size() || raw[p] != 'P' || raw[p + 1] != '6') {
    throw std::runtime_error("unsupported image format: not a PPM P6");
  }
  p += 2;
  auto next_int = [&]() {
    skip_ws_comments();
    int v = 0;
    while (p < raw.size() && std::isdigit(raw[p])) { v = v * 10 + (raw[p] - '0'); ++p; }
    return v;
  };
  int w = next_int();
  int h = next_int();
  next_int();  // maxval
  if (w <= 0 || h <= 0) throw std::runtime_error("ppm: invalid dimensions");
  if (static_cast<int64_t>(w) * h > max_decode_pixels) {
    throw std::runtime_error("image exceeds decode pixel limit");
  }
  skip_ws_comments();
  ImageData img;
  img.width = w;
  img.height = h;
  img.channels = 3;
  img.pixels.assign(raw.begin() + p, raw.end());
  if (img.pixels.size() < static_cast<size_t>(w) * h * 3) {
    throw std::runtime_error("ppm: truncated pixel data");
  }
  img.pixels.resize(static_cast<size_t>(w) * h * 3);
  return img;
}

}  // namespace

std::vector<unsigned char> base64_decode(const std::string& b64) {
  std::vector<unsigned char> out;
  out.reserve(b64.size() * 3 / 4);
  int acc = 0, bits = 0;
  int pad = 0;
  for (size_t i = 0; i < b64.size(); ++i) {
    char c = b64[i];
    if (c == '=') { ++pad; continue; }
    if (pad > 0) throw std::runtime_error("base64: padding in the middle");
    int v = b64_val(c);
    if (v < 0) throw std::runtime_error("base64: invalid character");
    acc = (acc << 6) | v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<unsigned char>((acc >> bits) & 0xffu));
    }
  }
  if (pad > 2) throw std::runtime_error("base64: too much padding");
  return out;
}

std::string base64_encode(const std::vector<unsigned char>& bytes) {
  static const char tbl[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 3 <= bytes.size(); i += 3) {
    int v = (bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2];
    out.push_back(tbl[(v >> 18) & 63]);
    out.push_back(tbl[(v >> 12) & 63]);
    out.push_back(tbl[(v >> 6) & 63]);
    out.push_back(tbl[v & 63]);
  }
  if (size_t rem = bytes.size() - i; rem > 0) {
    int v = bytes[i] << 16;
    if (rem == 2) v |= bytes[i + 1] << 8;
    out.push_back(tbl[(v >> 18) & 63]);
    out.push_back(tbl[(v >> 12) & 63]);
    out.push_back(rem == 2 ? tbl[(v >> 6) & 63] : '=');
    out.push_back('=');
  }
  return out;
}

DataUrlMeta parse_data_url(const std::string& url_in, int max_bytes) {
  if (url_in.empty()) throw std::runtime_error("image_url.url must be a non-empty string");
  std::string url = url_in;
  size_t a = url.find_first_not_of(" \t\r\n");
  size_t b = url.find_last_not_of(" \t\r\n");
  if (a == std::string::npos) throw std::runtime_error("image_url.url must be non-empty");
  url = url.substr(a, b - a + 1);

  if (url.rfind("data:", 0) != 0) {
    std::string low = lower(url);
    if (low.rfind("http://", 0) == 0 || low.rfind("https://", 0) == 0) {
      throw std::runtime_error(
          "only `data:` URLs are supported for image_url; this build does not "
          "fetch remote images -- send the bytes inline as "
          "`data:image/png;base64,...`");
    }
    throw std::runtime_error("image_url.url must be a `data:image/<type>;base64,<payload>` URL");
  }
  const std::string rest = url.substr(5);
  size_t comma = rest.find(',');
  if (comma == std::string::npos) {
    throw std::runtime_error("image_url.url must be a `data:image/<type>;base64,<payload>` URL");
  }
  std::string head = rest.substr(0, comma);
  std::string data = rest.substr(comma + 1);

  // head: mime 或 mime;base64
  size_t semi = head.find(';');
  std::string mime = semi == std::string::npos ? head : head.substr(0, semi);
  std::string params = semi == std::string::npos ? "" : head.substr(semi + 1);
  mime = lower(mime);
  params = lower(params);
  if (mime.empty()) mime = "image/png";
  if (mime == "image/jpg") mime = "image/jpeg";
  if (!kImageMimes.count(mime)) {
    throw std::runtime_error("unsupported image type " + mime +
                             "; supported: image/png, image/jpeg, image/webp, image/bmp, image/gif");
  }
  if (params.find("base64") == std::string::npos) {
    throw std::runtime_error("image_url.url must be base64-encoded (data:...;base64,)");
  }
  std::string cleaned;
  for (char c : data) {
    if (!std::isspace(static_cast<unsigned char>(c))) cleaned.push_back(c);
  }
  if (cleaned.empty()) throw std::runtime_error("image_url.url carries no data");

  // base64 字符集预检：非法字符在这里就报 400，避免漏到引擎变成 500。
  int pad = 0;
  for (size_t i = 0; i < cleaned.size(); ++i) {
    char c = cleaned[i];
    if (c == '=') { ++pad; continue; }
    if (pad > 0 || b64_val(c) < 0) {
      throw std::runtime_error("image_url.url is not valid base64");
    }
  }
  if (static_cast<int>(cleaned.size()) > max_bytes) {
    throw std::runtime_error("image is over the per-image base64 limit; downscale it first");
  }
  DataUrlMeta out;
  out.b64 = cleaned;
  out.mime = mime;
  return out;
}

DataUrlImage decode_data_url(const std::string& url, int max_bytes) {
  DataUrlMeta meta = parse_data_url(url, max_bytes);
  std::vector<unsigned char> raw;
  try {
    raw = base64_decode(meta.b64);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("image_url.url is not valid base64: ") + e.what());
  }
  if (raw.empty()) throw std::runtime_error("image_url.url decodes to zero bytes");
  DataUrlImage out;
  out.bytes = std::move(raw);
  out.mime = meta.mime;
  return out;
}

ImageData decode_image_bytes(const std::vector<unsigned char>& raw,
                             const std::string& mime, int max_decode_pixels) {
  if (raw.empty()) throw std::runtime_error("image payload decodes to zero bytes");
  // 按魔数分流，mime 只用于报错文本。
  bool png = raw.size() >= 8 && raw[0] == 0x89 && std::memcmp(raw.data() + 1, "PNG", 3) == 0;
  bool ppm = raw.size() >= 2 && raw[0] == 'P' && raw[1] == '6';
  if (png) return decode_png(raw, max_decode_pixels);
  if (ppm) return decode_ppm(raw, max_decode_pixels);
  throw std::runtime_error("image could not be decoded (" + mime +
                           "): this build only supports PNG and PPM P6");
}

ImageData decode_b64_image(const std::string& b64, const std::string& mime,
                            int max_decode_pixels) {
  std::vector<unsigned char> raw = base64_decode(b64);
  return decode_image_bytes(raw, mime, max_decode_pixels);
}

ImageData resize_to_grid(const ImageData& img, int patch_size, int spatial_merge_size,
                         int min_pixels, int max_pixels) {
  if (img.width <= 0 || img.height <= 0) throw std::runtime_error("resize: empty image");
  const int grid_step = patch_size * spatial_merge_size;
  double area = static_cast<double>(img.width) * img.height;
  double scale = 1.0;
  if (min_pixels > 0 && area < min_pixels) {
    scale = std::sqrt(static_cast<double>(min_pixels) / area);
  } else if (max_pixels > 0 && area > max_pixels) {
    scale = std::sqrt(static_cast<double>(max_pixels) / area);
  }
  int new_w = static_cast<int>(std::llround(img.width * scale));
  int new_h = static_cast<int>(std::llround(img.height * scale));
  if (grid_step > 1) {
    new_w = ((new_w + grid_step - 1) / grid_step) * grid_step;
    new_h = ((new_h + grid_step - 1) / grid_step) * grid_step;
  }
  if (new_w < grid_step) new_w = grid_step;
  if (new_h < grid_step) new_h = grid_step;

  ImageData out;
  out.width = new_w;
  out.height = new_h;
  out.channels = 3;
  out.pixels.assign(static_cast<size_t>(new_w) * new_h * 3, 0);

  for (int y = 0; y < new_h; ++y) {
    int sy = static_cast<int>(std::llround(static_cast<double>(y) * img.height / new_h));
    sy = std::min(sy, img.height - 1);
    for (int x = 0; x < new_w; ++x) {
      int sx = static_cast<int>(std::llround(static_cast<double>(x) * img.width / new_w));
      sx = std::min(sx, img.width - 1);
      size_t src = (static_cast<size_t>(sy) * img.width + sx) * 3;
      size_t dst = (static_cast<size_t>(y) * new_w + x) * 3;
      out.pixels[dst] = img.pixels[src];
      out.pixels[dst + 1] = img.pixels[src + 1];
      out.pixels[dst + 2] = img.pixels[src + 2];
    }
  }
  return out;
}

}  // namespace coffin
