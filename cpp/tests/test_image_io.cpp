// Coffin.cpp -- 图像解码 / 预处理 / data URL 校验单测。
#include "test_util.hpp"

#include "coffin/image_io.hpp"
#include "coffin/mm.hpp"

#include <cstdint>
#include <string>
#include <vector>

using namespace coffin;

namespace {

std::string ppm_data(int w, int h, unsigned char r, unsigned char g, unsigned char b) {
  std::string out = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
  out.reserve(out.size() + static_cast<size_t>(w) * h * 3);
  for (int i = 0; i < w * h; ++i) {
    out.push_back(static_cast<char>(r));
    out.push_back(static_cast<char>(g));
    out.push_back(static_cast<char>(b));
  }
  return out;
}

std::string data_url(const std::string& b64, const std::string& mime = "image/png") {
  return "data:" + mime + ";base64," + b64;
}

}  // namespace

TEST(image_io_base64_roundtrip) {
  std::vector<unsigned char> bytes;
  for (int i = 0; i < 200; ++i) bytes.push_back(static_cast<unsigned char>(i));
  std::string b64 = base64_encode(bytes);
  std::vector<unsigned char> back = base64_decode(b64);
  CHECK_EQ(back.size(), bytes.size());
  CHECK(back == bytes);
}

TEST(image_io_data_url_valid) {
  std::vector<unsigned char> raw(16, 0xAB);
  std::string b64 = base64_encode(raw);
  DataUrlMeta meta = parse_data_url(data_url(b64), 1 << 20);
  CHECK_EQ(meta.b64, b64);
  CHECK_EQ(meta.mime, std::string("image/png"));

  // image/jpg 归一到 image/jpeg。
  DataUrlMeta jpg = parse_data_url(data_url(b64, "image/jpg"), 1 << 20);
  CHECK_EQ(jpg.mime, std::string("image/jpeg"));
}

TEST(image_io_data_url_rejects_http) {
  CHECK_THROWS(parse_data_url("https://example.com/a.png", 1 << 20));
  CHECK_THROWS(parse_data_url("http://example.com/a.png", 1 << 20));
  CHECK_THROWS(parse_data_url("not-a-url", 1 << 20));
}

TEST(image_io_data_url_rejects_bad_mime_and_payload) {
  CHECK_THROWS(parse_data_url("data:image/svg+xml;base64,AAAA", 1 << 20));
  CHECK_THROWS(parse_data_url("data:image/png;base64,", 1 << 20));
  CHECK_THROWS(parse_data_url("data:image/png,AAAA", 1 << 20));
  CHECK_THROWS(parse_data_url("data:image/png;base64,!!!notbase64!!!", 1 << 20));
}

TEST(image_io_ppm_decode) {
  std::string ppm = ppm_data(2, 2, 255, 0, 0);
  std::string b64 = base64_encode(std::vector<unsigned char>(ppm.begin(), ppm.end()));
  ImageData pic = decode_b64_image(b64, "image/ppm", 1 << 20);
  CHECK_EQ(pic.width, 2);
  CHECK_EQ(pic.height, 2);
  CHECK_EQ(pic.channels, 3);
  CHECK_EQ(pic.pixels.size(), static_cast<size_t>(2 * 2 * 3));
  CHECK_EQ(pic.pixels[0], 255);
  CHECK_EQ(pic.pixels[1], 0);
  CHECK_EQ(pic.pixels[2], 0);
}

TEST(image_io_resize_pads_to_grid) {
  // 原图 3x3，patch=2、merge=2，网格步长 4；补边到 4x4。
  ImageData img;
  img.width = 3;
  img.height = 3;
  img.channels = 3;
  img.pixels.assign(3 * 3 * 3, 100);
  ImageData out = resize_to_grid(img, 2, 2, 0, 1 << 20);
  CHECK_EQ(out.width, 4);
  CHECK_EQ(out.height, 4);

  // 已经是网格整数倍时保持不变。
  ImageData square;
  square.width = 4;
  square.height = 4;
  square.channels = 3;
  square.pixels.assign(4 * 4 * 3, 0);
  ImageData same = resize_to_grid(square, 2, 2, 0, 1 << 20);
  CHECK_EQ(same.width, 4);
  CHECK_EQ(same.height, 4);
}

TEST(image_io_patch_normalize_shape) {
  // 2x2 图、patch=2、temporal=1：1 个 patch，patch_dim = 3*2*2 = 12。
  ImageData img;
  img.width = 2;
  img.height = 2;
  img.channels = 3;
  img.pixels.assign(2 * 2 * 3, 255);
  std::vector<float> pv = pixel_values_from_rgb(
      img.pixels.data(), img.width, img.height, img.channels, 2, 1);
  CHECK_EQ(pv.size(), static_cast<size_t>(1 * 3 * 2 * 2));
  std::vector<int> grid = grid_from_image(img.width, img.height, 2, 1);
  CHECK_EQ(grid.size(), 3);
  CHECK_EQ(grid[0], 1);
  CHECK_EQ(grid[1], 1);
  CHECK_EQ(grid[2], 1);
}
