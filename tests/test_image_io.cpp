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

TEST(image_io_png_stored_and_invalid_lengths) {
  const auto png = base64_decode(
      "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAQAAABeK7cBAAAAEElEQVR4AQEFAPr/ACX/XA8EXQGQzRqWqwAAAABJRU5ErkJggg==");
  const auto img = decode_image_bytes(png, "image/png", 2);
  const std::vector<unsigned char> expected{37, 37, 37, 92, 92, 92};
  CHECK(img.pixels == expected);
  CHECK_THROWS(decode_image_bytes(png, "image/png", 1));
  for (size_t n = 0; n < png.size(); ++n) {
    std::vector<unsigned char> truncated(png.begin(), png.begin() + n);
    CHECK_THROWS(decode_image_bytes(truncated, "image/png", 2));
  }
  for (int width : {1, 3}) {
    auto bad = png;
    bad[19] = static_cast<unsigned char>(width);
    CHECK_THROWS(decode_image_bytes(bad, "image/png", 3));
  }
  auto bad = png;
  bad[33] = 255;  // IDAT length exceeds input
  CHECK_THROWS(decode_image_bytes(bad, "image/png", 2));
}

#ifdef COFFIN_HAVE_ZLIB
TEST(image_io_png_fixed_huffman_rgba_sub_filter) {
  const auto img = decode_b64_image(
      "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGPkEVH+z8jEzAAABtsBSuoM7gwAAAAASUVORK5CYII=",
      "image/png", 2);
  const std::vector<unsigned char> expected{12, 20, 35, 13, 22, 38};
  CHECK(img.pixels == expected);
}

TEST(image_io_png_dynamic_huffman_split_idat) {
  auto png = base64_decode(
      "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAB0lEQVR4nO3PsQkAF0FBAAAAAHNJREFUIBDAwO9trd1/"
      "TIewOIRABrjM2ufrhgsa0IIGtKABLWhACxrQgga0oAEtaEALGtCCBrSgAS1oQAsa0IIGtKABLWhACxrQgga0oAEtaEAL"
      "GtCCBrSgAS1oQAsa0IIGtKABLWhACxrQgga0oAEteOwCZCLQLmRfhX8AAAAASUVORK5CYII=");
  const auto img = decode_image_bytes(png, "image/png", 4096);
  CHECK_EQ(img.width, 64);
  CHECK_EQ(img.height, 64);
  CHECK_EQ(img.pixels.size(), 4096u * 3);
  const unsigned char rgb[] = {11, 20, 30};
  for (size_t i = 0; i < img.pixels.size(); ++i) CHECK_EQ(img.pixels[i], rgb[i % 3]);
  png[png.size() - 17] ^= 1;  // Corrupt the zlib checksum.
  CHECK_THROWS(decode_image_bytes(png, "image/png", 4096));
}
#endif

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

TEST(image_io_patch_layout_merge_order_and_temporal_copy) {
  // 8x8 image, patch=2, temporal=2, merge=2 -> 4x4 patches, 16 rows, patch_dim=24.
  // Row order is merge-block order (block_row, block_col, intra_r, intra_c), row
  // layout is (C, T, ph, pw), and static frames duplicate along T.
  const int W = 8, H = 8, P = 2, T = 2, M = 2;
  std::vector<unsigned char> rgb(static_cast<size_t>(W) * H * 3);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const int v = (y * W + x) % 256;
      rgb[(y * W + x) * 3 + 0] = static_cast<unsigned char>(v);
      rgb[(y * W + x) * 3 + 1] = static_cast<unsigned char>((v * 3) % 256);
      rgb[(y * W + x) * 3 + 2] = static_cast<unsigned char>((v * 5) % 256);
    }
  }
  std::vector<float> pv = pixel_values_from_rgb(rgb.data(), W, H, 3, P, T, M);
  const int patch_dim = 3 * T * P * P;
  CHECK_EQ(pv.size(), static_cast<size_t>(16 * patch_dim));
  const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  const float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  // Merge order: token 2 = block(0,0) intra(1,0) = patch row 1, col 0
  // (row-major order would have been patch row 0, col 2).
  for (int tok : {0, 1, 2, 3, 4, 9, 15}) {
    const int br = tok / 8, rem = tok % 8;
    const int bc = rem / 4, intra = rem % 4;
    const int row = br * M + intra / M;
    const int col = bc * M + intra % M;
    for (int c = 0; c < 3; ++c) {
      for (int t = 0; t < T; ++t) {
        for (int pr = 0; pr < P; ++pr) {
          for (int pc = 0; pc < P; ++pc) {
            const int y = row * P + pr, x = col * P + pc;
            const float v = static_cast<float>(rgb[(y * W + x) * 3 + c]) / 255.0f;
            const float expected = (v - mean[c]) / stdv[c];
            const int idx = ((c * T + t) * P + pr) * P + pc;
            CHECK_NEAR(pv[tok * patch_dim + idx], expected, 1e-6f);
          }
        }
      }
    }
  }
}
