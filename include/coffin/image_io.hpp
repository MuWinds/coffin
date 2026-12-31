// Coffin.cpp -- 图像解码与预处理（对齐 Python serving 图像前端）。
//
// 对应 ``entrypoints/openai/request.py`` 的 data URL 解析与 ``runtime_parts.py`` 的
// 图像解码/缩放：base64 校验、PNG/PPM 解码到 RGB、按 min/max pixels 保持长宽比缩放，
// 再补边到 patch 网格整数倍。归一化在 ``pixel_values_from_rgb`` 里完成。
//
// 公共接口只依赖标准库。实现可用系统 zlib 解码压缩 PNG。
#pragma once

#include <string>
#include <vector>

namespace coffin {

// 解码后的 RGB 图像，HWC 三通道。
struct ImageData {
  int width = 0;
  int height = 0;
  int channels = 3;
  std::vector<unsigned char> pixels;  // HWC，长度 = width * height * 3
};

// 严格 base64 解码：非法字符 / 长度不对齐抛 ``std::runtime_error``。
std::vector<unsigned char> base64_decode(const std::string& b64);

// 标准 base64 编码（无换行）。
std::string base64_encode(const std::vector<unsigned char>& bytes);

// 由 base64 载荷 + 媒体类型直接解码出 RGB 图像（跳过 URL 形状校验）。
ImageData decode_b64_image(const std::string& b64, const std::string& mime,
                           int max_decode_pixels);

// 解析后的 data URL：base64 载荷 + 归一化媒体类型（``image/jpg`` 归一到 ``image/jpeg``）。
struct DataUrlMeta {
  std::string b64;
  std::string mime;
};

// 解析后的 data URL：原始字节 + 归一化媒体类型。
struct DataUrlImage {
  std::vector<unsigned char> bytes;
  std::string mime;
};

// 只做 URL 形状 / 媒体类型 / base64 字符集校验，返回清洗后的 base64 载荷与 mime，
// 不解码像素。解码推迟到预处理阶段。
DataUrlMeta parse_data_url(const std::string& url, int max_bytes);

// 解析 ``data:<mime>[;base64],<payload>`` 并解码成原始字节。
//
// 拒绝：非 data URL（含远端 http(s)）、未知媒体类型、非 base64、空载荷、解码为零字节、
// 或超过 ``max_bytes`` 字节。报错信息可直接转发给客户端。
DataUrlImage decode_data_url(const std::string& url, int max_bytes);

// 把 PNG / PPM(P6) 原始字节解码成 RGB。解码后像素数超过 ``max_decode_pixels`` 抛错。
// 不支持的格式 / 截断文件抛 ``std::runtime_error``。
ImageData decode_image_bytes(const std::vector<unsigned char>& raw,
                             const std::string& mime, int max_decode_pixels);

// 按 Qwen 视觉处理器规则缩放并补边。
//
// 保持长宽比：面积落在 ``[min_pixels, max_pixels]`` 区间；不足下限则放大，超过上限则
// 缩小。宽高再向上取整到 ``patch_size * spatial_merge_size`` 的整数倍，不足部分补黑边。
ImageData resize_to_grid(const ImageData& img, int patch_size, int spatial_merge_size,
                         int min_pixels, int max_pixels);

}  // namespace coffin
