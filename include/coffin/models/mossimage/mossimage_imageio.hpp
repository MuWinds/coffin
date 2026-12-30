// Coffin.cpp -- minimal image I/O for MOSS-Image output (no third-party libs).
//
// PPM (P6) writer: trivial, opens in any viewer.
// PNG writer: zlib stored blocks (BTYPE=00), Adler32 per block, CRC32 per chunk;
// only filter type 0 (raw scanlines) is produced. A minimal matching decoder is
// provided for round-trip smoke tests (it only supports the layout this writer
// emits: 8-bit RGB/RGBA, stored deflate blocks).
#pragma once

#include "coffin/tensor.hpp"

#include <string>

namespace coffin {

// Convert a [3, H, W] fp32 image (approx [-1, 1], unclipped) to [H, W, 3] uint8.
Tensor image_to_uint8_hwc(const Tensor& chw_f32);

// Write a [H, W, 3] uint8 tensor as a P6 PPM file.
bool write_ppm(const std::string& path, const Tensor& hwc_u8);

// Write a [H, W, 3] uint8 tensor as a PNG file.
bool write_png(const std::string& path, const Tensor& hwc_u8);

// Minimal PNG reader for the round-trip test. Returns a [H, W, 3] uint8 tensor.
// Throws std::runtime_error on unsupported/truncated input.
Tensor read_png(const std::string& path);

}  // namespace coffin
