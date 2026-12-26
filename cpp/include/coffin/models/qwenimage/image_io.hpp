// Minimal zero-dependency PPM / PNG image IO for the qwenimage CLI and tests.
//
// PNG encoding uses zlib stored (uncompressed) blocks, so the bundled decoder
// can round-trip our own output without a DEFLATE inflator.
#pragma once

#include "coffin/models/qwenimage/common.hpp"

#include <string>
#include <vector>

namespace coffin {
namespace qwenimage {

// Read a PPM (P6) or PNG file. Throws std::runtime_error on unsupported format.
ImageData read_image(const std::string& path);

void write_ppm(const std::string& path, const ImageData& img);
void write_png(const std::string& path, const ImageData& img);

// Dispatch by extension; `.ppm` -> PPM, `.png` -> PNG.
void write_image(const std::string& path, const ImageData& img);

}  // namespace qwenimage
}  // namespace coffin
