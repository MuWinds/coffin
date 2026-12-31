// Coffin.cpp -- 请求级多模态编排实现。
#include "coffin/mm_prep.hpp"
#include "coffin/image_io.hpp"
#include "coffin/models/qwen4exp/qwen4exp.hpp"

#include <utility>

namespace coffin {

namespace {

template <typename ModelT>
PreparedMM prepare_request_mm_impl(const std::vector<ImagePart>& images, ModelT& model,
                                   const Tokenizer& tok, std::vector<int> prompt_ids,
                                   const ServerLimits& limits, bool vision_int8) {
  PreparedMM out;
  out.prompt_ids = std::move(prompt_ids);
  if (images.empty()) return out;
  (void)tok;

  if (!model.has_vision()) {
    throw std::runtime_error("this checkpoint was loaded without its vision tower; "
                             "restart with vision enabled to accept images");
  }
  const auto& vc = model.vision_config();

  std::vector<float> all_pixel;
  std::vector<int> all_grid;
  std::vector<std::vector<unsigned char>> chunks;
  chunks.reserve(images.size());

  for (const ImagePart& img : images) {
    std::vector<unsigned char> b64_bytes(img.b64.begin(), img.b64.end());
    chunks.push_back(std::move(b64_bytes));

    ImageData pic = decode_b64_image(img.b64, img.mime, limits.max_decode_pixels);
    pic = resize_to_grid(pic, vc.patch_size, vc.spatial_merge_size,
                          limits.image_min_pixels, limits.image_max_pixels);

    std::vector<float> pv = pixel_values_from_rgb(
        pic.pixels.data(), pic.width, pic.height, pic.channels,
        vc.patch_size, vc.temporal_patch_size, vc.spatial_merge_size);
    std::vector<int> grid =
        grid_from_image(pic.width, pic.height, vc.patch_size, vc.temporal_patch_size);

    all_pixel.insert(all_pixel.end(), pv.begin(), pv.end());
    all_grid.insert(all_grid.end(), grid.begin(), grid.end());
  }

  model.enable_vision(vision_int8);
  std::vector<float> embeds = model.image_embeds(all_pixel, all_grid);

  out.prompt_ids = expand_image_tokens(out.prompt_ids, all_grid, kImageTokenId,
                                       vc.spatial_merge_size);
  const std::string digest = image_digest(chunks);

  MMInput mm = make_mm(out.prompt_ids, embeds, all_grid, kImageTokenId,
                       vc.spatial_merge_size, digest);
  out.mm = std::shared_ptr<MMInput>(std::make_shared<MMInput>(std::move(mm)));
  return out;
}

}  // namespace

PreparedMM prepare_request_mm(const std::vector<ImagePart>& images, Qwen35& model,
                              const Tokenizer& tok, std::vector<int> prompt_ids,
                              const ServerLimits& limits, bool vision_int8) {
  return prepare_request_mm_impl(images, model, tok, std::move(prompt_ids), limits,
                                 vision_int8);
}

PreparedMM prepare_request_mm(const std::vector<ImagePart>& images, Qwen4Exp& model,
                              const Tokenizer& tok, std::vector<int> prompt_ids,
                              const ServerLimits& limits, bool vision_int8) {
  return prepare_request_mm_impl(images, model, tok, std::move(prompt_ids), limits,
                                 vision_int8);
}

}  // namespace coffin
