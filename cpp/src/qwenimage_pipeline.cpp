// Pipeline orchestration port (see include/coffin/qwenimage/pipeline.hpp).

#include "coffin/qwenimage/pipeline.hpp"

#include "coffin/qwenimage/image_io.hpp"
#include "coffin/qwenimage/prompt.hpp"
#include "qwenimage_internal.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace coffin {
namespace qwenimage {

struct Pipeline::Impl {
  std::string model_dir;
  Vae vae;
  Scheduler sched;
  float theta = 10000.0f;
  bool verbose = false;
  std::unique_ptr<TextEncoder> text;
  std::unique_ptr<Dit> dit;
  std::unique_ptr<Prompter> prompter;

  Impl(const std::string& dir, bool v) : model_dir(dir), vae(dir + "/vae"), verbose(v) {
    Json sc = read_json_file(dir + "/scheduler/scheduler_config.json");
    sched = Scheduler(
        sc.get_int("num_train_timesteps", 1000),
        static_cast<float>(sc.get_number("shift_terminal", 0.02)),
        static_cast<float>(sc.get_number("base_image_seq_len", 256)),
        static_cast<float>(sc.get_number("max_image_seq_len", 8192)),
        static_cast<float>(sc.get_number("base_shift", 0.5)),
        static_cast<float>(sc.get_number("max_shift", 0.9)));
    Json tc = read_json_file(dir + "/transformer/config.json");
    theta = static_cast<float>(tc.get_number("rope_theta", 10000.0));
  }
};

Pipeline::Pipeline(const std::string& model_dir, bool verbose) {
  impl_ = std::make_unique<Impl>(model_dir, verbose);
  theta_ = impl_->theta;
}

Pipeline::~Pipeline() = default;

Vae& Pipeline::vae() { return impl_->vae; }
Scheduler& Pipeline::scheduler() { return impl_->sched; }

TextEncoder& Pipeline::text() {
  if (!impl_->text) impl_->text = std::make_unique<TextEncoder>(impl_->model_dir + "/text_encoder");
  return *impl_->text;
}

Dit& Pipeline::dit() {
  if (!impl_->dit) impl_->dit = std::make_unique<Dit>(impl_->model_dir + "/transformer");
  return *impl_->dit;
}

Prompter& Pipeline::prompter() {
  if (!impl_->prompter) impl_->prompter = std::make_unique<Prompter>(impl_->model_dir);
  return *impl_->prompter;
}

namespace {

// Pad (zero) or truncate a [S, h] condition so its row count matches the cond
// branch. The DiT plan is built once from the cond sequence; the uncond
// condition must occupy the same number of text rows.
TensorF align_rows(TensorF t, int rows) {
  const int h = t.size(1);
  if (t.size(0) == rows) return t;
  TensorF out({rows, h});
  out.data.resize(static_cast<size_t>(rows) * h, 0.0f);
  const int copy = std::min(static_cast<int>(t.size(0)), rows);
  std::copy(t.data.begin(), t.data.begin() + static_cast<size_t>(copy) * h,
            out.data.begin());
  return out;
}

// Pack target latent rows into a [ch, h, w] latent for the VAE decoder.
TensorF pack_latent(const std::vector<float>& x, int n_tgt, int ch, int h, int w) {
  TensorF z({ch, h, w});
  z.data.resize(static_cast<size_t>(ch) * h * w);
  for (int r = 0; r < n_tgt; ++r) {
    for (int c = 0; c < ch; ++c)
      z.data[c * h * w + (r / w) * w + (r % w)] = x[r * ch + c];
  }
  return z;
}

ImageData decode_to_image(Vae& vae, const TensorF& z) {
  TensorF dec = vae.decode(z, true);
  int oh = dec.size(1), ow = dec.size(2);
  ImageData img;
  img.width = ow;
  img.height = oh;
  img.channels = 3;
  img.pixels.resize(oh * ow * 3);
  for (int i = 0; i < oh; ++i) {
    for (int j = 0; j < ow; ++j) {
      for (int c = 0; c < 3; ++c) {
        float v = dec.data[c * oh * ow + i * ow + j];
        v = std::max(-1.0f, std::min(1.0f, v));
        uint8_t u = static_cast<uint8_t>(std::round((v + 1.0f) * 127.5f));
        img.pixels[(i * ow + j) * 3 + c] = u;
      }
    }
  }
  return img;
}

}  // namespace

ImageData Pipeline::t2i(const std::string& prompt, const PipelineParams& params) {
  Prompter& pr = prompter();
  std::vector<int32_t> ids = pr.encode_text(prompt);
  TensorF ctx = text().encode(ids);
  std::vector<char> mask(ids.size(), 0);

  // Optional CFG: encode the negative prompt as the uncond condition. When the
  // guidance scale is <= 1.0 or the negative prompt is empty, the sampler runs a
  // single cond branch (matching the reference t2i path).
  TensorF nctx;
  const TensorF* nctx_ptr = nullptr;
  if (params.guidance > 1.0001f && !params.negative_prompt.empty()) {
    std::vector<int32_t> nids = pr.encode_text(params.negative_prompt);
    nctx = text().encode(nids);
    nctx = align_rows(nctx, static_cast<int>(ctx.size(0)));
    nctx_ptr = &nctx;
  }

  const int h = params.height / 16;
  const int w = params.width / 16;
  return sample(ctx, mask, /*cond=*/nullptr, {{1, h, w}}, params, nctx_ptr);
}

ImageData Pipeline::i2i(const std::string& prompt, const std::string& image_path,
                        const PipelineParams& params) {
  // Read the condition image (RGB) and convert to [4,H,W] fp32 [-1,1] with an
  // alpha channel filled with 1 (mirror pipeline.py rgba_of).
  ImageData src = read_image(image_path);
  const int oh = src.height, ow = src.width;
  if (params.height % 16 != 0 || params.width % 16 != 0)
    throw std::runtime_error("qwenimage: height/width must be multiples of 16");

  TensorF pixels({4, oh, ow});
  pixels.data.resize(static_cast<size_t>(4) * oh * ow);
  for (int i = 0; i < oh; ++i) {
    for (int j = 0; j < ow; ++j) {
      for (int c = 0; c < 3; ++c) {
        float v = src.pixels[(i * ow + j) * 3 + c] / 127.5f - 1.0f;
        pixels.data[c * oh * ow + i * ow + j] = v;
      }
      pixels.data[3 * oh * ow + i * ow + j] = 1.0f;
    }
  }

  Prompter& pr = prompter();
  std::vector<int32_t> ids = pr.encode_image_ids(prompt);
  TensorF ctx = text().encode(ids);

  // Condition latent: [z, hc, wc] -> rows [hc*wc, z].
  TensorF lat = impl_->vae.encode(pixels);
  const int z = lat.size(0), hc = lat.size(1), wc = lat.size(2);
  const int n_cond = hc * wc;
  TensorF cond({n_cond, z});
  cond.data.resize(static_cast<size_t>(n_cond) * z);
  for (int r = 0; r < n_cond; ++r)
    for (int c = 0; c < z; ++c)
      cond.data[r * z + c] = lat.data[c * hc * wc + r];

  // NOTE (P1 gap): the vision-tower patch features that normally populate the
  // image-slot rows of ``ctx`` are not produced here. The condition image enters
  // the DiT joint sequence only through its VAE cond latent below. The image-slot
  // mask is therefore left all-false in this simplified i2i path.
  std::vector<char> mask(ids.size(), 0);

  const int h = params.height / 16;
  const int w = params.width / 16;
  return sample(ctx, mask, &cond, {{1, hc, wc}, {1, h, w}}, params);
}

ImageData Pipeline::t2i_with_embeds(const TensorF& ctx, const std::vector<char>& mask,
                                    const PipelineParams& params) {
  if (params.height % 16 != 0 || params.width % 16 != 0)
    throw std::runtime_error("qwenimage: height/width must be multiples of 16");
  const int h = params.height / 16;
  const int w = params.width / 16;
  return sample(ctx, mask, /*cond=*/nullptr, {{1, h, w}}, params);
}

ImageData Pipeline::sample(const TensorF& ctx, const std::vector<char>& mask,
                           const TensorF* cond,
                           const std::vector<std::tuple<int, int, int>>& shapes,
                           const PipelineParams& params, const TensorF* nctx) {
  Impl& p = *impl_;
  const int s_vlm = static_cast<int>(ctx.size(0));
  std::vector<char> m = mask;
  if (m.empty()) m.assign(s_vlm, 0);

  DitPlan plan(shapes, m, s_vlm, p.theta);
  const int n_tgt = plan.n_tgt;
  const int n_cond = plan.n - n_tgt;
  const int ch = dit().ch();

  NormalRng rng(params.seed);
  std::vector<float> x(n_tgt * ch);
  for (auto& v : x) v = rng.next();

  // Joint packed latent: condition rows first, target rows last.
  std::vector<float> joint(static_cast<size_t>(plan.n) * ch);
  if (cond != nullptr) {
    std::copy(cond->data.begin(), cond->data.end(), joint.begin());
    for (int r = 0; r < n_tgt; ++r)
      for (int c = 0; c < ch; ++c)
        joint[(n_cond + r) * ch + c] = x[r * ch + c];
  } else {
    std::copy(x.begin(), x.end(), joint.begin());
  }

  p.sched.set_timesteps(params.steps, n_tgt);

  const bool use_cfg = nctx != nullptr && params.guidance > 1.0001f;
  for (int i = 0; i < params.steps; ++i) {
    float t = p.sched.timesteps()[i] / 1000.0f;
    TensorF jt({plan.n, ch}, joint);
    TensorF vc = dit().forward(jt, ctx, t, plan);
    if (use_cfg) {
      TensorF vu = dit().forward(jt, *nctx, t, plan);
      for (size_t k = 0; k < vc.data.size(); ++k)
        vc.data[k] = vu.data[k] + params.guidance * (vc.data[k] - vu.data[k]);
    }
    x = p.sched.step(vc.data, i, x);
    if (cond != nullptr) {
      for (int r = 0; r < n_tgt; ++r)
        for (int c = 0; c < ch; ++c)
          joint[(n_cond + r) * ch + c] = x[r * ch + c];
    }
  }

  const int h = params.height / 16;
  const int w = params.width / 16;
  TensorF z = pack_latent(x, n_tgt, ch, h, w);
  return decode_to_image(p.vae, z);
}

}  // namespace qwenimage
}  // namespace coffin
