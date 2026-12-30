// MOSS-Image text-to-image pipeline (fp32 CPU port of models/mossimage/pipeline.py).
#include "coffin/models/mossimage/mossimage_pipeline.hpp"

#include "mossimage_internal.hpp"

#include "coffin/backend_accel.hpp"
#include "coffin/json.hpp"
#include "coffin/models/mossimage/mossimage_dit.hpp"
#include "coffin/models/mossimage/mossimage_imageio.hpp"
#include "coffin/models/mossimage/mossimage_scheduler.hpp"
#include "coffin/models/mossimage/mossimage_text.hpp"
#include "coffin/models/mossimage/mossimage_vae.hpp"
#include "coffin/tokenizer.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <system_error>

namespace coffin {
namespace mossimage {
namespace {
// Chat-template prefix, byte-for-byte aligned with the Python reference.
constexpr const char* kChatPrefix =
    "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n";

std::string render_prompt(const std::string& prompt) {
  std::string out = kChatPrefix;
  const std::string marker = "{prompt}";
  const size_t at = out.find(marker);
  if (at != std::string::npos) out.replace(at, marker.size(), prompt);
  return out;
}
}  // namespace
}  // namespace mossimage

using namespace mossimage;

struct MossImagePipeline::Impl {
  std::string root;
  std::unique_ptr<Tokenizer> tok;
  std::unique_ptr<MossImageTextTower> text;
  std::unique_ptr<MossImageDit> dit;
  std::unique_ptr<MossImageVae> vae;
  std::unique_ptr<MossImageDeviceRunner> corex;
  bool corex_tried = false;

  MossImageDeviceRunner* try_corex(const std::string& mode) {
    if (mode == "cpu") return nullptr;
    if (!corex_tried) {
      corex_tried = true;
      std::string err;
      corex = create_corex_mossimage_runner(root, &err);
      if (!corex && mode == "corex") {
        throw std::runtime_error("MossImagePipeline: " + err);
      }
      if (!corex && mode == "auto" && !err.empty()) {
        std::cerr << "[mossimage] CoreX unavailable, falling back to CPU: " << err << "\n";
      }
    }
    return corex.get();
  }
};

MossImagePipeline::MossImagePipeline(const std::string& model_dir) : root_(model_dir) {
  impl_ = std::make_unique<Impl>();
  impl_->root = model_dir;
}

MossImagePipeline::~MossImagePipeline() = default;

std::vector<int> MossImagePipeline::ids(const std::string& text) const {
  if (!impl_->tok) {
    // Real checkpoints place the tokenizer under ``tokenizer/``; some layouts
    // keep it at the root or under ``text_encoder/``/``processor/``.
    const std::vector<std::string> candidates = {
        join_path(root_, "tokenizer/tokenizer.json"),
        join_path(root_, "tokenizer.json"),
        join_path(root_, "text_encoder/tokenizer.json"),
        join_path(root_, "processor/tokenizer.json"),
    };
    std::string tok_path;
    for (const std::string& c : candidates) {
      std::error_code ec;
      if (std::filesystem::is_regular_file(c, ec)) { tok_path = c; break; }
    }
    if (tok_path.empty())
      throw std::runtime_error("MossImagePipeline: tokenizer.json not found under " + root_);
    impl_->tok = std::make_unique<Tokenizer>(Tokenizer::load(tok_path));
  }
  return impl_->tok->encode(render_prompt(text), false);
}

std::pair<Tensor, Tensor> MossImagePipeline::encode(const std::vector<int>& pos,
                                                     const std::vector<int>& neg) const {
  if (pos.empty() || neg.empty())
    throw std::runtime_error("MossImagePipeline::encode: prompt encodes to an empty sequence");
  if (!impl_->text)
    impl_->text = std::make_unique<MossImageTextTower>(join_path(root_, "text_encoder"));
  Tensor ctx = impl_->text->forward(pos);
  Tensor nctx = impl_->text->forward(neg);
  return {std::move(ctx), std::move(nctx)};
}

Tensor MossImagePipeline::fake_condition(int seq_len, int cols, uint64_t seed) const {
  if (seq_len <= 0 || cols <= 0)
    throw std::runtime_error("MossImagePipeline::fake_condition: empty shape");
  Tensor out({seq_len, cols}, DType::F32);
  // 与 Python --fake-text 对齐：PCG 派生标准正态后乘 0.05；种子相同、序列长度
  // 相同则条件逐元素一致（对拍可复现）。RNG 本身仍是 PCG32，不与 numpy PCG64 逐位对齐。
  mossimage::Rng rng(seed);
  float* p = out.f32();
  for (int64_t i = 0; i < out.numel(); ++i) p[i] = rng.next_normal() * 0.05f;
  return out;
}

int MossImagePipeline::text_dim_from_config() const {
  // 文本塔没装载时也要知道 DiT 期望的条件宽度，直接读 transformer/config.json。
  const std::string cfg_path = join_path(root_, "transformer/config.json");
  std::error_code ec;
  if (!std::filesystem::is_regular_file(cfg_path, ec))
    throw std::runtime_error("MossImagePipeline: transformer/config.json not found under " + root_);
  const Json cfg = Json::parse_file(cfg_path);
  const int cols = cfg.get_int("text_dim", 0);
  if (cols <= 0)
    throw std::runtime_error("MossImagePipeline: transformer/config.json has no text_dim");
  return cols;
}

Tensor MossImagePipeline::sample(const Tensor& ctx, const Tensor& nctx, int height, int width,
                                 int steps, float guidance, int skip_layer, uint64_t seed,
                                 const Tensor* latent, const std::string& solver,
                                 bool cfg_reuse, bool verbose) const {
  if (!impl_->dit)
    impl_->dit = std::make_unique<MossImageDit>(join_path(root_, "transformer"));

  const int64_t h_lat = height / 16;
  const int64_t w_lat = width / 16;
  const int64_t ch = impl_->dit->latent_channels();
  if (h_lat <= 0 || w_lat <= 0)
    throw std::runtime_error("MossImagePipeline::sample: height/width must be >= 16");

  std::vector<float> lat(static_cast<size_t>(ch) * h_lat * w_lat);
  if (latent != nullptr) {
    if (latent->numel() != static_cast<int64_t>(lat.size()))
      throw std::runtime_error("MossImagePipeline::sample: provided latent shape mismatch");
    std::memcpy(lat.data(), latent->f32(), lat.size() * sizeof(float));
  } else {
    Rng rng(seed);
    for (auto& v : lat) v = rng.next_normal();
  }

  MossImageScheduler sched(1000, 5.0, 1.0, solver);
  const std::vector<float>& timesteps = sched.set_timesteps(steps);

  const bool use_cfg = guidance > 1.0001f;
  // MOSS CFG bypass: the cond branch runs every DiT block; the uncond branch
  // skips the block indexed by ``skip_layer`` (negative disables).
  const std::vector<int> skip_cond;
  const std::vector<int> skip_uncond =
      skip_layer >= 0 ? std::vector<int>{skip_layer} : std::vector<int>{};
  Tensor lat_tensor({1, ch, h_lat, w_lat}, DType::F32);

  // cfg_reuse 的后段增量复用是 CoreX 路径上的优化；CPU 端口每步都跑完整双支，
  // 开关只保留 API/CLI 对齐，不改变 CPU 数值。
  (void)cfg_reuse;
  using Clock = std::chrono::steady_clock;
  std::vector<float> v_prev;  // velocity from the previous step (multistep2)
  for (size_t i = 0; i < timesteps.size(); ++i) {
    const auto step_t0 = Clock::now();
    std::memcpy(lat_tensor.f32(), lat.data(), lat.size() * sizeof(float));
    Tensor vc = impl_->dit->forward(lat_tensor, timesteps[i], ctx, skip_cond);

    std::vector<float> v(lat.size());
    if (use_cfg) {
      Tensor vu = impl_->dit->forward(lat_tensor, timesteps[i], nctx, skip_uncond);
      const float* vcp = vc.f32();
      const float* vup = vu.f32();
      for (size_t j = 0; j < v.size(); ++j)
        v[j] = vup[j] + guidance * (vcp[j] - vup[j]);
    } else {
      std::memcpy(v.data(), vc.f32(), v.size() * sizeof(float));
    }
    lat = sched.step(v, static_cast<int>(i), lat,
                     v_prev.empty() ? nullptr : &v_prev);
    v_prev = std::move(v);

    if (verbose) {
      double sum = 0.0, sq = 0.0, amax = 0.0;
      for (float x : lat) {
        sum += x;
        sq += static_cast<double>(x) * x;
        amax = std::max(amax, static_cast<double>(std::fabs(x)));
      }
      const double mean = sum / static_cast<double>(lat.size());
      const double sd = std::sqrt(std::max(0.0, sq / static_cast<double>(lat.size()) - mean * mean));
      const double secs = std::chrono::duration<double>(Clock::now() - step_t0).count();
      std::cout << "[mossimage] step " << (i + 1) << "/" << timesteps.size()
                << " sigma=" << timesteps[i] << " " << secs << "s"
                << " std=" << sd << " absmax=" << amax << "\n";
    }
  }

  Tensor out({1, ch, h_lat, w_lat}, DType::F32);
  std::memcpy(out.f32(), lat.data(), lat.size() * sizeof(float));
  return out;
}

Tensor MossImagePipeline::decode(const Tensor& latents) const {
  if (!impl_->vae) impl_->vae = std::make_unique<MossImageVae>(join_path(root_, "vae"));
  Tensor denormed = impl_->vae->denorm(latents);
  Tensor unp = MossImageVae::unpatch(denormed);
  Tensor img = impl_->vae->decode(unp);  // [1, 3, H, W]
  const auto& s = img.shape();
  Tensor out({s[1], s[2], s[3]}, DType::F32);
  const float* ip = img.f32();
  float* op = out.f32();
  std::memcpy(op, ip, out.numel() * sizeof(float));
  return out;
}

Tensor MossImagePipeline::run(const std::string& prompt, const std::string& negative,
                              const MossImagePipelineOptions& opt) const {
  std::vector<int> pos = ids(prompt);
  std::vector<int> neg = ids(negative);

  // CoreX 执行器内部自己编码文本塔并在末尾解码 VAE；--fake-text / --no-vae
  // 这两条路径走 CPU 端口，避免在设备侧再补一套条件替换与跳过解码逻辑。
  if (!opt.fake_text && !opt.skip_vae) {
    if (MossImageDeviceRunner* cx = impl_->try_corex(opt.backend)) {
      MossImageRunTiming tm;
      Tensor img = cx->run(pos, neg, opt.height, opt.width, opt.steps, opt.guidance,
                           opt.skip_layer, opt.solver, opt.seed, nullptr,
                           opt.cfg_reuse, opt.keep_all, &tm);
      std::cout << "[moss-corex] timing text_load_s=" << tm.text_load_s
                << " encode_s=" << tm.encode_s
                << " dit_load_s=" << tm.dit_load_s
                << " sample_s=" << tm.sample_s
                << " vae_load_s=" << tm.vae_load_s
                << " decode_s=" << tm.decode_s << "\n";
      return img;
    }
  }

  Tensor ctx, nctx;
  if (opt.fake_text) {
    const int cols = text_dim_from_config();
    // 与 Python run.py 一致：同一个 RNG 先画正向条件再画负向条件，条件宽度
    // 取 DiT config 的 text_dim。
    Rng rng(opt.seed);
    ctx = Tensor({static_cast<int64_t>(pos.size()), cols}, DType::F32);
    nctx = Tensor({static_cast<int64_t>(neg.size()), cols}, DType::F32);
    for (int64_t i = 0; i < ctx.numel(); ++i) ctx.f32()[i] = rng.next_normal() * 0.05f;
    for (int64_t i = 0; i < nctx.numel(); ++i) nctx.f32()[i] = rng.next_normal() * 0.05f;
  } else {
    std::tie(ctx, nctx) = encode(pos, neg);
  }

  Tensor lat = sample(ctx, nctx, opt.height, opt.width, opt.steps, opt.guidance,
                      opt.skip_layer, opt.seed, nullptr, opt.solver,
                      opt.cfg_reuse, opt.verbose);

  if (opt.skip_vae) return lat;

  return decode(lat);
}

void MossImagePipeline::close() const {
  if (impl_->corex) {
    impl_->corex->close();
    impl_->corex.reset();
  }
  impl_->text.reset();
  impl_->dit.reset();
  impl_->vae.reset();
  impl_->tok.reset();
}

}  // namespace coffin
