// @file runner_qwen4_vision.hpp
// @brief `CorexVisionEngine`: f32 Qwen4-Exp ViT tower on CoreX (BI-V100).
//        all linear layers through libcublas f32 GEMM, elementwise/layout via
//        vision_ops.cu + moss_ops.cu, position embeddings + axial RoPE per
//        request on host.

#pragma once

#include "corex_backend.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

// CorexVisionEngine: f32 Qwen4-Exp vision tower (ViT) on CoreX (BI-V100).
//
// All linear layers run through cublas f32 GEMM; elementwise/layout steps use
// vision_ops.cu + moss_ops.cu. Position embeddings and axial RoPE tables are
// precomputed on host (fp32) per request and uploaded once.
class CorexVisionEngine {
 public:
  CorexVisionEngine(CorexBackend& be, const Qwen4VisionSpec& spec)
      : be_(be), spec_(spec) {
    if (!spec_.enabled) throw std::runtime_error("CorexVisionEngine: vision disabled");
    if (!be_.cublas().available())
      throw std::runtime_error("CorexVisionEngine: cublas unavailable");
    if (spec_.depth <= 0 || spec_.hidden <= 0 || spec_.intermediate <= 0 ||
        spec_.num_heads <= 0 || spec_.head_dim <= 0 || spec_.patch_dim <= 0 ||
        spec_.merge_unit <= 0 || spec_.out_hidden_size <= 0) {
      throw std::runtime_error("CorexVisionEngine: bad vision geometry");
    }
    if (spec_.hidden != spec_.num_heads * spec_.head_dim) {
      throw std::runtime_error("CorexVisionEngine: hidden != num_heads * head_dim");
    }
    if (static_cast<int>(spec_.layers.size()) != spec_.depth) {
      throw std::runtime_error("CorexVisionEngine: layer weight count mismatch");
    }
    if (spec_.num_grid_per_side <= 0) {
      throw std::runtime_error("CorexVisionEngine: num_position_embeddings is not a square");
    }
    if (!spec_.pos_embed) {
      throw std::runtime_error("CorexVisionEngine: missing pos_embed");
    }
    upload_weights();
  }

  std::vector<float> forward(const std::vector<float>& pixel_values,
                             const std::vector<int>& grid_thw) {
    const Qwen4VisionSpec& c = spec_;
    const int H = c.hidden, heads = c.num_heads, hd = c.head_dim;
    const int m = c.spatial_merge_size, mu = c.merge_unit;
    const int inter = c.intermediate;
    const int out_h = c.out_hidden_size;

    int n_patches = 0;
    for (size_t i = 0; i + 2 < grid_thw.size(); i += 3) {
      const int t = grid_thw[i], hh = grid_thw[i + 1], ww = grid_thw[i + 2];
      if (t <= 0 || hh <= 0 || ww <= 0) {
        throw std::runtime_error("CorexVisionEngine: bad grid_thw");
      }
      n_patches += t * hh * ww;
    }
    if (n_patches <= 0) return {};
    if (static_cast<size_t>(n_patches) * c.patch_dim != pixel_values.size()) {
      throw std::runtime_error("CorexVisionEngine: pixel_values shape mismatch");
    }
    if (n_patches % mu != 0) {
      throw std::runtime_error("CorexVisionEngine: patch count not divisible by merge_unit");
    }

    q4exp::VisionConfig vc;
    vc.depth = c.depth;
    vc.hidden_size = H;
    vc.intermediate_size = inter;
    vc.num_heads = heads;
    vc.in_channels = c.in_channels;
    vc.patch_size = c.patch_size;
    vc.spatial_merge_size = m;
    vc.temporal_patch_size = c.temporal_patch_size;
    vc.num_position_embeddings = c.num_position_embeddings;
    vc.out_hidden_size = out_h;
    vc.head_dim = hd;
    vc.num_grid_per_side = c.num_grid_per_side;
    vc.merge_unit = mu;
    vc.patch_dim = c.patch_dim;
    vc.spatial_rotary_dim = hd / 2;
    vc.layer_norm_eps = c.layer_norm_eps;
    vc.rope_theta = c.rope_theta;

    std::vector<float> pos, cos_h, sin_h;
    q4exp::vision_position_embedding(vc, grid_thw, c.pos_embed, pos);
    q4exp::vision_rope_tables(vc, grid_thw, cos_h, sin_h);
    const std::vector<q4exp::VisionSegment> segs = q4exp::vision_segments(grid_thw);
    int max_seg = 0;
    for (const auto& sg : segs) max_seg = std::max(max_seg, sg.end - sg.start);
    if (max_seg <= 0) return {};

    const size_t NH = static_cast<size_t>(n_patches) * H;
    CXstream st = be_.device().stream();
    CxErrBuf err;

    void* pv_d = ws_pv_.ptr(static_cast<size_t>(n_patches) * c.patch_dim * sizeof(float));
    void* pos_d = ws_pos_.ptr(NH * sizeof(float));
    void* cos_d = ws_cos_.ptr(static_cast<size_t>(n_patches) * hd * sizeof(float));
    void* sin_d = ws_sin_.ptr(static_cast<size_t>(n_patches) * hd * sizeof(float));
    void* x_d = ws_x_.ptr(NH * sizeof(float));
    void* ln_d = ws_ln_.ptr(NH * sizeof(float));
    void* qkv_d = ws_qkv_.ptr(static_cast<size_t>(n_patches) * 3 * H * sizeof(float));
    void* q_d = ws_q_.ptr(NH * sizeof(float));
    void* k_d = ws_k_.ptr(NH * sizeof(float));
    void* v_d = ws_v_.ptr(NH * sizeof(float));
    void* attn_h_d = ws_attnh_.ptr(NH * sizeof(float));
    void* attn_tok_d = ws_attntok_.ptr(NH * sizeof(float));
    void* proj_d = ws_proj_.ptr(NH * sizeof(float));
    void* mlp_d = ws_mlp_.ptr(static_cast<size_t>(n_patches) * inter * sizeof(float));
    void* merge_d = ws_merge_.ptr(NH * sizeof(float));
    void* scores_d = ws_scores_.ptr(static_cast<size_t>(max_seg) * max_seg * sizeof(float));
    const int n_out = n_patches / mu;
    const size_t OUT_N = static_cast<size_t>(n_out) * out_h;
    void* out_d = ws_out_.ptr(OUT_N * sizeof(float));

    auto h2d = [&](void* dst, const void* src, size_t bytes) {
      corex::detail::cudaMemcpyAsync(dst, src, bytes, corex::CX_MEMCPY_HOST_TO_DEVICE, st);
    };
    h2d(pv_d, pixel_values.data(), static_cast<size_t>(n_patches) * c.patch_dim * sizeof(float));
    h2d(pos_d, pos.data(), NH * sizeof(float));
    h2d(cos_d, cos_h.data(), static_cast<size_t>(n_patches) * hd * sizeof(float));
    h2d(sin_d, sin_h.data(), static_cast<size_t>(n_patches) * hd * sizeof(float));

    auto gemm_tn = [&](const CxDeviceBuffer& w, const void* x, void* y, int M, int N, int K) {
      if (be_.cublas().gemm_ex_f32_tn(static_cast<const float*>(w.ptr()),
                                      static_cast<const float*>(x),
                                      static_cast<float*>(y), M, N, K, st) != 0) {
        throw corex::CxError("CorexVisionEngine: f32 TN GEMM failed");
      }
    };
    auto add_bias = [&](void* y, const CxDeviceBuffer& b, int cols, long long total,
                        const char* what) {
      err.check(coffin_moss_add_bias(y, b.ptr(), cols, total, CX_KF32, st, err.buf,
                                     CX_ERR_LEN),
                what);
    };
    auto res_add = [&](void* inout, const void* add, const char* what) {
      err.check(coffin_moss_res(inout, add, nullptr, H, static_cast<long long>(NH), CX_KF32, 1,
                                st, err.buf, CX_ERR_LEN),
                what);
    };

    // Patch embed + bias + learned position embedding.
    gemm_tn(patch_w_, pv_d, x_d, n_patches, H, c.patch_dim);
    add_bias(x_d, patch_b_, H, static_cast<long long>(NH), "vision patch bias");
    res_add(x_d, pos_d, "vision pos add");

    const float qscale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int li = 0; li < c.depth; ++li) {
      const VLayer& dl = layers_[li];
      err.check(coffin_vision_layernorm_f32(x_d, dl.n1w.ptr(), dl.n1b.ptr(), ln_d,
                                            n_patches, H, c.layer_norm_eps, st, err.buf,
                                            CX_ERR_LEN),
                "vision ln1");
      gemm_tn(dl.qkv_w, ln_d, qkv_d, n_patches, 3 * H, H);
      add_bias(qkv_d, dl.qkv_b, 3 * H, static_cast<long long>(n_patches) * 3 * H,
               "vision qkv bias");
      err.check(coffin_vision_qkv_rope_f32(qkv_d, cos_d, sin_d, q_d, k_d, v_d, n_patches,
                                           heads, hd, qscale, st, err.buf, CX_ERR_LEN),
                "vision qkv_rope");
      for (const auto& sg : segs) {
        const int s = sg.start, e = sg.end, S = e - s;
        if (S <= 0) continue;
        for (int h = 0; h < heads; ++h) {
          const float* qh = static_cast<const float*>(q_d) +
                            (static_cast<size_t>(h) * n_patches + s) * hd;
          const float* kh = static_cast<const float*>(k_d) +
                            (static_cast<size_t>(h) * n_patches + s) * hd;
          const float* vh = static_cast<const float*>(v_d) +
                            (static_cast<size_t>(h) * n_patches + s) * hd;
          float* oh = static_cast<float*>(attn_h_d) +
                      (static_cast<size_t>(h) * n_patches + s) * hd;
          if (be_.cublas().gemm_ex_f32_tn(kh, qh, static_cast<float*>(scores_d), S, S, hd,
                                          st) != 0) {
            throw corex::CxError("CorexVisionEngine: QK^T GEMM failed");
          }
          err.check(coffin_moss_softmax(scores_d, S, S, CX_KF32, st, err.buf, CX_ERR_LEN),
                    "vision softmax");
          if (be_.cublas().gemm_ex_f32_nn(vh, static_cast<const float*>(scores_d), oh, S, hd,
                                          S, st) != 0) {
            throw corex::CxError("CorexVisionEngine: PV GEMM failed");
          }
        }
      }
      err.check(coffin_vision_heads_to_tokens_f32(attn_h_d, attn_tok_d, n_patches, heads, hd,
                                                  st, err.buf, CX_ERR_LEN),
                "vision heads_to_tokens");
      gemm_tn(dl.proj_w, attn_tok_d, proj_d, n_patches, H, H);
      add_bias(proj_d, dl.proj_b, H, static_cast<long long>(NH), "vision proj bias");
      res_add(x_d, proj_d, "vision attn residual");

      err.check(coffin_vision_layernorm_f32(x_d, dl.n2w.ptr(), dl.n2b.ptr(), ln_d,
                                            n_patches, H, c.layer_norm_eps, st, err.buf,
                                            CX_ERR_LEN),
                "vision ln2");
      gemm_tn(dl.fc1_w, ln_d, mlp_d, n_patches, inter, H);
      add_bias(mlp_d, dl.fc1_b, inter, static_cast<long long>(n_patches) * inter,
               "vision fc1 bias");
      err.check(coffin_vision_gelu_f32(mlp_d, mlp_d,
                                       static_cast<long long>(n_patches) * inter, 0, st,
                                       err.buf, CX_ERR_LEN),
                "vision mlp gelu");
      gemm_tn(dl.fc2_w, mlp_d, proj_d, n_patches, H, inter);
      add_bias(proj_d, dl.fc2_b, H, static_cast<long long>(NH), "vision fc2 bias");
      res_add(x_d, proj_d, "vision mlp residual");
    }

    // Merger: LayerNorm on hidden before merge -> 2x2 concatenation (the
    // [n_patches, H] row-major layout is already [n_out, merge_unit * H]) ->
    // fc1 -> exact-erf GELU -> fc2.
    const int merge_dim = H * mu;
    err.check(coffin_vision_layernorm_f32(x_d, mnorm_w_.ptr(), mnorm_b_.ptr(), ln_d,
                                          n_patches, H, c.layer_norm_eps, st, err.buf,
                                          CX_ERR_LEN),
              "vision merger ln");
    gemm_tn(mfc1_w_, ln_d, merge_d, n_out, merge_dim, merge_dim);
    add_bias(merge_d, mfc1_b_, merge_dim, static_cast<long long>(n_out) * merge_dim,
             "vision merger fc1 bias");
    err.check(coffin_vision_gelu_f32(merge_d, merge_d,
                                     static_cast<long long>(n_out) * merge_dim, 1, st,
                                     err.buf, CX_ERR_LEN),
              "vision merger gelu");
    gemm_tn(mfc2_w_, merge_d, out_d, n_out, out_h, merge_dim);
    add_bias(out_d, mfc2_b_, out_h, static_cast<long long>(OUT_N), "vision merger fc2 bias");

    std::vector<float> out(OUT_N);
    be_.device().synchronize();
    corex::detail::cudaMemcpy(out.data(), out_d, OUT_N * sizeof(float),
                              corex::CX_MEMCPY_DEVICE_TO_HOST);
    return out;
  }

 private:
  struct VLayer {
    CxDeviceBuffer n1w, n1b, n2w, n2b;
    CxDeviceBuffer qkv_w, qkv_b, proj_w, proj_b;
    CxDeviceBuffer fc1_w, fc1_b, fc2_w, fc2_b;
  };

  static void up(const float* src, size_t n, CxDeviceBuffer& dst, const std::string& what) {
    if (!src || n == 0) throw std::runtime_error("CorexVisionEngine: missing " + what);
    dst = CxDeviceBuffer(n * sizeof(float));
    dst.copy_host_to_device(src, n * sizeof(float));
  }

  void upload_weights() {
    const Qwen4VisionSpec& c = spec_;
    const size_t H = static_cast<size_t>(c.hidden);
    const size_t I = static_cast<size_t>(c.intermediate);
    const size_t H3 = 3 * H;
    const size_t md = H * static_cast<size_t>(c.merge_unit);
    up(c.patch_w, H * static_cast<size_t>(c.patch_dim), patch_w_, "patch_w");
    up(c.patch_b, H, patch_b_, "patch_b");
    layers_.resize(c.depth);
    for (int i = 0; i < c.depth; ++i) {
      const Qwen4VisionLayerWeights& lw = c.layers[i];
      VLayer& dl = layers_[i];
      const std::string p = "layer " + std::to_string(i) + ".";
      up(lw.n1w, H, dl.n1w, p + "n1w");
      up(lw.n1b, H, dl.n1b, p + "n1b");
      up(lw.n2w, H, dl.n2w, p + "n2w");
      up(lw.n2b, H, dl.n2b, p + "n2b");
      up(lw.qkv_w, H3 * H, dl.qkv_w, p + "qkv_w");
      up(lw.qkv_b, H3, dl.qkv_b, p + "qkv_b");
      up(lw.proj_w, H * H, dl.proj_w, p + "proj_w");
      up(lw.proj_b, H, dl.proj_b, p + "proj_b");
      up(lw.fc1_w, I * H, dl.fc1_w, p + "fc1_w");
      up(lw.fc1_b, I, dl.fc1_b, p + "fc1_b");
      up(lw.fc2_w, H * I, dl.fc2_w, p + "fc2_w");
      up(lw.fc2_b, H, dl.fc2_b, p + "fc2_b");
    }
    up(c.mnorm_w, H, mnorm_w_, "mnorm_w");
    up(c.mnorm_b, H, mnorm_b_, "mnorm_b");
    up(c.mfc1_w, md * md, mfc1_w_, "mfc1_w");
    up(c.mfc1_b, md, mfc1_b_, "mfc1_b");
    up(c.mfc2_w, static_cast<size_t>(c.out_hidden_size) * md, mfc2_w_, "mfc2_w");
    up(c.mfc2_b, static_cast<size_t>(c.out_hidden_size), mfc2_b_, "mfc2_b");
  }

  CorexBackend& be_;
  Qwen4VisionSpec spec_;
  std::vector<VLayer> layers_;
  CxDeviceBuffer patch_w_, patch_b_;
  CxDeviceBuffer mnorm_w_, mnorm_b_, mfc1_w_, mfc1_b_, mfc2_w_, mfc2_b_;
  GrowBuf ws_pv_, ws_pos_, ws_cos_, ws_sin_, ws_x_, ws_ln_, ws_qkv_;
  GrowBuf ws_q_, ws_k_, ws_v_, ws_attnh_, ws_attntok_, ws_proj_, ws_mlp_;
  GrowBuf ws_merge_, ws_scores_, ws_out_;
};

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
