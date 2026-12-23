// @file w8a8.cu
// @brief W8A8 预填充激活量化与 epilogue（移植自 coffin/backends/corex/kernels/w8a8*.cu）。
//
// BI-V100 实测口径：
//   * quant_act_i8: 一行一块，amax 下限 1e-5，__float2int_rn，截断 [-127, 127]。
//   * w8a8_epilogue: 固定 EPI_BLOCKS = 16 * 8 块（实测比按形状起块快 1.19-1.35x），
//     行在外、列在内避免每个元素一次整数除法。

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "corex_scalar.h"
#include "corex_tensor.h"

namespace {

constexpr int CX_QUANT_THREADS = 256;
constexpr int CX_EPI_THREADS = 256;
// cx4b20 实测 qkvzb_a M=2041: g=256 (0.341 ms) 比 g=128 (0.452 ms) 快 1.33x。
constexpr int CX_EPI_BLOCKS = 16 * 16;

template <typename XT>
__global__ void quant_act_i8_kernel(const XT* __restrict__ x,
                                    int8_t* __restrict__ out_q,
                                    float* __restrict__ out_s,
                                    int K) {
  const int row = blockIdx.x;
  const XT* xr = x + static_cast<size_t>(row) * K;
  int8_t* qr = out_q + static_cast<size_t>(row) * K;

  const int t = static_cast<int>(threadIdx.x);
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  float amax = 0.f;
  for (int i = t; i < K; i += static_cast<int>(blockDim.x)) {
    amax = fmaxf(amax, fabsf(CxScalar<XT>::to_float(xr[i])));
  }
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
  __shared__ float red[32];
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float s = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_down_sync(0xffffffffu, s, o));
    if (lane == 0) red[0] = fmaxf(s, 1e-5f) / 127.0f;
  }
  __syncthreads();
  const float sc = red[0];
  const float inv = 1.0f / sc;
  if (t == 0) out_s[row] = sc;
  for (int i = t; i < K; i += static_cast<int>(blockDim.x)) {
    int q = __float2int_rn(CxScalar<XT>::to_float(xr[i]) * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[i] = static_cast<int8_t>(q);
  }
}

template <typename XT>
__global__ void w8a8_epilogue_kernel(const int32_t* __restrict__ c,
                                     const float* __restrict__ xs,
                                     const float* __restrict__ ws,
                                     XT* __restrict__ out,
                                     int M, int N, int stride) {
  for (int m = blockIdx.x; m < M; m += gridDim.x) {
    const float xm = xs[m];
    const int32_t* cr = c + static_cast<size_t>(m) * N;
    XT* orow = out + static_cast<size_t>(m) * stride;
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
      orow[col] = CxScalar<XT>::from_float(static_cast<float>(cr[col]) * xm * ws[col]);
    }
  }
}

}  // namespace

extern "C" int coffin_quant_act_i8(const void* xp, void* out_qp, void* out_sp,
                                   long long m, long long k, int code, void* stream,
                                   char* errbuf, int errlen) {
  const cx::Err e{errbuf, errlen};
  if (xp == nullptr || out_qp == nullptr || out_sp == nullptr) {
    return cx::fail(e, "quant_act_i8 needs non-null x/out_q/out_s");
  }
  if (m <= 0 || k <= 0) return cx::fail(e, "quant_act_i8 got m=%lld k=%lld", m, k);
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  const dim3 grid(static_cast<unsigned>(m));
  if (code == cx::kF32) {
    quant_act_i8_kernel<float><<<grid, CX_QUANT_THREADS, 0, cs>>>(
        static_cast<const float*>(xp), static_cast<int8_t*>(out_qp),
        static_cast<float*>(out_sp), static_cast<int>(k));
  } else if (code == cx::kBF16) {
    quant_act_i8_kernel<uint16_t><<<grid, CX_QUANT_THREADS, 0, cs>>>(
        static_cast<const uint16_t*>(xp), static_cast<int8_t*>(out_qp),
        static_cast<float*>(out_sp), static_cast<int>(k));
  } else {
    return cx::fail(e, "quant_act_i8 unsupported dtype code %d", code);
  }
  return cx::finish(e);
}

extern "C" int coffin_w8a8_epilogue(const void* cp, const void* xsp, const void* wsp,
                                    void* outp, long long rows, long long cols,
                                    long long stride, int code, void* stream,
                                    char* errbuf, int errlen) {
  const cx::Err e{errbuf, errlen};
  if (cp == nullptr || xsp == nullptr || wsp == nullptr || outp == nullptr) {
    return cx::fail(e, "w8a8_epilogue needs non-null c/xs/ws/out");
  }
  if (rows <= 0 || cols <= 0 || stride < cols) {
    return cx::fail(e, "w8a8_epilogue bad shape rows=%lld cols=%lld stride=%lld",
                    rows, cols, stride);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  const dim3 grid(static_cast<unsigned>(CX_EPI_BLOCKS));
  if (code == cx::kF32) {
    w8a8_epilogue_kernel<float><<<grid, CX_EPI_THREADS, 0, cs>>>(
        static_cast<const int32_t*>(cp), static_cast<const float*>(xsp),
        static_cast<const float*>(wsp), static_cast<float*>(outp),
        static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(stride));
  } else if (code == cx::kBF16) {
    w8a8_epilogue_kernel<uint16_t><<<grid, CX_EPI_THREADS, 0, cs>>>(
        static_cast<const int32_t*>(cp), static_cast<const float*>(xsp),
        static_cast<const float*>(wsp), static_cast<uint16_t*>(outp),
        static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(stride));
  } else {
    return cx::fail(e, "w8a8_epilogue unsupported dtype code %d", code);
  }
  return cx::finish(e);
}

// 融合 gate_up epilogue + SiLU*up + down 激活 int8 量化（BI-V100 cx4b23 冠军）：
//   I=9216 专走 reg_t512_k18 零 smem 寄存器常驻快路径（512 * 18 = 9216，满 SM 占用）：
//     M=521:  0.271 -> 0.113 ms (8.7 -> 3.6 ms/32L, 383.1 GB/s, 2.40x!)
//     M=2041: 1.024 -> 0.424 ms (32.8 -> 13.6 ms/32L, 398.8 GB/s, 2.42x!)
//   其他 I 回退共享内存版（支持任意 I*4 <= 48 KB）。
template <int TH, int KPER>
__global__ void w8a8_gu_silu_quant_i8_reg_kernel(const int32_t* __restrict__ c,
                                                 const float* __restrict__ xs,
                                                 const float* __restrict__ ws,
                                                 int8_t* __restrict__ out_q,
                                                 float* __restrict__ out_s,
                                                 int M, int I) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const float xm = xs[m];
  const int32_t* cg = c + static_cast<size_t>(m) * (2 * I);
  const int32_t* cu = cg + I;
  const int t = static_cast<int>(threadIdx.x);
  float reg[KPER];
  float amax = 0.f;
#pragma unroll
  for (int k = 0; k < KPER; ++k) {
    const int i = t + k * TH;
    const float gv = static_cast<float>(cg[i]) * xm * ws[i];
    const float uv = static_cast<float>(cu[i]) * xm * ws[i + I];
    const float v = (gv / (1.f + __expf(-gv))) * uv;
    reg[k] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = TH >> 5;
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
  __shared__ float red[32];
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float s = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_down_sync(0xffffffffu, s, o));
    if (lane == 0) red[0] = fmaxf(s, 1e-5f) / 127.0f;
  }
  __syncthreads();
  const float sc = red[0];
  const float inv = 1.0f / sc;
  if (t == 0) out_s[m] = sc;
  int8_t* qr = out_q + static_cast<size_t>(m) * I;
#pragma unroll
  for (int k = 0; k < KPER; ++k) {
    int q = __float2int_rn(reg[k] * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[t + k * TH] = static_cast<int8_t>(q);
  }
}

__global__ void w8a8_gu_silu_quant_i8_kernel(const int32_t* __restrict__ c,
                                             const float* __restrict__ xs,
                                             const float* __restrict__ ws,
                                             int8_t* __restrict__ out_q,
                                             float* __restrict__ out_s,
                                             int M, int I) {
  extern __shared__ float sh[];
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const float xm = xs[m];
  const int32_t* cg = c + static_cast<size_t>(m) * (2 * I);
  const int32_t* cu = cg + I;
  const int t = static_cast<int>(threadIdx.x);
  float amax = 0.f;
  for (int i = t; i < I; i += static_cast<int>(blockDim.x)) {
    const float gv = static_cast<float>(cg[i]) * xm * ws[i];
    const float uv = static_cast<float>(cu[i]) * xm * ws[i + I];
    const float v = (gv / (1.f + __expf(-gv))) * uv;
    sh[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
  __shared__ float red[32];
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float s = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_down_sync(0xffffffffu, s, o));
    if (lane == 0) red[0] = fmaxf(s, 1e-5f) / 127.0f;
  }
  __syncthreads();
  const float sc = red[0];
  const float inv = 1.0f / sc;
  if (t == 0) out_s[m] = sc;
  int8_t* qr = out_q + static_cast<size_t>(m) * I;
  for (int i = t; i < I; i += static_cast<int>(blockDim.x)) {
    int q = __float2int_rn(sh[i] * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[i] = static_cast<int8_t>(q);
  }
}

extern "C" int coffin_w8a8_gu_silu_quant_i8(const void* c_i32, const void* xs_f32,
                                            const void* ws_f32, void* out_q, void* out_s,
                                            long long m, long long I, void* stream,
                                            char* errbuf, int errlen) {
  const cx::Err e{errbuf, errlen};
  if (!c_i32 || !xs_f32 || !ws_f32 || !out_q || !out_s) {
    return cx::fail(e, "w8a8_gu_silu_quant_i8 needs non-null pointers");
  }
  if (m <= 0 || I <= 0 || static_cast<size_t>(I) * sizeof(float) > 48 * 1024) {
    return cx::fail(e, "w8a8_gu_silu_quant_i8 bad shape m=%lld I=%lld", m, I);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  if (I == 9216) {
    w8a8_gu_silu_quant_i8_reg_kernel<512, 18><<<dim3(static_cast<unsigned>(m)), 512, 0, cs>>>(
        static_cast<const int32_t*>(c_i32), static_cast<const float*>(xs_f32),
        static_cast<const float*>(ws_f32), static_cast<int8_t*>(out_q),
        static_cast<float*>(out_s), static_cast<int>(m), static_cast<int>(I));
    return cx::finish(e);
  }
  w8a8_gu_silu_quant_i8_kernel<<<dim3(static_cast<unsigned>(m)), CX_QUANT_THREADS,
                                 static_cast<size_t>(I) * sizeof(float), cs>>>(
      static_cast<const int32_t*>(c_i32), static_cast<const float*>(xs_f32),
      static_cast<const float*>(ws_f32), static_cast<int8_t*>(out_q),
      static_cast<float*>(out_s), static_cast<int>(m), static_cast<int>(I));
  return cx::finish(e);
}

// ---------------------------------------------------------------------------
// INT8 布局转置与 ldc-strided epilogue（BI-V100 libcublas NT/NN + ldc=N+32 快路径）：
//   * atgp3 实测: gate_up 32.1T -> 53.6T (1.67x!), qkvzb_a 31.8T -> 52.2T (1.64x!),
//     down 44.6T -> 60.1T (1.35x!), lin_out 38.5T -> 55.0T (1.43x!), qkv 31.9T -> 50.9T!
// ---------------------------------------------------------------------------
namespace {

__global__ void transpose_i8_tile_kernel(const int8_t* __restrict__ src,
                                         int8_t* __restrict__ dst,
                                         int rows, int cols,
                                         int src_ld, int dst_ld) {
  __shared__ int8_t tile[32][33];
  const int c0 = static_cast<int>(blockIdx.x) * 32;
  const int r0 = static_cast<int>(blockIdx.y) * 32;
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int r = r0 + ty + j;
    const int c = c0 + tx;
    tile[ty + j][tx] = (r < rows && c < cols) ? src[static_cast<size_t>(r) * src_ld + c] : static_cast<int8_t>(0);
  }
  __syncthreads();
  const int dr0 = c0;
  const int dc0 = r0;
#pragma unroll
  for (int j = 0; j < 32; j += 8) {
    const int dr = dr0 + ty + j;
    const int dc = dc0 + tx;
    if (dr < cols && dc < dst_ld) {
      dst[static_cast<size_t>(dr) * dst_ld + dc] =
          (dc < rows) ? tile[tx][ty + j] : static_cast<int8_t>(0);
    }
  }
}

template <typename XT>
__global__ void w8a8_epilogue_ldc_kernel(const int32_t* __restrict__ c,
                                         const float* __restrict__ xs,
                                         const float* __restrict__ ws,
                                         XT* __restrict__ out,
                                         int M, int N, int ldc, int out_stride) {
  for (int m = blockIdx.x; m < M; m += gridDim.x) {
    const float xm = xs[m];
    const int32_t* cr = c + static_cast<size_t>(m) * ldc;
    XT* orow = out + static_cast<size_t>(m) * out_stride;
    for (int col = threadIdx.x; col < N; col += blockDim.x) {
      orow[col] = CxScalar<XT>::from_float(static_cast<float>(cr[col]) * xm * ws[col]);
    }
  }
}

template <int TH, int KPER>
__global__ void w8a8_gu_silu_quant_i8_reg_ldc_kernel(const int32_t* __restrict__ c,
                                                     const float* __restrict__ xs,
                                                     const float* __restrict__ ws,
                                                     int8_t* __restrict__ out_q,
                                                     float* __restrict__ out_s,
                                                     int M, int I, int ldc) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const float xm = xs[m];
  const int32_t* cg = c + static_cast<size_t>(m) * ldc;
  const int32_t* cu = cg + I;
  const int t = static_cast<int>(threadIdx.x);
  float reg[KPER];
  float amax = 0.f;
#pragma unroll
  for (int k = 0; k < KPER; ++k) {
    const int i = t + k * TH;
    const float gv = static_cast<float>(cg[i]) * xm * ws[i];
    const float uv = static_cast<float>(cu[i]) * xm * ws[i + I];
    const float v = (gv / (1.f + __expf(-gv))) * uv;
    reg[k] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = TH >> 5;
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
  __shared__ float red[32];
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float s = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_down_sync(0xffffffffu, s, o));
    if (lane == 0) red[0] = fmaxf(s, 1e-5f) / 127.0f;
  }
  __syncthreads();
  const float sc = red[0];
  const float inv = 1.0f / sc;
  if (t == 0) out_s[m] = sc;
  int8_t* qr = out_q + static_cast<size_t>(m) * I;
#pragma unroll
  for (int k = 0; k < KPER; ++k) {
    int q = __float2int_rn(reg[k] * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[t + k * TH] = static_cast<int8_t>(q);
  }
}

__global__ void w8a8_gu_silu_quant_i8_ldc_kernel(const int32_t* __restrict__ c,
                                                 const float* __restrict__ xs,
                                                 const float* __restrict__ ws,
                                                 int8_t* __restrict__ out_q,
                                                 float* __restrict__ out_s,
                                                 int M, int I, int ldc) {
  extern __shared__ float sh[];
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const float xm = xs[m];
  const int32_t* cg = c + static_cast<size_t>(m) * ldc;
  const int32_t* cu = cg + I;
  const int t = static_cast<int>(threadIdx.x);
  float amax = 0.f;
  for (int i = t; i < I; i += static_cast<int>(blockDim.x)) {
    const float gv = static_cast<float>(cg[i]) * xm * ws[i];
    const float uv = static_cast<float>(cu[i]) * xm * ws[i + I];
    const float v = (gv / (1.f + __expf(-gv))) * uv;
    sh[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
  __shared__ float red[32];
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float s = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_down_sync(0xffffffffu, s, o));
    if (lane == 0) red[0] = fmaxf(s, 1e-5f) / 127.0f;
  }
  __syncthreads();
  const float sc = red[0];
  const float inv = 1.0f / sc;
  if (t == 0) out_s[m] = sc;
  int8_t* qr = out_q + static_cast<size_t>(m) * I;
  for (int i = t; i < I; i += static_cast<int>(blockDim.x)) {
    int q = __float2int_rn(sh[i] * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[i] = static_cast<int8_t>(q);
  }
}

}  // namespace

extern "C" int coffin_transpose_i8(const void* src, void* dst,
                                   long long rows, long long cols,
                                   long long src_ld, long long dst_ld,
                                   void* stream, char* errbuf, int errlen) {
  const cx::Err e{errbuf, errlen};
  if (!src || !dst) return cx::fail(e, "transpose_i8 needs non-null src/dst");
  if (rows <= 0 || cols <= 0 || src_ld < cols || dst_ld < rows) {
    return cx::fail(e, "transpose_i8 bad shape %lldx%lld ld=%lld/%lld",
                    rows, cols, src_ld, dst_ld);
  }
  const dim3 block(32, 8);
  const dim3 grid(static_cast<unsigned>((cols + 31) / 32),
                  static_cast<unsigned>((dst_ld + 31) / 32));
  transpose_i8_tile_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(src), static_cast<int8_t*>(dst),
      static_cast<int>(rows), static_cast<int>(cols),
      static_cast<int>(src_ld), static_cast<int>(dst_ld));
  return cx::finish(e);
}

extern "C" int coffin_w8a8_epilogue_ldc(const void* cp, const void* xsp, const void* wsp,
                                        void* outp, long long rows, long long cols,
                                        long long ldc, long long out_stride, int code,
                                        void* stream, char* errbuf, int errlen) {
  const cx::Err e{errbuf, errlen};
  if (!cp || !xsp || !wsp || !outp) {
    return cx::fail(e, "w8a8_epilogue_ldc needs non-null c/xs/ws/out");
  }
  if (rows <= 0 || cols <= 0 || ldc < cols || out_stride < cols) {
    return cx::fail(e, "w8a8_epilogue_ldc bad shape rows=%lld cols=%lld ldc=%lld stride=%lld",
                    rows, cols, ldc, out_stride);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  const dim3 grid(static_cast<unsigned>(CX_EPI_BLOCKS));
  if (code == cx::kF32) {
    w8a8_epilogue_ldc_kernel<float><<<grid, CX_EPI_THREADS, 0, cs>>>(
        static_cast<const int32_t*>(cp), static_cast<const float*>(xsp),
        static_cast<const float*>(wsp), static_cast<float*>(outp),
        static_cast<int>(rows), static_cast<int>(cols),
        static_cast<int>(ldc), static_cast<int>(out_stride));
  } else if (code == cx::kBF16) {
    w8a8_epilogue_ldc_kernel<uint16_t><<<grid, CX_EPI_THREADS, 0, cs>>>(
        static_cast<const int32_t*>(cp), static_cast<const float*>(xsp),
        static_cast<const float*>(wsp), static_cast<uint16_t*>(outp),
        static_cast<int>(rows), static_cast<int>(cols),
        static_cast<int>(ldc), static_cast<int>(out_stride));
  } else {
    return cx::fail(e, "w8a8_epilogue_ldc unsupported dtype code %d", code);
  }
  return cx::finish(e);
}

extern "C" int coffin_w8a8_gu_silu_quant_i8_ldc(const void* c_i32, const void* xs_f32,
                                                const void* ws_f32, void* out_q, void* out_s,
                                                long long m, long long I, long long ldc,
                                                void* stream, char* errbuf, int errlen) {
  const cx::Err e{errbuf, errlen};
  if (!c_i32 || !xs_f32 || !ws_f32 || !out_q || !out_s) {
    return cx::fail(e, "w8a8_gu_silu_quant_i8_ldc needs non-null pointers");
  }
  if (m <= 0 || I <= 0 || ldc < 2 * I || static_cast<size_t>(I) * sizeof(float) > 48 * 1024) {
    return cx::fail(e, "w8a8_gu_silu_quant_i8_ldc bad shape m=%lld I=%lld ldc=%lld", m, I, ldc);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  if (I == 9216) {
    w8a8_gu_silu_quant_i8_reg_ldc_kernel<512, 18><<<dim3(static_cast<unsigned>(m)), 512, 0, cs>>>(
        static_cast<const int32_t*>(c_i32), static_cast<const float*>(xs_f32),
        static_cast<const float*>(ws_f32), static_cast<int8_t*>(out_q),
        static_cast<float*>(out_s), static_cast<int>(m), static_cast<int>(I), static_cast<int>(ldc));
    return cx::finish(e);
  }
  w8a8_gu_silu_quant_i8_ldc_kernel<<<dim3(static_cast<unsigned>(m)), CX_QUANT_THREADS,
                                     static_cast<size_t>(I) * sizeof(float), cs>>>(
      static_cast<const int32_t*>(c_i32), static_cast<const float*>(xs_f32),
      static_cast<const float*>(ws_f32), static_cast<int8_t*>(out_q),
      static_cast<float*>(out_s), static_cast<int>(m), static_cast<int>(I), static_cast<int>(ldc));
  return cx::finish(e);
}

// ---------------------------------------------------------------------------
// ATG 4-bit dyadic group-128 权重打包器：将 int8 [N,K] + 逐行 fp32 scale 压缩为
// uint32 [N, K/8] (q ∈ [-7,7] + 8 偏移编码) + __half [N, K/128] 组缩放（已折入行 scale）。
// ---------------------------------------------------------------------------
namespace {

__global__ void pack_i8_to_i4_g128_kernel(const int8_t* __restrict__ w_i8,
                                          const float* __restrict__ row_scale,
                                          uint32_t* __restrict__ out_w4,
                                          __half* __restrict__ out_gs,
                                          int N, int K) {
  const int r = static_cast<int>(blockIdx.x);
  const int g = static_cast<int>(blockIdx.y);
  if (r >= N) return;
  const int ng = K >> 7;
  const int k8 = K >> 3;
  const float rsc = row_scale[r];
  const int8_t* src = w_i8 + static_cast<size_t>(r) * K + (g << 7);
  const int tid = static_cast<int>(threadIdx.x);  // 32 threads: 4 elems/thread

  float amax = 0.f;
  float vals[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float v = static_cast<float>(src[tid * 4 + i]) * rsc;
    vals[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float raw_gs = fmaxf(amax, 1e-8f) / 7.0f;
  // Flush subnormal group scales to zero (BI-V100 FP16 FTZ hygiene).
  const __half gs_h = __float2half(raw_gs < 6.103515625e-5f ? 0.f : raw_gs);
  const float gs_f = __half2float(gs_h);
  const float inv = (gs_f > 0.f) ? (1.0f / gs_f) : 0.f;
  if (tid == 0) out_gs[static_cast<size_t>(r) * ng + g] = gs_h;

  uint32_t nibs = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int q = __float2int_rn(vals[i] * inv);
    if (q > 7) q = 7;
    if (q < -7) q = -7;
    nibs |= (static_cast<uint32_t>(q + 8) << (i * 4));
  }
  // 合并相邻偶数/奇数线程的 4 个 nibble 成 1 个 uint32 (8 nibbles = 16 个 uint32/组)。
  const uint32_t partner = __shfl_down_sync(0xffffffffu, nibs, 1);
  if ((tid & 1) == 0) {
    out_w4[static_cast<size_t>(r) * k8 + g * 16 + (tid >> 1)] = nibs | (partner << 16);
  }
}

}  // namespace

extern "C" int coffin_pack_i8_to_i4_g128(const void* w_i8, const void* row_scale,
                                         void* out_w4, void* out_gs,
                                         long long N, long long K,
                                         void* stream, char* errbuf, int errlen) {
  const cx::Err e{errbuf, errlen};
  if (!w_i8 || !row_scale || !out_w4 || !out_gs) {
    return cx::fail(e, "pack_i8_to_i4_g128 needs non-null pointers");
  }
  if (N <= 0 || K <= 0 || (K & 127) != 0) {
    return cx::fail(e, "pack_i8_to_i4_g128 bad shape N=%lld K=%lld (K must be mult of 128)", N, K);
  }
  // Put N in grid.x (max 2^31-1) so lm_head N=248320 never exceeds maxGridSize.y (65535).
  const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(K >> 7));
  pack_i8_to_i4_g128_kernel<<<grid, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(w_i8), static_cast<const float*>(row_scale),
      static_cast<uint32_t*>(out_w4), static_cast<__half*>(out_gs),
      static_cast<int>(N), static_cast<int>(K));
  return cx::finish(e);
}
