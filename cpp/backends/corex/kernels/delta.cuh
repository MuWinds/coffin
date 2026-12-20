// Coffin.cpp -- gated delta rule: recurrent step + replay (port of delta.cuh).
//
// One block per head (x) and column block (y); z is the batch row. State and
// output are dense, row offsets computed on device. All operands fp32.
//
// record (optional) layout: [rows, record_width, heads, dk + dv + 1], matching
// the C++ Backend::delta_step_record contract.

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

constexpr int CX_DELTA_THREADS = 128;
constexpr int CX_DELTA_WAY = 4;

template <int WAY>
__global__ void delta_kernel(const float* __restrict__ q, const float* __restrict__ k,
                             const float* __restrict__ v, const float* __restrict__ beta,
                             const float* __restrict__ g, float* __restrict__ st,
                             float* __restrict__ out, float* __restrict__ record,
                             int record_slot, int record_width,
                             int heads, int dk, int dv) {
  const int head = blockIdx.x;
  const int ncol = (int)blockDim.x / WAY;
  const int j = (int)blockIdx.y * ncol + (int)threadIdx.x % ncol;
  const int part = (int)threadIdx.x / ncol;
  const int iper = (dk + WAY - 1) / WAY;
  const int i0 = part * iper;
  const int i1 = i0 + iper < dk ? i0 + iper : dk;

  const size_t row = blockIdx.z;
  const size_t oq = row * heads * dk;
  const size_t ov = row * heads * dv;
  const size_t ob = row * heads;
  const size_t os = row * heads * dk * dv;

  const bool active = j < dv;

  extern __shared__ float sh[];
  float* ks = sh;
  float* qs = sh + dk;
  for (int i = (int)threadIdx.x; i < dk; i += (int)blockDim.x) {
    ks[i] = k[oq + (size_t)head * dk + i];
    qs[i] = q[oq + (size_t)head * dk + i];
  }
  __shared__ float decay_sh;
  __shared__ float rate_sh;
  if (threadIdx.x == 0) {
    decay_sh = __expf(g[ob + head]);
    rate_sh = beta[ob + head];
  }
  __syncthreads();
  const float decay = decay_sh;
  const float rate = rate_sh;

  float* head_record = nullptr;
  if (record) {
    const int record_dim = dk + dv + 1;
    head_record = record +
        ((row * (size_t)record_width + record_slot) * heads + head) * record_dim;
    if (blockIdx.y == 0) {
      if (threadIdx.x == 0) head_record[dk + dv] = decay;
      for (int i = (int)threadIdx.x; i < dk; i += (int)blockDim.x) {
        head_record[i] = ks[i];
      }
    }
  }

  const float value = active ? v[ov + (size_t)head * dv + j] : 0.f;
  float* column = st + os + (size_t)head * dk * dv + j;
  float* red = sh + 2 * dk;

  float kv_mem = 0.f;
  if (active) {
#pragma unroll 8
    for (int i = i0; i < i1; ++i) {
      kv_mem = fmaf(column[(size_t)i * dv] * decay, ks[i], kv_mem);
    }
    red[part * dv + j] = kv_mem;
  }
  __syncthreads();
  if (active && part == 0) {
    float total = red[j];
    for (int p = 1; p < WAY; ++p) total += red[p * dv + j];
    red[j] = total;
  }
  __syncthreads();
  const float kv_total = active ? red[j] : 0.f;
  __syncthreads();

  const float delta = (value - kv_total) * rate;
  float result = 0.f;
  if (active) {
#pragma unroll 8
    for (int i = i0; i < i1; ++i) {
      const float s = fmaf(ks[i], delta, column[(size_t)i * dv] * decay);
      column[(size_t)i * dv] = s;
      result = fmaf(s, qs[i], result);
    }
    red[part * dv + j] = result;
  }
  __syncthreads();
  if (active && part == 0) {
    float total = red[j];
    for (int p = 1; p < WAY; ++p) total += red[p * dv + j];
    if (head_record) head_record[dk + j] = delta;
    out[ov + (size_t)head * dv + j] = total;
  }
}

// Replay recorded rank-1 updates onto a copy of the base state.
__global__ void delta_commit_kernel(const float* __restrict__ base,
                                   const float* __restrict__ record,
                                   float* __restrict__ st, int heads, int dk,
                                   int dv, int steps) {
  const int head = (int)blockIdx.x;
  const int j = (int)(blockIdx.y * blockDim.x + threadIdx.x);
  if (j >= dv) return;

  const int record_dim = dk + dv + 1;
  const size_t state_head = (size_t)head * dk * dv;
  const size_t record_head = (size_t)head * record_dim;
#pragma unroll 8
  for (int i = 0; i < dk; ++i) {
    float value = base[state_head + (size_t)i * dv + j];
#pragma unroll 8
    for (int t = 0; t < steps; ++t) {
      const float* step = record + ((size_t)t * heads * record_dim) + record_head;
      const float decay = step[dk + dv];
      value = fmaf(step[i], step[dk + j], value * decay);
    }
    st[state_head + (size_t)i * dv + j] = value;
  }
}

// Launcher for the recurrent step.
inline void launch_delta(const float* q, const float* k, const float* v,
                         const float* beta, const float* g, float* st, float* out,
                         float* record, int record_slot, int record_width, int rows,
                         int heads, int dk, int dv, cudaStream_t stream) {
  int ncol = dv < CX_DELTA_THREADS / CX_DELTA_WAY ? dv : CX_DELTA_THREADS / CX_DELTA_WAY;
  int blocks_y = (dv + ncol - 1) / ncol;
  while ((int64_t)heads * blocks_y * rows < 64 && ncol >= 16 && (ncol % 2 == 0)) {
    ncol /= 2;
    blocks_y = (dv + ncol - 1) / ncol;
  }
  const int threads = ncol * CX_DELTA_WAY;
  const size_t smem = (size_t)(2 * dk + CX_DELTA_WAY * dv) * sizeof(float);
  delta_kernel<CX_DELTA_WAY><<<dim3(heads, blocks_y, rows), threads, smem, stream>>>(
      q, k, v, beta, g, st, out, record, record_slot, record_width, heads, dk, dv);
}
