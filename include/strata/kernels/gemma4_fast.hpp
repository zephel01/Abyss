// include/strata/kernels/gemma4_fast.hpp - Google Gemma 4 26B-A4B's (GGUF arch gemma4) one-token decode kernels.
//
// The pieces the shared kernels do not cover (src/core/gemma4_fast_path.cu runs them in order; the projections are
// glm_fast's mv, the dense FFN and the experts glm_fast's GELU GLU at kGeluLimit):
//   * the attention's head prep: q / k RMS norms with their weights, v an RMS norm without one, NEOX RoPE (pairs j,
//     j + hd / 2) from a per-token (cos, sin) table, the K / V rows written FP16 into the layer's cache
//   * the decode attention, scale 1, GQA (q head h on KV head h / (n_head / n_head_kv)): the scores of every cached
//     row, a softmax a head, the probabilities times V - a fixed order everywhere (the same bits every run)
//   * the sandwich norms' residual steps: R = (R + rms(y [+ y2]) * w) [* scale[0]], and out = rms(x) [* w] * a
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::kernels::gem4 {

constexpr int kMaxGroup = 16;   // q heads a KV head
constexpr int kMaxHeads = 64;

/// cs[j] = (cos, sin)(pos * freq[j]) in double, j < n_pairs (freq: the pairs' frequencies as doubles on the device;
/// 0 = an unrotated pair)
void rope_table(int64_t pos, const double* freq, int n_pairs, float2* cs, cudaStream_t s);

/// The head prep at one position, hd 256 or 512: q_out[h] = rope(rms(q[h]) * q_norm) for h < n_head; kc row =
/// rope(rms(k[g]) * k_norm), vc row = rms(v[g]) (no weight) for g < n_kv.  v may be k (the full layers' V = K's
/// projection, read before its norm).  The cache rows are FP16 [row][n_kv][hd]
void head_prep(const float* q, const float* k, const float* v, const float* q_norm, const float* k_norm, float eps,
               int n_head, int n_kv, int hd, const float2* cs, float* q_out, uint16_t* kc_row, uint16_t* vc_row,
               cudaStream_t s);

/// Scratch floats attend() takes for n rows (scores + split partials)
size_t attend_floats(int n_head, int hd, int64_t n);
/// out [n_head][hd] = softmax_rows(q . K^T * scale) V over the cache's first n rows (FP16 [row][n_kv][hd])
void attend(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t n, int n_head, int n_kv, int hd, float scale,
            float* scratch, float* out, cudaStream_t s);

/// R = (R + rms(y + y2) * w) * (scale ? scale[0] : 1); y2 may be null.  n <= 4096
void add_norm(float* R, const float* y, const float* y2, const float* w, float eps, int n, const float* scale,
              cudaStream_t s);
/// out = rms(x) * (w ? w : 1) * a.  n <= 4096; out may be x
void norm(const float* x, const float* w, float a, float eps, int n, float* out, cudaStream_t s);
/// x[i] *= a
void scale(float* x, float a, int n, cudaStream_t s);

/// Kernel launches of this family that failed since the process started
int launch_errors();

}  // namespace strata::kernels::gem4
