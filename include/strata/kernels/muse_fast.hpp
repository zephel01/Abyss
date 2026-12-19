// include/strata/kernels/muse_fast.hpp - Muse-Glimmer's (GGUF arch muse-glimmer) pieces the shared kernels do not cover.
// The attention itself is the laguna kernels' (laguna_fast.hpp: NORM RoPE pairs on the window layers, none on the full
// layers); the projections and the dense FFN the shared GEMV / GEMM paths.  What is left:
//   * the sandwich norms' post norm, in place: y = rms(y) * w over rows of n (the attention's and the FFN's outputs, at
//     the post norms' eps), and the embedding's norm without a weight (w null);
//   * the attention's output gate: o *= sigmoid(g), a value each (the gate's logits n_head x 128 a row).
// The math follows llama.cpp's src/models/muse-glimmer.cpp; the kernels are the engine's own.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::kernels::muse {

/// T rows of n floats at y (row t at y + t * n): y = y * rsqrt(mean(y^2) + eps) * (w ? w : 1), in place.
void norm_rows(float* y, const float* w, float eps, int T, int n, cudaStream_t s);

/// o[i] *= sigmoid(g[i]) for i < n (o and g T rows of the same width laid out back to back).
void sigmoid_gate(float* o, const float* g, int64_t n, cudaStream_t s);

/// The kernels' launch errors since the start (a failed launch also prints its name).
int launch_errors();

}  // namespace strata::kernels::muse
