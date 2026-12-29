// include/strata/prefill/i8_tile.hpp - a prompt's large dense products on the int8 tensor cores with the weights unpacked
// first (NVIDIA, sm_90 and newer: an RTX 50 card).
//
// The weights become int8 with one scale a row, the activations int8 with one scale a 128 values: Y = X . W^T sums 128
// products in int32, then adds them in FP32 under the activations' scale; the row's scale comes once at the end.  (One
// scale an activation row, as Basalt's product has it, moved Qwen3.8-27B's and Muse-Glimmer's answers ~5x as far.)  Both
// lie in memory as the tiles the kernel copies, so a stage is one bulk copy and there are no texture descriptors.
//
// The kernel's pipeline (a producer warp, a ring of two stages, the ping-pong fragments) is adapted from Basalt's
// src/prefill/i8_gemm.cu (MIT, Copyright (c) 2026 Jesús Gulfo), itself adapted from ninfer (Apache-2.0, Neroued and the
// ninfer contributors): third_party/basalt, third_party/ninfer.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::prefill::i8t {
/// The current device runs the kernels
bool ok();
/// K and N multiples of 128
bool usable(int64_t N, int64_t K);
size_t w_bytes(int64_t N, int64_t K);
size_t x_bytes(int64_t T, int64_t K);
/// fine (pack_w and the products over it alike): the weights too have a scale a 128 values, ~9% slower.
/// Rows r0 .. r0 + n - 1 (FP16, [n][K]) of an [N][K] matrix into its packed form
void pack_w(const uint16_t* w, int64_t r0, int64_t n, int64_t N, int64_t K, void* dst, cudaStream_t s, bool fine = false);
/// T rows of K values, `ld` apart, FP32 or FP16
void pack_x(const float* x, int64_t T, int64_t K, int64_t ld, void* dst, cudaStream_t s);
void pack_x(const uint16_t* x, int64_t T, int64_t K, int64_t ld, void* dst, cudaStream_t s);
/// Y[t][n] = sum_k X[t][k] W[n][k]
void gemm(const void* W, int64_t N, int64_t K, const void* X, int64_t T, float* Y, int64_t ld, cudaStream_t s, bool fine = false);
/// h[t][n] = silu(gate[t][n]) up[t][n] as FP16, both products in one launch
void gate_up(const void* Wg, const void* Wu, int64_t N, int64_t K, const void* X, int64_t T, uint16_t* h, int64_t ld, cudaStream_t s);
}  // namespace strata::prefill::i8t
