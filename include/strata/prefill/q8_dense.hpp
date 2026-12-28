// include/strata/prefill/q8_dense.hpp - a dense product of the prompt path on the int8 tensor cores (CUDA, sm_80+).
//
// Y[t][n] = sum_k X[t][k] W[n][k] for a Q8_0 weight matrix and q8_1-like activations (int8 and an FP32
// scale a 32 values) - the decode's arithmetic for such a matrix. cuBLAS's FP16 GEMM sums in FP32, which a GeForce card
// runs at half its FP16 rate (RTX 5090: 256 TFLOPS at most, cuBLAS reaches ~218); int8 has four times that.
// The weights are unpacked once (a layer's sub-batches share them) into the GEMM's word order.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::prefill::q8d {
constexpr int kTile = 128;   // rows and tokens of a tile, values of a step

/// Runs on this device: CUDA, sm_80 or later.
bool available();
/// N rows of K values: K a multiple of 128 (N and T: any).
inline bool usable(int64_t N, int64_t K) { return N > 0 && K > 0 && K % 128 == 0; }
/// Bytes of an operand - the weights or the activations - of n rows of K values in the tiles' order (q8_dense.cu).
inline size_t bytes(int64_t n, int64_t K) { return (size_t) ((n + kTile - 1) / kTile) * kTile * (size_t) (K / 128) * 144; }
/// q8_0: ggml's 34-byte blocks (FP16 scale, 32 int8). hc 4: the rows in gate_mix's order.
void unpack(const void* q8_0, int64_t N, int64_t K, void* w, cudaStream_t s, int hc = 1);
/// T rows of K values, ld apart (16-byte aligned; FP32 or FP16), as int8 with a scale a 32 values.
void quantize(const float* x, int64_t K, int64_t ld, int64_t T, void* xq, cudaStream_t s);
void quantize(const uint16_t* x, int64_t K, int64_t ld, int64_t T, void* xq, cudaStream_t s);
/// w: unpack's output, xq: quantize's. Y rows are ldy floats apart.
void gemm(const void* w, int64_t N, int64_t K, const void* xq, int64_t T, float* Y, int64_t ldy, cudaStream_t s);
/// qwen4exp's hyper-connection read: gate[t] = W xq[t] (N = 4 streams x E rows, E a multiple of 32, unpacked with hc 4),
/// x[t][e] = 1/4 sum_c xn[t][c][e] sigmoid(gate[t][c][e]) and x16 its FP16 - without the gates' trip through memory.
void gate_mix(const void* w, int64_t N, int64_t K, const void* xq, int64_t T, const uint16_t* xn, float* x, uint16_t* x16,
              cudaStream_t s);
}  // namespace strata::prefill::q8d
