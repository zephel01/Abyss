// include/strata/kernels/fp4_sparse_down.hpp - a ReLU^2 expert's MXFP4 down product over column-major weights, reading only
// the columns whose activation code is not zero (STRATA_NC_SPARSE; adapted from Basalt, see the .cu).
//
// The layout (cpu::fp4_colmajor): groups of 32 columns, n_embd * 17 bytes each - the n_embd rows' E8M0 scales, then the 32
// columns of n_embd / 2 bytes; in a column, byte 32 c + i holds row 64 c + i (low nibble) and row 64 c + 32 + i (high).
#pragma once

#include "strata/kernels/glm_fast.hpp"

#include <cuda_runtime.h>

#include <cstddef>

namespace strata::kernels::fp4s {
constexpr int kMaxFF = 4096;
struct Args {
    const unsigned long long* plan_ptr = nullptr;   // [k] the experts' blobs (0: not on the device) ...
    const float* plan_w = nullptr;                  // ... and weights; with `cols`: each column's own
    const glmf::MoeColArgs* cols = nullptr;
    int k = 0, n_embd = 0, n_ff = 0;
    size_t down_off = 0;
    const void* hq = nullptr;                       // [k][n_ff] q8_1, column c at + c * hq_cs bytes
    size_t hq_cs = 0;
    float* out = nullptr;                           // [n_embd] the weighted sum, column c at + c * out_cs
    size_t out_cs = 0;
    float* part = nullptr;                          // scratch: [T][k][n_embd]
    unsigned* cnt = nullptr;                        // scratch: [T][n_embd / 64], zeroed once
};
bool supported(int d_type, int n_embd, int n_ff);
bool down(const Args& a, int T, cudaStream_t s);
/// n experts' down matrices (w + i * stride) back to rows of MXFP4 blocks at dst + i * dst_stride, the experts with rows in
/// the chunk (bounds[i] < bounds[i + 1])
bool to_rows(const void* w, size_t stride, void* dst, size_t dst_stride, int n, int n_embd, int n_ff, const int* bounds, cudaStream_t s);
}  // namespace strata::kernels::fp4s
