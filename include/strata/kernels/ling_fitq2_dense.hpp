// include/strata/kernels/ling_fitq2_dense.hpp - FITQ 2.0 dense projections for Ling-3.3-flash.
//
// The dense FITQ weight type the engine's WSlot/MvJob carry: one projection [n, k] stored as
// packed trellis (or plain8) payload, per-row scales, optional output signs, and the input rotation's
// sign mask.  The kernels are a port of TensorFold's ling_fitq2_dense.cuh / ling_fitq2_codes.cuh
// (cantkow/TensorFold, Apache-2.0), with an FP16/F32 source load and FP32 output for Abyss's buffers.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::kernels::fitq {

/// The weight type the engine's MvJob / WSlot carry for FITQ 2.0 dense projections: `w` points to a
/// (host-resident, stable) DenseWeight; the GPU buffers live behind it.
constexpr int kTypeFITQ = 201;

/// One dense FITQ projection.  `w`, `s_row`, `out_signs` and `sign_in` are device pointers.
struct DenseWeight {
    const uint8_t* w = nullptr;           // packed payload or plain8 bytes
    const float* s_row = nullptr;         // [n] positive-normal FP32
    const uint32_t* out_signs = nullptr;  // ((n + 31) / 32) words when rot_out > 1
    const uint32_t* sign_in = nullptr;    // ((k + 31) / 32) words when rot_in > 1
    float unit = 1.0f;
    int code = 10;                        // 0..14 trellis, 15 plain8
    int rot_in = 128, rot_out = 128;
    int n = 0, k = 0;
};

enum class Input : int { F32 = 0, BF16 = 1, F16 = 2 };

/// Allocates the per-device scratch for dense_run (call once per device before any graph capture).
/// dense_run handles wider calls by strips of max_rows, so 256 rows is enough for decode and prompts.
bool prepare(int max_rows, int max_k, int max_n);

/// y[r][c] = alpha * bf16( W_c . x[r] ) + (bias ? bias[c] : 0), for r in [0, rows), c in [0, n).
/// x is rows of K values with row stride ldx (F32 / BF16 / F16); y is rows with row stride ldy (F32).
/// The output carries TF's BF16 rounding, widened to F32 so the engine's float buffers stay untouched.
bool dense_run(const DenseWeight& w, const void* x, int ldx, int rows, float* y, int ldy, float alpha,
               const float* bias, Input src, cudaStream_t s);

}  // namespace strata::kernels::fitq
