// src/kernels/cuda/gdn_prompt.hpp - the prompt's delta-net layer between its projections (gdn_prompt.cu; NVIDIA, sm_90+)
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace strata::kernels::q35 {
/// The geometry (state side 128, 16 key heads, 32 or 48 value heads, 4 conv taps) and the current device run it
bool gdn_prompt_ok(int S, int h_k, int h_v, int d_conv);
/// Bytes of `work` for T rows
size_t gdn_prompt_work_bytes(int T, int h_v);
/// T rows: conv_rows + gdn_prep_gates + gdn_scan + gdn_out_norm (silu: gdn_out_norm_silu) - qkv [T][(32 + h_v) 128] raw, read
/// only; alpha / beta [T][h_v] raw, left as the gate and the sigmoid; the state [128][h_v][128] and the conv history
/// [C][3] carried.  o: [T][h_v][128] scratch (floats' room); y: the normed, gated rows.  q / k and the state as an operand
/// are BF16: not gdn_scan's bits.  false: nothing usable was written (gdn_prompt_ok first)
bool gdn_prompt(float* state, float* hist, const float* qkv, const float* conv_w, float* alpha, float* beta, const float* dt,
                const float* ssm_a, const float* z, const float* gamma, float eps, void* work, float* o, float* y, int T, int h_v,
                bool silu, cudaStream_t s);
}  // namespace strata::kernels::q35
