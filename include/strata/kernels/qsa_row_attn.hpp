// include/strata/kernels/qsa_row_attn.hpp - qwen4exp's QSA prompt attention, a block a (row, KV head).
//
// Each row walks its own selection, so nothing is computed for cells it did not select (a group's union - qsa_group_attn.hpp -
// is ~2.4 rows' selections wide from 8K tokens on); the neighbours' common cells come from the L2 cache. Four warps, each
// with whole tiles of 16 cells (cells w, w + 4, .. of the list), its own online softmax and double-buffered copies; one merge
// at the end, in the block. q and p are FP16, the sums FP32.
//
// Adapted from Basalt (MIT, Copyright (c) 2026 Jesús Gulfo; src/models/qwen4exp/kernels/qsa_prompt_attn_body_warp.inc),
// whose kernel adapts Infernix (Apache-2.0, Ian Ranson and the Infernix contributors; src/ops/qsa/qsa_prompt.cu).
// Changes here: FP16 caches only, one flat K / V array in place of the paged pools, no output gate; a kernel of its own for 8
// query heads (the cells as the products' first side: half the products, two blocks a unit).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace strata::kernels {

/// whether this device has a kernel for the shape: CUDA sm_80 and newer, 8 or 12 query heads a KV head; AMD gfx12 (matrix
/// cores, a kernel of its own in the same file), 8, 12 or 16
bool qsa_row_attn_ok(int n_head, int n_head_kv, int head_dim);

/// whether this device's default for 8 query heads a KV head is this kernel, not qsa_group_attn (RTX 50: yes; asked once a launch)
bool qsa_row_attn_first();

/// q [rows][n_head][256], kc / vc FP16 [cell][n_head_kv][256], ids [rows][cap], steps [rows][4] (width last) -> out
/// [rows][n_head][256]. False (nothing launched): a shape or a device qsa_row_attn_ok declines.
bool qsa_row_attn(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* ids, const int32_t* steps, int cap,
                  int rows, int n_head, int n_head_kv, int head_dim, float scale, float* out, cudaStream_t s);

/// ... for 16 query heads a KV head (NemoChonk): RTX 50 - the 8-head kernel, two blocks over the same cells; AMD gfx12 -
/// qsa_row_attn's own. A call of its own: qsa_row_attn_ok's callers keep their kernels for that shape.
bool qsa_row_attn16(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* ids, const int32_t* steps, int cap,
                    int rows, int n_head, int n_head_kv, int head_dim, float scale, float* out, cudaStream_t s);

}  // namespace strata::kernels
