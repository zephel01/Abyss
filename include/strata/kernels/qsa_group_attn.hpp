// include/strata/kernels/qsa_group_attn.hpp - qwen4exp's QSA prompt attention for rows that share their K / V reads.
//
// Each row of a prompt attends to its own ~2,051 selected cells. One row at a time that is 4.2 MB of FP16 K / V a row
// and layer (2 KV heads), and the GPU's memory bandwidth is the limit. Consecutive rows select much the same cells:
// on a 35K-token prompt the union of 8 rows' selections is 3.4-4.6x smaller than their sum. So:
//   1. qsa_union: a block a group of 8 rows merges the ascending selections into one ascending list with a row mask;
//   2. qsa_group_attn: a block a (group, KV head, split) walks its part of the union in chunks of 32 cells. A cell's K
//      and V are read once; q.k and p.v are FP16 tensor-core products with FP32 sums; a cell a row did not select gets
//      no weight in that row - the selection is exactly the row's own. The splits' partials have attn_merge's format.
// q enters as FP16 (a power-of-two scale a group), as every activation of the prompt path's GEMMs does; QLO adds its
// low half. Not bitwise attn_decode_rows; q4x_prompt_parity bounds the difference.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr int kQsaGroupRows = 8;    // rows a union
constexpr int kQsaGroupSplit = 8;   // blocks a union and KV head, at most

/// Bytes of scratch for `rows` rows of at most `cap` selected cells.
size_t qsa_group_scratch_bytes(int rows, int cap);
/// Floats of partials (part) for `rows` rows.
size_t qsa_group_part_floats(int rows, int n_head);
/// The blocks a union and KV head that suit this GPU (its SMs), 1..kQsaGroupSplit: qsa_group_attn's `splits`.
int qsa_group_splits(int rows, int n_head_kv);

/// q [rows][n_head][256], kc / vc FP16 [cell][n_head_kv][256], ids [rows][cap] ascending, steps [rows][4] (width last),
/// `cells`: every id is below it. part gets [rows * n_head][splits][258] for attn_merge. False (nothing
/// launched): another shape than 8 query heads a KV head of 256 dims, a card before sm_80, HIP.
bool qsa_group_attn(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* ids, const int32_t* steps,
                    int cap, int rows, int cells, int n_head, int n_head_kv, int head_dim, float scale, void* scratch,
                    float* part, int splits, cudaStream_t s);

}  // namespace strata::kernels
