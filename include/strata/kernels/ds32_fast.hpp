// include/strata/kernels/ds32_fast.hpp - XingChen-AGI Xing4.1-Preview's (DeepseekV32ForCausalLM, GGUF arch deepseek32)
// one-token decode kernels: the pieces the shared kernels do not cover (src/core/ds32_fast_path.cu runs them in order;
// the MLA's rope table / cache row are giga_fast's, its absorb / attention ling_fast's, the indexer's scores / top-k /
// gather giga_fast's):
//   * the MLA output without a gate: o[h][v] = v_b[h][v] . ctx[h]
//   * the DSA indexer's key: LayerNorm (weight + bias, the model's nn.LayerNorm(index_head_dim, eps 1e-6)) of the raw
//     key, its first kRot dims roped (half-split pairs j, j + kRot / 2), FP16; the query heads' first kRot dims roped
//     the same way
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::kernels::ds32 {

constexpr int kLat = 512, kRot = 64, kV = 128, kIdxKey = 128;

/// o[h][v] = v_b[h][v] . ctx[h]; v_b F32 [n_head][kV][kLat], ctx [n_head][kLat], o [n_head][kV]
void mla_out(const float* ctx, const float* v_b, int n_head, float* o, cudaStream_t s);
/// key_row (FP16 [kIdxKey]) = rope(LayerNorm(kraw) * w + b); iq (null: none) [n_heads][kIdxKey]: each head roped in
/// place.  cs: the token's (cos, sin) for kRot / 2 pairs (giga's rope_table)
void idx_prep(float* iq, int n_heads, const float* kraw, const float* w, const float* b, float eps, const float2* cs,
              uint16_t* key_row, cudaStream_t s);
// ---- the prompt path (src/core/ds32_prefill.cu): the same arithmetic over rows (row t = position p0 + t)
/// idx_prep's key a row, its own rope table (freq: the pairs' frequencies as doubles; no mscale): keys (the first
/// row's place) from kraw rows of kIdxKey
void idx_keys_rows(const float* kraw, const float* w, const float* b, float eps, const double* freq, int64_t p0,
                   int rows, uint16_t* keys, cudaStream_t s);
/// lat rows [kLat] = rms(kv row's first kLat) * w (kv rows of kv_ld floats)
void lat_rows(const float* kv, int kv_ld, const float* w, float eps, int rows, float* lat, cudaStream_t s);
/// launches that failed (all ds32 kernels)
int launch_errors();

}  // namespace strata::kernels::ds32
