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
constexpr int kIdxHeads = 64;   // (the heads giga's score kernels read)
constexpr int kPack = 128;   // (the shared attention kernels' offset of a query head's rope part: giga's / ling's kNope)

/// o[h][v] = v_b[h][v] . ctx[h]; v_b F32 [n_head][kV][kLat], ctx [n_head][kLat], o [n_head][kV]
void mla_out(const float* ctx, const float* v_b, int n_head, float* o, cudaStream_t s);
/// key_row (FP16 [kIdxKey]) = rope(LayerNorm(kraw) * w + b); iq (null: none) [n_heads][kIdxKey]: each head roped in
/// place.  cs: the token's (cos, sin) for kRot / 2 pairs (giga's rope_table)
void idx_prep(float* iq, int n_heads, const float* kraw, const float* w, const float* b, float eps, const float2* cs,
              uint16_t* key_row, cudaStream_t s, bool interleave = false);
// ---- the prompt path (src/core/ds32_prefill.cu): the same arithmetic over rows (row t = position p0 + t)
/// idx_prep's key a row, its own rope table (freq: the pairs' frequencies as doubles; no mscale): keys (the first
/// row's place) from kraw rows of kIdxKey
void idx_keys_rows(const float* kraw, const float* w, const float* b, float eps, const double* freq, int64_t p0,
                   int rows, uint16_t* keys, cudaStream_t s, bool interleave = false);
/// lat rows [kLat] = rms(kv row's first kLat) * w (kv rows of kv_ld floats)
void lat_rows(const float* kv, int kv_ld, const float* w, float eps, int rows, float* lat, cudaStream_t s);
// ---- glm-loop (Z.ai GLM-5.4, GGUF arch glm-loop): DeepSeek V3.2's layer with wider heads (qk_nope 192, v 256: k_b / v_b by
// GEMM), interleaved indexer pairs, layers that reuse an earlier layer's choice, and a block of layers that runs twice
/// q rows [n_head][nope | kRot] -> qn [n_head][nope] and the rope parts where the shared kernels read them (qr rows of
/// [n_head][kPack | kRot])
void split_q(const float* q, int rows, int n_head, int nope, float* qn, float* qr, cudaStream_t s);
/// y[h] = W[h] . x[h] (W FP16 [n_head][n_out][n_in], n_in a multiple of 64, n_out of 8): the absorbed k_b, and v_b
void head_mv(const float* x, const uint16_t* W, int n_head, int n_in, int n_out, float* y, cudaStream_t s);
/// giga's idx_q_rope_rows with interleaved pairs
void idx_q_rope_rows_il(float* iq, int n_heads, const double* freq, int64_t p0, int rows, cudaStream_t s);
/// The second pass' cache rows a row: out + t * (k + win) = row p0 + t's first-pass positions (sel + (t - sel_row0) * k
/// past k positions, else every one), then its last `win` positions in the second bank (row bank + position % ring);
/// cnt[t] = how many
void loop_rows(const int* sel, int k, int64_t p0, int sel_row0, int rows, int win, int64_t bank, int64_t ring, int* out,
               int* cnt, cudaStream_t s);
/// A pass of the loop begins: R += y (null: nothing), keep = R, beta = sigmoid(w . rms(R) + b); and ends:
/// R = keep + (R + y - keep) * beta.  R rows ldr apart, y rows of n, keep rows ldk and beta values ldb apart
void loop_enter(float* R, int ldr, const float* y, const float* w, const float* b, float eps, int n, int rows,
                float* keep, int ldk, float* beta, int ldb, cudaStream_t s);
void loop_leave(float* R, int ldr, const float* y, int n, int rows, const float* keep, int ldk, const float* beta,
                int ldb, cudaStream_t s);
/// launches that failed (all ds32 kernels)
int launch_errors();

}  // namespace strata::kernels::ds32
