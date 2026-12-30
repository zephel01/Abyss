// include/strata/kernels/nemochonk_fast.hpp - Mistral NemoChonk-Nano's (GGUF arch nemochonk) one-token decode kernels.
//
// The pieces the shared kernels do not cover (src/core/nemochonk_fast_path.cu runs them in order; the projections are
// glm_fast's mv, the GDP's conv + SiLU qwen35_fast's conv_silu_step, the MQA attention qwen35_fast's attn_decode, the
// routed experts glm_fast's moe_* with the ReLU^2 limit).  The math is llama.cpp's src/models/nemochonk.cpp:
//   * the wide residual, hc streams R [hc][n_embd] with static weights:
//       read   x = rms(sum_s w[s] R[s]) * norm
//       write  R'[i] = sum_k M[i][k] R[k] + w[i] u        (M [hc][hc] row-major)
//   * GDP (gated delta product), a head h of `heads`: q, k_r (128) L2-normed, v_r (64), r < steps
//       S (64 x 128) *= exp(g), g = softplus(alpha + dt) * a [clamped to [decay_min, 0] when decay_min < 0]
//       for r: d = sigmoid(beta_r) (v_r - S k_r); S += d k_r^T
//       o = S q / sqrt(128); o *= silu(gate); y = o * rsqrt(mean_head(o^2) + eps) * norm
//   * an MQA layer's K / V row into the FP16 caches (no norm, no RoPE)
//   * ReLU^2: relu(16 tanh(x / 16))^2 over a vector (the dense FFN's and the shared expert's hidden)
//   * y = rms(x) * w (the routed sum's norm in the latent)
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::kernels::nc {

constexpr int kMaxStreams = 4;
constexpr int kGdpD = 128;   // a GDP head's q / k width (the state's columns)
constexpr int kGdpV = 64;    // ... its value width (the state's rows)
constexpr int kGdpMaxSteps = 4;

/// x = rms(sum_s w[s] R[s]) * norm_w.  R: [hc][n_embd]; w: [hc] (device); hc <= kMaxStreams.
void hc_read(const float* R, const float* w, const float* norm_w, float eps, int hc, int n_embd, float* x,
             cudaStream_t s);
/// R[i] = sum_k M[i * hc + k] R[k] + w[i] * u, in place.  M: [hc][hc] (device), w: [hc] (device), u: [n_embd].
void hc_write(float* R, const float* M, const float* w, const float* u, int hc, int n_embd, cudaStream_t s);
/// One token of the GDP recurrence over every head.  mixed: the conv's output [heads 128 (q) | steps x heads x 128
/// (k) | steps x heads x 64 (v)]; beta_raw [steps][heads], alpha_raw [heads] (the projections, before the sigmoid /
/// softplus); dt_bias, ssm_a [heads]; gate_raw [heads x 64]; norm_w [heads x 64]; state [heads][64][128], updated;
/// y [heads x 64] out.
void gdp_step(const float* mixed, const float* beta_raw, const float* alpha_raw, const float* dt_bias,
              const float* ssm_a, float decay_min, const float* gate_raw, const float* norm_w, float eps, int heads,
              int steps, float* state, float* y, cudaStream_t s);
/// k, v (n floats each) -> FP16 rows.
void kv_store(const float* k, const float* v, int n, uint16_t* k_row, uint16_t* v_row, cudaStream_t s);
/// out[i] = relu(16 tanh(in[i] / 16))^2 (in place allowed).
void relu2(const float* in, float* out, int n, cudaStream_t s);
/// out = x * rsqrt(mean(x^2) + eps) * w (w null: no weight; in place allowed).
void rms(const float* x, const float* w, float eps, int n, float* out, cudaStream_t s);

// ---- fused launches of the token path and the verify window (STRATA_NC_FUSE): the kernels above in one, the same bits
/// A read of hc_step: x[t] (stride n_embd) = hc_read_rows' row, xq (null: none) its quantize_q8_1.  x null: no read.
struct HcRead {
    const float *w = nullptr, *norm_w = nullptr;
    float* x = nullptr;
    void* xq = nullptr;
    int ldx = 0;               // x's row stride (0: n_embd)
    uint16_t* x16 = nullptr;   // FP16 of x, stride n_embd (null: none)
};
/// hc_write_rows (M null: none), then the reads a and b of the written streams, a block a row.  False: a shape it does
/// not take (nothing ran).
bool hc_step(float* R, int ldr, const float* M, const float* w, const float* u, int ldu, const HcRead& a, const HcRead& b,
             float eps, int hc, int n_embd, int T, cudaStream_t s);
/// relu2 + quantize_q8_1 (n a multiple of 32), rms over T rows of n + quantize_q8_1.
void relu2_q8(const float* in, float* out, void* q, int n, cudaStream_t s);
void rms_q8(const float* x, const float* w, float eps, int n, int T, float* out, void* q, cudaStream_t s);

// ---- the prompt path: the same math over T rows (row t = position p0 + t; nemochonk_prefill.cu)
/// hc_read a row a block (the token kernel's sums, the same bits): x[t] = rms(sum_s w[s] R[t][s]) * norm_w, R's row
/// stride ldr floats (its streams [hc][n_embd] first), x's stride ldx; x16 (null: none) its FP16, stride n_embd.
void hc_read_rows(const float* R, int ldr, const float* w, const float* norm_w, float eps, int hc, int n_embd, int T,
                  float* x, int ldx, uint16_t* x16, cudaStream_t s);
/// hc_write over T rows: R[t][i] = sum_k M[i][k] R[t][k] + w[i] u[t] (u's row stride ldu).
void hc_write_rows(float* R, int ldr, const float* M, const float* w, const float* u, int ldu, int hc, int n_embd,
                   int T, cudaStream_t s);
/// gdp_step over T rows in order (a block a head, the state in registers across the rows; a row's arithmetic is
/// gdp_step's): mixed [T][C] (the conv's rows), beta_raw [T][steps x heads], alpha_raw [T][heads], gate_raw / y
/// [T][heads x 64].
void gdp_scan(const float* mixed, int C, const float* beta_raw, const float* alpha_raw, const float* dt_bias,
              const float* ssm_a, float decay_min, const float* gate_raw, const float* norm_w, float eps, int heads,
              int steps, int T, float* state, float* y, cudaStream_t s, int bstride = 0, float* save = nullptr);
/// (bstride: the floats between two rows of beta_raw and of alpha_raw, 0: contiguous rows; save: the state after row 0)
/// conv_silu_step over T rows [T][C] in order (the same sums), save: the conv state after row 0
void conv_silu_steps(float* conv_state, const float* x, const float* kW, int C, int d_conv, int T, float* out, float* save,
                     cudaStream_t s);
// ---- the chunked GDP (the prompt path): gdp_scan's rows in chunks of c tokens, each chunk in closed form - batched
// GEMMs with these kernels between them (nemochonk_gdp_chunk.hpp's gdp_chunked runs them in order)
constexpr int kGdpChunkMax = 64;   // a chunk's tokens (c), at most
/// The scratch of T rows in chunks of c (nB = ceil(T / c) heads batch entries, C = c steps), floats:
///   xq [nB][C + c][128] (k's rows, then q's), coef [nB][2 C], x [nB][C][192], kq [nB][C + c][C], z [nB][192][128],
///   mx [nB][c][192], sj [nB][64][128]
struct GdpChunk {
    float *xq = nullptr, *coef = nullptr, *x = nullptr, *kq = nullptr, *z = nullptr, *mx = nullptr, *sj = nullptr;
};
bool gdp_chunk_ok(int heads, int steps, int c);
/// q / k L2-normed into xq, beta / the summed log decays into coef, the right-hand sides [b v | b e^G k] into x.
void gdp_chunk_prep(const float* mixed, int C, const float* beta_raw, const float* alpha_raw, const float* dt_bias,
                    const float* ssm_a, float decay_min, int heads, int steps, int T, int c, const GdpChunk& B,
                    cudaStream_t s);
/// kq (the Gram rows) -> [L ; M], xq's k rows -> Dk, then x <- (I + L)^-1 x = [W | Kt].
void gdp_chunk_solve(int heads, int steps, int T, int c, const GdpChunk& B, cudaStream_t s);
/// z -> [N ; P], mx's [M W | M Kt] -> [M W | Qt]; then the chunks in order: sj <- the state, state <- state P + N.
void gdp_chunk_states(int heads, int steps, int T, int c, const GdpChunk& B, float* state, cudaStream_t s);
/// mx's reads (rows of 192, the first 64) -> y [T][heads x 64]: the gate and the head's RMS norm.
void gdp_chunk_out(const float* gate_raw, const float* norm_w, float eps, int heads, int T, int c, const GdpChunk& B,
                   float* y, cudaStream_t s);
/// The DSA indexer's key of T rows: k[t] = LayerNorm(raw[t]; w, b) over n (<= 1024) values -> FP16 rows.
void idx_key_rows(const float* raw, const float* w, const float* b, float eps, int n, int T, uint16_t* keys,
                  cudaStream_t s);
/// The indexer's query input of T rows: y[t] = LayerNorm(x[t]; w, b) over n values (F32, and FP16 in y16 if not null).
void layer_norm_rows(const float* x, const float* w, const float* b, float eps, int n, int T, float* y, uint16_t* y16,
                     cudaStream_t s);
/// The lightning indexer's scores of T rows: row t (position p0 + t) against the keys of positions j <= p0 + t:
/// score[t][j] = sum_h w[t][h] * scale * relu(q[t][h] . keys[j]) (q [T][heads][dim] F32, keys [pos][dim] FP16,
/// dim 128, heads <= 8; w [T][heads]); the cells past the row's own position are not written.  ld: score's row stride.
void idx_score_rows(const float* q, const float* w, float scale, const uint16_t* keys, int heads, int dim, int64_t p0,
                    int T, float* score, int64_t ld, cudaStream_t s);
/// idx_score_rows' second half, the dots from a GEMM: raw [T x heads][ldr] (row t * heads + h: query head h of row t
/// against the keys of positions 0 .. p0 + T - 1) -> score[t][j] = sum_h relu(raw) * (w[t][h] * scale) for j <= p0 + t.
void idx_combine_rows(const float* raw, int64_t ldr, const float* w, float scale, int heads, int64_t p0, int T,
                      float* score, int64_t ld, cudaStream_t s);
/// (the top k of a row's scores: giga_fast's idx_topk / idx_topk_rows - ascending positions, ties to the lower)
/// The chosen cache rows side by side: dst_k / dst_v [n][row] = kc / vc [sel[i]][row] (FP16 rows of `row` values).
void gather_kv(const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int n, int row, uint16_t* dst_k,
               uint16_t* dst_v, cudaStream_t s);
/// steps[t * 4 + 3] = k for T rows (q35::attn_decode_rows' step records: a row's cell count).
void fill_steps(int32_t* steps, int T, int k, cudaStream_t s);
/// Launch failures since the process started (the kernels print each).
int launch_errors();

}  // namespace strata::kernels::nc
