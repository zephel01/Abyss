// include/strata/kernels/nemotron_fast.hpp - NVIDIA Nemotron-H MoE's (Nemotron-Labs Cascade-3-30B-A3B, GGUF arch
// nemotron_h_moe) kernels: the Mamba-2 mixer's pieces and the plain ReLU^2.
//
// What the shared kernels do not cover (src/core/nemotron_fast_path.cu runs them in order; the projections are
// glm_fast's mv, the attention laguna_fast's attn over nemochonk_fast's kv_store rows, the routed experts glm_fast's
// moe_* with the plain ReLU^2 limit).  The math is llama.cpp's src/models/mamba-base.cpp (build_mamba2_layer) and
// ggml's ssm_conv / ssm_scan:
//   zxBCdt = ssm_in x            z [inner] | xBC [inner + 2 groups d_state] | dt [heads]
//   xBC    = silu(conv(xBC) + b) a causal depthwise conv of d_conv taps, a channel's last d_conv - 1 inputs its state
//   x [inner] | B [groups][d_state] | C [groups][d_state] = xBC
//   a head h (inner / heads values, group g = h / (heads / groups)):
//       dt' = softplus(dt[h] + dt_bias[h]); dA = exp(dt' A[h])
//       S[i][c] = S[i][c] dA + B[g][c] (x[i] dt');   y[i] = sum_c S[i][c] C[g][c]
//   y = (y + x D[h]) silu(z);   y = y rsqrt(mean_group(y^2) + eps) norm_w   (a group: inner / groups values)
//   mixer = ssm_out y
// Every kernel takes T rows (row t = the t-th token in order); the token path is T = 1, the same arithmetic.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::kernels::nh {

constexpr int kState = 128;     // d_state
constexpr int kMaxConv = 8;     // d_conv, at most

/// out[t][c] = silu(b[c] + sum_k w[c][k] v[t + k][c]), v = [the state's d_conv - 1 rows | x's T rows] of channel c.
/// x: row t at x + t * ldx (C values); state [C][d_conv - 1] (oldest first; read only); w [C][d_conv] (the tap of the
/// row itself last); b [C] (null: none); out [T][C].
void conv_silu_rows(const float* x, int ldx, const float* state, const float* w, const float* b, int C, int d_conv,
                    int T, float* out, cudaStream_t s);
/// The conv's state after T rows of x: a channel's last d_conv - 1 inputs.
void conv_state_rows(const float* x, int ldx, int C, int d_conv, int T, float* state, cudaStream_t s);
/// The selective scan over T rows in order.  xbc [T][C]: the conv's rows (x | B | C); zx: ssm_in's rows (z | xBC | dt,
/// row t at zx + t * ldz) - z and dt are read, the xBC and dt slots overwritten (the rows' decays: the conv has read
/// xBC by then); dt_bias, A, D [heads]; state [kState][inner] (c outermost), updated; y [T][inner] = (scan + x D)
/// silu(z).  inner / groups a multiple of 32.
void scan_rows(const float* xbc, int C, float* zx, int ldz, const float* dt_bias, const float* A, const float* D,
               int inner, int heads, int groups, int T, float* state, float* y, cudaStream_t s);
/// out[t] = y[t] rsqrt(mean_group(y[t]^2) + eps) w, a group inner / groups values (<= 1024); in place allowed.
void group_norm_rows(const float* y, const float* w, float eps, int inner, int groups, int T, float* out,
                     cudaStream_t s);
/// The token path's mixer between ssm_in and ssm_out in two launches (T = 1: conv_silu_rows + conv_state_rows +
/// scan_rows, a block a head, the scan's sum in 8 parts; then group_norm_rows with y's q8_1 row - yq non-null,
/// quantize_q8_1's bits).  zx: ssm_in's row (z | xBC | dt).  false: a shape the kernels do not take (a head over 128
/// values, a group over 1024, either not a multiple of 32) - the caller runs the rows kernels.
bool mamba_token(const float* zx, float* conv_state, const float* w, const float* b, const float* dt_bias,
                 const float* A, const float* D, const float* norm_w, float eps, int inner, int heads, int groups,
                 int d_conv, float* state, float* y, void* yq, cudaStream_t s);
/// mamba_token over T rows in order (a verify window's columns): row t of zx at zx + t * ldz, y [T][inner] with its q8_1
/// rows - every row the bits mamba_token makes one after the other.  The states before the first row cin / sin, after
/// the last cout / sout (the same buffers allowed), copies of the ones before in csnap / snap (null: none).  y null:
/// the states alone (a rewind's replay of the kept rows).  false: a shape mamba_token does not take either.
bool mamba_rows(const float* zx, int ldz, int T, const float* cin, float* cout, float* csnap, const float* w, const float* b,
                const float* dt_bias, const float* A, const float* D, const float* norm_w, float eps, int inner, int heads,
                int groups, int d_conv, const float* sin, float* sout, float* snap, float* y, void* yq, cudaStream_t s);
/// out[i] = relu(in[i])^2 and its q8_1 row (quantize_q8_1's bits; n a multiple of 32; in place allowed).
void relu2_q8(const float* in, float* out, void* q, int n, cudaStream_t s);
/// out[i] = relu(in[i])^2 (in place allowed).
void relu2(const float* in, float* out, int n, cudaStream_t s);
/// Launch failures since the process started (the kernels print each).
int launch_errors();

}  // namespace strata::kernels::nh
