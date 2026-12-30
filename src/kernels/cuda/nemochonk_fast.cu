// src/kernels/cuda/nemochonk_fast.cu - see include/strata/kernels/nemochonk_fast.hpp.
#include "strata/kernels/nemochonk_fast.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>

namespace strata::kernels::nc {
namespace {
std::atomic<int> g_errors{0};
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "nemochonk_fast %s: %s\n", what, cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// a block's sum (blockDim.x a multiple of 32, <= 1024); every thread gets it
__device__ __forceinline__ float block_sum(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sred[i];
    __syncthreads();   // (sred is free for the next sum)
    return t;
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigm(x); }

// ---------------------------------------------------------------- the wide residual
// one block: the mix and its sum of squares, then the norm
__global__ void __launch_bounds__(1024) hc_read_kernel(const float* __restrict__ R, const float* __restrict__ w,
                                                       const float* __restrict__ norm_w, float eps, int hc, int n,
                                                       float* __restrict__ x) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ float sred[32];
    float ws[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) ws[k] = k < hc ? w[k] : 0.0f;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float m = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxStreams; ++k)
            if (k < hc) m += ws[k] * R[(size_t) k * n + i];
        x[i] = m;
        ss += m * m;
    }
    const float tot = block_sum(ss, sred);
    const float inv = rsqrtf(tot / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] = x[i] * inv * norm_w[i];
}

__global__ void hc_write_kernel(float* __restrict__ R, const float* __restrict__ M, const float* __restrict__ w,
                                const float* __restrict__ u, int hc, int n) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float r[kMaxStreams], o[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) r[k] = k < hc ? R[(size_t) k * n + i] : 0.0f;
    const float uv = u[i];
#pragma unroll
    for (int a = 0; a < kMaxStreams; ++a) {
        if (a >= hc) break;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxStreams; ++k)
            if (k < hc) acc += M[a * hc + k] * r[k];
        o[a] = acc + w[a] * uv;
    }
#pragma unroll
    for (int a = 0; a < kMaxStreams; ++a)
        if (a < hc) R[(size_t) a * n + i] = o[a];
}

// ---------------------------------------------------------------- GDP
// a block a head, 128 threads: thread t holds the state row v = t % 64's columns [64 (t / 64), + 64) in registers
__global__ void __launch_bounds__(kGdpD) gdp_kernel(const float* __restrict__ mixed, const float* __restrict__ beta_raw,
                                                    const float* __restrict__ alpha_raw, const float* __restrict__ dt_bias,
                                                    const float* __restrict__ ssm_a, float decay_min,
                                                    const float* __restrict__ gate_raw, const float* __restrict__ norm_w,
                                                    float eps, int H, int steps, float* __restrict__ state,
                                                    float* __restrict__ y) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    constexpr int D = kGdpD, V = kGdpV, HALF = D / 2;
    __shared__ float sred[32];
    __shared__ float qs[D], ks[kGdpMaxSteps][D], part[2][V];
    const int h = blockIdx.x, t = threadIdx.x;
    // q and the keys, L2-normed
    {
        const float qv = mixed[(size_t) h * D + t];
        const float qn = block_sum(qv * qv, sred);
        qs[t] = qv * rsqrtf(qn + 1e-6f);
        for (int r = 0; r < steps; ++r) {
            const float kv = mixed[(size_t) H * D + ((size_t) r * H + h) * D + t];
            const float kn = block_sum(kv * kv, sred);
            ks[r][t] = kv * rsqrtf(kn + 1e-6f);
        }
    }
    __syncthreads();
    const int v = t & (V - 1), half = t >> 6, c0 = half * HALF;
    float* row = state + ((size_t) h * V + v) * D + c0;
    // the log decay (the first update only)
    float g;
    {
        const float a = alpha_raw[h] + dt_bias[h];
        g = (a > 20.0f ? a : log1pf(expf(a))) * ssm_a[h];
        if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
    }
    const float dec = expf(g);
    float sr[HALF];
#pragma unroll
    for (int j = 0; j < HALF; ++j) sr[j] = row[j] * dec;
    const float* vbase = mixed + (size_t) H * D * (1 + steps);
    for (int r = 0; r < steps; ++r) {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < HALF; ++j) dot += sr[j] * ks[r][c0 + j];
        part[half][v] = dot;
        __syncthreads();
        const float sk = part[0][v] + part[1][v];
        const float d = sigm(beta_raw[(size_t) r * H + h]) * (vbase[((size_t) r * H + h) * V + v] - sk);
#pragma unroll
        for (int j = 0; j < HALF; ++j) sr[j] += d * ks[r][c0 + j];
        __syncthreads();   // (part is read before the next step writes it)
    }
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < HALF; ++j) {
        row[j] = sr[j];
        dot += sr[j] * qs[c0 + j];
    }
    part[half][v] = dot;
    __syncthreads();
    // the read / sqrt(128), the SiLU gate, the head's RMS norm
    float o = 0.0f;
    if (half == 0) {
        o = (part[0][v] + part[1][v]) * 0.08838834764831845f;
        o *= silu(gate_raw[(size_t) h * V + v]);
    }
    const float ss = block_sum(o * o, sred);
    if (half == 0) y[(size_t) h * V + v] = o * rsqrtf(ss / (float) V + eps) * norm_w[(size_t) h * V + v];
}

__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int n, __half* __restrict__ kr,
                                __half* __restrict__ vr) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    kr[i] = __float2half(k[i]);
    vr[i] = __float2half(v[i]);
}

__global__ void relu2_kernel(const float* in, float* out, int n) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)   // (in place allowed)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = fmaxf(16.0f * tanhf(in[i] * 0.0625f), 0.0f);
    out[i] = t * t;
}

__global__ void __launch_bounds__(1024) rms_kernel(const float* x, const float* __restrict__ w, float eps, int n,
                                                   float* out) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)   // (in place allowed)
    __shared__ float sred[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    const float inv = rsqrtf(block_sum(ss, sred) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv * (w != nullptr ? w[i] : 1.0f);
}

// ---------------------------------------------------------------- the prompt path's rows
// hc_read_kernel a row a block (the same sums in the same order)
__global__ void __launch_bounds__(1024) hc_read_rows_kernel(const float* __restrict__ R, int ldr, const float* __restrict__ w,
                                                            const float* __restrict__ norm_w, float eps, int hc, int n,
                                                            float* __restrict__ x, int ldx, __half* __restrict__ x16) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ float sred[32];
    const float* Rr = R + (size_t) blockIdx.x * ldr;
    float* xr = x + (size_t) blockIdx.x * ldx;
    float ws[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) ws[k] = k < hc ? w[k] : 0.0f;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float m = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxStreams; ++k)
            if (k < hc) m += ws[k] * Rr[(size_t) k * n + i];
        xr[i] = m;
        ss += m * m;
    }
    const float tot = block_sum(ss, sred);
    const float inv = rsqrtf(tot / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] * inv * norm_w[i];
        xr[i] = v;
        if (x16 != nullptr) x16[(size_t) blockIdx.x * n + i] = __float2half(v);
    }
}

__global__ void hc_write_rows_kernel(float* __restrict__ R, int ldr, const float* __restrict__ M,
                                     const float* __restrict__ w, const float* __restrict__ u, int ldu, int hc, int n) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* Rr = R + (size_t) blockIdx.y * ldr;
    float r[kMaxStreams], o[kMaxStreams];
#pragma unroll
    for (int k = 0; k < kMaxStreams; ++k) r[k] = k < hc ? Rr[(size_t) k * n + i] : 0.0f;
    const float uv = u[(size_t) blockIdx.y * ldu + i];
#pragma unroll
    for (int a = 0; a < kMaxStreams; ++a) {
        if (a >= hc) break;
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxStreams; ++k)
            if (k < hc) acc += M[a * hc + k] * r[k];
        o[a] = acc + w[a] * uv;
    }
#pragma unroll
    for (int a = 0; a < kMaxStreams; ++a)
        if (a < hc) Rr[(size_t) a * n + i] = o[a];
}

// gdp_kernel over T rows in order: the state stays in the registers between the rows (a row's arithmetic is
// gdp_kernel's, operation for operation)
__global__ void __launch_bounds__(kGdpD) gdp_scan_kernel(const float* __restrict__ mixed, int C,
                                                         const float* __restrict__ beta_raw,
                                                         const float* __restrict__ alpha_raw,
                                                         const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                                                         float decay_min, const float* __restrict__ gate_raw,
                                                         const float* __restrict__ norm_w, float eps, int H, int steps,
                                                         int T, float* __restrict__ state, float* __restrict__ y, int bs,
                                                         float* __restrict__ save) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    constexpr int D = kGdpD, V = kGdpV, HALF = D / 2;
    __shared__ float sred[32];
    __shared__ float qs[D], ks[kGdpMaxSteps][D], part[2][V];
    const int h = blockIdx.x, t = threadIdx.x;
    const int v = t & (V - 1), half = t >> 6, c0 = half * HALF;
    float* row = state + ((size_t) h * V + v) * D + c0;
    float sr[HALF];
#pragma unroll
    for (int j = 0; j < HALF; ++j) sr[j] = row[j];
    const float dtb = dt_bias[h], sa = ssm_a[h];
    for (int tok = 0; tok < T; ++tok) {
        const float* mx = mixed + (size_t) tok * C;
        {
            const float qv = mx[(size_t) h * D + t];
            const float qn = block_sum(qv * qv, sred);
            qs[t] = qv * rsqrtf(qn + 1e-6f);
            for (int r = 0; r < steps; ++r) {
                const float kv = mx[(size_t) H * D + ((size_t) r * H + h) * D + t];
                const float kn = block_sum(kv * kv, sred);
                ks[r][t] = kv * rsqrtf(kn + 1e-6f);
            }
        }
        __syncthreads();
        float g;
        {
            const float a = alpha_raw[(size_t) tok * (bs ? bs : H) + h] + dtb;
            g = (a > 20.0f ? a : log1pf(expf(a))) * sa;
            if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
        }
        const float dec = expf(g);
#pragma unroll
        for (int j = 0; j < HALF; ++j) sr[j] = sr[j] * dec;
        const float* vbase = mx + (size_t) H * D * (1 + steps);
        const float* br = beta_raw + (size_t) tok * (bs ? bs : H * steps);
        for (int r = 0; r < steps; ++r) {
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < HALF; ++j) dot += sr[j] * ks[r][c0 + j];
            part[half][v] = dot;
            __syncthreads();
            const float sk = part[0][v] + part[1][v];
            const float d = sigm(br[(size_t) r * H + h]) * (vbase[((size_t) r * H + h) * V + v] - sk);
#pragma unroll
            for (int j = 0; j < HALF; ++j) sr[j] += d * ks[r][c0 + j];
            __syncthreads();
        }
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < HALF; ++j) dot += sr[j] * qs[c0 + j];
        part[half][v] = dot;
        __syncthreads();
        float o = 0.0f;
        if (half == 0) {
            o = (part[0][v] + part[1][v]) * 0.08838834764831845f;
            o *= silu(gate_raw[(size_t) tok * H * V + (size_t) h * V + v]);
        }
        const float ss = block_sum(o * o, sred);
        if (half == 0)
            y[(size_t) tok * H * V + (size_t) h * V + v] = o * rsqrtf(ss / (float) V + eps) * norm_w[(size_t) h * V + v];
        if (tok == 0 && save != nullptr) {   // (a window's rewind: the state after its first row)
            float* sv = save + ((size_t) h * V + v) * D + c0;
#pragma unroll
            for (int j = 0; j < HALF; ++j) sv[j] = sr[j];
        }
        __syncthreads();   // (qs / ks / part are read before the next row writes them)
    }
#pragma unroll
    for (int j = 0; j < HALF; ++j) row[j] = sr[j];
}

// qwen35_fast's conv_silu_step over T rows in order (a thread a channel, the same sums), save: the state after row 0
__global__ void __launch_bounds__(256) conv_silu_steps_kernel(float* __restrict__ cs, const float* __restrict__ x,
                                                              const float* __restrict__ kW, float* __restrict__ out, int C,
                                                              int dc, int T, float* __restrict__ save) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float* st = cs + (size_t) c * (dc - 1);
    const float* w = kW + (size_t) c * dc;
    float v[8];
    for (int i = 0; i < dc - 1; ++i) v[i] = st[i];
    for (int t = 0; t < T; ++t) {
        const float in = x[(size_t) t * C + c];
        float acc = 0.0f;
        for (int i = 0; i < dc - 1; ++i) acc += v[i] * w[i];
        acc += in * w[dc - 1];
        out[(size_t) t * C + c] = silu(acc);
        for (int i = 0; i < dc - 2; ++i) v[i] = v[i + 1];
        v[dc - 2] = in;
        if (t == 0 && save != nullptr)
            for (int i = 0; i < dc - 1; ++i) save[(size_t) c * (dc - 1) + i] = v[i];
    }
    for (int i = 0; i < dc - 1; ++i) st[i] = v[i];
}

// LayerNorm (ggml_norm: the mean, the variance of the centred values, 1 / sqrt(var + eps)) * w + b, a row a block
template <bool HALF_OUT>
__global__ void __launch_bounds__(256) layer_norm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                              const float* __restrict__ b, float eps, int n,
                                                              float* __restrict__ y, __half* __restrict__ y16) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ float sred[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float sm = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sm += xr[i];
    const float mean = block_sum(sm, sred) / (float) n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float c = xr[i] - mean;
        ss += c * c;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss, sred) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = (xr[i] - mean) * inv * w[i] + b[i];
        if (y != nullptr) y[(size_t) blockIdx.x * n + i] = v;
        if (HALF_OUT && y16 != nullptr) y16[(size_t) blockIdx.x * n + i] = __float2half(v);
    }
}

// the lightning indexer's scores: a block = one row's 256 positions; a thread a position (its key's FP16 row against
// the row's query heads in shared memory)
__global__ void __launch_bounds__(256) idx_score_rows_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                             float scale, const __half* __restrict__ keys, int heads,
                                                             int dim, long long p0, float* __restrict__ score,
                                                             long long ld) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    constexpr int kMaxQ = 8 * 128;
    __shared__ float qs[kMaxQ];
    const int t = blockIdx.y;
    const long long last = p0 + t;
    if ((long long) blockIdx.x * 256 > last) return;
    const float* qr = q + (size_t) t * heads * dim;
    for (int i = threadIdx.x; i < heads * dim; i += blockDim.x) qs[i] = qr[i];
    __syncthreads();
    const long long j = (long long) blockIdx.x * 256 + threadIdx.x;
    if (j > last) return;
    const __half* kr = keys + (size_t) j * dim;
    float acc[8];
#pragma unroll
    for (int h = 0; h < 8; ++h) acc[h] = 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float kv = __half2float(kr[d]);
#pragma unroll
        for (int h = 0; h < 8; ++h)
            if (h < heads) acc[h] += qs[h * dim + d] * kv;
    }
    float sc = 0.0f;
#pragma unroll
    for (int h = 0; h < 8; ++h)
        if (h < heads) sc += fmaxf(acc[h], 0.0f) * (w[(size_t) t * heads + h] * scale);
    score[(size_t) t * ld + j] = sc;
}

// the indexer's scores from the dots of a GEMM: raw [T x heads][ldr] (row t * heads + h = query head h of row t against
// every key) -> score[t][j] = sum_h relu(raw) * (w[t][h] * scale), the positions up to the row's own
__global__ void __launch_bounds__(256) idx_combine_rows_kernel(const float* __restrict__ raw, long long ldr,
                                                               const float* __restrict__ w, float scale, int heads,
                                                               long long p0, float* __restrict__ score, long long ld) {
    const int t = blockIdx.y;
    const long long j = (long long) blockIdx.x * 256 + threadIdx.x;
    if (j > p0 + t) return;
    float sc = 0.0f;
#pragma unroll
    for (int h = 0; h < 8; ++h)
        if (h < heads) sc += fmaxf(raw[((size_t) t * heads + h) * ldr + j], 0.0f) * (w[(size_t) t * heads + h] * scale);
    score[(size_t) t * ld + j] = sc;
}

__global__ void gather_kv_kernel(const __half* __restrict__ kc, const __half* __restrict__ vc,
                                 const int* __restrict__ sel, int row, __half* __restrict__ dk, __half* __restrict__ dv) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const size_t src = (size_t) sel[blockIdx.x] * row, dst = (size_t) blockIdx.x * row;
    for (int i = threadIdx.x; i < row; i += blockDim.x) {
        dk[dst + i] = kc[src + i];
        dv[dst + i] = vc[src + i];
    }
}

__global__ void fill_steps_kernel(int* steps, int T, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T) return;
    steps[i * 4 + 0] = 0;
    steps[i * 4 + 1] = 0;
    steps[i * 4 + 2] = 0;
    steps[i * 4 + 3] = k;
}

// ---------------------------------------------------------------- the chunked GDP (the prompt path, chunks of c tokens)
// A chunk's micro-steps i = t * R + r (C = c R of them) from the state S0 at its start, in closed form:
//   S_i = a_i S_{i-1} + u_i k_i^T,  u_i = b_i (v_i - a_i S_{i-1} k_i)      (a_i = exp(g_t) at r = 0, else 1)
//   with G_i = sum of the log decays up to i:  (I + L) U = B (Vm - diag(e^G) K S0^T),
//   L_ij = b_i e^(G_i - G_j) (k_i . k_j) for j < i  ->  U = W - Kt S0^T,  [W | Kt] = (I + L)^-1 [B Vm | B e^G K]
//   the state after the chunk  S_C = S0 P + N,  P = e^(G_C) I - Kt^T Dk,  N = W^T Dk,  Dk_j = e^(G_C - G_j) k_j
//   a token's read             o_t = S0 Qt_t + (M W)_t,  Qt = e^(G_t) Q - M Kt,
//                              M_tj = e^(G_t - G_j) (q_t . k_j) for the steps j up to the token's last
// The products are batched GEMMs (nemochonk_gdp_chunk.hpp); the kernels here are what is between them.
// Batch entry b = chunk * H + head; a last chunk's rows past T are identity steps (b = 0, k = q = 0, g = 0).
constexpr int kNX = kGdpV + kGdpD;

// a block a batch entry, 8 warps: the coefficients, then a warp a vector - q / k L2-normed (the scan's sums in the
// scan's order: the same bits), the right-hand sides' rows [b v | b e^G k]
__global__ void __launch_bounds__(256) gdp_chunk_prep_kernel(const float* __restrict__ mixed, int Cc,
                                                             const float* __restrict__ beta_raw,
                                                             const float* __restrict__ alpha_raw,
                                                             const float* __restrict__ dt_bias,
                                                             const float* __restrict__ ssm_a, float decay_min, int H,
                                                             int R, int T, int c, float* __restrict__ xq,
                                                             float* __restrict__ coef, float* __restrict__ x) {
    constexpr int D = kGdpD, V = kGdpV, NX = kNX;
    __shared__ float sb[kGdpChunkMax * kGdpMaxSteps], sG[kGdpChunkMax * kGdpMaxSteps], sg[kGdpChunkMax];
    const int b = blockIdx.x, ch = b / H, h = b % H, C = c * R, t0 = ch * c;
    for (int t = threadIdx.x; t < c; t += blockDim.x) {
        float g = 0.0f;
        if (t0 + t < T) {
            const float a = alpha_raw[(size_t) (t0 + t) * H + h] + dt_bias[h];
            g = (a > 20.0f ? a : log1pf(expf(a))) * ssm_a[h];
            if (decay_min < 0.0f) g = fminf(fmaxf(g, decay_min), 0.0f);
        }
        sg[t] = g;
    }
    __syncthreads();
    float* cf = coef + (size_t) b * 2 * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const int t = i / R, r = i % R;
        float G = 0.0f;
        for (int u = 0; u <= t; ++u) G += sg[u];
        const float be = t0 + t < T ? sigm(beta_raw[(size_t) (t0 + t) * H * R + (size_t) r * H + h]) : 0.0f;
        sG[i] = G;
        sb[i] = be;
        cf[i] = be;
        cf[C + i] = G;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    float* xqb = xq + (size_t) b * (C + c) * D;
    float* xb = x + (size_t) b * C * NX;
    for (int n = threadIdx.x >> 5; n < C + c; n += nw) {
        const bool isk = n < C;
        const int t = isk ? n / R : n - C, r = isk ? n % R : 0;
        const bool live = t0 + t < T;
        const float* mx = mixed + (size_t) (t0 + (live ? t : 0)) * Cc;
        const float* src = isk ? mx + (size_t) H * D + ((size_t) r * H + h) * D : mx + (size_t) h * D;
        float e[4], ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            e[u] = live ? src[lane + 32 * u] : 0.0f;
            ss += warp_sum(e[u] * e[u]);   // (the scan's block sum: a warp's tree, the warps in order)
        }
        const float inv = rsqrtf(ss + 1e-6f);
        const float sc = isk ? sb[n] * expf(sG[n]) : 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float kn = e[u] * inv;
            xqb[(size_t) n * D + lane + 32 * u] = kn;
            if (isk) xb[(size_t) n * NX + V + lane + 32 * u] = kn * sc;
        }
        if (isk) {
            const float* vs = mx + (size_t) H * D * (1 + R) + ((size_t) r * H + h) * V;
#pragma unroll
            for (int u = 0; u < 2; ++u) xb[(size_t) n * NX + lane + 32 * u] = live ? sb[n] * vs[lane + 32 * u] : 0.0f;
        }
    }
}

// the Gram rows [k_i . k_j ; q_t . k_j] -> [L ; M] in place, and K's rows -> Dk in place.  L goes in mirrored too
// (the Gram is symmetric): row j's columns past j hold L's column j, contiguous - what the solve reads
__global__ void __launch_bounds__(256) gdp_chunk_lm_kernel(const float* __restrict__ coef, int R, int c,
                                                           float* __restrict__ kq, float* __restrict__ xq) {
    constexpr int D = kGdpD;
    __shared__ float sb[kGdpChunkMax * kGdpMaxSteps], sG[kGdpChunkMax * kGdpMaxSteps];
    const int b = blockIdx.x, C = c * R;
    const float* cf = coef + (size_t) b * 2 * C;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sb[i] = cf[i];
        sG[i] = cf[C + i];
    }
    __syncthreads();
    float* kqb = kq + (size_t) b * (C + c) * C;
    for (int idx = threadIdx.x; idx < (C + c) * C; idx += blockDim.x) {
        const int i = idx / C, j = idx - i * C;
        float val = 0.0f;
        if (i < C) {
            const int hi = i > j ? i : j, lo = i > j ? j : i;   // L[hi][lo]
            if (hi != lo) val = sb[hi] * expf(sG[hi] - sG[lo]) * kqb[idx];
        } else {
            const int last = (i - C) * R + R - 1;
            if (j <= last) val = expf(sG[last] - sG[j]) * kqb[idx];
        }
        kqb[idx] = val;
    }
    float* k = xq + (size_t) b * (C + c) * D;
    const float Gl = sG[C - 1];
    for (int idx = threadIdx.x; idx < C * D; idx += blockDim.x) k[idx] *= expf(Gl - sG[idx / D]);
}

// (I + L) X = RHS in place, a thread a column of [W | Kt] (the columns are independent: no barrier).  Tiles of 32
// rows in registers: the rows before the tile subtracted (a row of X, 32 of L's column - the mirrored half), then the
// tile's own triangle
__global__ void __launch_bounds__(kNX) gdp_chunk_solve_kernel(const float* __restrict__ kq, int R, int c,
                                                              float* __restrict__ x) {
    constexpr int NX = kNX, TB = 32;
    const int b = blockIdx.x, C = c * R;
    const float* L = kq + (size_t) b * (C + c) * C;
    float* xb = x + (size_t) b * C * NX + threadIdx.x;
    for (int i0 = 0; i0 < C; i0 += TB) {
        const int n = C - i0 < TB ? C - i0 : TB;
        float a[TB];
#pragma unroll
        for (int ii = 0; ii < TB; ++ii) a[ii] = ii < n ? xb[(size_t) (i0 + ii) * NX] : 0.0f;
        for (int j = 0; j < i0; ++j) {
            const float xj = xb[(size_t) j * NX];
            const float4* l = reinterpret_cast<const float4*>(L + (size_t) j * C + i0);
#pragma unroll
            for (int q = 0; q < TB / 4; ++q) {
                const float4 lv = l[q];
                a[4 * q + 0] -= lv.x * xj;
                a[4 * q + 1] -= lv.y * xj;
                a[4 * q + 2] -= lv.z * xj;
                a[4 * q + 3] -= lv.w * xj;
            }
        }
#pragma unroll
        for (int jj = 0; jj < TB - 1; ++jj) {
            const float4* l = reinterpret_cast<const float4*>(L + (size_t) (i0 + jj) * C + i0);
            const float xj = a[jj];
#pragma unroll
            for (int q = (jj + 1) / 4; q < TB / 4; ++q) {
                const float4 lv = l[q];
                if (4 * q + 0 > jj) a[4 * q + 0] -= lv.x * xj;
                if (4 * q + 1 > jj) a[4 * q + 1] -= lv.y * xj;
                if (4 * q + 2 > jj) a[4 * q + 2] -= lv.z * xj;
                if (4 * q + 3 > jj) a[4 * q + 3] -= lv.w * xj;
            }
        }
#pragma unroll
        for (int ii = 0; ii < TB; ++ii)
            if (ii < n) xb[(size_t) (i0 + ii) * NX] = a[ii];
    }
}

// Z's rows [N ; Kt^T Dk] -> [N ; P] and M X's [M W | M Kt] -> [M W | Qt], in place
__global__ void __launch_bounds__(256) gdp_chunk_fix_kernel(const float* __restrict__ coef, const float* __restrict__ xq,
                                                            int R, int c, float* __restrict__ z, float* __restrict__ mx) {
    constexpr int D = kGdpD, V = kGdpV, NX = kNX;
    const int b = blockIdx.x, C = c * R;
    const float* G = coef + (size_t) b * 2 * C + C;
    const float gC = expf(G[C - 1]);
    float* P = z + (size_t) b * NX * D + (size_t) V * D;
    for (int idx = threadIdx.x; idx < D * D; idx += blockDim.x) {
        const int a = idx / D, d = idx - a * D;
        P[idx] = (a == d ? gC : 0.0f) - P[idx];
    }
    const float* q = xq + (size_t) b * (C + c) * D + (size_t) C * D;
    float* m = mx + (size_t) b * c * NX;
    for (int idx = threadIdx.x; idx < c * D; idx += blockDim.x) {
        const int t = idx / D, d = idx - t * D;
        m[(size_t) t * NX + V + d] = expf(G[t * R + R - 1]) * q[idx] - m[(size_t) t * NX + V + d];
    }
}

// one chunk's step for every head: out = in P + N (in / out [H][64][128]).  A launch a chunk, 8 blocks a head (16 of
// the state's columns each, 128 threads: a state row's 8 columns a thread) - the whole device takes a step, where one
// block a head looping over the chunks ran on `heads` of its 170 multiprocessors (29-44 us a chunk)
__global__ void __launch_bounds__(128) gdp_chunk_step_kernel(const float* __restrict__ zb, const float* __restrict__ in,
                                                             float* __restrict__ out) {
    constexpr int D = kGdpD, V = kGdpV, NX = kNX, CB = 16;
    __shared__ __align__(16) float S[V * D];
    __shared__ __align__(16) float Pc[D * CB];
    const int h = blockIdx.x, c0 = blockIdx.y * CB, tid = threadIdx.x, v = tid & (V - 1), d0 = (tid >> 6) * 8;
    const float* N = zb + (size_t) h * NX * D;
    const float* P = N + (size_t) V * D;
    const float4* in4 = reinterpret_cast<const float4*>(in + (size_t) h * V * D);
#pragma unroll
    for (int u = 0; u < V * D / 4 / 128; ++u) reinterpret_cast<float4*>(S)[u * 128 + tid] = in4[u * 128 + tid];
#pragma unroll
    for (int u = 0; u < D * CB / 4 / 128; ++u) {
        const int i = u * 128 + tid, a = i / (CB / 4), q = i - a * (CB / 4);
        reinterpret_cast<float4*>(Pc)[i] = *reinterpret_cast<const float4*>(P + (size_t) a * D + c0 + 4 * q);
    }
    float acc[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) acc[u] = N[(size_t) v * D + c0 + d0 + u];
    __syncthreads();
    const float* Sv = S + v * D;
#pragma unroll 4
    for (int a = 0; a < D; ++a) {
        const float sv = Sv[a];
        const float4 p0 = reinterpret_cast<const float4*>(Pc + a * CB + d0)[0];
        const float4 p1 = reinterpret_cast<const float4*>(Pc + a * CB + d0)[1];
        acc[0] += sv * p0.x;
        acc[1] += sv * p0.y;
        acc[2] += sv * p0.z;
        acc[3] += sv * p0.w;
        acc[4] += sv * p1.x;
        acc[5] += sv * p1.y;
        acc[6] += sv * p1.z;
        acc[7] += sv * p1.w;
    }
    float* o = out + ((size_t) h * V + v) * D + c0 + d0;
#pragma unroll
    for (int u = 0; u < 8; ++u) o[u] = acc[u];
}

// the reads -> y: / sqrt(128), the SiLU gate, the head's RMS norm (the scan's sums); a block a token, a warp a head
__global__ void __launch_bounds__(1024) gdp_chunk_out_kernel(const float* __restrict__ mx,
                                                             const float* __restrict__ gate_raw,
                                                             const float* __restrict__ norm_w, float eps, int H, int c,
                                                             float* __restrict__ y) {
    constexpr int V = kGdpV, NX = kNX;
    const int tok = blockIdx.x, ch = tok / c, tt = tok - ch * c, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int h = threadIdx.x >> 5; h < H; h += nw) {
        const float* o = mx + ((size_t) (ch * H + h) * c + tt) * NX;
        const size_t yo = (size_t) tok * H * V + (size_t) h * V;
        float e[2], ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            e[u] = o[lane + 32 * u] * 0.08838834764831845f;
            e[u] *= silu(gate_raw[yo + lane + 32 * u]);
            ss += warp_sum(e[u] * e[u]);
        }
        const float inv = rsqrtf(ss / (float) V + eps);
#pragma unroll
        for (int u = 0; u < 2; ++u) y[yo + lane + 32 * u] = e[u] * inv * norm_w[(size_t) h * V + lane + 32 * u];
    }
}
// ---------------------------------------------------------------- the decode path's fused launches (STRATA_NC_FUSE)
struct Q81 {   // glm_fast.cu's block_q8_1
    __half2 ds;
    int8_t qs[32];
};
// glm_fast.cu's q8_1_store_warp, the same arithmetic (the products read the bits quantize_q8_1 would write)
__device__ __forceinline__ void q81_store(float v, Q81* dst, int lane) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

// hc_write_rows_kernel, then up to two of hc_read_rows_kernel with quantize_kernel on each: a block a row, the reads'
// sums thread for thread as hc_read_rows_kernel's (1,024 threads, i = thread + 1024 m), so every value has its bits
__global__ void __launch_bounds__(1024) hc_step_kernel(float* __restrict__ R, int ldr, const float* __restrict__ M,
                                                       const float* __restrict__ ww, const float* __restrict__ u, int ldu,
                                                       const HcRead r0, const HcRead r1, float eps, int hc, int n) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    constexpr int kIt = 8;   // (n_embd <= 8,192: hc_step's check)
    __shared__ float sred[32];
    float* Rr = R + (size_t) blockIdx.x * ldr;
    const float* ur = u + (size_t) blockIdx.x * ldu;
    const HcRead* rd[2] = {&r0, &r1};
    float ws[2][kMaxStreams], Mv[kMaxStreams][kMaxStreams], wv[kMaxStreams];
#pragma unroll
    for (int a = 0; a < kMaxStreams; ++a) {
        ws[0][a] = r0.x != nullptr && a < hc ? r0.w[a] : 0.0f;
        ws[1][a] = r1.x != nullptr && a < hc ? r1.w[a] : 0.0f;
        wv[a] = M != nullptr && a < hc ? ww[a] : 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxStreams; ++k) Mv[a][k] = M != nullptr && a < hc && k < hc ? M[a * hc + k] : 0.0f;
    }
    float m[2][kIt], ss[2] = {0.0f, 0.0f};
    int it = 0;
    for (int i = threadIdx.x; i < n; i += 1024, ++it) {
        float o[kMaxStreams];
#pragma unroll
        for (int k = 0; k < kMaxStreams; ++k) o[k] = k < hc ? Rr[(size_t) k * n + i] : 0.0f;
        if (M != nullptr) {
            const float uv = ur[i];
            float q[kMaxStreams];
#pragma unroll
            for (int a = 0; a < kMaxStreams; ++a) {
                float acc = 0.0f;
#pragma unroll
                for (int k = 0; k < kMaxStreams; ++k)
                    if (k < hc) acc += Mv[a][k] * o[k];
                q[a] = acc + wv[a] * uv;
            }
#pragma unroll
            for (int a = 0; a < kMaxStreams; ++a) {
                o[a] = q[a];
                if (a < hc) Rr[(size_t) a * n + i] = q[a];
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (rd[j]->x == nullptr) continue;
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < kMaxStreams; ++k)
                if (k < hc) v += ws[j][k] * o[k];
            m[j][it] = v;
            ss[j] += v * v;
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (rd[j]->x == nullptr) continue;
        const float inv = rsqrtf(block_sum(ss[j], sred) / (float) n + eps);
        float* x = rd[j]->x + (size_t) blockIdx.x * (rd[j]->ldx > 0 ? rd[j]->ldx : n);
        __half* x16 = (__half*) rd[j]->x16;
        Q81* xq = (Q81*) rd[j]->xq;
        const float* nw = rd[j]->norm_w;
        it = 0;
        for (int i = threadIdx.x; i < n; i += 1024, ++it) {
            const float v = m[j][it] * inv * nw[i];
            x[i] = v;
            if (x16 != nullptr) x16[(size_t) blockIdx.x * n + i] = __float2half(v);
            if (xq != nullptr) q81_store(v, xq + (size_t) blockIdx.x * (n / 32) + i / 32, threadIdx.x & 31);
        }
    }
}

// relu2_kernel / rms_kernel with quantize_kernel in the same launch
__global__ void relu2_q8_kernel(const float* in, float* out, Q81* q, int n) {   // (in place allowed)
    STRATA_PDL_ENTRY();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = fmaxf(16.0f * tanhf(in[i] * 0.0625f), 0.0f);
    const float o = t * t;
    out[i] = o;
    q81_store(o, q + i / 32, threadIdx.x & 31);
}
// (rows: a block a row; rms_kernel's sums need blockDim.x = min(1024, ...) as its launch: 1,024)
__global__ void __launch_bounds__(1024) rms_q8_kernel(const float* x, const float* __restrict__ w, float eps, int n,
                                                      float* out, Q81* q) {
    STRATA_PDL_ENTRY();
    __shared__ float sred[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* o = out + (size_t) blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, sred) / (float) n + eps);
    // (n may end inside the block, on a whole warp: n % 32 == 0)
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] * inv * (w != nullptr ? w[i] : 1.0f);
        o[i] = v;
        q81_store(v, q + (size_t) blockIdx.x * (n / 32) + i / 32, threadIdx.x & 31);
    }
}
}  // namespace

bool hc_step(float* R, int ldr, const float* M, const float* w, const float* u, int ldu, const HcRead& a, const HcRead& b,
             float eps, int hc, int n_embd, int T, cudaStream_t s) {
    if (T <= 0 || hc > kMaxStreams || n_embd > 8192 || n_embd % 32 != 0) return false;
    pdl_launch(hc_step_kernel, T, 1024, 0, s, R, ldr, M, w, u, ldu, a, b, eps, hc, n_embd);
    check("hc_step");
    return true;
}

void relu2_q8(const float* in, float* out, void* q, int n, cudaStream_t s) {
    pdl_launch(relu2_q8_kernel, (n + 255) / 256, 256, 0, s, in, out, (Q81*) q, n);
    check("relu2_q8");
}

void rms_q8(const float* x, const float* w, float eps, int n, int T, float* out, void* q, cudaStream_t s) {
    if (T <= 0) return;
    pdl_launch(rms_q8_kernel, T, 1024, 0, s, x, w, eps, n, out, (Q81*) q);
    check("rms_q8");
}

void hc_read(const float* R, const float* w, const float* norm_w, float eps, int hc, int n_embd, float* x,
             cudaStream_t s) {
    pdl_launch(hc_read_kernel, 1, 1024, 0, s, R, w, norm_w, eps, hc, n_embd, x);
    check("hc_read");
}

void hc_write(float* R, const float* M, const float* w, const float* u, int hc, int n_embd, cudaStream_t s) {
    pdl_launch(hc_write_kernel, (n_embd + 255) / 256, 256, 0, s, R, M, w, u, hc, n_embd);
    check("hc_write");
}

void gdp_step(const float* mixed, const float* beta_raw, const float* alpha_raw, const float* dt_bias,
              const float* ssm_a, float decay_min, const float* gate_raw, const float* norm_w, float eps, int heads,
              int steps, float* state, float* y, cudaStream_t s) {
    if (steps < 1 || steps > kGdpMaxSteps || heads < 1) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "nemochonk_fast gdp_step: %d heads, %d steps\n", heads, steps);
        return;
    }
    pdl_launch(gdp_kernel, heads, kGdpD, 0, s, mixed, beta_raw, alpha_raw, dt_bias, ssm_a, decay_min, gate_raw, norm_w, eps,
                                       heads, steps, state, y);
    check("gdp_step");
}

void kv_store(const float* k, const float* v, int n, uint16_t* k_row, uint16_t* v_row, cudaStream_t s) {
    pdl_launch(kv_store_kernel, (n + 255) / 256, 256, 0, s, k, v, n, (__half*) k_row, (__half*) v_row);
    check("kv_store");
}

void relu2(const float* in, float* out, int n, cudaStream_t s) {
    pdl_launch(relu2_kernel, (n + 255) / 256, 256, 0, s, in, out, n);
    check("relu2");
}

void rms(const float* x, const float* w, float eps, int n, float* out, cudaStream_t s) {
    pdl_launch(rms_kernel, 1, 1024, 0, s, x, w, eps, n, out);
    check("rms");
}

void hc_read_rows(const float* R, int ldr, const float* w, const float* norm_w, float eps, int hc, int n_embd, int T,
                  float* x, int ldx, uint16_t* x16, cudaStream_t s) {
    if (T <= 0) return;
    pdl_launch(hc_read_rows_kernel, T, 1024, 0, s, R, ldr, w, norm_w, eps, hc, n_embd, x, ldx, (__half*) x16);
    check("hc_read_rows");
}

void hc_write_rows(float* R, int ldr, const float* M, const float* w, const float* u, int ldu, int hc, int n_embd,
                   int T, cudaStream_t s) {
    if (T <= 0) return;
    pdl_launch(hc_write_rows_kernel, dim3((unsigned) ((n_embd + 255) / 256), (unsigned) T), 256, 0, s, R, ldr, M, w, u, ldu, hc,
                                                                                              n_embd);
    check("hc_write_rows");
}

void gdp_scan(const float* mixed, int C, const float* beta_raw, const float* alpha_raw, const float* dt_bias,
              const float* ssm_a, float decay_min, const float* gate_raw, const float* norm_w, float eps, int heads,
              int steps, int T, float* state, float* y, cudaStream_t s, int bstride, float* save) {
    if (T <= 0) return;
    if (steps < 1 || steps > kGdpMaxSteps || heads < 1) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "nemochonk_fast gdp_scan: %d heads, %d steps\n", heads, steps);
        return;
    }
    pdl_launch(gdp_scan_kernel, heads, kGdpD, 0, s, mixed, C, beta_raw, alpha_raw, dt_bias, ssm_a, decay_min, gate_raw, norm_w,
               eps, heads, steps, T, state, y, bstride, save);
    check("gdp_scan");
}

void conv_silu_steps(float* conv_state, const float* x, const float* kW, int C, int d_conv, int T, float* out, float* save,
                     cudaStream_t s) {
    if (d_conv < 2 || d_conv > 9) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "nemochonk_fast conv_silu_steps: a conv of %d\n", d_conv);
        return;
    }
    pdl_launch(conv_silu_steps_kernel, (C + 255) / 256, 256, 0, s, conv_state, x, kW, out, C, d_conv, T, save);
    check("conv_silu_steps");
}

void idx_key_rows(const float* raw, const float* w, const float* b, float eps, int n, int T, uint16_t* keys,
                  cudaStream_t s) {
    if (T <= 0) return;
    pdl_launch(layer_norm_rows_kernel<true>, T, 128, 0, s, raw, w, b, eps, n, (float*) nullptr, (__half*) keys);
    check("idx_key_rows");
}

void layer_norm_rows(const float* x, const float* w, const float* b, float eps, int n, int T, float* y, uint16_t* y16,
                     cudaStream_t s) {
    if (T <= 0) return;
    pdl_launch(layer_norm_rows_kernel<true>, T, 256, 0, s, x, w, b, eps, n, y, (__half*) y16);
    check("layer_norm_rows");
}

void idx_score_rows(const float* q, const float* w, float scale, const uint16_t* keys, int heads, int dim, int64_t p0,
                    int T, float* score, int64_t ld, cudaStream_t s) {
    if (T <= 0) return;
    if (heads < 1 || heads > 8 || dim != 128) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "nemochonk_fast idx_score_rows: %d heads of %d\n", heads, dim);
        return;
    }
    const int64_t n = p0 + T;   // (the last row's positions)
    pdl_launch(idx_score_rows_kernel, dim3((unsigned) ((n + 255) / 256), (unsigned) T), 256, 0, s,
        q, w, scale, (const __half*) keys, heads, dim, (long long) p0, score, (long long) ld);
    check("idx_score_rows");
}

void idx_combine_rows(const float* raw, int64_t ldr, const float* w, float scale, int heads, int64_t p0, int T,
                      float* score, int64_t ld, cudaStream_t s) {
    if (T <= 0) return;
    if (heads < 1 || heads > 8) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "nemochonk_fast idx_combine_rows: %d heads\n", heads);
        return;
    }
    const int64_t n = p0 + T;
    idx_combine_rows_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) T), 256, 0, s>>>(
        raw, (long long) ldr, w, scale, heads, (long long) p0, score, (long long) ld);
    check("idx_combine_rows");
}

void gather_kv(const uint16_t* kc, const uint16_t* vc, const int32_t* sel, int n, int row, uint16_t* dst_k,
               uint16_t* dst_v, cudaStream_t s) {
    if (n <= 0) return;
    pdl_launch(gather_kv_kernel, n, 128, 0, s, (const __half*) kc, (const __half*) vc, sel, row, (__half*) dst_k, (__half*) dst_v);
    check("gather_kv");
}

void fill_steps(int32_t* steps, int T, int k, cudaStream_t s) {
    if (T <= 0) return;
    fill_steps_kernel<<<(T + 255) / 256, 256, 0, s>>>(steps, T, k);
    check("fill_steps");
}

bool gdp_chunk_ok(int heads, int steps, int c) {
    // (c a multiple of 4: the solve's 16-byte loads of L)
    return heads >= 1 && steps >= 1 && steps <= kGdpMaxSteps && c >= 4 && c <= kGdpChunkMax && c % 4 == 0;
}

void gdp_chunk_prep(const float* mixed, int C, const float* beta_raw, const float* alpha_raw, const float* dt_bias,
                    const float* ssm_a, float decay_min, int heads, int steps, int T, int c, const GdpChunk& B,
                    cudaStream_t s) {
    const int nB = (T + c - 1) / c * heads;
    gdp_chunk_prep_kernel<<<nB, 256, 0, s>>>(mixed, C, beta_raw, alpha_raw, dt_bias, ssm_a, decay_min, heads, steps, T,
                                             c, B.xq, B.coef, B.x);
    check("gdp_chunk_prep");
}

void gdp_chunk_solve(int heads, int steps, int T, int c, const GdpChunk& B, cudaStream_t s) {
    const int nB = (T + c - 1) / c * heads;
    gdp_chunk_lm_kernel<<<nB, 256, 0, s>>>(B.coef, steps, c, B.kq, B.xq);
    check("gdp_chunk_lm");
    gdp_chunk_solve_kernel<<<nB, kNX, 0, s>>>(B.kq, steps, c, B.x);
    check("gdp_chunk_solve");
}

void gdp_chunk_states(int heads, int steps, int T, int c, const GdpChunk& B, float* state, cudaStream_t s) {
    const int nb = (T + c - 1) / c;
    gdp_chunk_fix_kernel<<<nb * heads, 256, 0, s>>>(B.coef, B.xq, steps, c, B.z, B.mx);
    check("gdp_chunk_fix");
    constexpr size_t SB = (size_t) kGdpV * kGdpD, ZB = (size_t) kNX * kGdpD;
    cudaMemcpyAsync(B.sj, state, (size_t) heads * SB * sizeof(float), cudaMemcpyDeviceToDevice, s);
    for (int j = 0; j < nb; ++j)
        gdp_chunk_step_kernel<<<dim3((unsigned) heads, kGdpD / 16), 128, 0, s>>>(
            B.z + (size_t) j * heads * ZB, B.sj + (size_t) j * heads * SB,
            j + 1 < nb ? B.sj + (size_t) (j + 1) * heads * SB : state);
    check("gdp_chunk_step");
}

void gdp_chunk_out(const float* gate_raw, const float* norm_w, float eps, int heads, int T, int c, const GdpChunk& B,
                   float* y, cudaStream_t s) {
    gdp_chunk_out_kernel<<<T, 32 * (heads < 32 ? heads : 32), 0, s>>>(B.mx, gate_raw, norm_w, eps, heads, c, y);
    check("gdp_chunk_out");
}

int launch_errors() { return g_errors.load(); }

}  // namespace strata::kernels::nc
