// src/kernels/cuda/gemma4_fast.cu - see include/strata/kernels/gemma4_fast.hpp.
#include "strata/kernels/gemma4_fast.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>

namespace strata::kernels::gem4 {
namespace {

std::atomic<int> g_errors{0};
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "gemma4_fast %s: %s\n", what, cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block's sum / max (blockDim.x a multiple of 32, <= 1024); every thread gets it.  A fixed order: the same bits
// every run
__device__ __forceinline__ float block_sum(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    float t = lane < nw ? sred[lane] : 0.0f;
    t = warp_sum(t);
    return t;
}
__device__ __forceinline__ float block_max(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    float t = lane < nw ? sred[lane] : -INFINITY;
    t = warp_max(t);
    return t;
}

__global__ void rope_table_kernel(int64_t pos, const double* __restrict__ freq, int n_pairs, float2* __restrict__ cs) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_pairs) return;
    const double a = (double) pos * freq[j];
    cs[j] = make_float2((float) cos(a), (float) sin(a));
}

// block b, HD threads (a dim each): b < n_head q head b, < n_head + n_kv KV head b - n_head's key, else its value
template <int HD>
__global__ void __launch_bounds__(HD) head_prep_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                                       const float* __restrict__ v, const float* __restrict__ q_norm,
                                                       const float* __restrict__ k_norm, float eps, int n_head, int n_kv,
                                                       const float2* __restrict__ cs, float* __restrict__ q_out,
                                                       uint16_t* __restrict__ kc_row, uint16_t* __restrict__ vc_row) {
    __shared__ float sv[HD];
    __shared__ float sred[32];
    const int b = blockIdx.x, d = threadIdx.x;
    const int kind = b < n_head ? 0 : b < n_head + n_kv ? 1 : 2;
    const int h = kind == 0 ? b : kind == 1 ? b - n_head : b - n_head - n_kv;
    const float* src = kind == 0 ? q : kind == 1 ? k : v;
    const float x = src[(size_t) h * HD + d];
    const float ss = block_sum(x * x, sred);
    const float inv = 1.0f / sqrtf(ss / (float) HD + eps);
    const float* w = kind == 0 ? q_norm : kind == 1 ? k_norm : nullptr;
    const float y = w != nullptr ? x * inv * w[d] : x * inv;
    if (kind == 2) {
        vc_row[(size_t) h * HD + d] = __half_as_ushort(__float2half(y));
        return;
    }
    sv[d] = y;
    __syncthreads();
    constexpr int H2 = HD / 2;
    const float2 c = cs[d < H2 ? d : d - H2];
    const float o = d < H2 ? y * c.x - sv[d + H2] * c.y : y * c.x + sv[d - H2] * c.y;
    if (kind == 0)
        q_out[(size_t) h * HD + d] = o;
    else
        kc_row[(size_t) h * HD + d] = __half_as_ushort(__float2half(o));
}

constexpr int kScoreWarps = 8, kKeysPerWarp = 8, kKeysPerBlock = kScoreWarps * kKeysPerWarp;

// grid (n_kv, key blocks): the scores of a KV head's q heads (G) for the block's keys; sc [n_head][n]
template <int HD>
__global__ void __launch_bounds__(kScoreWarps * 32) score_kernel(const float* __restrict__ q,
                                                                 const uint16_t* __restrict__ kc, int64_t n, int n_kv,
                                                                 int G, float scale, float* __restrict__ sc) {
    extern __shared__ float qs[];   // [G][HD]
    const int g = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < G * HD; i += blockDim.x) qs[i] = q[(size_t) g * G * HD + i];
    __syncthreads();
    constexpr int C = HD / 256;   // (uint4 chunks a lane: 8 halves each)
    const int64_t r0 = (int64_t) blockIdx.y * kKeysPerBlock + warp * kKeysPerWarp;
    for (int kk = 0; kk < kKeysPerWarp; ++kk) {
        const int64_t r = r0 + kk;
        if (r >= n) break;
        const uint16_t* row = kc + ((size_t) r * n_kv + g) * HD;
        float kf[C * 8];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const uint4 u = *reinterpret_cast<const uint4*>(row + c * 256 + lane * 8);
            const __half2* hp = reinterpret_cast<const __half2*>(&u);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(hp[i]);
                kf[c * 8 + 2 * i] = f.x;
                kf[c * 8 + 2 * i + 1] = f.y;
            }
        }
        for (int gi = 0; gi < G; ++gi) {
            const float* qq = qs + gi * HD;
            float dot = 0.0f;
#pragma unroll
            for (int c = 0; c < C; ++c)
#pragma unroll
                for (int i = 0; i < 8; ++i) dot += qq[c * 256 + lane * 8 + i] * kf[c * 8 + i];
            dot = warp_sum(dot);
            if (lane == 0) sc[(size_t) (g * G + gi) * n + r] = dot * scale;
        }
    }
}

// a head's softmax over its n scores, in place
__global__ void __launch_bounds__(1024) softmax_kernel(float* __restrict__ sc, int64_t n) {
    __shared__ float sred[32];
    float* row = sc + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    m = block_max(m, sred);
    float l = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf(row[i] - m);
        row[i] = e;
        l += e;
    }
    l = block_sum(l, sred);
    const float il = 1.0f / l;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) row[i] *= il;
}

constexpr int kPvTile = 32;

// grid (n_kv, splits), HD threads: part[split][g G + gi][d] = sum over the split's keys of p[g G + gi][r] v[r][g][d]
template <int HD>
__global__ void __launch_bounds__(HD) pv_kernel(const float* __restrict__ p, const uint16_t* __restrict__ vc, int64_t n,
                                                int n_kv, int G, int64_t per, float* __restrict__ part, int n_head) {
    __shared__ float ps[kMaxGroup][kPvTile];
    const int g = blockIdx.x, d = threadIdx.x;
    const int64_t r0 = (int64_t) blockIdx.y * per, r1 = n < r0 + per ? n : r0 + per;
    float acc[kMaxGroup];
#pragma unroll
    for (int gi = 0; gi < kMaxGroup; ++gi) acc[gi] = 0.0f;
    for (int64_t t0 = r0; t0 < r1; t0 += kPvTile) {
        const int nt = (int) (r1 - t0 < kPvTile ? r1 - t0 : kPvTile);
        __syncthreads();
        for (int i = threadIdx.x; i < G * kPvTile; i += blockDim.x) {
            const int gi = i / kPvTile, t = i % kPvTile;
            ps[gi][t] = t < nt ? p[(size_t) (g * G + gi) * n + t0 + t] : 0.0f;
        }
        __syncthreads();
        for (int t = 0; t < nt; ++t) {
            const float vv = __half2float(__ushort_as_half(vc[((size_t) (t0 + t) * n_kv + g) * HD + d]));
#pragma unroll
            for (int gi = 0; gi < kMaxGroup; ++gi)
                if (gi < G) acc[gi] += ps[gi][t] * vv;
        }
    }
#pragma unroll
    for (int gi = 0; gi < kMaxGroup; ++gi)
        if (gi < G) part[((size_t) blockIdx.y * n_head + g * G + gi) * HD + d] = acc[gi];
}

__global__ void combine_kernel(const float* __restrict__ part, int splits, int n_head, int hd, float* __restrict__ out) {
    const int h = blockIdx.x;
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < splits; ++s) a += part[((size_t) s * n_head + h) * hd + d];
        out[(size_t) h * hd + d] = a;
    }
}

int64_t pv_per(int64_t n) {   // (keys a split: at least 128, at most 512 splits)
    return std::max<int64_t>(128, (n + 511) / 512);
}

constexpr int kNormThreads = 1024, kNormPer = 4;   // (n <= 4096)

__global__ void __launch_bounds__(kNormThreads) add_norm_kernel(float* __restrict__ R, const float* __restrict__ y,
                                                                const float* __restrict__ y2, const float* __restrict__ w,
                                                                float eps, int n, const float* __restrict__ scale) {
    __shared__ float sred[32];
    float t[kNormPer];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormPer; ++k) {
        const int i = threadIdx.x + k * kNormThreads;
        t[k] = i < n ? y[i] + (y2 != nullptr ? y2[i] : 0.0f) : 0.0f;
        ss += t[k] * t[k];
    }
    ss = block_sum(ss, sred);
    const float inv = 1.0f / sqrtf(ss / (float) n + eps);
    const float sc = scale != nullptr ? scale[0] : 1.0f;
#pragma unroll
    for (int k = 0; k < kNormPer; ++k) {
        const int i = threadIdx.x + k * kNormThreads;
        if (i < n) R[i] = (R[i] + t[k] * inv * w[i]) * sc;
    }
}

__global__ void __launch_bounds__(kNormThreads) norm_kernel(const float* x, const float* __restrict__ w, float a,
                                                            float eps, int n, float* out) {
    __shared__ float sred[32];
    float t[kNormPer];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kNormPer; ++k) {
        const int i = threadIdx.x + k * kNormThreads;
        t[k] = i < n ? x[i] : 0.0f;
        ss += t[k] * t[k];
    }
    ss = block_sum(ss, sred);
    const float inv = 1.0f / sqrtf(ss / (float) n + eps);
#pragma unroll
    for (int k = 0; k < kNormPer; ++k) {
        const int i = threadIdx.x + k * kNormThreads;
        if (i < n) out[i] = (w != nullptr ? t[k] * inv * w[i] : t[k] * inv) * a;
    }
}

__global__ void scale_kernel(float* x, float a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= a;
}

}  // namespace

void rope_table(int64_t pos, const double* freq, int n_pairs, float2* cs, cudaStream_t s) {
    rope_table_kernel<<<(n_pairs + 255) / 256, 256, 0, s>>>(pos, freq, n_pairs, cs);
    check("rope_table");
}

void head_prep(const float* q, const float* k, const float* v, const float* q_norm, const float* k_norm, float eps,
               int n_head, int n_kv, int hd, const float2* cs, float* q_out, uint16_t* kc_row, uint16_t* vc_row,
               cudaStream_t s) {
    const int blocks = n_head + 2 * n_kv;
    if (hd == 256)
        head_prep_kernel<256><<<blocks, 256, 0, s>>>(q, k, v, q_norm, k_norm, eps, n_head, n_kv, cs, q_out, kc_row, vc_row);
    else if (hd == 512)
        head_prep_kernel<512><<<blocks, 512, 0, s>>>(q, k, v, q_norm, k_norm, eps, n_head, n_kv, cs, q_out, kc_row, vc_row);
    else {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "gemma4_fast head_prep: head_dim %d (256 / 512 only)\n", hd);
        return;
    }
    check("head_prep");
}

size_t attend_floats(int n_head, int hd, int64_t n) {
    const int64_t splits = (n + pv_per(n) - 1) / pv_per(n);
    return (size_t) n_head * (size_t) n + (size_t) splits * n_head * hd + 64;
}

void attend(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t n, int n_head, int n_kv, int hd, float scale,
            float* scratch, float* out, cudaStream_t s) {
    const int G = n_head / n_kv;
    if (n < 1 || G < 1 || G > kMaxGroup || G * n_kv != n_head || (hd != 256 && hd != 512)) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "gemma4_fast attend: n %lld, heads %d / %d, head_dim %d not served\n", (long long) n, n_head,
                     n_kv, hd);
        return;
    }
    float* sc = scratch;
    float* part = scratch + (size_t) n_head * (size_t) n;
    const dim3 sg((unsigned) n_kv, (unsigned) ((n + kKeysPerBlock - 1) / kKeysPerBlock));
    const size_t shq = (size_t) G * hd * sizeof(float);
    if (hd == 256)
        score_kernel<256><<<sg, kScoreWarps * 32, shq, s>>>(q, kc, n, n_kv, G, scale, sc);
    else
        score_kernel<512><<<sg, kScoreWarps * 32, shq, s>>>(q, kc, n, n_kv, G, scale, sc);
    check("attend scores");
    softmax_kernel<<<n_head, 1024, 0, s>>>(sc, n);
    check("attend softmax");
    const int64_t per = pv_per(n), splits = (n + per - 1) / per;
    const dim3 pg((unsigned) n_kv, (unsigned) splits);
    if (hd == 256)
        pv_kernel<256><<<pg, 256, 0, s>>>(sc, vc, n, n_kv, G, per, part, n_head);
    else
        pv_kernel<512><<<pg, 512, 0, s>>>(sc, vc, n, n_kv, G, per, part, n_head);
    check("attend pv");
    combine_kernel<<<n_head, 256, 0, s>>>(part, (int) splits, n_head, hd, out);
    check("attend combine");
}

void add_norm(float* R, const float* y, const float* y2, const float* w, float eps, int n, const float* scale,
              cudaStream_t s) {
    if (n > kNormThreads * kNormPer) { g_errors.fetch_add(1); return; }
    add_norm_kernel<<<1, kNormThreads, 0, s>>>(R, y, y2, w, eps, n, scale);
    check("add_norm");
}

void norm(const float* x, const float* w, float a, float eps, int n, float* out, cudaStream_t s) {
    if (n > kNormThreads * kNormPer) { g_errors.fetch_add(1); return; }
    norm_kernel<<<1, kNormThreads, 0, s>>>(x, w, a, eps, n, out);
    check("norm");
}

void scale(float* x, float a, int n, cudaStream_t s) {
    scale_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, a, n);
    check("scale");
}

int launch_errors() { return g_errors.load(); }

}  // namespace strata::kernels::gem4
