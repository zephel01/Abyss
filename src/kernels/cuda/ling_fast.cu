// src/kernels/cuda/ling_fast.cu - see include/strata/kernels/ling_fast.hpp.
#include "strata/kernels/ling_fast.hpp"
#include "strata/kernels/mrope.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>

// the prompt attention's WMMA (sm_70+; AMD and older targets: the per-row kernels - prompt_attn_ok false)
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#define STRATA_LING_PA 0
#else
#define STRATA_LING_PA 1
#include <mma.h>
#endif

namespace strata::kernels::ling {
namespace {

std::atomic<int> g_errors{0};
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "ling_fast %s: %s\n", what, cudaGetErrorString(e));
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
// a block's sum (blockDim.x a multiple of 32, <= 1024); every thread gets it
__device__ __forceinline__ float block_sum(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sred[i];
    return t;
}
__device__ __forceinline__ float block_max(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < nw; ++i) t = fmaxf(t, sred[i]);
    return t;
}
__device__ __forceinline__ uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }

// ---------------------------------------------------------------- KDA
struct KdaArgs {
    const float* proj;
    const float* conv_w[3];
    float* conv_state;
    float* out;
    const float* f;
    const float* dt_bias;
    const float* a;
    float lb;
    float* g1;
    int n_head, head_dim, d_conv;
};

// grid (n_head, 4): roles 0..2 the q / k / v convs of the head's channels, role 3 its gates; a thread a channel
__global__ void kda_prep_kernel(const __grid_constant__ KdaArgs a) {
    __shared__ float sred[32];
    const int h = blockIdx.x, role = blockIdx.y, tid = threadIdx.x;
    const int d_inner = a.n_head * a.head_dim;
    const int c = h * a.head_dim + tid;
    if (role < 3) {
        const int hist = a.d_conv - 1;
        float* st = a.conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
        const float* w = a.conv_w[role] + (size_t) a.d_conv * c;
        const float xp = a.proj[(size_t) role * d_inner + c];
        float acc = 0.0f;
        for (int tap = 0; tap < hist; ++tap) acc += w[tap] * st[tap];
        acc += w[hist] * xp;
        float y = acc / (1.0f + expf(-acc));
        for (int j = 0; j + 1 < hist; ++j) st[j] = st[j + 1];
        st[hist - 1] = xp;
        if (role < 2) {   // (ggml_l2_norm: x / max(|x|, eps))
            const float ss = block_sum(y * y, sred);
            y = y / fmaxf(sqrtf(ss), 1e-6f);
        }
        a.out[(size_t) role * d_inner + c] = y;
        return;
    }
    const float v = (a.f[c] + a.dt_bias[c]) * a.a[h];
    a.g1[c] = a.lb * (1.0f / (1.0f + expf(-v)));
}

// ---------------------------------------------------------------- MLA
// Images (mrope.hpp's table set: pos is a cell index, the table holds each cell's (t, h, w)): HF's apply_video_rope
// with mrope_section [8, 12, 12] - of the 32 rotated pairs the first 24 alternate h (even) and w (odd), the last 8
// take t.  Without a table (text) the position is the cell, the same arithmetic as before.
__device__ __forceinline__ double ling_rope_pos(const int32_t* tab, int64_t pos, int j) {
    if (tab == nullptr) return (double) pos;
    return (double) __ldg(tab + (size_t) pos * 3 + (j < 24 ? 1 + (j & 1) : 0));
}

__global__ void rope_table_kernel(int64_t pos, double base, float2* cs, const int32_t* tab) {
    const int j = threadIdx.x;
    if (j >= kRot / 2) return;
    const double th = ling_rope_pos(tab, pos, j) * pow(base, -2.0 * (double) j / (double) kRot);
    cs[j] = make_float2((float) cos(th), (float) sin(th));
}

// block 0: the cache row (the latent's rms norm, the key's rope); block 1 + h: q head h's rope part
__global__ void mla_prep_kernel(float* q, const float* __restrict__ kv, const float* __restrict__ kv_norm, float eps,
                                const float2* __restrict__ cs, uint16_t* __restrict__ row, int halves) {
    __shared__ float sred[32];
    const int i0 = halves ? threadIdx.x : 2 * threadIdx.x, i1 = halves ? threadIdx.x + kRot / 2 : 2 * threadIdx.x + 1;
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        const float x = kv[tid];   // (blockDim 512 = kLat)
        const float ss = block_sum(x * x, sred);
        const float inv = rsqrtf(ss / (float) kLat + eps);
        row[tid] = f2h(x * inv * kv_norm[tid]);
        if (tid < kRot / 2) {
            const float2 c = cs[tid];
            const float x0 = kv[kLat + i0], x1 = kv[kLat + i1];
            row[kLat + i0] = f2h(x0 * c.x - x1 * c.y);
            row[kLat + i1] = f2h(x0 * c.y + x1 * c.x);
        }
        return;
    }
    if (tid >= kRot / 2) return;
    float* qr = q + (size_t) (blockIdx.x - 1) * kQHead + kNope;
    const float2 c = cs[tid];
    const float x0 = qr[i0], x1 = qr[i1];
    qr[i0] = x0 * c.x - x1 * c.y;
    qr[i1] = x0 * c.y + x1 * c.x;
}

// grid (n_head, kLat / 8), 8 warps: a warp a row c of k_b
__global__ void mla_absorb_kernel(const float* __restrict__ q, const float* __restrict__ k_b, float* __restrict__ qabs) {
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = blockIdx.y * 8 + warp;
    const float4 w = reinterpret_cast<const float4*>(k_b + ((size_t) h * kLat + c) * kNope)[lane];
    const float4 x = reinterpret_cast<const float4*>(q + (size_t) h * kQHead)[lane];
    const float d = warp_sum(w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w);
    if (lane == 0) qabs[(size_t) h * kLat + c] = d;
}

// the scores: grid (ceil(n / 32), n_head / 8), 8 warps of 4 positions; the 8 heads' query rows (q_abs, then q_rot) in
// shared memory; a lane takes 9 of a row's 288 half pairs
constexpr int kScHeads = 8;
__global__ void mla_scores_kernel(const float* __restrict__ qabs, const float* __restrict__ q,
                                  const uint16_t* __restrict__ cache, int64_t n, float scale, float* __restrict__ sc) {
    __shared__ float sq[kScHeads][kRow];
    const int h0 = blockIdx.y * kScHeads, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < kScHeads * kRow; i += blockDim.x) {
        const int hh = i / kRow, d = i % kRow;
        sq[hh][d] = d < kLat ? qabs[(size_t) (h0 + hh) * kLat + d] : q[(size_t) (h0 + hh) * kQHead + kNope + (d - kLat)];
    }
    __syncthreads();
    for (int i = 0; i < 4; ++i) {
        const int64_t t = (int64_t) blockIdx.x * 32 + warp * 4 + i;
        if (t >= n) break;
        const __half2* r = reinterpret_cast<const __half2*>(cache + (size_t) t * kRow);
        float acc[kScHeads];
#pragma unroll
        for (int hh = 0; hh < kScHeads; ++hh) acc[hh] = 0.0f;
#pragma unroll
        for (int m = 0; m < kRow / 64; ++m) {
            const int k = lane + 32 * m;
            const float2 v = __half22float2(r[k]);
#pragma unroll
            for (int hh = 0; hh < kScHeads; ++hh) acc[hh] += sq[hh][2 * k] * v.x + sq[hh][2 * k + 1] * v.y;
        }
#pragma unroll
        for (int hh = 0; hh < kScHeads; ++hh) {
            const float s = warp_sum(acc[hh]);
            if (lane == 0) sc[(size_t) (h0 + hh) * n + t] = s * scale;
        }
    }
}

// the softmax of a head's row in place: grid n_head, 256 threads
__global__ void mla_softmax_kernel(float* sc, int64_t n) {
    __shared__ float sred[32];
    float* r = sc + (size_t) blockIdx.x * n;
    float mx = -INFINITY;
    for (int64_t t = threadIdx.x; t < n; t += blockDim.x) mx = fmaxf(mx, r[t]);
    mx = block_max(mx, sred);
    float sum = 0.0f;
    for (int64_t t = threadIdx.x; t < n; t += blockDim.x) {
        const float e = expf(r[t] - mx);
        r[t] = e;
        sum += e;
    }
    sum = block_sum(sum, sred);
    const float inv = 1.0f / sum;
    for (int64_t t = threadIdx.x; t < n; t += blockDim.x) r[t] *= inv;
}

// a chunk's context partials: grid (chunks, ceil(n_head / 32)), 256 threads a pair of latent dims each; the chunk's
// probabilities of 32 heads in shared memory
constexpr int kCtxHeads = 32;
__global__ void __launch_bounds__(256) mla_ctx_kernel(const float* __restrict__ p, const uint16_t* __restrict__ cache,
                                                      int64_t n, int n_head, float* __restrict__ part) {
    __shared__ float sp[kCtxHeads][kChunk];
    const int64_t t0 = (int64_t) blockIdx.x * kChunk;
    const int h0 = blockIdx.y * kCtxHeads, nh = min(kCtxHeads, n_head - h0);
    const int nt = (int) (n - t0 < (int64_t) kChunk ? n - t0 : (int64_t) kChunk);
    for (int i = threadIdx.x; i < kCtxHeads * kChunk; i += blockDim.x) {
        const int hh = i / kChunk, tt = i % kChunk;
        sp[hh][tt] = hh < nh && tt < nt ? p[(size_t) (h0 + hh) * n + t0 + tt] : 0.0f;
    }
    __syncthreads();
    float ax[kCtxHeads], ay[kCtxHeads];
#pragma unroll
    for (int hh = 0; hh < kCtxHeads; ++hh) ax[hh] = ay[hh] = 0.0f;
    const int k = threadIdx.x;   // half pair k: dims 2k, 2k + 1
    for (int tt = 0; tt < nt; ++tt) {
        const float2 v = __half22float2(reinterpret_cast<const __half2*>(cache + (size_t) (t0 + tt) * kRow)[k]);
#pragma unroll
        for (int hh = 0; hh < kCtxHeads; ++hh) {
            ax[hh] += sp[hh][tt] * v.x;
            ay[hh] += sp[hh][tt] * v.y;
        }
    }
    for (int hh = 0; hh < nh; ++hh) {
        float* o = part + ((size_t) blockIdx.x * n_head + h0 + hh) * kLat;
        o[2 * k] = ax[hh];
        o[2 * k + 1] = ay[hh];
    }
}

// the chunks' partials summed in chunk order: grid n_head, kLat threads
__global__ void mla_ctx_sum_kernel(const float* __restrict__ part, int chunks, int n_head, float* __restrict__ ctx) {
    const int h = blockIdx.x, c = threadIdx.x;
    float s = 0.0f;
    for (int i = 0; i < chunks; ++i) s += part[((size_t) i * n_head + h) * kLat + c];
    ctx[(size_t) h * kLat + c] = s;
}

// grid (n_head, kV / 8), 8 warps: a warp a row v of v_b
__global__ void mla_out_kernel(const float* __restrict__ ctx, const float* __restrict__ v_b,
                               const float* __restrict__ gate, float* __restrict__ o) {
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v = blockIdx.y * 8 + warp;
    const float4* w = reinterpret_cast<const float4*>(v_b + ((size_t) h * kV + v) * kLat);
    const float4* x = reinterpret_cast<const float4*>(ctx + (size_t) h * kLat);
    float d = 0.0f;
#pragma unroll
    for (int i = 0; i < kLat / 128; ++i) {
        const float4 a = w[lane + 32 * i], b = x[lane + 32 * i];
        d += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    d = warp_sum(d);
    if (lane == 0) o[(size_t) h * kV + v] = d * (1.0f / (1.0f + expf(-gate[h])));
}

// ---------------------------------------------------------------- the routed experts' groups
__global__ void group_bias_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int E, int G, int TG,
                                  float* __restrict__ out) {
    __shared__ float s[512];
    __shared__ float gs[32];
    __shared__ int keep[32];
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        s[e] = 1.0f / (1.0f + expf(-logits[e])) + (bias != nullptr ? bias[e] : 0.0f);
    __syncthreads();
    const int per = E / G;
    if (threadIdx.x < G) {   // a group's score: its best two
        float b1 = -INFINITY, b2 = -INFINITY;
        for (int i = 0; i < per; ++i) {
            const float v = s[threadIdx.x * per + i];
            if (v > b1) {
                b2 = b1;
                b1 = v;
            } else if (v > b2) {
                b2 = v;
            }
        }
        gs[threadIdx.x] = b1 + b2;
        keep[threadIdx.x] = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0)
        for (int r = 0; r < TG; ++r) {   // the best TG groups (ties: the lower index)
            int best = -1;
            for (int gi = 0; gi < G; ++gi)
                if (!keep[gi] && (best < 0 || gs[gi] > gs[best])) best = gi;
            keep[best] = 1;
        }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        out[e] = keep[e / per] ? (bias != nullptr ? bias[e] : 0.0f) : -1e30f;
}


// ---------------------------------------------------------------- the prompt path's MLA
// one block a row (position p0 + t): the cache row (the latent's rms norm, the key's rope) and the q heads' rope parts -
// mla_prep's arithmetic with the position's table computed in the block (rope_table's)
__global__ void mla_prep_rows_kernel(float* q, int ldq, const float* __restrict__ kv, const float* __restrict__ kv_norm,
                                     float eps, int64_t p0, double base, uint16_t* __restrict__ cache,
                                     const int32_t* tab, int halves) {
    const int i0 = halves ? threadIdx.x : 2 * threadIdx.x, i1 = halves ? threadIdx.x + kRot / 2 : 2 * threadIdx.x + 1;
    __shared__ float sred[32];
    __shared__ float2 cs[kRot / 2];
    const int t = blockIdx.x, tid = threadIdx.x;
    const int64_t pos = p0 + t;
    if (tid < kRot / 2) {
        const double th = ling_rope_pos(tab, pos, tid) * pow(base, -2.0 * (double) tid / (double) kRot);
        cs[tid] = make_float2((float) cos(th), (float) sin(th));
    }
    __syncthreads();
    if (blockIdx.y == 0) {
        const float* r = kv + (size_t) t * kRow;
        uint16_t* row = cache + (size_t) pos * kRow;
        const float x = r[tid];
        const float ss = block_sum(x * x, sred);
        const float inv = rsqrtf(ss / (float) kLat + eps);
        row[tid] = f2h(x * inv * kv_norm[tid]);
        if (tid < kRot / 2) {
            const float2 c = cs[tid];
            const float x0 = r[kLat + i0], x1 = r[kLat + i1];
            row[kLat + i0] = f2h(x0 * c.x - x1 * c.y);
            row[kLat + i1] = f2h(x0 * c.y + x1 * c.x);
        }
        return;
    }
    if (tid >= kRot / 2) return;
    float* qr = q + (size_t) t * ldq + (size_t) (blockIdx.y - 1) * kQHead + kNope;
    const float2 c = cs[tid];
    const float x0 = qr[i0], x1 = qr[i1];
    qr[i0] = x0 * c.x - x1 * c.y;
    qr[i1] = x0 * c.y + x1 * c.x;
}

// ---------------------------------------------------------------- CSA (Ling-3.3): the pooled indexer
// value i of a row whose first kRot dims are interleaved rope pairs
__device__ __forceinline__ float roped(const float* k, const float2* cs, int i) {
    if (i >= kRot) return k[i];
    const float2 c = cs[i >> 1];
    return (i & 1) == 0 ? k[i] * c.x - k[i + 1] * c.y : k[i] * c.x + k[i - 1] * c.y;
}

// a block a pool (kIdx threads): its kPool members' raw keys, a softmax over the members per channel of gate + ape,
// a LayerNorm, the rope of the pool's first position.  A member before p0 is read from the ring
__global__ void csa_pool_kernel(const float* __restrict__ kraw, const float* __restrict__ graw, int64_t p0,
                                const float* __restrict__ ring, const float* __restrict__ ape,
                                const float* __restrict__ nw, const float* __restrict__ nb, float eps, double base,
                                const int32_t* tab, int64_t b0, uint16_t* __restrict__ keys) {
    __shared__ float sred[32];
    __shared__ float kn[kIdx];
    __shared__ float2 cs[kRot / 2];
    const int e = threadIdx.x;
    const int64_t b = b0 + (int64_t) blockIdx.x, first = b * kPool;
    if (e < kRot / 2) {
        const double th = ling_rope_pos(tab, first, e) * pow(base, -2.0 * (double) e / (double) kRot);
        cs[e] = make_float2((float) cos(th), (float) sin(th));
    }
    float k[kPool], w[kPool], mx = -INFINITY;
    for (int m = 0; m < kPool; ++m) {
        const int64_t p = first + m;
        float gv;
        if (p < p0) {
            const float* r = ring + (size_t) (p % kCsaRing) * 2 * kIdx;
            k[m] = r[e];
            gv = r[kIdx + e];
        } else {
            k[m] = kraw[(size_t) (p - p0) * kIdx + e];
            gv = graw[(size_t) (p - p0) * kIdx + e];
        }
        w[m] = gv + ape[m * kIdx + e];
        mx = fmaxf(mx, w[m]);
    }
    float sum = 0.0f, x = 0.0f;
    for (int m = 0; m < kPool; ++m) {
        const float v = expf(w[m] - mx);
        sum += v;
        x += v * k[m];
    }
    x /= sum;
    const float mean = block_sum(x, sred) / (float) kIdx;
    __syncthreads();
    const float d = x - mean;
    const float var = block_sum(d * d, sred) / (float) kIdx;
    kn[e] = d * rsqrtf(var + eps) * nw[e] + nb[e];
    __syncthreads();
    keys[(size_t) b * kIdx + e] = f2h(roped(kn, cs, e));
}

// a row a block: the raw key and gate into the ring
__global__ void csa_ring_kernel(const float* __restrict__ kraw, const float* __restrict__ graw, int64_t p0, int r0,
                                float* __restrict__ ring) {
    const int r = r0 + blockIdx.x, e = threadIdx.x;
    float* o = ring + (size_t) ((p0 + r) % kCsaRing) * 2 * kIdx;
    o[e] = kraw[(size_t) r * kIdx + e];
    o[kIdx + e] = graw[(size_t) r * kIdx + e];
}

// a row a block: every query head's first kRot dims roped at the row's position
__global__ void csa_q_rope_kernel(float* iq, int heads, int stride, int64_t p0, double base, const int32_t* tab) {
    __shared__ float2 cs[kRot / 2];
    const int tid = threadIdx.x, half = kRot / 2;
    const size_t t = blockIdx.x;
    if (tid < half) {
        const double th = ling_rope_pos(tab, p0 + (int64_t) t, tid) * pow(base, -2.0 * (double) tid / (double) kRot);
        cs[tid] = make_float2((float) cos(th), (float) sin(th));
    }
    __syncthreads();
    for (int i = tid; i < heads * half; i += blockDim.x) {
        const int h = i / half, j = i - h * half;
        float* q = iq + (t * (size_t) stride + (size_t) h) * kIdx;
        const float2 c = cs[j];
        const float x0 = q[2 * j], x1 = q[2 * j + 1];
        q[2 * j] = x0 * c.x - x1 * c.y;
        q[2 * j + 1] = x0 * c.y + x1 * c.x;
    }
}

// a row a block: the chosen pools' positions, then the unfinished pool's
__global__ void csa_cells_kernel(const int* __restrict__ sel, int k, int64_t p0, int* __restrict__ cells, int ld,
                                 int* __restrict__ cnt) {
    const int t = blockIdx.x;
    const int64_t p = p0 + t, done = (p + 1) / kPool * kPool;
    int* o = cells + (size_t) t * ld;
    for (int i = threadIdx.x; i < k * kPool; i += blockDim.x) o[i] = sel[(size_t) t * k + i / kPool] * kPool + i % kPool;
    const int tail = (int) (p + 1 - done), i = threadIdx.x;
    if (i < tail) o[k * kPool + i] = (int) (done + i);
    if (i == 0 && cnt != nullptr) cnt[t] = k * kPool + tail;
}

// o[t][h][v] *= sigmoid(gate[t][h]): a block a row and head
__global__ void gate_rows_kernel(float* o, const float* __restrict__ gate) {
    const size_t i = blockIdx.x;
    o[i * kV + threadIdx.x] *= 1.0f / (1.0f + expf(-gate[i]));
}

#if STRATA_LING_PA
namespace wm = nvcuda::wmma;
constexpr int kPaH = 32;           // the query rows a block: a position's heads
constexpr int kPaK = 32;           // the keys a tile
constexpr int kPaLd = kRow + 8;    // the FP16 tiles' row pitch
constexpr int kPaSld = kPaK + 4;   // the scores' pitch
constexpr int kPaPld = kPaK + 8;   // the probabilities' pitch
constexpr size_t kPaSmem = (size_t) 2 * kPaH * kPaLd * 2 + (size_t) 2 * kPaH * kPaSld * 4 + (size_t) kPaH * kPaPld * 2 +
                           (size_t) 3 * kPaH * 4;
// the accumulator element e's row in a 16 x 16 F32 fragment (the sm_80+ layout; layout_probe checks it at first use)
__device__ __forceinline__ int acc_row(int lane, int e) { return (lane >> 2) + 8 * ((e >> 1) & 1); }

__global__ void layout_probe_kernel(int* bad) {
    __shared__ float m[16 * 16];
    for (int i = threadIdx.x; i < 256; i += 32) m[i] = (float) (i / 16);
    __syncwarp();
    wm::fragment<wm::accumulator, 16, 16, 16, float> f;
    wm::load_matrix_sync(f, m, 16, wm::mem_row_major);
    for (int e = 0; e < f.num_elements; ++e)
        if (f.x[e] != (float) acc_row(threadIdx.x, e)) atomicExch(bad, 1);
    if (f.num_elements != 8) atomicExch(bad, 1);
}

// ctx[t][h] = softmax_j(scale (q_abs . lat_j + q_rot . k_rot_j)) . lat_j over j <= p0 + t, times sigmoid(gate[t][h]) -
// mla_attend's sums as one flash pass a position: FP16 operands (q pre-scaled), F32 accumulation and online softmax.
// qc: q_abs in, ctx out (a block reads its rows before it writes them)
__global__ void __launch_bounds__(256) mla_prompt_kernel(float* qc, const float* __restrict__ q, int ldq,
                                                         const uint16_t* __restrict__ cache, int64_t p0,
                                                         const float* __restrict__ gate, float scale) {
    extern __shared__ __align__(16) unsigned char smem[];
    __half* sQ = (__half*) smem;
    __half* sK = sQ + kPaH * kPaLd;
    float* sS = (float*) (sK + kPaH * kPaLd);             // two partial score tiles
    __half* sP = (__half*) (sS + 2 * kPaH * kPaSld);
    float* sm = (float*) (sP + kPaH * kPaPld);
    float* sl = sm + kPaH;
    float* sa = sl + kPaH;
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int64_t p = p0 + t;
    float* qrow = qc + (size_t) t * kPaH * kLat;
    for (int i = tid; i < kPaH * kRow; i += 256) {
        const int h = i / kRow, d = i - h * kRow;
        const float v = d < kLat ? qrow[(size_t) h * kLat + d] : q[(size_t) t * ldq + (size_t) h * kQHead + kNope + (d - kLat)];
        sQ[h * kPaLd + d] = __float2half(v * scale);
    }
    if (tid < kPaH) { sm[tid] = -INFINITY; sl[tid] = 0.0f; }
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) wm::fill_fragment(o[r][c], 0.0f);
    for (int64_t j0 = 0; j0 <= p; j0 += kPaK) {
        __syncthreads();   // (the last tile's readers done)
        for (int i = tid; i < kPaK * (kRow / 8); i += 256) {
            const int r = i / (kRow / 8), c8 = i - r * (kRow / 8);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (j0 + r <= p) v = *(const uint4*) (cache + (size_t) (j0 + r) * kRow + c8 * 8);
            *(uint4*) (sK + r * kPaLd + c8 * 8) = v;
        }
        __syncthreads();
        {   // the scores: warp w the tile (w & 3) over half (w >> 2) of the 576 dims
            const int f = warp & 3, kh = warp >> 2, rt = f >> 1, ct = f & 1;
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.0f);
            for (int ks = kh * (kRow / 32); ks < (kh + 1) * (kRow / 32); ++ks) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                wm::load_matrix_sync(a, sQ + rt * 16 * kPaLd + ks * 16, kPaLd);
                wm::load_matrix_sync(b, sK + ct * 16 * kPaLd + ks * 16, kPaLd);
                wm::mma_sync(acc, a, b, acc);
            }
            wm::store_matrix_sync(sS + kh * kPaH * kPaSld + rt * 16 * kPaSld + ct * 16, acc, kPaSld, wm::mem_row_major);
        }
        __syncthreads();
        // the online softmax: warp w rows 4w .. 4w + 3, a lane a key
        for (int rr = 0; rr < 4; ++rr) {
            const int r = warp * 4 + rr;
            float sv = sS[r * kPaSld + lane] + sS[kPaH * kPaSld + r * kPaSld + lane];
            if (j0 + lane > p) sv = -INFINITY;
            const float mx = warp_max(sv);
            const float m_old = sm[r], m_new = fmaxf(m_old, mx);
            const float e = __expf(sv - m_new);
            const float sum = warp_sum(e);
            sP[r * kPaPld + lane] = __float2half(e);
            __syncwarp();
            if (lane == 0) {
                const float al = __expf(m_old - m_new);
                sl[r] = sl[r] * al + sum;
                sm[r] = m_new;
                sa[r] = al;
            }
        }
        __syncthreads();
        // O = O * alpha + P . V: warp w the value columns [64w, 64w + 64) of both row tiles
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int e = 0; e < 8; ++e) o[r][c].x[e] *= sa[r * 16 + acc_row(lane, e)];
#pragma unroll
        for (int ks = 0; ks < kPaK / 16; ++ks) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
                wm::load_matrix_sync(a, sP + r * 16 * kPaPld + ks * 16, kPaPld);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b;
                    wm::load_matrix_sync(b, sK + ks * 16 * kPaLd + (warp * 4 + c) * 16, kPaLd);
                    wm::mma_sync(o[r][c], a, b, o[r][c]);
                }
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int h = r * 16 + acc_row(lane, e);
                const float gv = gate[(size_t) t * kPaH + h];
                o[r][c].x[e] *= (1.0f / sl[h]) * (1.0f / (1.0f + expf(-gv)));
            }
            wm::store_matrix_sync(qrow + (size_t) r * 16 * kLat + (warp * 4 + c) * 16, o[r][c], kLat, wm::mem_row_major);
        }
}
#endif
}  // namespace

void kda_prep(const float* proj, const float* const conv_w[3], float* conv_state, float* out, const float* f,
              const float* dt_bias, const float* a, float lb, float* g1, int n_head, int head_dim, int d_conv,
              cudaStream_t s) {
    KdaArgs k{proj, {conv_w[0], conv_w[1], conv_w[2]}, conv_state, out, f, dt_bias, a, lb, g1, n_head, head_dim, d_conv};
    kda_prep_kernel<<<dim3(n_head, 4), head_dim, 0, s>>>(k);
    check("kda_prep");
}

void rope_table(int64_t pos, double base, float2* cs, cudaStream_t s) {
    rope_table_kernel<<<1, 32, 0, s>>>(pos, base, cs, mrope_table());
    check("rope_table");
}

void mla_prep(float* q, int n_head, const float* kv, const float* kv_norm, float eps, const float2* cs,
              uint16_t* cache_row, cudaStream_t s, bool halves) {
    mla_prep_kernel<<<1 + n_head, kLat, 0, s>>>(q, kv, kv_norm, eps, cs, cache_row, halves ? 1 : 0);
    check("mla_prep");
}

void mla_absorb(const float* q, const float* k_b, int n_head, float* qabs, cudaStream_t s) {
    mla_absorb_kernel<<<dim3(n_head, kLat / 8), 256, 0, s>>>(q, k_b, qabs);
    check("mla_absorb");
}

void mla_attend(const float* qabs, const float* q, const uint16_t* cache, int64_t n, float scale, int n_head,
                float* sc, float* part, float* ctx, cudaStream_t s) {
    mla_scores_kernel<<<dim3((unsigned) ((n + 31) / 32), n_head / kScHeads), 256, 0, s>>>(qabs, q, cache, n, scale, sc);
    mla_softmax_kernel<<<n_head, 256, 0, s>>>(sc, n);
    const int chunks = (int) ((n + kChunk - 1) / kChunk);
    mla_ctx_kernel<<<dim3(chunks, (n_head + kCtxHeads - 1) / kCtxHeads), 256, 0, s>>>(sc, cache, n, n_head, part);
    mla_ctx_sum_kernel<<<n_head, kLat, 0, s>>>(part, chunks, n_head, ctx);
    check("mla_attend");
}

void mla_out(const float* ctx, const float* v_b, const float* gate, int n_head, float* o, cudaStream_t s) {
    mla_out_kernel<<<dim3(n_head, kV / 8), 256, 0, s>>>(ctx, v_b, gate, o);
    check("mla_out");
}

void group_bias(const float* logits, const float* bias, int n_expert, int n_group, int topk_group, float* out,
                cudaStream_t s) {
    group_bias_kernel<<<1, 512, 0, s>>>(logits, bias, n_expert, n_group, topk_group, out);
    check("group_bias");
}

void mla_prep_rows(float* q, int ldq, const float* kv, const float* kv_norm, float eps, int64_t p0, int T, double base,
                   uint16_t* cache, int n_head, cudaStream_t s, bool halves) {
    if (T <= 0) return;
    mla_prep_rows_kernel<<<dim3(T, 1 + n_head), kLat, 0, s>>>(q, ldq, kv, kv_norm, eps, p0, base, cache, mrope_table(), halves ? 1 : 0);
    check("mla_prep_rows");
}

bool prompt_attn_ok(int n_head) {
#if STRATA_LING_PA
    static const int ok = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            major < 8)
            return 0;
        if (cudaFuncSetAttribute(mla_prompt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kPaSmem) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        int* d = nullptr;
        int bad = 1;
        if (cudaMalloc(&d, 4) == cudaSuccess && cudaMemset(d, 0, 4) == cudaSuccess) {
            layout_probe_kernel<<<1, 32>>>(d);
            if (cudaMemcpy(&bad, d, 4, cudaMemcpyDeviceToHost) != cudaSuccess) bad = 1;
        }
        if (d != nullptr) cudaFree(d);
        cudaGetLastError();
        if (bad) std::fprintf(stderr, "ling: the WMMA accumulator layout is not the expected one - the prompt's MLA a row at a time\n");
        return bad ? 0 : 1;
    }();
    return ok != 0 && n_head == kPaH;
#else
    (void) n_head;
    return false;
#endif
}

void mla_prompt_attn(float* qc, const float* q, int ldq, const uint16_t* cache, int64_t p0, int T, const float* gate,
                     float scale, cudaStream_t s) {
#if STRATA_LING_PA
    if (T <= 0) return;
    mla_prompt_kernel<<<T, 256, kPaSmem, s>>>(qc, q, ldq, cache, p0, gate, scale);
    check("mla_prompt_attn");
#else
    (void) qc; (void) q; (void) ldq; (void) cache; (void) p0; (void) T; (void) gate; (void) scale; (void) s;
    g_errors.fetch_add(1);
#endif
}

void csa_keys_rows(const float* kraw, const float* graw, int64_t p0, int rows, float* ring, const float* ape,
                   const float* w, const float* b, float eps, double base, uint16_t* keys, cudaStream_t s) {
    if (rows < 1) return;
    const int64_t b0 = p0 / kPool, b1 = (p0 + rows) / kPool;
    if (b1 > b0) csa_pool_kernel<<<(unsigned) (b1 - b0), kIdx, 0, s>>>(kraw, graw, p0, ring, ape, w, b, eps, base, mrope_table(), b0, keys);
    const int keep = rows < kCsaRing ? rows : kCsaRing;
    csa_ring_kernel<<<keep, kIdx, 0, s>>>(kraw, graw, p0, rows - keep, ring);
    check("csa_keys_rows");
}

void csa_q_rope_rows(float* iq, int heads, int stride, int64_t p0, int rows, double base, cudaStream_t s) {
    if (rows < 1) return;
    csa_q_rope_kernel<<<rows, 256, 0, s>>>(iq, heads, stride, p0, base, mrope_table());
    check("csa_q_rope_rows");
}

void csa_cells_rows(const int* sel, int k, int64_t p0, int rows, int* cells, int ld, int* cnt, cudaStream_t s) {
    if (rows < 1) return;
    csa_cells_kernel<<<rows, 256, 0, s>>>(sel, k, p0, cells, ld, cnt);
    check("csa_cells_rows");
}

void gate_rows(float* o, const float* gate, int n_head, int rows, cudaStream_t s) {
    if (rows < 1) return;
    gate_rows_kernel<<<rows * n_head, kV, 0, s>>>(o, gate);
    check("gate_rows");
}

int launch_errors() { return g_errors.load(); }

}  // namespace strata::kernels::ling
