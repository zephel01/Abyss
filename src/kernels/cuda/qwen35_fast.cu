// src/kernels/cuda/qwen35_fast.cu - see include/strata/kernels/qwen35_fast.hpp.
#if defined(STRATA_USE_HIP)
// (as glm_batch.cu: the headers rocWMMA pulls in define the __shfl_*_sync names the hip_compat macros remap)
#pragma push_macro("__shfl_xor_sync")
#undef __shfl_xor_sync
#pragma push_macro("__shfl_down_sync")
#undef __shfl_down_sync
#pragma push_macro("__shfl_up_sync")
#undef __shfl_up_sync
#pragma push_macro("__shfl_sync")
#undef __shfl_sync
#include <rocwmma/rocwmma.hpp>
#pragma pop_macro("__shfl_xor_sync")
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_sync")
#endif
#include "strata/clear_now.hpp"
#include "strata/kernels/qwen35_fast.hpp"
#include "gdn_tc.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/mrope.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/kernels/packed_bytes.hpp"
#if !defined(STRATA_USE_HIP)
#include <mma.h>
#include <cooperative_groups.h>
#include <cuda_pipeline.h>
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <type_traits>

namespace strata::kernels::q35 {
namespace {

constexpr int kD = 256;       // head_dim
constexpr int kChunk = 256;   // attention positions a block
constexpr int kWarps = 4;     // ... its warps
constexpr int kMinChunks = 130;   // the chunks a row and head attn_split's scratch always holds
// YaRN on the attention's RoPE (set_rope_yarn; SenseNova-Loop): theta_i = p * c_yarn_freq[i], cos / sin times c_yarn_ms.
// The RoPE kernels take it as a template flag (Y): a run-time branch changed how the plain RoPE compiled, and with it
// every other model's outputs; Y false is the plain theta_i = p * base^(-2 i / n_rot), compiled as before
__constant__ float c_yarn_freq[128];
__constant__ float c_yarn_ms;
static bool g_yarn = false;   // (host: set_rope_yarn's; the launches pick Y by it)
template <bool Y>
__device__ __forceinline__ void rope_cs(float pr, float rope_base, int i, int n_rot, float& c, float& sn) {
    if constexpr (Y) {
        const float theta = pr * c_yarn_freq[i];
        c = cosf(theta) * c_yarn_ms;
        sn = sinf(theta) * c_yarn_ms;
    } else {
        const float theta = pr * powf(rope_base, -2.0f * (float) i / (float) n_rot);
        c = cosf(theta);
        sn = sinf(theta);
    }
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }   // (ggml's)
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
// ggml's block_q8_1 (36 bytes: d and the sum as half2, 32 codes) and glm_fast's q8_1_store_warp - the same arithmetic
// as gf::quantize_q8_1, so a kernel that also writes the q8_1 of its output gives the same bytes as a quantize after it
struct Q81 {
    __half2 ds;
    int8_t qs[32];
};
__device__ __forceinline__ void q81_store_warp(float v, Q81* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}
// a 256-thread block's sum (sh: 8 floats)
__device__ __forceinline__ float block_sum256(float v, float* sh) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = threadIdx.x < 8 ? sh[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
__device__ __forceinline__ float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ uint16_t f2h(float f) { return __half_as_ushort(__float2half(f)); }

// ---- --kv q4_0 (kv_q4.hpp's idea on this file's layout): a cache row (one position, one KV head) holds K or V
// rotated by the orthonormal 256-point Walsh-Hadamard H, in 8 groups of 32 dims, each ggml q4_0's arithmetic
// (scale = the value of largest |x| / -8, code = clamp(trunc(x / scale + 8.5), 0, 15), x ~ (code - 8) * scale), laid
// out for the kernels' lanes: the 8 FP16 scales first (16 B), then 32 words of 8 codes - word c the dims 8c .. 8c + 7,
// dim 8c + i in bits 4i .. 4i + 3 - so a lane's 8 dims are one aligned 32-bit load and one scale.  144 B a row (FP16:
// 512).  Q is rotated the same way (<Hq, Hk> = <q, k>) and the output rotated back (H is its own inverse).
constexpr int kQ4Row = 144;
// lane `col`'s 8 dims of cache row ch (= position * n_head_kv + KV head) of a q4_0 cache
__device__ __forceinline__ void q4_ld8(const uint16_t* c, size_t ch, int col, float* f) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(c) + ch * kQ4Row;
    const float d = h2f(reinterpret_cast<const uint16_t*>(b)[col >> 2]);
    const uint32_t w = reinterpret_cast<const uint32_t*>(b + 16)[col];
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = (float) ((int) ((w >> (4 * i)) & 15u) - 8) * d;
}
// ... as 8 FP16 values (the kernels that stage FP16 tiles in shared memory)
__device__ __forceinline__ uint4 q4_ld8h(const uint16_t* c, size_t ch, int col) {
    float f[8];
    q4_ld8(c, ch, col, f);
    uint4 u;
    uint32_t* p = reinterpret_cast<uint32_t*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = (uint32_t) f2h(f[2 * i]) | ((uint32_t) f2h(f[2 * i + 1]) << 16);
    return u;
}
// H x over a 256-thread block (thread d holds sh[d]; every thread calls it); the result sh[d] * (1 / 16)
__device__ __forceinline__ void fwht256_sh(float* sh, int d) {
#pragma unroll
    for (int h = 1; h < 256; h <<= 1) {
        __syncthreads();
        const float a = sh[d], b = sh[d ^ h];
        __syncthreads();
        sh[d] = (d & h) ? b - a : a + b;
    }
    __syncthreads();
}
// thread d's value x (dim d of a rotated row, d < 256) into the q4_0 row at b: a warp is one group of 32
__device__ __forceinline__ void q4_put(uint8_t* b, int d, float x) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {   // (equal |x|: the larger value, so every lane agrees on the scale)
        const float a = __shfl_xor_sync(0xffffffffu, amax, o), v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) {
            amax = a;
            mval = v;
        }
    }
    const float sc = mval / -8.0f, id = sc != 0.0f ? 1.0f / sc : 0.0f;
    const int q = min(15, max(0, __float2int_rz(x * id + 8.5f)));
    int w = q << (4 * (d & 7));
    w |= __shfl_xor_sync(0xffffffffu, w, 1);
    w |= __shfl_xor_sync(0xffffffffu, w, 2);
    w |= __shfl_xor_sync(0xffffffffu, w, 4);
    if ((d & 7) == 0) reinterpret_cast<uint32_t*>(b + 16)[d >> 3] = (uint32_t) w;
    if ((d & 31) == 0) reinterpret_cast<uint16_t*>(b)[d >> 5] = f2h(sc);
}
// --kv int8 (and k8v4's K): unrotated, 8 groups of 32 dims, scale = max |x| / 127, code = round(x / scale) - the 8 FP16
// scales, then the 256 int8 codes in dim order (a lane's 8 dims one aligned 64-bit load).  272 B a row
constexpr int kQ8Row = 272;
__device__ __forceinline__ void q8_ld8(const uint16_t* c, size_t ch, int col, float* f) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(c) + ch * kQ8Row;
    const float d = h2f(reinterpret_cast<const uint16_t*>(b)[col >> 2]);
    const uint2 w = reinterpret_cast<const uint2*>(b + 16)[col];
    const int8_t* q = reinterpret_cast<const int8_t*>(&w);
#pragma unroll
    for (int i = 0; i < 8; ++i) f[i] = (float) q[i] * d;
}
__device__ __forceinline__ void q8_put(uint8_t* b, int d, float x) {
    const float amax = warp_max(fabsf(x));
    const float sc = amax / 127.0f, id = sc != 0.0f ? 1.0f / sc : 0.0f;
    reinterpret_cast<int8_t*>(b + 16)[d] = (int8_t) max(-127, min(127, __float2int_rn(x * id)));
    if ((d & 31) == 0) reinterpret_cast<uint16_t*>(b)[d >> 5] = f2h(sc);
}
// The cache formats (the host's `kv` argument): 0 FP16, 1 q4_0 (K and V rotated), 2 int8, 3 k8v4 (K int8, V rotated
// q4_0).  A half's format: 0 FP16, 1 q4_0, 2 int8
__host__ __device__ constexpr int kv_kf(int kv) { return kv == 1 ? 1 : kv >= 2 ? 2 : 0; }
__host__ __device__ constexpr int kv_vf(int kv) { return kv == 1 || kv == 3 ? 1 : kv == 2 ? 2 : 0; }
__host__ __device__ constexpr int kv_row(int f) { return f == 1 ? kQ4Row : f == 2 ? kQ8Row : 2 * kD; }
template <int F>
__device__ __forceinline__ void kv_ld8(const uint16_t* c, size_t ch, int col, float* f) {
    if constexpr (F == 1) q4_ld8(c, ch, col, f);
    else if constexpr (F == 2) q8_ld8(c, ch, col, f);
    else {
        const __half2* h = reinterpret_cast<const __half2*>(c + ch * kD + col * 8);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 x = __half22float2(h[i]);
            f[2 * i] = x.x;
            f[2 * i + 1] = x.y;
        }
    }
}
template <int F>
__device__ __forceinline__ uint4 kv_ld8h(const uint16_t* c, size_t ch, int col) {
    if constexpr (F == 0) return *reinterpret_cast<const uint4*>(c + ch * kD + col * 8);
    float f[8];
    kv_ld8<F>(c, ch, col, f);
    uint4 u;
    uint32_t* p = reinterpret_cast<uint32_t*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] = (uint32_t) f2h(f[2 * i]) | ((uint32_t) f2h(f[2 * i + 1]) << 16);
    return u;
}

__global__ void silu_kernel(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * sigmoid_f(x[i]);
}
__global__ void scale_kernel(float* __restrict__ x, int n, float a) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= a;
}
__global__ void gdn_gates_kernel(const float* __restrict__ alpha, const float* __restrict__ dt, const float* __restrict__ A,
                                 float* __restrict__ beta, float* __restrict__ gate, int h_v) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= h_v) return;
    gate[h] = softplus_f(alpha[h] + dt[h]) * A[h];
    beta[h] = sigmoid_f(beta[h]);
}
__global__ void scale_sigmoid_kernel(float* __restrict__ x, int n, const float* __restrict__ g) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= sigmoid_f(g[0]);
}
__global__ void scale_sigmoid_rows_kernel(float* __restrict__ x, int n, const float* __restrict__ g) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i < n) x[(size_t) t * n + i] *= sigmoid_f(g[t]);
}
__global__ void attn_gate_kernel(float* __restrict__ o, const float* __restrict__ qf, int n_head) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int h = blockIdx.x, d = threadIdx.x;
    if (h < n_head) o[h * kD + d] *= sigmoid_f(qf[(size_t) h * 2 * kD + kD + d]);
}

// block b < n_head: q head b (its q half of q_full); b >= n_head: KV head b - n_head.  256 threads, one a dim
template <bool Y>
__global__ void __launch_bounds__(kD) attn_prep_kernel(const float* __restrict__ qf, const float* __restrict__ k,
                                                       const float* __restrict__ v, const float* __restrict__ q_norm,
                                                       const float* __restrict__ k_norm, float eps, int n_head,
                                                       int n_head_kv, int n_rot, float rope_base, int p,
                                                       uint16_t* __restrict__ kc, uint16_t* __restrict__ vc,
                                                       float* __restrict__ q, const int32_t* __restrict__ mtab) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ float sv[kD];
    __shared__ float sred[8];
    const int b = blockIdx.x, d = threadIdx.x;
    const bool is_q = b < n_head;
    const int g = is_q ? 0 : b - n_head;
    const float x = is_q ? qf[(size_t) b * 2 * kD + d] : k[(size_t) g * kD + d];
    const float ss = block_sum256(x * x, sred);
    const float inv = rsqrtf(ss / (float) kD + eps);
    const float xn = x * inv * (is_q ? q_norm[d] : k_norm[d]);
    sv[d] = xn;
    __syncthreads();
    float y = xn;
    if (d < n_rot) {   // NEOX pairs (i, i + n_rot / 2), theta_i = p * base^(-2 i / n_rot)
        const int half = n_rot / 2;
        const int i = d < half ? d : d - half;
        // (an image request: the pair's M-RoPE stream position from the cell's (t, h, w), mrope.hpp; else the cell)
        const float pr = mtab != nullptr ? (float) mrope_pos(mtab, (int) p, i) : (float) p;
        float c, s;
        rope_cs<Y>(pr, rope_base, i, n_rot, c, s);
        const float x0 = sv[i], x1 = sv[i + half];
        y = d < half ? x0 * c - x1 * s : x0 * s + x1 * c;
    }
    if (is_q) {
        q[(size_t) b * kD + d] = y;
    } else {
        const size_t row = ((size_t) p * n_head_kv + g) * kD;
        kc[row + d] = f2h(y);
        vc[row + d] = f2h(v[(size_t) g * kD + d]);
    }
}

// grid (n_head, chunks), 128 threads: warp w takes positions t0 + w, t0 + w + 4, ..; a lane holds 8 dims of q (scaled)
// and of the V accumulator; the online softmax per warp, the 4 warps merged into the chunk's partial (max, sum, acc)
template <int KV>
__global__ void __launch_bounds__(kWarps * 32) attn_part_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                                                const uint16_t* __restrict__ vc, int n_head, int n_head_kv,
                                                                int n_pos, float scale, float* __restrict__ part,
                                                                int n_chunks) {
    __shared__ float sm[kWarps], sl[kWarps];
    __shared__ float sacc[kWarps][kD];
    const int h = blockIdx.x, c = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = h / (n_head / n_head_kv);
    const int t0 = c * kChunk, t1 = min(n_pos, t0 + kChunk);
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = q[(size_t) h * kD + lane * 8 + i] * scale;
    float m = -INFINITY, l = 0.0f, acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    for (int t = t0 + warp; t < t1; t += kWarps) {
        if constexpr (KV != 0) {
            float kf[8], vf[8];
            kv_ld8<kv_kf(KV)>(kc, (size_t) t * n_head_kv + g, lane, kf);
            kv_ld8<kv_vf(KV)>(vc, (size_t) t * n_head_kv + g, lane, vf);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot += qv[i] * kf[i];
            const float sc = warp_sum(dot);
            const float mn = fmaxf(m, sc);
            const float a = expf(m - mn), pr = expf(sc - mn);
            l = l * a + pr;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = acc[i] * a + pr * vf[i];
            m = mn;
            continue;
        }
        const size_t row = ((size_t) t * n_head_kv + g) * kD + lane * 8;
        const uint4 kw = *(const uint4*) (kc + row);
        const uint4 vw = *(const uint4*) (vc + row);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot += qv[i] * h2f(pk_u16(kw, i));
        const float sc = warp_sum(dot);
        const float mn = fmaxf(m, sc);
        const float a = expf(m - mn), pr = expf(sc - mn);
        l = l * a + pr;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * a + pr * h2f(pk_u16(vw, i));
        m = mn;
    }
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sacc[warp][lane * 8 + i] = acc[i];
    __syncthreads();
    if (warp == 0) {
        float M = sm[0];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) M = fmaxf(M, sm[w]);
        float L = 0.0f, f[kWarps];
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            f[w] = sm[w] == -INFINITY ? 0.0f : expf(sm[w] - M);
            L += sl[w] * f[w];
        }
        float* out = part + ((size_t) h * n_chunks + c) * (kD + 2);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) o += sacc[w][lane * 8 + i] * f[w];
            out[lane * 8 + i] = o;
        }
        if (lane == 0) {
            out[kD] = M;
            out[kD + 1] = L;
        }
    }
}

// attn_part_kernel for many rows at once, each over ITS OWN selected cells: row r attends to kc / vc rows
// ids[r * ld_ids + j], j < steps[r * 4 + 3] (the QSA selection, read in place: no gathered copy).  grid (n_head / HPW,
// n_chunks, rows), 128 threads: a block takes HPW heads of one KV group, so a K / V row loaded once serves them all;
// per head the arithmetic is attn_part_kernel's step for step (the same warp / position split, dot order, online
// softmax and 4-warp merge), so the partials are bit-identical to gather_rows + attn_part_kernel's.  A chunk past a
// row's width writes the empty partial (max -inf, sum 0), which attn_merge_kernel adds as exact zeros.
// KF / VF: the K / V halves' formats (kv_kf / kv_vf; 0 FP16): a quantized row read as the FP16 values a gathered,
// decoded copy would hold (kv_ld8h) - the same arithmetic as gather_rows(kv) + attn_decode
template <int HPW, int KF = 0, int VF = 0>
__global__ void __launch_bounds__(kWarps * 32) attn_part_ids_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                                                    const uint16_t* __restrict__ vc,
                                                                    const int32_t* __restrict__ ids, int ld_ids,
                                                                    const int32_t* __restrict__ steps, int n_head,
                                                                    int n_head_kv, float scale, float* __restrict__ part,
                                                                    int n_chunks) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ float sm[kWarps][HPW], sl[kWarps][HPW];
    __shared__ float sacc[kWarps][HPW][kD];
    const int h0 = blockIdx.x * HPW, c = blockIdx.y, r = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = h0 / (n_head / n_head_kv);
    const int n_pos = steps[(size_t) r * 4 + 3];
    const int t0 = c * kChunk, t1 = min(n_pos, t0 + kChunk);
    const int32_t* id = ids != nullptr ? ids + (size_t) r * ld_ids : nullptr;   // null: the cells 0 .. n_pos - 1
    const float* qr = q + (size_t) r * n_head * kD;
    float qv[HPW][8], m[HPW], l[HPW], acc[HPW][8];
#pragma unroll
    for (int j = 0; j < HPW; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qv[j][i] = qr[(size_t) (h0 + j) * kD + lane * 8 + i] * scale;
            acc[j][i] = 0.0f;
        }
        m[j] = -INFINITY;
        l[j] = 0.0f;
    }
    // kU of the warp's keys at a time: their ids and K / V rows loaded first, their dots next (independent), then the
    // softmax steps in key order - the loads and dots overlap, each key's arithmetic and the order stay attn_part's
    constexpr int kU = 8;
    for (int tb = t0 + warp; tb < t1; tb += kWarps * kU) {
        uint4 kw[kU], vw[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const int t = tb + u * kWarps;
            if (t < t1) {
                const size_t ch = (size_t) (id != nullptr ? id[t] : t) * n_head_kv + g;
                kw[u] = kv_ld8h<KF>(kc, ch, lane);
                vw[u] = kv_ld8h<VF>(vc, ch, lane);
            }
        }
        float sc[kU][HPW];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            if (tb + u * kWarps >= t1) break;
#pragma unroll
            for (int j = 0; j < HPW; ++j) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot += qv[j][i] * h2f(pk_u16(kw[u], i));
                sc[u][j] = warp_sum(dot);
            }
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            if (tb + u * kWarps >= t1) break;
#pragma unroll
            for (int j = 0; j < HPW; ++j) {
                const float mn = fmaxf(m[j], sc[u][j]);
                const float a = expf(m[j] - mn), pr = expf(sc[u][j] - mn);
                l[j] = l[j] * a + pr;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = acc[j][i] * a + pr * h2f(pk_u16(vw[u], i));
                m[j] = mn;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < HPW; ++j) {
        if (lane == 0) {
            sm[warp][j] = m[j];
            sl[warp][j] = l[j];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sacc[warp][j][lane * 8 + i] = acc[j][i];
    }
    __syncthreads();
    // the 4 warps' merge, a head per warp in turn (attn_part_kernel's warp-0 merge, the same order)
    for (int j = warp; j < HPW; j += kWarps) {
        float M = sm[0][j];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) M = fmaxf(M, sm[w][j]);
        float L = 0.0f, f[kWarps];
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            f[w] = sm[w][j] == -INFINITY ? 0.0f : expf(sm[w][j] - M);
            L += sl[w][j] * f[w];
        }
        float* out = part + (((size_t) r * n_head + h0 + j) * n_chunks + c) * (kD + 2);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float o = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) o += sacc[w][j][lane * 8 + i] * f[w];
            out[lane * 8 + i] = o;
        }
        if (lane == 0) {
            out[kD] = M;
            out[kD + 1] = L;
        }
    }
}

// grid (n_head, rows), 256 threads (a dim each): the chunks' partials merged (part and out row-major: [row][head])
__global__ void __launch_bounds__(kD) attn_merge_kernel(const float* __restrict__ part, int n_chunks, float* __restrict__ out) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int h = blockIdx.y * gridDim.x + blockIdx.x, d = threadIdx.x;
    const float* P = part + (size_t) h * n_chunks * (kD + 2);
    float M = -INFINITY;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, P[(size_t) c * (kD + 2) + kD]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float* pc = P + (size_t) c * (kD + 2);
        const float f = pc[kD] == -INFINITY ? 0.0f : expf(pc[kD] - M);
        L += pc[kD + 1] * f;
        o += pc[d] * f;
    }
    out[(size_t) h * kD + d] = o / L;
}

// ---------------------------------------------------------------- the prompt path (rows = a sub-batch's tokens)
// R[t][i] (row stride ldr) += add[t][i], x[t][i] = rms(R[t]) * w[i], x16 its FP16; a block a row
__global__ void __launch_bounds__(256) add_rms_rows_kernel(float* __restrict__ R, int ldr, const float* __restrict__ add,
                                                           const float* __restrict__ w, float eps, int n,
                                                           float* __restrict__ x, uint16_t* __restrict__ x16) {
    __shared__ float sred[8];
    const int t = blockIdx.x;
    float* r = R + (size_t) t * ldr;
    const float* a = add != nullptr ? add + (size_t) t * n : nullptr;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) {
        float v = r[i];
        if (a != nullptr) {
            v += a[i];
            r[i] = v;
        }
        ss += v * v;
    }
    ss = block_sum256(ss, sred);
    const float inv = rsqrtf(ss / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += 256) {
        const float y = r[i] * inv * w[i];
        x[(size_t) t * n + i] = y;
        x16[(size_t) t * n + i] = f2h(y);
    }
}
// out[t][c] = silu(sum_i kW[c][i] * in(t - (dc - 1) + i, c)), the rows before the chunk from the state (cs[c][0] the
// oldest - gdn_conv_kernel's layout); grid (C / 256, T)
__global__ void __launch_bounds__(256) conv_rows_kernel(const float* __restrict__ x, int C, const float* __restrict__ kW,
                                                        int dc, const float* __restrict__ cs, float* __restrict__ out) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int c = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    const float* w = kW + (size_t) c * dc;
    float acc = 0.0f;
    for (int i = 0; i < dc; ++i) {
        const int tau = t - (dc - 1) + i;
        const float v = tau >= 0 ? x[(size_t) tau * C + c] : cs[(size_t) c * (dc - 1) + (tau + dc - 1)];
        acc += v * w[i];
    }
    out[(size_t) t * C + c] = acc * sigmoid_f(acc);
}
// the state after T rows: the last dc - 1 inputs (the state's own rows when T < dc - 1); dc <= 9
__global__ void __launch_bounds__(256) conv_state_rows_kernel(const float* __restrict__ x, int T, int C, int dc,
                                                              float* __restrict__ cs, float* __restrict__ save) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float* st = cs + (size_t) c * (dc - 1);
    float nv[8];
    for (int i = 0; i < dc - 1; ++i) {
        const int tau = T - (dc - 1) + i;
        nv[i] = tau >= 0 ? x[(size_t) tau * C + c] : st[tau + dc - 1];
    }
    if (save != nullptr)   // (the state as it was: a verify window's rewind)
        for (int i = 0; i < dc - 1; ++i) save[(size_t) c * (dc - 1) + i] = st[i];
    for (int i = 0; i < dc - 1; ++i) st[i] = nv[i];
}
// row t's q head hh (hh < h_k) or k head hh - h_k, in place: x / sqrt(sum x^2 + eps) (the sum in double, as
// gdn_l2_kernel's), q also scaled; grid (T, 2 h_k), S threads
__global__ void __launch_bounds__(128) gdn_prep_rows_kernel(float* __restrict__ h, int C, int h_k, int S, float eps,
                                                            float qscale) {
    __shared__ double sh[4];
    const int t = blockIdx.x, hh = blockIdx.y, i = threadIdx.x;
    float* p = h + (size_t) t * C + (size_t) hh * S;   // the q heads, then the k heads: head hh of [q | k]
    const float v = i < S ? p[i] : 0.0f;
    double acc = (double) v * (double) v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((i & 31) == 0) sh[i >> 5] = acc;
    __syncthreads();
    const double sum = sh[0] + sh[1] + sh[2] + sh[3];
    const float inv = (float) (1.0 / sqrt(sum + (double) eps)) * (hh < h_k ? qscale : 1.0f);
    if (i < S) p[i] = v * inv;
}
__global__ void gdn_gates_rows_kernel(float* __restrict__ alpha, float* __restrict__ beta, const float* __restrict__ dt,
                                      const float* __restrict__ A, int n, int h_v) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int h = i % h_v;
    alpha[i] = softplus_f(alpha[i] + dt[h]) * A[h];   // (the gate, in place)
    beta[i] = sigmoid_f(beta[i]);
}
// gdn_prep_rows_kernel's blocks (y < 2 h_k) and, past them, the gates of row t (gdn_gates_rows over its h_v heads):
// one launch for both; grid (T, 2 h_k + ceil(h_v / 128))
__global__ void __launch_bounds__(128) gdn_prep_gates_kernel(float* __restrict__ h, int C, int h_k, int S, float eps,
                                                             float qscale, float* __restrict__ alpha,
                                                             float* __restrict__ beta, const float* __restrict__ dt,
                                                             const float* __restrict__ A, int h_v) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ double sh[4];
    const int t = blockIdx.x, hh = blockIdx.y, i = threadIdx.x;
    if (hh >= 2 * h_k) {
        const int hv = (hh - 2 * h_k) * 128 + i;
        if (hv < h_v) {
            const size_t at = (size_t) t * h_v + hv;
            alpha[at] = softplus_f(alpha[at] + dt[hv]) * A[hv];
            beta[at] = sigmoid_f(beta[at]);
        }
        return;
    }
    float* p = h + (size_t) t * C + (size_t) hh * S;
    const float v = i < S ? p[i] : 0.0f;
    double acc = (double) v * (double) v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((i & 31) == 0) sh[i >> 5] = acc;
    __syncthreads();
    const double sum = sh[0] + sh[1] + sh[2] + sh[3];
    const float inv = (float) (1.0 / sqrt(sum + (double) eps)) * (hh < h_k ? qscale : 1.0f);
    if (i < S) p[i] = v * inv;
}
// ... its norms summed in FP32 (128 squares as a tree: ~1e-7 of the FP64 sum's), for a prompt's rows: GeForce adds FP64 at
// 1/64 of FP32's rate, and the 64 sums a row and layer took a third of the recurrence's time
__global__ void __launch_bounds__(128) gdn_prep_gates_f32_kernel(float* __restrict__ h, int C, int h_k, int S, float eps,
                                                             float qscale, float* __restrict__ alpha,
                                                             float* __restrict__ beta, const float* __restrict__ dt,
                                                             const float* __restrict__ A, int h_v) {
    __shared__ float sh[4];
    const int t = blockIdx.x, hh = blockIdx.y, i = threadIdx.x;
    if (hh >= 2 * h_k) {
        const int hv = (hh - 2 * h_k) * 128 + i;
        if (hv < h_v) {
            const size_t at = (size_t) t * h_v + hv;
            alpha[at] = softplus_f(alpha[at] + dt[hv]) * A[hv];
            beta[at] = sigmoid_f(beta[at]);
        }
        return;
    }
    float* p = h + (size_t) t * C + (size_t) hh * S;
    const float v = i < S ? p[i] : 0.0f;
    float acc = v * v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((i & 31) == 0) sh[i >> 5] = acc;
    __syncthreads();
    const float sum = (sh[0] + sh[1]) + (sh[2] + sh[3]);
    const float inv = rsqrtf(sum + eps) * (hh < h_k ? qscale : 1.0f);
    if (i < S) p[i] = v * inv;
}
// the decode conv (gdn_conv_kernel's state slide) with the SiLU in the same launch
__global__ void conv_silu_step_kernel(float* __restrict__ cs, const float* __restrict__ x, const float* __restrict__ kW,
                                      float* __restrict__ out, int C, int dc) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float* st = cs + (size_t) c * (dc - 1);
    const float* w = kW + (size_t) c * dc;
    float acc = 0.0f;
    for (int i = 0; i < dc - 1; ++i) acc += st[i] * w[i];   // kernel[0] reads the OLDEST state row
    acc += x[c] * w[dc - 1];                                // the new input lands in the LAST tap
    out[c] = acc * sigmoid_f(acc);
    for (int i = 0; i < dc - 2; ++i) st[i] = st[i + 1];     // slide: drop the oldest, append the newest
    st[dc - 2] = x[c];
}
// the recurrence over T rows: a block a v head, a thread a state column j held in registers, the rows in order.  The
// state (S, h_v, S) and the math are gdn_step's (gdn.cu): s *= dec, d = (v - s.k) beta, s += k d, o = s.q
// (#73, sh-Tx2Lym) HIP: a scheduling barrier every SB products of the recurrence, and the state column's addresses
// computed again for the store back (an empty asm on the pointer and the stride) - on gfx1201 the compiler hoisted the
// shared k / q rows into registers and spilled the state to scratch inside the loop (256 VGPRs + ~1.1 KB a lane), and
// kept the column's 128 64-bit addresses live from the loads to the store.  The same expressions in the same order:
// the same bits (SB = 0: the kernel as it was; CUDA: nothing)
#if defined(STRATA_USE_HIP)
#define GDN_SB_POINT(SB, i) do { if constexpr ((SB) > 0) { if ((i) % (SB) == (SB) - 1) __builtin_amdgcn_sched_barrier(0); } } while (0)
template <int SB>
__device__ __forceinline__ void gdn_col_again(float*& col, size_t& stride) {
    if constexpr (SB > 0) asm volatile("" : "+v"(col), "+s"(stride));
}
#else
#define GDN_SB_POINT(SB, i) do { } while (0)
template <int SB>
__device__ __forceinline__ void gdn_col_again(float*&, size_t&) {}
#endif
template <int S, int SB = 0>
__global__ void __launch_bounds__(S) gdn_scan_kernel(float* __restrict__ state, const float* __restrict__ h, int T, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, float* __restrict__ o) {
    // (the next row's q / k / v / gate / beta load while this row computes, into the other half of a double buffer:
    // one barrier a row instead of two and no load latency on the chain - the same arithmetic, the same bits)
    __shared__ float ks[2][S], qs[2][S];
    const int hv = blockIdx.x, j = threadIdx.x, src = hv % h_k;   // (MODULO head pairing, as gdn_step)
    size_t stride = (size_t) h_v * S;
    float* col = state + (size_t) hv * S + j;
    float st[S];
#pragma unroll
    for (int i = 0; i < S; ++i) st[i] = col[(size_t) i * stride];
    float nq = 0.0f, nk = 0.0f, nv = 0.0f, ng = 0.0f, nb = 0.0f;
    if (T > 0) {
        nq = h[src * S + j];
        nk = h[(h_k + src) * S + j];
        nv = h[(2 * h_k + hv) * S + j];
        ng = gate[hv];
        nb = beta[hv];
    }
    for (int t = 0; t < T; ++t) {
        const int bf = t & 1;
        qs[bf][j] = nq;
        ks[bf][j] = nk;
        const float v = nv, dec = expf(ng), b = nb;
        __syncthreads();
        if (t + 1 < T) {
            const float* row = h + (size_t) (t + 1) * C;
            nq = row[src * S + j];
            nk = row[(h_k + src) * S + j];
            nv = row[(2 * h_k + hv) * S + j];
            ng = gate[(size_t) (t + 1) * h_v + hv];
            nb = beta[(size_t) (t + 1) * h_v + hv];
        }
        const float* kk = ks[bf];
        const float* qq = qs[bf];
        float sk = 0.0f;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            st[i] *= dec;
            sk += st[i] * kk[i];
            GDN_SB_POINT(SB, i);
        }
        const float d = (v - sk) * b;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            st[i] += kk[i] * d;
            dot += st[i] * qq[i];
            GDN_SB_POINT(SB, i);
        }
        o[((size_t) t * h_v + hv) * S + j] = dot;
    }
    gdn_col_again<SB>(col, stride);
#pragma unroll
    for (int i = 0; i < S; ++i) col[(size_t) i * stride] = st[i];
}
#if !defined(STRATA_USE_HIP)
// gdn_scan_kernel for a prompt's rows: a v head's columns over 4 blocks of 32 (they do not couple) and its 128 state rows
// over the block's 4 warps - 32 state values a thread - and B = 4 rows of the prompt a step.  With S the state before the
// step, g_t = exp(gate_t), e_i = d_i decayed by the g after row i:
//   X_t = k_t.S, Y_t = q_t.S (all 4 rows in one pass over S), then row by row, G = g_0 .. g_t:
//   d_t = (v_t - G X_t - sum_{i<t} (k_t.k_i) e_i) beta_t,  o_t = G Y_t + sum_{i<=t} (q_t.k_i) e_i,
//   S = G S + sum_i k_i e_i at the step's end.
// One barrier a step (the next step staged and this one's partial sums written before it, both double-buffered); a row at
// a time each row waited on two chains of 128 dependent adds.  FP32 throughout, the same recurrence with its sums in
// another order: not gdn_scan_kernel's bits, a little closer to FP64 (q4x_prompt_parity)
template <int NW>
__global__ void __launch_bounds__(NW * 32) gdn_scan_rows_kernel(float* __restrict__ state, const float* __restrict__ h, int T,
                                                            int C, const float* __restrict__ gate,
                                                            const float* __restrict__ beta, int h_k, int h_v,
                                                            float* __restrict__ o) {
    constexpr int S = 128, R = S / NW, B = 4, NP = B * (B - 1) / 2 + B * (B + 1) / 2;   // NP: the k.k (i < t) and q.k (i <= t) pairs
    __shared__ __align__(16) float ks[2][B][S], qs[2][B][S];
    __shared__ __align__(16) float2 sm[2][NW][B][32];
    __shared__ float gr[2][4][NP];
    const int hv = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, j = blockIdx.y * 32 + lane, src = hv % h_k;
    const size_t stride = (size_t) h_v * S;
    float* col = state + (size_t) w * R * stride + (size_t) hv * S + j;
    float st[R];
#pragma unroll
    for (int i = 0; i < R; ++i) st[i] = col[(size_t) i * stride];
    struct Rows { float q[B], k[B], v[B], g[B], b[B]; };
    const auto load = [&](int t0, Rows& r) {   // (past the last row: k = q = 0, gate 0, beta 0 - nothing changes)
#pragma unroll
        for (int u = 0; u < B; ++u) {
            const int t = t0 + u;
            r.q[u] = r.k[u] = r.v[u] = r.g[u] = r.b[u] = 0.0f;
            if (t < T) {
                const float* row = h + (size_t) t * C;
                if (tid < S) {
                    r.q[u] = row[src * S + tid];
                    r.k[u] = row[(h_k + src) * S + tid];
                }
                r.v[u] = row[(2 * h_k + hv) * S + j];
                r.g[u] = gate[(size_t) t * h_v + hv];
                r.b[u] = beta[(size_t) t * h_v + hv];
            }
        }
    };
    const auto stage = [&](int bf, const Rows& r) {   // (4 warps hold the 128 k / q values)
        if (tid >= S) return;
        int n = 0;
#pragma unroll
        for (int u = 0; u < B; ++u) {
            qs[bf][u][tid] = r.q[u];
            ks[bf][u][tid] = r.k[u];
#pragma unroll
            for (int i = 0; i <= u; ++i) {
                if (i < u) {
                    const float p = warp_sum(r.k[u] * r.k[i]);
                    if (lane == 0) gr[bf][w][n] = p;
                    ++n;
                }
                const float p = warp_sum(r.q[u] * r.k[i]);
                if (lane == 0) gr[bf][w][n] = p;
                ++n;
            }
        }
    };
    Rows nx;
    load(0, nx);
    stage(0, nx);
    float v[B], g[B], b[B];
#pragma unroll
    for (int u = 0; u < B; ++u) { v[u] = nx.v[u]; g[u] = nx.g[u]; b[u] = nx.b[u]; }
    load(B, nx);
    __syncthreads();
    for (int t = 0, bf = 0; t < T; t += B, bf ^= 1) {
        // (ks, qs and gr of this step are read before its barrier only: past it a faster warp stages this buffer again)
        float gp[NP];
#pragma unroll
        for (int p = 0; p < NP; ++p) gp[p] = (gr[bf][0][p] + gr[bf][1][p]) + (gr[bf][2][p] + gr[bf][3][p]);
        float4 kk[B][R / 4];
#pragma unroll
        for (int u = 0; u < B; ++u) {
            float2 a[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int i = 0; i < R / 4; ++i) {
                const float4 k4 = *reinterpret_cast<const float4*>(&ks[bf][u][w * R + i * 4]);
                const float4 q4 = *reinterpret_cast<const float4*>(&qs[bf][u][w * R + i * 4]);
                kk[u][i] = k4;
                a[0].x += st[i * 4] * k4.x;     a[0].y += st[i * 4] * q4.x;
                a[1].x += st[i * 4 + 1] * k4.y; a[1].y += st[i * 4 + 1] * q4.y;
                a[2].x += st[i * 4 + 2] * k4.z; a[2].y += st[i * 4 + 2] * q4.z;
                a[3].x += st[i * 4 + 3] * k4.w; a[3].y += st[i * 4 + 3] * q4.w;
            }
            sm[bf][w][u][lane] = make_float2((a[0].x + a[1].x) + (a[2].x + a[3].x), (a[0].y + a[1].y) + (a[2].y + a[3].y));
        }
        float tv[B], dec[B], tb[B];
#pragma unroll
        for (int u = 0; u < B; ++u) { tv[u] = v[u]; dec[u] = expf(g[u]); tb[u] = b[u]; }
        if (t + B < T) {
            stage(bf ^ 1, nx);
#pragma unroll
            for (int u = 0; u < B; ++u) { v[u] = nx.v[u]; g[u] = nx.g[u]; b[u] = nx.b[u]; }
            load(t + 2 * B, nx);
        }
        __syncthreads();
        float e[B], G = 1.0f;
        int n = 0;
#pragma unroll
        for (int u = 0; u < B; ++u) {
            float2 z = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int p = 0; p < NW; p += 4) {
                const float2 s0 = sm[bf][p][u][lane], s1 = sm[bf][p + 1][u][lane], s2 = sm[bf][p + 2][u][lane],
                             s3 = sm[bf][p + 3][u][lane];
                z.x += (s0.x + s1.x) + (s2.x + s3.x);
                z.y += (s0.y + s1.y) + (s2.y + s3.y);
            }
            G *= dec[u];
            float x = G * z.x, y = G * z.y;
#pragma unroll
            for (int i = 0; i <= u; ++i) {
                if (i < u) {
                    e[i] *= dec[u];
                    x += gp[n++] * e[i];
                } else {
                    e[u] = (tv[u] - x) * tb[u];
                }
                y += gp[n++] * e[i];
            }
            if (w == 0 && t + u < T) o[((size_t) (t + u) * h_v + hv) * S + j] = y;
        }
#pragma unroll
        for (int i = 0; i < R / 4; ++i) {
            float4 z = make_float4(st[i * 4] * G, st[i * 4 + 1] * G, st[i * 4 + 2] * G, st[i * 4 + 3] * G);
#pragma unroll
            for (int u = 0; u < B; ++u) {
                z.x += kk[u][i].x * e[u]; z.y += kk[u][i].y * e[u]; z.z += kk[u][i].z * e[u]; z.w += kk[u][i].w * e[u];
            }
            st[i * 4] = z.x; st[i * 4 + 1] = z.y; st[i * 4 + 2] = z.z; st[i * 4 + 3] = z.w;
        }
    }
#pragma unroll
    for (int i = 0; i < R; ++i) col[(size_t) i * stride] = st[i];
}
#endif
#if !defined(STRATA_USE_HIP)
// gdn_core_kernel for a window's T = 2..8 rows after gdn_prep_gates: a row's update and output (st += k d, the dot with
// q) share one walk over the state with the next row's decay and its dot with k - T + 1 walks instead of 2 T, the three
// vectors in one 16-byte shared load.  Every sum adds the same terms in the same order: the same bits (gdn_core_parity)
constexpr int kGdnWinRows = 8;
template <int S>
__global__ void __launch_bounds__(S) gdn_core_win_kernel(float* __restrict__ state, const float* __restrict__ h, int T, int C,
                                                         const float* __restrict__ gate, const float* __restrict__ beta,
                                                         int h_k, int h_v, const float* __restrict__ z,
                                                         const float* __restrict__ ssm_norm, float out_eps,
                                                         float* __restrict__ y, Q81* __restrict__ yq,
                                                         float* __restrict__ save) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ float4 kq[kGdnWinRows][S];   // [t][i]: k of row t, q of row t, k of row t + 1
    __shared__ float os[kGdnWinRows][S];
    __shared__ float s_inv[kGdnWinRows];
    const int hv = blockIdx.x, j = threadIdx.x, src = hv % h_k;
    const size_t stride = (size_t) h_v * S;
    float* col = state + (size_t) hv * S + j;
    float st[S];
#pragma unroll
    for (int i = 0; i < S; ++i) st[i] = col[(size_t) i * stride];
    if (save != nullptr) {   // (the state before the window, for a rewind)
        float* sc = save + (size_t) hv * S + j;
#pragma unroll
        for (int i = 0; i < S; ++i) sc[(size_t) i * stride] = st[i];
    }
    for (int t = 0; t < T; ++t) {
        const float* row = h + (size_t) t * C;
        const float kv = row[(h_k + src) * S + j];
        kq[t][j].x = kv;
        kq[t][j].y = row[src * S + j];
        if (t > 0) kq[t - 1][j].z = kv;
    }
    __syncthreads();
    float dec = expf(gate[hv]), sk = 0.0f;
#pragma unroll
    for (int i = 0; i < S; ++i) {
        st[i] *= dec;
        sk += st[i] * kq[0][i].x;
    }
    for (int t = 0; t < T; ++t) {
        const float d = (h[(size_t) t * C + (2 * h_k + hv) * S + j] - sk) * beta[(size_t) t * h_v + hv];
        float dot = 0.0f;
        sk = 0.0f;
        if (t + 1 < T) {
            dec = expf(gate[(size_t) (t + 1) * h_v + hv]);
#pragma unroll
            for (int i = 0; i < S; ++i) {
                const float4 v = kq[t][i];
                st[i] += v.x * d;
                dot += st[i] * v.y;
                st[i] *= dec;
                sk += st[i] * v.z;
            }
        } else {
#pragma unroll
            for (int i = 0; i < S; ++i) {
                const float2 v = *(const float2*) &kq[t][i];
                st[i] += v.x * d;
                dot += st[i] * v.y;
            }
        }
        os[t][j] = dot;
    }
    __syncthreads();
    for (int t = j >> 5; t < T; t += S / 32) {   // (the output norms, a warp a row: gdn_core_kernel's sums)
        double acc = 0.0;
        for (int i = j & 31; i < S; i += 32) acc += (double) os[t][i] * (double) os[t][i];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if ((j & 31) == 0) s_inv[t] = (float) (1.0 / sqrt(acc / (double) S + (double) out_eps));
    }
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        const size_t at = ((size_t) t * h_v + hv) * S + j;
        const float yv = os[t][j] * s_inv[t] * ssm_norm[j] * sigmoid_f(z[at]);
        y[at] = yv;
        if (yq != nullptr) q81_store_warp(yv, yq + at / 32, j & 31);
    }
#pragma unroll
    for (int i = 0; i < S; ++i) col[(size_t) i * stride] = st[i];
}
#endif
// gdn_scan_kernel with the launches around it (gdn_core): prep (raw rows: the q / k heads' L2 norm and the gates computed
// here - gdn_prep_gates_kernel's arithmetic, each block its own copy, nothing written back), the recurrence, then the
// output norm with the sigmoid gate (gdn.cu's gdn_out_norm_kernel<false>: one warp's sums in its order) and the q8_1
// of y (quantize_q8_1's) - one launch for four or five, the same bits.  A block a v head, S = 128 threads
template <int S, int SB = 0>
__global__ void __launch_bounds__(S) gdn_core_kernel(float* __restrict__ state, const float* __restrict__ h, int T, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, bool prep, float eps, float qscale,
                                                     const float* __restrict__ dt, const float* __restrict__ A,
                                                     const float* __restrict__ z, const float* __restrict__ ssm_norm,
                                                     float out_eps, float* __restrict__ y, Q81* __restrict__ yq) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ float ks[S], qs[S], os[S];
    __shared__ double sh[2][4];
    __shared__ float s_inv;
    const int hv = blockIdx.x, j = threadIdx.x, src = hv % h_k;   // (MODULO head pairing, as gdn_step)
    size_t stride = (size_t) h_v * S;
    float* col = state + (size_t) hv * S + j;
    float st[S];
#pragma unroll
    for (int i = 0; i < S; ++i) st[i] = col[(size_t) i * stride];
    for (int t = 0; t < T; ++t) {
        const float* row = h + (size_t) t * C;
        float qv = row[src * S + j], kv = row[(h_k + src) * S + j];
        float g = gate[(size_t) t * h_v + hv], b = beta[(size_t) t * h_v + hv];
        if (prep) {   // (gdn_prep_gates_kernel: a double sum a head - a warp's xor tree, then the 4 warps in order)
            double aq = (double) qv * (double) qv, ak = (double) kv * (double) kv;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                aq += __shfl_xor_sync(0xffffffffu, aq, o);
                ak += __shfl_xor_sync(0xffffffffu, ak, o);
            }
            __syncthreads();   // (the previous row's readers of sh)
            if ((j & 31) == 0) {
                sh[0][j >> 5] = aq;
                sh[1][j >> 5] = ak;
            }
            __syncthreads();
            const double sq = sh[0][0] + sh[0][1] + sh[0][2] + sh[0][3];
            const double sk2 = sh[1][0] + sh[1][1] + sh[1][2] + sh[1][3];
            qv = qv * ((float) (1.0 / sqrt(sq + (double) eps)) * qscale);
            kv = kv * ((float) (1.0 / sqrt(sk2 + (double) eps)) * 1.0f);
            g = softplus_f(g + dt[hv]) * A[hv];
            b = sigmoid_f(b);
        }
        __syncthreads();
        qs[j] = qv;
        ks[j] = kv;
        __syncthreads();
        const float dec = expf(g);
        const float v = row[(2 * h_k + hv) * S + j];
        float sk = 0.0f;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            st[i] *= dec;
            sk += st[i] * ks[i];
            GDN_SB_POINT(SB, i);
        }
        const float d = (v - sk) * b;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < S; ++i) {
            st[i] += ks[i] * d;
            dot += st[i] * qs[i];
            GDN_SB_POINT(SB, i);
        }
        // the output norm of this (row, head): warp 0's lanes sum o[l], o[l + 32], .. in double, then shfl_down
        os[j] = dot;
        __syncthreads();
        if (j < 32) {
            double acc = 0.0;
            for (int i = j; i < S; i += 32) acc += (double) os[i] * (double) os[i];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (j == 0) s_inv = (float) (1.0 / sqrt(acc / (double) S + (double) out_eps));
        }
        __syncthreads();
        const size_t at = ((size_t) t * h_v + hv) * S + j;
        const float yv = os[j] * s_inv * ssm_norm[j] * sigmoid_f(z[at]);
        y[at] = yv;
        if (yq != nullptr) q81_store_warp(yv, yq + at / 32, j & 31);
    }
gdn_col_again<SB>(col, stride);
    #pragma unroll
    for (int i = 0; i < S; ++i) col[(size_t) i * stride] = st[i];
}
#if !defined(STRATA_USE_HIP)
// The token path's delta-net middle after the qkv / z projection in ONE launch (gdn_mid): alpha and beta (F32 rows:
// glm_fast's row_dot_f32 - a lane's float4 chain, then the xor tree - and mv_kernel's 1 * s + 0), the conv + SiLU
// (conv_silu_step_kernel's), then gdn_core_kernel's prep, recurrence, output norm and y's q8_1 - the same arithmetic
// in the same order, so the same bits (gdn_core_parity).  A cluster of R = h_v / h_k blocks per k head: block (src,
// rank) takes v head src + h_k * rank (the MODULO pairing); every block of the cluster computes the k head's q / k conv
// from the old state, and after the cluster barrier rank 0 alone slides that state (each block its own v channels).
// The block also pulls its state column and its slice of the next GEMV's weights (pf, pf_bytes) toward L2 at the start.
__device__ __forceinline__ float mid_row_dot_f32(const float* row, const float* x, int n_in, int lane) {
    float s = 0.0f;
    const float4* r4 = (const float4*) row;
    const float4* x4 = (const float4*) x;
    for (int k = lane; k < n_in / 4; k += 32) {
        const float4 a = r4[k], b = x4[k];
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return warp_sum(s);
}
__device__ __forceinline__ float mid_row_dot_bf16(const uint16_t* row, const float* x, int n_in, int lane) {   // (row_dot_bf16)
    float s = 0.0f;
    const uint4* r8 = (const uint4*) row;
    const float4* x4 = (const float4*) x;
    for (int k = lane; k < n_in / 8; k += 32) {
        const uint4 w = r8[k];
        const float4 a = x4[2 * k], b = x4[2 * k + 1];
        s += __uint_as_float(w.x << 16) * a.x + __uint_as_float(w.x & 0xffff0000u) * a.y +
             __uint_as_float(w.y << 16) * a.z + __uint_as_float(w.y & 0xffff0000u) * a.w +
             __uint_as_float(w.z << 16) * b.x + __uint_as_float(w.z & 0xffff0000u) * b.y +
             __uint_as_float(w.w << 16) * b.z + __uint_as_float(w.w & 0xffff0000u) * b.w;
    }
    return warp_sum(s);
}
__device__ __forceinline__ float mid_conv4(float s0, float s1, float s2, float x, float4 w) {   // (conv_silu_step's, d_conv 4)
    float acc = 0.0f;
    acc += s0 * w.x;
    acc += s1 * w.y;
    acc += s2 * w.z;
    acc += x * w.w;
    return acc * sigmoid_f(acc);
}
template <int S>
__global__ void __launch_bounds__(S) gdn_mid_kernel(float* __restrict__ state, float* cs,
                                                    const float* __restrict__ qkv, const float* __restrict__ kW, int dc,
                                                    const float* __restrict__ xf, const void* __restrict__ wa,
                                                    const void* __restrict__ wb, bool ab_bf16, int n_in, int h_k, int h_v,
                                                    float eps, float qscale, const float* __restrict__ dt,
                                                    const float* __restrict__ A, const float* __restrict__ z,
                                                    const float* __restrict__ ssm_norm, float out_eps,
                                                    float* __restrict__ h_out, float* __restrict__ ab_out,
                                                    float* __restrict__ y, Q81* __restrict__ yq,
                                                    const uint8_t* __restrict__ pf, size_t pf_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    __shared__ float ks[S], qs[S], os[S];
    __shared__ double sh[2][4];
    __shared__ float s_inv, s_ab[2];
    const int R = h_v / h_k, rank = (int) cl.block_rank(), src = blockIdx.x / R, hv = src + h_k * rank;
    const int j = threadIdx.x, lane = j & 31, warp = j >> 5;
    const size_t stride = (size_t) h_v * S;
    float* col = state + (size_t) hv * S + j;
    // the next GEMV's weights toward L2 (this block's slice)
    if (pf != nullptr) {
        const size_t per = (pf_bytes / gridDim.x + 127) & ~(size_t) 127, b0 = per * blockIdx.x;
        const size_t b1 = b0 + per < pf_bytes ? b0 + per : pf_bytes;
        for (size_t o = b0 + (size_t) j * 128; o < b1; o += (size_t) S * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + o));
    }
    // into shared memory with cp.async (one round trip, no registers held): this v head's state slice [S][S], x and
    // its alpha / beta rows.  Then alpha (warp 0) and beta (warp 1): mv_kernel's row (alpha 1, no bias)
    extern __shared__ __align__(16) unsigned char mid_sm[];
    float* sst = (float*) mid_sm;                                   // [i][j]: state row i of this head
    float* sx = sst + S * S;
    const int rb = ab_bf16 ? n_in * 2 : n_in * 4;   // (a row's bytes)
    unsigned char* sw = (unsigned char*) (sx + n_in);
    {
        for (int c = j; c < S * S / 4; c += S) {   // (16-byte pieces: row c / 32, piece c % 32)
            const int i = c / (S / 4), p = c % (S / 4);
            __pipeline_memcpy_async(sst + i * S + p * 4, state + (size_t) i * stride + (size_t) hv * S + p * 4, 16);
        }
        const char* gx = (const char*) xf;
        const char* ga = (const char*) wa + (size_t) hv * rb;
        const char* gb = (const char*) wb + (size_t) hv * rb;
        for (int o = j * 16; o < n_in * 4; o += S * 16) __pipeline_memcpy_async((unsigned char*) sx + o, gx + o, 16);
        for (int o = j * 16; o < rb; o += S * 16) {
            __pipeline_memcpy_async(sw + o, ga + o, 16);
            __pipeline_memcpy_async(sw + rb + o, gb + o, 16);
        }
        __pipeline_commit();
    }
    // meanwhile the small inputs into registers (one round trip): this thread's q, k (the k head's) and v (the v
    // head's) channels - the input, the old conv state, the taps (d_conv 4) - and the gates' and the norm's numbers
    const int cq = src * S + j, ck = (h_k + src) * S + j, cv = (2 * h_k + hv) * S + j;
    float* sq = cs + (size_t) cq * 3;
    float* sk = cs + (size_t) ck * 3;
    float* sv = cs + (size_t) cv * 3;
    const float xq = qkv[cq], xk = qkv[ck], xv = qkv[cv];
    // (the k head's q / k state through volatile loads: rank 0 overwrites it after the cluster barrier, so these reads
    // must not be moved past it)
    const volatile float* vq = sq;
    const volatile float* vk = sk;
    const float q0 = vq[0], q1 = vq[1], q2 = vq[2], k0 = vk[0], k1 = vk[1], k2 = vk[2], v0 = sv[0], v1 = sv[1], v2 = sv[2];
    const float4 wq = *(const float4*) (kW + (size_t) cq * 4), wk = *(const float4*) (kW + (size_t) ck * 4),
                 wv = *(const float4*) (kW + (size_t) cv * 4);
    const size_t at = (size_t) hv * S + j;
    const float zt = z[at], nrm = ssm_norm[j], dth = dt[hv], Ah = A[hv];
    // the conv + SiLU (conv_silu_step_kernel's sum: kernel[0] on the oldest state row, the input on the last tap)
    float qv = mid_conv4(q0, q1, q2, xq, wq);
    float kv = mid_conv4(k0, k1, k2, xk, wk);
    const float v = mid_conv4(v0, v1, v2, xv, wv);
    if (h_out != nullptr) {
        h_out[cv] = v;
        if (rank == 0) {
            h_out[cq] = qv;
            h_out[ck] = kv;
        }
    }
    sv[0] = v1;   // (slide: drop the oldest, append the newest - the v channels are this block's alone)
    sv[1] = v2;
    sv[2] = xv;
    __pipeline_wait_prior(0);
    __syncthreads();
    if (warp < 2) {
        const unsigned char* w = sw + (size_t) warp * rb;
        const float s = ab_bf16 ? mid_row_dot_bf16((const uint16_t*) w, sx, n_in, lane)
                                : mid_row_dot_f32((const float*) w, sx, n_in, lane);
        if (lane == 0) {
            const float yv = 1.0f * s + 0.0f;
            s_ab[warp] = yv;
            if (ab_out != nullptr) ab_out[warp * h_v + hv] = yv;
        }
    }
    cl.sync();   // (every block of the cluster has read the k head's old q / k state - and s_ab is visible)
    if (rank == 0) {
        sq[0] = q1;
        sq[1] = q2;
        sq[2] = xq;
        sk[0] = k1;
        sk[1] = k2;
        sk[2] = xk;
    }
    float g = s_ab[0], b = s_ab[1];
    {   // (gdn_core_kernel's prep)
        double aq = (double) qv * (double) qv, ak = (double) kv * (double) kv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            aq += __shfl_xor_sync(0xffffffffu, aq, o);
            ak += __shfl_xor_sync(0xffffffffu, ak, o);
        }
        if ((j & 31) == 0) {
            sh[0][j >> 5] = aq;
            sh[1][j >> 5] = ak;
        }
        __syncthreads();
        const double sq2 = sh[0][0] + sh[0][1] + sh[0][2] + sh[0][3];
        const double sk2 = sh[1][0] + sh[1][1] + sh[1][2] + sh[1][3];
        qv = qv * ((float) (1.0 / sqrt(sq2 + (double) eps)) * qscale);
        kv = kv * ((float) (1.0 / sqrt(sk2 + (double) eps)) * 1.0f);
        g = softplus_f(g + dth) * Ah;
        b = sigmoid_f(b);
    }
    qs[j] = qv;
    ks[j] = kv;
    __syncthreads();
    // gdn_core_kernel's recurrence, the state column read from shared memory twice (s *= dec recomputed: one
    // multiply, the same float) instead of held in registers - written back as it goes
    const float dec = expf(g);
    float skd = 0.0f;
#pragma unroll 16
    for (int i = 0; i < S; ++i) {
        const float sd = __fmul_rn(sst[i * S + j], dec);
        skd = __fmaf_rn(sd, ks[i], skd);
    }
    const float d = (v - skd) * b;
    float dot = 0.0f;
#pragma unroll 16
    for (int i = 0; i < S; ++i) {
        const float sn = __fmaf_rn(ks[i], d, __fmul_rn(sst[i * S + j], dec));   // (the products the register
        dot = __fmaf_rn(sn, qs[i], dot);                                        //  version's FMAs take, spelled out)
        col[(size_t) i * stride] = sn;
    }
    os[j] = dot;
    __syncthreads();
    if (j < 32) {
        double acc = 0.0;
        for (int i = j; i < S; i += 32) acc += (double) os[i] * (double) os[i];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (j == 0) s_inv = (float) (1.0 / sqrt(acc / (double) S + (double) out_eps));
    }
    __syncthreads();
    const float yv = os[j] * s_inv * nrm * sigmoid_f(zt);
    y[at] = yv;
    if (yq != nullptr) q81_store_warp(yv, yq + at / 32, j & 31);
#endif
}
#endif
// attn_prep_kernel over rows: grid (n_head + n_head_kv, T), row t at position p0 + t
template <bool Y>
__global__ void __launch_bounds__(kD) attn_prep_rows_kernel(const float* __restrict__ qf, const float* __restrict__ k,
                                                            const float* __restrict__ v, const float* __restrict__ q_norm,
                                                            const float* __restrict__ k_norm, float eps, int n_head,
                                                            int n_head_kv, int n_rot, float rope_base, int64_t p0,
                                                            uint16_t* __restrict__ kc, uint16_t* __restrict__ vc,
                                                            float* __restrict__ q, const int32_t* __restrict__ mtab) {
    __shared__ float sv[kD];
    __shared__ float sred[8];
    const int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const bool is_q = b < n_head;
    const int g = is_q ? 0 : b - n_head;
    const int64_t p = p0 + t;
    const float* qrow = qf + (size_t) t * 2 * kD * n_head;
    const float* krow = k + (size_t) t * kD * n_head_kv;
    const float* vrow = v + (size_t) t * kD * n_head_kv;
    const float x = is_q ? qrow[(size_t) b * 2 * kD + d] : krow[(size_t) g * kD + d];
    const float ss = block_sum256(x * x, sred);
    const float inv = rsqrtf(ss / (float) kD + eps);
    const float xn = x * inv * (is_q ? q_norm[d] : k_norm[d]);
    sv[d] = xn;
    __syncthreads();
    float y = xn;
    if (d < n_rot) {
        const int half = n_rot / 2;
        const int i = d < half ? d : d - half;
        // (an image request: the pair's M-RoPE stream position from the cell's (t, h, w), mrope.hpp; else the cell)
        const float pr = mtab != nullptr ? (float) mrope_pos(mtab, (int) p, i) : (float) p;
        float c, sn;
        rope_cs<Y>(pr, rope_base, i, n_rot, c, sn);
        const float x0 = sv[i], x1 = sv[i + half];
        y = d < half ? x0 * c - x1 * sn : x0 * sn + x1 * c;
    }
    if (is_q) {
        q[((size_t) t * n_head + b) * kD + d] = y;
    } else {
        const size_t row = ((size_t) p * n_head_kv + g) * kD;
        kc[row + d] = f2h(y);
        vc[row + d] = f2h(vrow[(size_t) g * kD + d]);
    }
}
// attn_prep_rows_kernel for a q4_0 cache: the same norms and RoPE, then q, k and v rotated by H; k and v go to the
// cache rows as q4_0 (kQ4Row bytes a row).  T 1 at p0 = p is attn_prep's token.  n_head 0: the K / V blocks alone
template <int KV, bool Y>
__global__ void __launch_bounds__(kD) attn_prep_q4_kernel(const float* __restrict__ qf, const float* __restrict__ k,
                                                          const float* __restrict__ v, const float* __restrict__ q_norm,
                                                          const float* __restrict__ k_norm, float eps, int n_head,
                                                          int n_head_kv, int n_rot, float rope_base, int64_t p0,
                                                          uint16_t* __restrict__ kc, uint16_t* __restrict__ vc,
                                                          float* __restrict__ q, const int32_t* __restrict__ mtab) {
    __shared__ float sv[kD], sk[kD], sw[kD];
    __shared__ float sred[8];
    const int b = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const bool is_q = b < n_head;
    const int g = is_q ? 0 : b - n_head;
    const int64_t p = p0 + t;
    const float* qrow = qf + (size_t) t * 2 * kD * n_head;
    const float* krow = k + (size_t) t * kD * n_head_kv;
    const float* vrow = v + (size_t) t * kD * n_head_kv;
    const float x = is_q ? qrow[(size_t) b * 2 * kD + d] : krow[(size_t) g * kD + d];
    const float ss = block_sum256(x * x, sred);
    const float inv = rsqrtf(ss / (float) kD + eps);
    const float xn = x * inv * (is_q ? q_norm[d] : k_norm[d]);
    sv[d] = xn;
    __syncthreads();
    float y = xn;
    if (d < n_rot) {
        const int half = n_rot / 2;
        const int i = d < half ? d : d - half;
        // (an image request: the pair's M-RoPE stream position from the cell's (t, h, w), mrope.hpp; else the cell)
        const float pr = mtab != nullptr ? (float) mrope_pos(mtab, (int) p, i) : (float) p;
        float c, sn;
        rope_cs<Y>(pr, rope_base, i, n_rot, c, sn);
        const float x0 = sv[i], x1 = sv[i + half];
        y = d < half ? x0 * c - x1 * sn : x0 * sn + x1 * c;
    }
    constexpr int KF = kv_kf(KV), VF = kv_vf(KV);   // (q4_0 halves rotated; q is rotated with K)
    sk[d] = y;
    sw[d] = is_q ? 0.0f : vrow[(size_t) g * kD + d];
    if constexpr (KF == 1) {
        fwht256_sh(sk, d);
        y = sk[d] * (1.0f / 16.0f);
    }
    float vv = sw[d];
    if constexpr (VF == 1) {
        if (!is_q) {   // (block-uniform)
            fwht256_sh(sw, d);
            vv = sw[d] * (1.0f / 16.0f);
        }
    }
    if (is_q) {
        q[((size_t) t * n_head + b) * kD + d] = y;
    } else {
        const size_t ch = (size_t) p * n_head_kv + g;
        uint8_t* kb = reinterpret_cast<uint8_t*>(kc) + ch * kv_row(KF);
        uint8_t* vb = reinterpret_cast<uint8_t*>(vc) + ch * kv_row(VF);
        if constexpr (KF == 1) q4_put(kb, d, y);
        else q8_put(kb, d, y);
        if constexpr (VF == 1) q4_put(vb, d, vv);
        else q8_put(vb, d, vv);
    }
}
// attn_gate_rows_kernel after rotating the q4_0 cache's attention output back: o[t][h] = H o[t][h], then the gate
__global__ void __launch_bounds__(kD) attn_gate_q4_kernel(float* __restrict__ o, const float* __restrict__ qf, int n_head) {
    __shared__ float sh[kD];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    float* row = o + ((size_t) t * n_head + h) * kD;
    sh[d] = row[d];
    fwht256_sh(sh, d);
    row[d] = sh[d] * (1.0f / 16.0f) * sigmoid_f(qf[((size_t) t * n_head + h) * 2 * kD + kD + d]);
}
__device__ __forceinline__ void unpack8(const uint4& u, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 x = __half22float2(h[i]);
        f[2 * i] = x.x;
        f[2 * i + 1] = x.y;
    }
}
// the causal attention of 4 queries a block over one KV head's group: 8 warps x HW heads, a lane 8 dims; the keys
// stream past once, each (query, head) pair an online softmax in registers.  grid (ceil(T / 4), n_head_kv)
template <int HW, int KV>
__global__ void __launch_bounds__(256) attn_prompt_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                                          const uint16_t* __restrict__ vc, int n_head, int n_head_kv,
                                                          int64_t p0, int T, float scale, float* __restrict__ out) {
    constexpr int QB = 4;
    const int g = blockIdx.y, t0 = blockIdx.x * QB, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int G = n_head / n_head_kv, h0 = g * G + warp * HW;
    if (warp * HW >= G) return;   // (a group of fewer than 8 HW heads: qwen4exp's 12 on HW 2 - 6 warps; no block sync)
    const int nq = min(QB, T - t0);
    float qr[QB][HW][8], acc[QB][HW][8], m[QB][HW], l[QB][HW];
#pragma unroll
    for (int qi = 0; qi < QB; ++qi)
#pragma unroll
        for (int hi = 0; hi < HW; ++hi) {
            const float* qp = q + ((size_t) (t0 + (qi < nq ? qi : 0)) * n_head + h0 + hi) * kD + lane * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                qr[qi][hi][e] = qp[e] * scale;
                acc[qi][hi][e] = 0.0f;
            }
            m[qi][hi] = -INFINITY;
            l[qi][hi] = 0.0f;
        }
    const int64_t pend = p0 + t0 + nq;   // the keys: positions < pend, each query's own and before
    for (int64_t kp = 0; kp < pend; ++kp) {
        float kf[8], vf[8];
        if constexpr (KV != 0) {
            kv_ld8<kv_kf(KV)>(kc, (size_t) kp * n_head_kv + g, lane, kf);
            kv_ld8<kv_vf(KV)>(vc, (size_t) kp * n_head_kv + g, lane, vf);
        } else {
            const size_t row = ((size_t) kp * n_head_kv + g) * kD + lane * 8;
            unpack8(*reinterpret_cast<const uint4*>(kc + row), kf);
            unpack8(*reinterpret_cast<const uint4*>(vc + row), vf);
        }
#pragma unroll
        for (int hi = 0; hi < HW; ++hi)
#pragma unroll
            for (int qi = 0; qi < QB; ++qi) {
                float sdot = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) sdot += qr[qi][hi][e] * kf[e];
                sdot = warp_sum(sdot);
                if (qi < nq && kp <= p0 + t0 + qi) {   // (warp-uniform)
                    const float mn = fmaxf(m[qi][hi], sdot);
                    const float corr = expf(m[qi][hi] - mn), pe = expf(sdot - mn);
                    l[qi][hi] = l[qi][hi] * corr + pe;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[qi][hi][e] = acc[qi][hi][e] * corr + pe * vf[e];
                    m[qi][hi] = mn;
                }
            }
    }
#pragma unroll
    for (int qi = 0; qi < QB; ++qi) {
        if (qi >= nq) break;
#pragma unroll
        for (int hi = 0; hi < HW; ++hi) {
            float* op = out + ((size_t) (t0 + qi) * n_head + h0 + hi) * kD + lane * 8;
            const float inv = 1.0f / l[qi][hi];
#pragma unroll
            for (int e = 0; e < 8; ++e) op[e] = acc[qi][hi][e] * inv;
        }
    }
}
// ---------------------------------------------------------------- the prompt's attention on tensor cores
// A block takes 8 tokens (a warp each) and one KV head's group of 16 heads: a warp's 16 rows are its token's heads, so
// one K / V tile in shared memory serves the 8 tokens' 128 rows.  WMMA 16x16x16 (rocWMMA on HIP, nvcuda::wmma on
// CUDA): FP16 operands (q scaled, then rounded; the caches are FP16), F32 sums.  Two passes over the keys: the first
// takes each row's max and sum, the second P = exp(s - max) / sum in FP16 against V - so the accumulators never need a
// rescale (their element-to-row layout is the library's).  grid (ceil(T / 8), n_head_kv)
#if defined(STRATA_USE_HIP)
namespace q35wm = rocwmma;
using wh16 = _Float16;
__device__ __forceinline__ wh16 to_wh16(float x) { return (wh16) x; }
#else
namespace q35wm = nvcuda::wmma;
using wh16 = __half;
__device__ __forceinline__ wh16 to_wh16(float x) { return __float2half(x); }
#endif
constexpr int kPT = 8;          // tokens a block
constexpr int kPB = 32;         // keys a tile
constexpr int kKP = kD + 16;    // sK's row pitch in halves (spreads the banks; keeps 32-byte fragment rows)
constexpr size_t kPromptTcSmem = (size_t) kPB * kKP * 2 + (size_t) kPB * kD * 2 + (size_t) kPT * 16 * kPB * 4 +
                                 (size_t) kPT * 16 * kPB * 2;

__global__ void q16_scale_kernel(const float* __restrict__ q, size_t n, float scale, wh16* __restrict__ q16) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) q16[i] = to_wh16(q[i] * scale);
}

template <int KV>
__global__ void __launch_bounds__(256) attn_prompt_tc_kernel(const wh16* __restrict__ q16, const uint16_t* __restrict__ kc,
                                                             const uint16_t* __restrict__ vc, int n_head, int n_head_kv,
                                                             int64_t p0, int T, float* __restrict__ out) {
    namespace wm = q35wm;
    extern __shared__ __align__(128) unsigned char q35_tc_sm[];
    wh16* sK = (wh16*) q35_tc_sm;                     // [kPB][kKP]
    wh16* sV = sK + kPB * kKP;                         // [kPB][kD]
    float* sS = (float*) (sV + kPB * kD);              // [warp][16][kPB]
    wh16* sP = (wh16*) (sS + kPT * 16 * kPB);          // [warp][16][kPB]
    const int g = blockIdx.y, t0 = blockIdx.x * kPT, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nt = min(kPT, T - t0), t = t0 + warp;
    const bool active = warp < nt;
    const int64_t lim = p0 + t;                        // the warp's last key
    const int64_t kend = p0 + t0 + nt;                 // the block's keys: [0, kend)
    float* wS = sS + warp * 16 * kPB;
    wh16* wP = sP + warp * 16 * kPB;
    wm::fragment<wm::matrix_a, 16, 16, 16, wh16, wm::row_major> qf[kD / 16];
    if (active) {
        const wh16* qa = q16 + ((size_t) t * n_head + (size_t) g * 16) * kD;
#pragma unroll
        for (int k = 0; k < kD / 16; ++k) wm::load_matrix_sync(qf[k], qa + k * 16, kD);
    }
    const int r = lane >> 1, hf = lane & 1;            // the softmax: a row a lane pair, 16 keys a lane
    const auto load_tile = [&](int64_t kt, bool with_v) {
#pragma unroll
        for (int it = 0; it < kPB * (kD / 8) / 256; ++it) {
            const int idx = it * 256 + tid, row = idx / (kD / 8), col = idx % (kD / 8);
            const int64_t kp = kt + row;
            const uint4 z = make_uint4(0, 0, 0, 0);
            if constexpr (KV != 0) {
                const size_t ch = (size_t) kp * n_head_kv + g;
                *reinterpret_cast<uint4*>(sK + row * kKP + col * 8) = kp < kend ? kv_ld8h<kv_kf(KV)>(kc, ch, col) : z;
                if (with_v) *reinterpret_cast<uint4*>(sV + row * kD + col * 8) = kp < kend ? kv_ld8h<kv_vf(KV)>(vc, ch, col) : z;
            } else {
            const size_t off = ((size_t) kp * n_head_kv + g) * kD + col * 8;
            *reinterpret_cast<uint4*>(sK + row * kKP + col * 8) = kp < kend ? *reinterpret_cast<const uint4*>(kc + off) : z;
            if (with_v)
                *reinterpret_cast<uint4*>(sV + row * kD + col * 8) =
                    kp < kend ? *reinterpret_cast<const uint4*>(vc + off) : z;
            }
        }
    };
    const auto scores = [&] {   // S = Q K^T over the tile into wS [16][kPB]
#pragma unroll
        for (int n = 0; n < kPB / 16; ++n) {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < kD / 16; ++k) {
                wm::fragment<wm::matrix_b, 16, 16, 16, wh16, wm::col_major> b;
                wm::load_matrix_sync(b, sK + n * 16 * kKP + k * 16, kKP);
                wm::mma_sync(acc, qf[k], b, acc);
            }
            wm::store_matrix_sync(wS + n * 16, acc, kPB, wm::mem_row_major);
        }
    };
    // pass 1: each row's max and sum
    float m = -INFINITY, l = 0.0f;
    for (int64_t kt = 0; kt < kend; kt += kPB) {
        __syncthreads();
        load_tile(kt, false);
        __syncthreads();
        const bool on = active && kt <= lim;
        if (on) scores();
        __syncthreads();
        if (on) {
            float sv[16], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int64_t kp = kt + hf * 16 + j;
                sv[j] = kp <= lim ? wS[r * kPB + hf * 16 + j] : -INFINITY;
                mx = fmaxf(mx, sv[j]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float mn = fmaxf(m, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) sum += expf(sv[j] - mn);
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            l = (m == -INFINITY ? 0.0f : l * expf(m - mn)) + sum;
            m = mn;
        }
    }
    // pass 2: O = sum P V with P normalized
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    wm::fragment<wm::accumulator, 16, 16, 16, float> of[kD / 16];
#pragma unroll
    for (int n = 0; n < kD / 16; ++n) wm::fill_fragment(of[n], 0.0f);
    for (int64_t kt = 0; kt < kend; kt += kPB) {
        __syncthreads();
        load_tile(kt, true);
        __syncthreads();
        const bool on = active && kt <= lim;
        if (on) scores();
        __syncthreads();
        if (on) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int64_t kp = kt + hf * 16 + j;
                const float pv = kp <= lim ? expf(wS[r * kPB + hf * 16 + j] - m) * inv : 0.0f;
                wP[r * kPB + hf * 16 + j] = to_wh16(pv);
            }
        }
        __syncthreads();
        if (on) {
            wm::fragment<wm::matrix_a, 16, 16, 16, wh16, wm::row_major> pa[kPB / 16];
#pragma unroll
            for (int kk = 0; kk < kPB / 16; ++kk) wm::load_matrix_sync(pa[kk], wP + kk * 16, kPB);
#pragma unroll
            for (int n = 0; n < kD / 16; ++n)
#pragma unroll
                for (int kk = 0; kk < kPB / 16; ++kk) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, wh16, wm::row_major> vb;
                    wm::load_matrix_sync(vb, sV + kk * 16 * kD + n * 16, kD);
                    wm::mma_sync(of[n], pa[kk], vb, of[n]);
                }
        }
    }
    if (active) {
        float* op = out + ((size_t) t * n_head + (size_t) g * 16) * kD;
#pragma unroll
        for (int n = 0; n < kD / 16; ++n) wm::store_matrix_sync(op + n * 16, of[n], kD, wm::mem_row_major);
    }
}

// The tensor-core prompt attention for a group of G < 16 heads (Qwen3.8-27B: 6): a warp's 16 rows are 16 consecutive
// (token, head) rows of one KV head's group - q16 laid out group-major ([n_head_kv][T][G][kD], q16_scale_grp_kernel) so
// they sit kD apart - a block 8 warps = floor(128 / G) tokens.  The math is attn_prompt_tc_kernel's (two passes, FP16
// operands, F32 sums), each row with its own last key; the output through the warp's score tile (rows of different
// tokens are not kD apart in out).  grid (ceil(T / tokens a block), n_head_kv)
__global__ void q16_scale_grp_kernel(const float* __restrict__ q, int T, int n_head, int G, float scale,
                                     wh16* __restrict__ q16) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x, n = (size_t) T * n_head * kD;
    if (i >= n) return;
    const int d = (int) (i % kD), hh = (int) ((i / kD) % n_head);
    const size_t t = i / ((size_t) kD * n_head);
    const int g = hh / G, h = hh % G;
    q16[(((size_t) g * T + t) * G + h) * kD + d] = to_wh16(q[i] * scale);
}

template <int KV>
__global__ void __launch_bounds__(256) attn_prompt_tcg_kernel(const wh16* __restrict__ q16, const uint16_t* __restrict__ kc,
                                                              const uint16_t* __restrict__ vc, int n_head, int n_head_kv,
                                                              int G, int64_t p0, int T, float* __restrict__ out) {
    namespace wm = q35wm;
    extern __shared__ __align__(128) unsigned char q35_tc_sm[];
    wh16* sK = (wh16*) q35_tc_sm;                     // [kPB][kKP]
    wh16* sV = sK + kPB * kKP;                         // [kPB][kD]
    float* sS = (float*) (sV + kPB * kD);              // [warp][16][kPB]
    wh16* sP = (wh16*) (sS + kPT * 16 * kPB);          // [warp][16][kPB]
    const int TB = (kPT * 16) / G;                     // tokens a block
    const int g = blockIdx.y, t0 = blockIdx.x * TB, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nt = min(TB, T - t0), rows = nt * G, w0 = warp * 16;   // the block's valid rows, the warp's first
    const bool active = w0 < rows;
    const int64_t kend = p0 + t0 + nt;                 // the block's keys: [0, kend)
    const int r = lane >> 1, hf = lane & 1;            // the softmax: a row a lane pair, 16 keys a lane
    const int myrow = w0 + r;
    const int64_t lim = p0 + t0 + (myrow < rows ? myrow / G : 0);   // this row's last key (a padding row: the first)
    const int64_t wlim = p0 + t0 + (min(w0 + 15, rows - 1)) / G;    // the warp's last key over its rows
    float* wS = sS + warp * 16 * kPB;
    wh16* wP = sP + warp * 16 * kPB;
    wm::fragment<wm::matrix_a, 16, 16, 16, wh16, wm::row_major> qf[kD / 16];
    if (active) {
        // (rows past the block's read the next block's or the pad after the buffer: discarded)
        const wh16* qa = q16 + (((size_t) g * T + t0) * G + w0) * kD;
#pragma unroll
        for (int k = 0; k < kD / 16; ++k) wm::load_matrix_sync(qf[k], qa + k * 16, kD);
    }
    const auto load_tile = [&](int64_t kt, bool with_v) {
#pragma unroll
        for (int it = 0; it < kPB * (kD / 8) / 256; ++it) {
            const int idx = it * 256 + tid, row = idx / (kD / 8), col = idx % (kD / 8);
            const int64_t kp = kt + row;
            const uint4 z = make_uint4(0, 0, 0, 0);
            if constexpr (KV != 0) {
                const size_t ch = (size_t) kp * n_head_kv + g;
                *reinterpret_cast<uint4*>(sK + row * kKP + col * 8) = kp < kend ? kv_ld8h<kv_kf(KV)>(kc, ch, col) : z;
                if (with_v) *reinterpret_cast<uint4*>(sV + row * kD + col * 8) = kp < kend ? kv_ld8h<kv_vf(KV)>(vc, ch, col) : z;
            } else {
                const size_t off = ((size_t) kp * n_head_kv + g) * kD + col * 8;
                *reinterpret_cast<uint4*>(sK + row * kKP + col * 8) = kp < kend ? *reinterpret_cast<const uint4*>(kc + off) : z;
                if (with_v)
                    *reinterpret_cast<uint4*>(sV + row * kD + col * 8) =
                        kp < kend ? *reinterpret_cast<const uint4*>(vc + off) : z;
            }
        }
    };
    const auto scores = [&] {
#pragma unroll
        for (int n = 0; n < kPB / 16; ++n) {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < kD / 16; ++k) {
                wm::fragment<wm::matrix_b, 16, 16, 16, wh16, wm::col_major> b;
                wm::load_matrix_sync(b, sK + n * 16 * kKP + k * 16, kKP);
                wm::mma_sync(acc, qf[k], b, acc);
            }
            wm::store_matrix_sync(wS + n * 16, acc, kPB, wm::mem_row_major);
        }
    };
    float m = -INFINITY, l = 0.0f;
    for (int64_t kt = 0; kt < kend; kt += kPB) {
        __syncthreads();
        load_tile(kt, false);
        __syncthreads();
        const bool on = active && kt <= wlim;
        if (on) scores();
        __syncthreads();
        if (on) {   // (every lane of the warp: the shuffles; a row past its last key keeps its m / l)
            const bool row_on = kt <= lim;
            float sv[16], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int64_t kp = kt + hf * 16 + j;
                sv[j] = kp <= lim ? wS[r * kPB + hf * 16 + j] : -INFINITY;
                mx = fmaxf(mx, sv[j]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const float mn = fmaxf(m, mx);
            float sum = 0.0f;
            if (row_on) {
#pragma unroll
                for (int j = 0; j < 16; ++j) sum += expf(sv[j] - mn);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            if (row_on) {
                l = (m == -INFINITY ? 0.0f : l * expf(m - mn)) + sum;
                m = mn;
            }
        }
    }
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    wm::fragment<wm::accumulator, 16, 16, 16, float> of[kD / 16];
#pragma unroll
    for (int n = 0; n < kD / 16; ++n) wm::fill_fragment(of[n], 0.0f);
    for (int64_t kt = 0; kt < kend; kt += kPB) {
        __syncthreads();
        load_tile(kt, true);
        __syncthreads();
        const bool on = active && kt <= wlim;
        if (on) scores();
        __syncthreads();
        if (on) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int64_t kp = kt + hf * 16 + j;
                const float pv = kp <= lim ? expf(wS[r * kPB + hf * 16 + j] - m) * inv : 0.0f;
                wP[r * kPB + hf * 16 + j] = to_wh16(pv);
            }
        }
        __syncthreads();
        if (on) {
            wm::fragment<wm::matrix_a, 16, 16, 16, wh16, wm::row_major> pa[kPB / 16];
#pragma unroll
            for (int kk = 0; kk < kPB / 16; ++kk) wm::load_matrix_sync(pa[kk], wP + kk * 16, kPB);
#pragma unroll
            for (int n = 0; n < kD / 16; ++n)
#pragma unroll
                for (int kk = 0; kk < kPB / 16; ++kk) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, wh16, wm::row_major> vb;
                    wm::load_matrix_sync(vb, sV + kk * 16 * kD + n * 16, kD);
                    wm::mma_sync(of[n], pa[kk], vb, of[n]);
                }
        }
    }
    if (active) {
        // a 16 x 16 tile at a time through the warp's score tile, then each valid row to its (token, head)
#pragma unroll 1
        for (int n = 0; n < kD / 16; ++n) {
            __syncwarp();
            wm::store_matrix_sync(wS, of[n], 16, wm::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int rr = w0 + e / 16;
                if (rr < rows) {
                    const int tt = t0 + rr / G, h = rr % G;
                    out[((size_t) tt * n_head + (size_t) g * G + h) * kD + n * 16 + (e % 16)] = wS[e];
                }
            }
        }
    }
}

// a verify window's attention (T <= 8 rows): attn_prompt_kernel's block (4 queries x one KV head's group) over one
// chunk of kWinChunk key positions, its partials (max, sum, the unnormalized accumulator) into part
// [row][head][chunk] for attn_merge_kernel - the window's few rows alone gave attn_prompt 1-4 blocks, each walking
// every cached position.  grid (ceil(T / 4), n_head_kv, n_chunks)
constexpr int kWinChunk = 128;
template <int HW, int KV>
__global__ void __launch_bounds__(256) attn_window_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                                          const uint16_t* __restrict__ vc, int n_head, int n_head_kv,
                                                          int64_t p0, int T, float scale, float* __restrict__ part,
                                                          int n_chunks) {
    constexpr int QB = 4;
    const int g = blockIdx.y, t0 = blockIdx.x * QB, c = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int G = n_head / n_head_kv, h0 = g * G + warp * HW;
    if (warp * HW >= G) return;   // (a group of fewer than 8 HW heads: Qwen3.8-27B's 6 on HW 1; no block sync)
    const int nq = min(QB, T - t0);
    float qr[QB][HW][8], acc[QB][HW][8], m[QB][HW], l[QB][HW];
#pragma unroll
    for (int qi = 0; qi < QB; ++qi)
#pragma unroll
        for (int hi = 0; hi < HW; ++hi) {
            const float* qp = q + ((size_t) (t0 + (qi < nq ? qi : 0)) * n_head + h0 + hi) * kD + lane * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                qr[qi][hi][e] = qp[e] * scale;
                acc[qi][hi][e] = 0.0f;
            }
            m[qi][hi] = -INFINITY;
            l[qi][hi] = 0.0f;
        }
    const int64_t k0 = (int64_t) c * kWinChunk, k1 = min(k0 + kWinChunk, p0 + t0 + nq);
    for (int64_t kp = k0; kp < k1; ++kp) {
        float kf[8], vf[8];
        if constexpr (KV != 0) {
            kv_ld8<kv_kf(KV)>(kc, (size_t) kp * n_head_kv + g, lane, kf);
            kv_ld8<kv_vf(KV)>(vc, (size_t) kp * n_head_kv + g, lane, vf);
        } else {
            const size_t row = ((size_t) kp * n_head_kv + g) * kD + lane * 8;
            unpack8(*reinterpret_cast<const uint4*>(kc + row), kf);
            unpack8(*reinterpret_cast<const uint4*>(vc + row), vf);
        }
#pragma unroll
        for (int hi = 0; hi < HW; ++hi)
#pragma unroll
            for (int qi = 0; qi < QB; ++qi) {
                float sdot = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) sdot += qr[qi][hi][e] * kf[e];
                sdot = warp_sum(sdot);
                if (qi < nq && kp <= p0 + t0 + qi) {   // (warp-uniform)
                    const float mn = fmaxf(m[qi][hi], sdot);
                    const float corr = expf(m[qi][hi] - mn), pe = expf(sdot - mn);
                    l[qi][hi] = l[qi][hi] * corr + pe;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[qi][hi][e] = acc[qi][hi][e] * corr + pe * vf[e];
                    m[qi][hi] = mn;
                }
            }
    }
#pragma unroll
    for (int qi = 0; qi < QB; ++qi) {
        if (qi >= nq) break;
#pragma unroll
        for (int hi = 0; hi < HW; ++hi) {
            float* op = part + (((size_t) (t0 + qi) * n_head + h0 + hi) * n_chunks + c) * (kD + 2);
#pragma unroll
            for (int e = 0; e < 8; ++e) op[lane * 8 + e] = acc[qi][hi][e];
            if (lane == 0) {
                op[kD] = m[qi][hi];
                op[kD + 1] = l[qi][hi];
            }
        }
    }
}
// the decode / verify-window attention over one chunk of keys, its partials into part [row][head][chunk] for
// attn_merge_kernel: a block takes RB rows x one KV head's group of G heads (RB * G = 8 * PW query-head pairs), a warp
// PW pairs, a lane 8 dims of each pair's q.  The keys go 8 at a time: a lane's 8 partial dots are summed over the warp
// in one transposed butterfly (9 shuffles for 8 keys, not 5 a key), and the softmax runs per tile of 32 keys (one max
// and one rescale a tile, not one a key); the tile's probabilities pass through shared memory to the P.V sums.
// grid (ceil(T / RB), n_head_kv, n_chunks)
// SEL: row r's keys are its own cells ids[r * ld .. + steps[r * 4 + 3]) (a QSA step record a row; one row a block: RB 1),
// read in place - the same bits as over gather_rows' copy
template <int PW, int KV, bool SEL = false>
__global__ void __launch_bounds__(256) attn_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                                         const uint16_t* __restrict__ vc, int n_head, int n_head_kv,
                                                         int64_t p0, int T, float scale, float* __restrict__ part,
                                                         int n_chunks, int chunk, const int32_t* __restrict__ ids,
                                                         int ld_ids, const int32_t* __restrict__ steps) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ __align__(16) float sp[8][PW][32];
    __shared__ __align__(16) uint4 sk[32][kD / 8], sv[32][kD / 8];   // the tile's K / V rows (one KV head), FP16
    const int g = blockIdx.y, c = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int G = n_head / n_head_kv, RB = 8 * PW / G, r0 = blockIdx.x * RB, nr = min(RB, T - r0);
    const int64_t kend = SEL ? (int64_t) steps[(size_t) r0 * 4 + 3] : p0 + r0 + nr;   // (the block's keys)
    if constexpr (SEL) ids += (size_t) r0 * ld_ids;
    float qr[PW][8], acc[PW][8], m[PW], l[PW];
    int64_t lim[PW];   // a pair's last key (its row's position); -1: no pair
#pragma unroll
    for (int j = 0; j < PW; ++j) {
        const int pi = warp * PW + j, r = pi / G, h = g * G + pi % G;
        const bool ok = r < nr;
        lim[j] = !ok ? -1 : SEL ? kend - 1 : p0 + r0 + r;
        const float* qp = q + ((size_t) (r0 + (ok ? r : 0)) * n_head + h) * kD + lane * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            qr[j][e] = ok ? qp[e] * scale : 0.0f;
            acc[j][e] = 0.0f;
        }
        m[j] = -INFINITY;
        l[j] = 0.0f;
    }
    // the key a lane holds after the butterfly: lane bits 4, 3, 2 (bits 1, 0 hold copies)
    const int kk = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
    const int64_t k0 = (int64_t) c * chunk, k1 = min(k0 + chunk, kend);
    for (int64_t kt = k0; kt < k1; kt += 32) {
        const int nk = (int) min((int64_t) 32, k1 - kt);
#pragma unroll
        for (int it = 0; it < 4; ++it) {   // 32 rows x 32 uint4 each for K and V, 256 threads
            const int idx = it * 256 + threadIdx.x, row = idx >> 5, col = idx & 31;
            const uint4 z = make_uint4(0, 0, 0, 0);
            int64_t cell = kt + row;
            if constexpr (SEL) cell = row < nk ? ids[cell] : 0;
            if constexpr (KV != 0) {
                const size_t ch = (size_t) cell * n_head_kv + g;
                sk[row][col] = row < nk ? kv_ld8h<kv_kf(KV)>(kc, ch, col) : z;
                sv[row][col] = row < nk ? kv_ld8h<kv_vf(KV)>(vc, ch, col) : z;
            } else {
            const size_t off = ((size_t) cell * n_head_kv + g) * kD + col * 8;
            sk[row][col] = row < nk ? *reinterpret_cast<const uint4*>(kc + off) : z;
            sv[row][col] = row < nk ? *reinterpret_cast<const uint4*>(vc + off) : z;
            }
        }
        __syncthreads();
        float sc[PW][4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            float v[PW][8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float kf[8];
                unpack8(sk[sub * 8 + i][lane], kf);
#pragma unroll
                for (int j = 0; j < PW; ++j) {
                    float d = 0.0f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) d += qr[j][e] * kf[e];
                    v[j][i] = d;
                }
            }
            // butterfly: 8 values over 32 lanes -> lane holds key kk's sum
            const bool b4 = lane & 16, b3 = lane & 8, b2 = lane & 4;
#pragma unroll
            for (int j = 0; j < PW; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float send = b4 ? v[j][i] : v[j][i + 4], keep = b4 ? v[j][i + 4] : v[j][i];
                    v[j][i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float send = b3 ? v[j][i] : v[j][i + 2], keep = b3 ? v[j][i + 2] : v[j][i];
                    v[j][i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
                }
                {
                    const float send = b2 ? v[j][0] : v[j][1], keep = b2 ? v[j][1] : v[j][0];
                    v[j][0] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
                }
                float t = v[j][0];
                t += __shfl_xor_sync(0xffffffffu, t, 2);
                t += __shfl_xor_sync(0xffffffffu, t, 1);
                const int64_t kp = kt + sub * 8 + kk;
                sc[j][sub] = (kp < k1 && kp <= lim[j]) ? t : -INFINITY;
            }
        }
        // the tile's softmax, a pair at a time (the 8 key-lanes of a quad-group hold distinct keys: reduce over bits 4..2)
#pragma unroll
        for (int j = 0; j < PW; ++j) {
            float mx = fmaxf(fmaxf(sc[j][0], sc[j][1]), fmaxf(sc[j][2], sc[j][3]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            const float mn = fmaxf(m[j], mx);
            float ps = 0.0f, pr[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                pr[sub] = mn == -INFINITY ? 0.0f : expf(sc[j][sub] - mn);
                ps += pr[sub];
            }
            ps += __shfl_xor_sync(0xffffffffu, ps, 16);
            ps += __shfl_xor_sync(0xffffffffu, ps, 8);
            ps += __shfl_xor_sync(0xffffffffu, ps, 4);
            const float corr = m[j] == -INFINITY ? 0.0f : expf(m[j] - mn);
            l[j] = l[j] * corr + ps;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[j][e] *= corr;
            m[j] = mn;
            if ((lane & 3) == 0) {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) sp[warp][j][sub * 8 + kk] = pr[sub];
            }
        }
        __syncthreads();
        for (int i4 = 0; i4 < nk; i4 += 4) {
            float vf[4][8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                unpack8(sv[i4 + i][lane], vf[i]);
            }
#pragma unroll
            for (int j = 0; j < PW; ++j) {
                const float4 p4 = *reinterpret_cast<const float4*>(&sp[warp][j][i4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[j][e] += pv[i] * vf[i][e];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PW; ++j) {
        if (lim[j] < 0) continue;
        const int pi = warp * PW + j, r = pi / G, h = g * G + pi % G;
        float* op = part + (((size_t) (r0 + r) * n_head + h) * n_chunks + c) * (kD + 2);
#pragma unroll
        for (int e = 0; e < 8; ++e) op[lane * 8 + e] = acc[j][e];
        if (lane == 0) {
            op[kD] = m[j];
            op[kD + 1] = l[j];
        }
    }
}
__global__ void attn_gate_rows_kernel(float* __restrict__ o, const float* __restrict__ qf, int n_head) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    o[((size_t) t * n_head + h) * kD + d] *= sigmoid_f(qf[((size_t) t * n_head + h) * 2 * kD + kD + d]);
}
// out[0] = exp(l[tok] - max) / sum exp(l - max): one block of 256
__global__ void __launch_bounds__(256) top_prob_kernel(const float* __restrict__ l, int n, const int* __restrict__ tok,
                                                       float* __restrict__ out) {
    __shared__ float sred[8];
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 256) m = fmaxf(m, l[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) sred[threadIdx.x >> 5] = m;
    __syncthreads();
    m = sred[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, sred[w]);
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) sum += expf(l[i] - m);
    sum = block_sum256(sum, sred);
    // (a token outside the vocabulary - the argmax's "no pick" when every logit is NaN: probability 0, the chain stops)
    if (threadIdx.x == 0) out[0] = tok[0] >= 0 && tok[0] < n ? expf(l[tok[0]] - m) / sum : 0.0f;
}
// top_prob_kernel's sum with the max given (mx: argmax_cols' picked value - the largest non-NaN logit, as the fmaxf
// reduction gives; a signed zero there changes no l - m) over 8 blocks: block w does the old block's warp w - lane j's
// partial sum of exp(l[i] - m), i = 32 w + j, + 256, .. in that order, then warp_sum - with the block's 8 warps
// computing the exps of a chunk of 128 steps into shared memory and warp 0 adding them in order; the last block to
// finish (a ticket) takes block_sum256's second stage over the 8 warp sums.  The same bits as top_prob_kernel
__global__ void __launch_bounds__(256) top_prob_m_kernel(const float* __restrict__ l, int n, const int* __restrict__ tok,
                                                         const float* __restrict__ mx, float* __restrict__ out,
                                                         float* __restrict__ part, unsigned int* __restrict__ ticket) {
    constexpr int kSteps = 128, kPer = kSteps * 32 / 256;   // (a chunk's steps; each thread's exps a chunk)
    __shared__ float es[kSteps * 32];
    __shared__ bool last;
    const int lane = threadIdx.x & 31, w = blockIdx.x, base = 32 * w;
    const float m = *mx;
    float sum = 0.0f;
    for (int k0 = 0; base + 256 * k0 < n; k0 += kSteps) {
#pragma unroll
        for (int q = 0; q < kPer; ++q) {
            const int idx = threadIdx.x + 256 * q, kk = idx >> 5, i = base + (idx & 31) + 256 * (k0 + kk);
            es[idx] = i < n ? expf(l[i] - m) : 0.0f;
        }
        __syncthreads();
        if (threadIdx.x < 32)
#pragma unroll 16
            for (int kk = 0; kk < kSteps; ++kk)
                if (base + lane + 256 * (k0 + kk) < n) sum += es[kk * 32 + lane];
        __syncthreads();
    }
    if (threadIdx.x >= 32) return;
    sum = warp_sum(sum);
    if (lane == 0) {
        part[w] = sum;
        __threadfence();
        last = atomicAdd(ticket, 1u) == gridDim.x - 1;
    }
    __syncwarp();
    if (!last) return;
    __threadfence();
    float t = lane < 8 ? ((const volatile float*) part)[lane] : 0.0f;
    t = warp_sum(t);
    if (lane == 0) {
        out[0] = tok[0] >= 0 && tok[0] < n ? expf(l[tok[0]] - m) / t : 0.0f;
        *ticket = 0u;
    }
}
// ffn[t] *= sigmoid(x[t] . w): a block a row
__global__ void __launch_bounds__(256) shexp_gate_rows_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                              float* __restrict__ ffn, int n) {
    __shared__ float sred[8];
    const int t = blockIdx.x;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n; i += 256) dot += x[(size_t) t * n + i] * w[i];
    dot = block_sum256(dot, sred);
    const float gs = sigmoid_f(dot);
    for (int i = threadIdx.x; i < n; i += 256) ffn[(size_t) t * n + i] *= gs;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "qwen35 %s: %s\n", what, cudaGetErrorString(e));
}
// qwen4exp (Qwen3.8-Flash-Next) hyper-connections - llama.cpp's src/models/qwen4exp.cpp build_hc_mix /
// build_hc_combine: the residual is hc streams [hc][n_embd] a row, no norm tensors (the mixer is the norm)
// block (c, t): row t's stream c - first R[c] += out * 2 sigmoid(inject[c] / hc) (the last block's combine, comb the
// identity; out == nullptr: none), then xn[c] = rms(R[c]) * gamma[c]
__global__ void __launch_bounds__(256) hc4_combine_norm_kernel(float* __restrict__ R, const float* __restrict__ out,
                                                               const float* __restrict__ inject,
                                                               const float* __restrict__ gamma, float eps, int n_embd,
                                                               int hc, int inj_stride, float* __restrict__ xn,
                                                               Q81* __restrict__ xq) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ float sh[8];
    const int c = blockIdx.x, t = blockIdx.y;
    float* r = R + ((size_t) t * hc + c) * n_embd;
    float ss = 0.0f;
    if (out != nullptr) {
        const float* o = out + (size_t) t * n_embd;
        const float w = 2.0f * sigmoid_f(inject[(size_t) t * inj_stride + c] / (float) hc);
        for (int e = threadIdx.x; e < n_embd; e += 256) {
            const float v = r[e] + o[e] * w;
            r[e] = v;
            ss += v * v;
        }
    } else {
        for (int e = threadIdx.x; e < n_embd; e += 256) ss += r[e] * r[e];
    }
    const float sc = rsqrtf(block_sum256(ss, sh) / (float) n_embd + eps);
    float* x = xn + ((size_t) t * hc + c) * n_embd;
    const float* gm = gamma + (size_t) c * n_embd;
    const size_t q0 = ((size_t) t * hc + c) * n_embd;
    for (int e = threadIdx.x; e < n_embd; e += 256) {
        const float v = r[e] * sc * gm[e];
        x[e] = v;
        if (xq != nullptr) q81_store_warp(v, xq + (q0 + e) / 32, threadIdx.x & 31);   // (n_embd % 256 == 0)
    }
}
#if defined(STRATA_USE_HIP)
// the AMD path (STRATA_HIP_PATH bit 4): hc4_combine_norm_kernel with 1024 threads a stream (n_embd a multiple of 256
// up to 2048) - the combine and the normed row 2 elements a thread, the values through shared memory, and the norm's
// partial sums as before: thread j < 256 adds the values j, j + 256, .. in that order, then block_sum256.  The same
// bits; 256 threads left 8 dependent loads a thread on 4 CUs (7.5 us a mix on gfx1201, ~80 a token)
__global__ void __launch_bounds__(1024) hc4_combine_norm_w_kernel(float* __restrict__ R, const float* __restrict__ out,
                                                                  const float* __restrict__ inject,
                                                                  const float* __restrict__ gamma, float eps, int n_embd,
                                                                  int hc, int inj_stride, float* __restrict__ xn,
                                                                  Q81* __restrict__ xq) {
    __shared__ float sv[2048];
    __shared__ float sh[32];   // (block_sum256's: waves 8.. write their unused slots)
    const int c = blockIdx.x, t = blockIdx.y;
    float* r = R + ((size_t) t * hc + c) * n_embd;
    if (out != nullptr) {
        const float* o = out + (size_t) t * n_embd;
        const float w = 2.0f * sigmoid_f(inject[(size_t) t * inj_stride + c] / (float) hc);
        for (int e = threadIdx.x; e < n_embd; e += 1024) {
            const float v = r[e] + o[e] * w;
            r[e] = v;
            sv[e] = v;
        }
    } else {
        for (int e = threadIdx.x; e < n_embd; e += 1024) sv[e] = r[e];
    }
    __syncthreads();
    float ss = 0.0f;
    if (threadIdx.x < 256)
        for (int e = threadIdx.x; e < n_embd; e += 256) {
            const float u = sv[e];
            ss += u * u;
        }
    const float sc = rsqrtf(block_sum256(ss, sh) / (float) n_embd + eps);
    float* x = xn + ((size_t) t * hc + c) * n_embd;
    const float* gm = gamma + (size_t) c * n_embd;
    const size_t q0 = ((size_t) t * hc + c) * n_embd;
    for (int e = threadIdx.x; e < n_embd; e += 1024) {
        const float v = sv[e] * sc * gm[e];
        x[e] = v;
        if (xq != nullptr) q81_store_warp(v, xq + (q0 + e) / 32, threadIdx.x & 31);
    }
}
#endif
#if !defined(STRATA_USE_HIP)
// hc4_combine_norm_kernel with a stream's n_embd over a cluster of NB = n_embd / 256 blocks: block rank b's thread j
// holds element j + 256 b (the old thread j's b-th) - its gamma loaded before the PDL wait (a weight), its combine
// written back - and the norm's partial sums run as before: thread j adds the NB values j, j + 256, .. in that order
// (read through distributed shared memory), then block_sum256 - every block of the cluster the same sum.  4 blocks a
// row left the decode's ~80 mixes a token on 4 SMs, 8 dependent loads a thread.  The same bits
__global__ void __launch_bounds__(256) hc4_combine_norm_cl_kernel(float* __restrict__ R, const float* __restrict__ out,
                                                                  const float* __restrict__ inject,
                                                                  const float* __restrict__ gamma, float eps, int n_embd,
                                                                  int hc, int inj_stride, float* __restrict__ xn,
                                                                  Q81* __restrict__ xq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900   // (clusters: sm_90+; the launcher only picks it there)
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    const int nb = n_embd / 256, b = (int) cl.block_rank(), c = blockIdx.x / nb, t = blockIdx.y;
    const int e = threadIdx.x + 256 * b;
    const float gm = gamma[(size_t) c * n_embd + e];
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any read of what an earlier kernel writes)
    __shared__ float sv[256];
    __shared__ float sh[8];
    float* r = R + ((size_t) t * hc + c) * n_embd;
    float v;
    if (out != nullptr) {
        const float w = 2.0f * sigmoid_f(inject[(size_t) t * inj_stride + c] / (float) hc);
        v = r[e] + out[(size_t) t * n_embd + e] * w;
        r[e] = v;
    } else {
        v = r[e];
    }
    sv[threadIdx.x] = v;
    cl.sync();
    float ss = 0.0f;
    for (int q = 0; q < nb; ++q) {
        const float u = cl.map_shared_rank(sv, (unsigned) q)[threadIdx.x];
        ss += u * u;
    }
    const float sc = rsqrtf(block_sum256(ss, sh) / (float) n_embd + eps);
    const size_t q0 = ((size_t) t * hc + c) * n_embd;
    const float x = v * sc * gm;
    xn[q0 + e] = x;
    if (xq != nullptr) q81_store_warp(x, xq + (q0 + e) / 32, threadIdx.x & 31);
    cl.sync();   // (the other blocks' reads of sv done before this block leaves)
#endif
}
#endif
// a quantized cache (KF / VF): row j's KV heads decoded to FP16 rows (kv_ld8h), 8 dims a thread; row: n_head_kv * kD
template <int KF, int VF>
__global__ void gather_rows_q_kernel(const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                                     const int32_t* __restrict__ ids, int row, uint16_t* __restrict__ ks,
                                     uint16_t* __restrict__ vs) {
    const int nkv = row / kD;
    const size_t dst = (size_t) blockIdx.x * row;
    for (int i = threadIdx.x; i < nkv * (kD / 8); i += blockDim.x) {
        const int g = i / (kD / 8), col = i % (kD / 8);
        const size_t ch = (size_t) ids[blockIdx.x] * nkv + g;
        *(uint4*) (ks + dst + (size_t) g * kD + col * 8) = kv_ld8h<KF>(kc, ch, col);
        *(uint4*) (vs + dst + (size_t) g * kD + col * 8) = kv_ld8h<VF>(vc, ch, col);
    }
}
// ks[j] = kc[ids[j]], vs[j] = vc[ids[j]]: a block a row, 8 bytes a thread
__global__ void gather_rows_kernel(const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                                   const int32_t* __restrict__ ids, int row, uint16_t* __restrict__ ks,
                                   uint16_t* __restrict__ vs) {
    const size_t src = (size_t) ids[blockIdx.x] * row, dst = (size_t) blockIdx.x * row;
    for (int i = threadIdx.x * 4; i < row; i += blockDim.x * 4) {
        *(uint2*) (ks + dst + i) = *(const uint2*) (kc + src + i);
        *(uint2*) (vs + dst + i) = *(const uint2*) (vc + src + i);
    }
}
// lo[i] = silu(lo[i] * a)
__global__ void silu_scale_kernel(float* __restrict__ x, int n, float a, Q81* __restrict__ xq) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {   // (with xq: n % 32 == 0, whole warps)
        const float v = x[i] * a;
        const float y = v / (1.0f + expf(-v));
        x[i] = y;
        if (xq != nullptr) q81_store_warp(y, xq + i / 32, threadIdx.x & 31);
    }
}
// mixed[t][e] = (1 / hc) sum_c xn[t][c][e] sigmoid(gate[t][c][e])
__global__ void hc4_mix_kernel(const float* __restrict__ xn, const float* __restrict__ gate, int n_embd, int hc,
                               float* __restrict__ mixed, Q81* __restrict__ xq) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= n_embd) return;   // (with xq: n_embd % 32 == 0, whole warps)
    const size_t b = (size_t) t * hc * n_embd + e;
    float m = 0.0f;
    for (int c = 0; c < hc; ++c) m += xn[b + (size_t) c * n_embd] * sigmoid_f(gate[b + (size_t) c * n_embd]);
    m = m / (float) hc;
    mixed[(size_t) t * n_embd + e] = m;
    if (xq != nullptr) q81_store_warp(m, xq + ((size_t) t * n_embd + e) / 32, threadIdx.x & 31);
}
// the prompt's pair (hc4_combine_norm16 / hc4_mix16): the normed streams go out as FP16 only - what the low rank's GEMMs
// read - and the mix reads them back, so a row's 8K values are written once, in half the bytes, not as FP32 and again as
// FP16; the mix writes x's FP16 beside x
__global__ void __launch_bounds__(256) hc4_combine_norm16_kernel(float* __restrict__ R, const float* __restrict__ out,
                                                               const float* __restrict__ inject,
                                                               const float* __restrict__ gamma, float eps, int n_embd,
                                                               int hc, int inj_stride, uint16_t* __restrict__ xn) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    __shared__ float sh[8];
    const int c = blockIdx.x, t = blockIdx.y;
    float* r = R + ((size_t) t * hc + c) * n_embd;
    float ss = 0.0f;
    if (out != nullptr) {
        const float* o = out + (size_t) t * n_embd;
        const float w = 2.0f * sigmoid_f(inject[(size_t) t * inj_stride + c] / (float) hc);
        for (int e = threadIdx.x; e < n_embd; e += 256) {
            const float v = r[e] + o[e] * w;
            r[e] = v;
            ss += v * v;
        }
    } else {
        for (int e = threadIdx.x; e < n_embd; e += 256) ss += r[e] * r[e];
    }
    const float sc = rsqrtf(block_sum256(ss, sh) / (float) n_embd + eps);
    uint16_t* x = xn + ((size_t) t * hc + c) * n_embd;
    const float* gm = gamma + (size_t) c * n_embd;
    for (int e = threadIdx.x; e < n_embd; e += 256) {
        x[e] = f2h(r[e] * sc * gm[e]);
    }
}
__global__ void hc4_mix16_kernel(const uint16_t* __restrict__ xn, const float* __restrict__ gate, int n_embd, int hc,
                               float* __restrict__ mixed, uint16_t* __restrict__ mixed16) {
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any global access)
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= n_embd) return;
    const size_t b = (size_t) t * hc * n_embd + e;
    float m = 0.0f;
    for (int c = 0; c < hc; ++c) m += h2f(xn[b + (size_t) c * n_embd]) * sigmoid_f(gate[b + (size_t) c * n_embd]);
    m = m / (float) hc;
    mixed[(size_t) t * n_embd + e] = m;
    mixed16[(size_t) t * n_embd + e] = f2h(m);
}
// ---- qwen4exp's hyper-connection mix in two launches (hc4_fused): the arithmetic of hc4_combine_norm_kernel,
// glm_fast's BF16 row dot (row_dot_bf16 / mv_kernel: a warp a row, 8 weights a lane a step, then the warp's sum),
// silu_scale_kernel and hc4_mix_kernel, expression for expression - the outputs are the same bits
constexpr int kHcMaxHE = 10240;
__device__ __forceinline__ float hc_bf16_dot8(const uint4 w, const float4 a, const float4 b) {
    return __uint_as_float(w.x << 16) * a.x + __uint_as_float(w.x & 0xffff0000u) * a.y +
           __uint_as_float(w.y << 16) * a.z + __uint_as_float(w.y & 0xffff0000u) * a.w +
           __uint_as_float(w.z << 16) * b.x + __uint_as_float(w.z & 0xffff0000u) * b.y +
           __uint_as_float(w.w << 16) * b.z + __uint_as_float(w.w & 0xffff0000u) * b.w;
}
// Q8_0 (the UD 3.1 packs' hc down / up): glm_fast's dot_q8_0 against a q8_1 activation, expression for expression
// (row: the weight row, 34-byte blocks; x: the activation's q8_1 blocks; call k = block kbx's ints iqs, iqs + 1)
__device__ __forceinline__ int hc_int_b2(const uint8_t* x, int i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
__device__ __forceinline__ float hc_q8_0_dot(const uint8_t* row, const Q81* x, int kbx, int iqs) {
    const uint8_t* b = row + (size_t) kbx * 34;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = hc_int_b2(b + 2, iqs + i);
        const int u = ((const int*) x[kbx].qs)[iqs + i];
        sumi = __dp4a(v, u, sumi);
    }
    return __half2float(*(const __half*) b) * __low2float(x[kbx].ds) * float(sumi);
}
// a warp's share of [w, w + bytes) into L2 (glm_fast's mv_prefetch_l2): weights only, so before STRATA_PDL_ENTRY
__device__ __forceinline__ void hc_prefetch_l2(const void* w, size_t bytes, int lane) {
#if defined(__CUDA_ARCH__) && !defined(STRATA_USE_HIP)
    const char* c = (const char*) w;
    for (size_t o = (size_t) lane * 128; o < bytes; o += (size_t) 32 * 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(c + o));
#else
    (void) w; (void) bytes; (void) lane;
#endif
}
// a: block b - the hc streams' combine (R + out * 2 sigmoid(inj_prev / hc), not written back) and grouped norm into
// shared memory (each stream as hc4_combine_norm_kernel's block: 256 threads, the same partial sums), then its 8 warps'
// rows of down (lr rows) and inject (hc rows after them): y = the row's dot + 0 (mv's alpha 1, no bias)
__global__ void __launch_bounds__(256) hc4_fused_a_kernel(const float* __restrict__ R, const float* __restrict__ out,
                                                          const float* __restrict__ inj_prev,
                                                          const float* __restrict__ gamma, float eps, int n_embd,
                                                          int hc, const uint16_t* __restrict__ down, int lr,
                                                          const void* __restrict__ inject, bool inj_f32,
                                                          float* __restrict__ lo, float* __restrict__ inj_out,
                                                          float* __restrict__ sc_out, int inj_stride) {
    // (the weights: nothing an earlier kernel writes - on their way before the PDL wait: this warp's row into L2, the
    // norm's gamma into registers)
    constexpr int kNe = kHcMaxHE / 4 / 256;   // (a thread's elements a stream, at most: unrolled, the loads in flight)
    if (gridDim.y <= 2) {   // (a wider window's columns already share the rows: 27.5 -> 30.2 us a 5-column mix with it)
        const int prow = blockIdx.x * 8 + (threadIdx.x >> 5), pin = hc * n_embd;
        if (prow < lr) hc_prefetch_l2(down + (size_t) prow * pin, (size_t) pin * 2, threadIdx.x & 31);
        else if (inject != nullptr && prow < lr + hc)
            hc_prefetch_l2((const char*) inject + (size_t) (prow - lr) * pin * (inj_f32 ? 4 : 2), (size_t) pin * (inj_f32 ? 4 : 2),
                           threadIdx.x & 31);
    }
    float gm[kNe][4];
#pragma unroll
    for (int ie = 0; ie < kNe; ++ie)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int e = threadIdx.x + 256 * ie;
            gm[ie][c] = e < n_embd ? gamma[(size_t) c * n_embd + e] : 0.0f;
        }
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any read of what an earlier kernel writes)
    __shared__ __align__(16) float xs[kHcMaxHE];
    {   // column blockIdx.y of a window (hc4_fused_cols; the token path's grid has one row)
        const int t = blockIdx.y;
        R += (size_t) t * hc * n_embd;
        if (out != nullptr) out += (size_t) t * n_embd;
        inj_prev += (size_t) t * inj_stride;
        lo += (size_t) t * lr;
        if (inj_out != nullptr) inj_out += (size_t) t * hc;
        sc_out += (size_t) t * 4;
    }
    __shared__ float sh[4][8];
    __shared__ float scs[4];
    // the four streams at once (hc == 4): each thread's partial sum of a stream runs over the same elements in the same
    // order as hc4_combine_norm_kernel's thread, and the four block sums take block_sum256's tree - two barriers
    // instead of eight, and the four streams' reads in flight together
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f}, w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (out != nullptr)
        for (int c = 0; c < 4; ++c) w[c] = 2.0f * sigmoid_f(inj_prev[c] / (float) hc);
#pragma unroll
    for (int ie = 0; ie < kNe; ++ie) {
        const int e = threadIdx.x + 256 * ie;
        if (e >= n_embd) break;
        const float o = out != nullptr ? out[e] : 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float r = R[(size_t) c * n_embd + e];
            if (out != nullptr) {
                const float v = r + o * w[c];
                xs[c * n_embd + e] = v;
                ss[c] += v * v;
            } else {
                xs[c * n_embd + e] = r;
                ss[c] += r * r;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float v = warp_sum(ss[c]);
        if ((threadIdx.x & 31) == 0) sh[c][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float t = threadIdx.x < 8 ? sh[c][threadIdx.x] : 0.0f;
            t = warp_sum(t);
            if (threadIdx.x == 0) {
                const float sc = rsqrtf(t / (float) n_embd + eps);
                scs[c] = sc;
                if (blockIdx.x == 0) sc_out[c] = sc;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int ie = 0; ie < kNe; ++ie) {
        const int e = threadIdx.x + 256 * ie;
        if (e >= n_embd) break;
#pragma unroll
        for (int c = 0; c < 4; ++c) xs[c * n_embd + e] = xs[c * n_embd + e] * scs[c] * gm[ie][c];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, row = blockIdx.x * 8 + (threadIdx.x >> 5), n_in = hc * n_embd;
    const uint16_t* wr;
    float* y;
    if (row < lr) {
        wr = down + (size_t) row * n_in;
        y = lo + row;
    } else if (inject != nullptr && row < lr + hc) {
        y = inj_out + (row - lr);
        if (inj_f32) {   // (the injects are widened to F32 at load: row_dot_f32's sum)
            const float4* r4 = (const float4*) ((const float*) inject + (size_t) (row - lr) * n_in);
            const float4* x4 = (const float4*) xs;
            float s = 0.0f;
            for (int k = lane; k < n_in / 4; k += 32) {
                const float4 a = r4[k], b = x4[k];
                s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            s = warp_sum(s);
            if (lane == 0) *y = s + 0.0f;
            return;
        }
        wr = (const uint16_t*) inject + (size_t) (row - lr) * n_in;
    } else {
        return;
    }
    const uint4* r8 = (const uint4*) wr;
    const float4* x4 = (const float4*) xs;
    float s = 0.0f;
#pragma unroll 8
    for (int k = lane; k < n_in / 8; k += 32) {
        const uint4 w = r8[k];
        const float4 a = x4[2 * k], b = x4[2 * k + 1];
        s += hc_bf16_dot8(w, a, b);
    }
    s = warp_sum(s);
    if (lane == 0) *y = s + 0.0f;
}
// a, Q8_0 down (hc4_fused_a_q8_kernel): mv()'s down is mv_kernel_ts<8, DS> - DS warps a row, warp p summing the
// calls of its k range, the DS sums added 0 -> DS - 1 - and with lo % 32 == 0 range p is streams 4p / DS .. 4(p+1) / DS
// - 1 of xn exactly.  So block (g, p) needs only those streams: their combine and norm (hc4_combine_norm_kernel's
// sums, as hc4_fused_a_kernel's), their q8_1 in shared memory (the same bytes), then its 8 warps' range-p sums of rows
// 8g .. 8g + 7 to part[p][row] (the warp sum, as mv_kernel_ts' s_part); b adds the parts in order.  The inject rows
// (F32, row_dot_f32's chain over all four streams: not divisible) are the last block's, with the four streams' floats -
// its weight rows pulled into L2 before the PDL wait and read 8 float4 ahead (the same adds in the same order)
template<int DS>
__global__ void __launch_bounds__(256) hc4_fused_a_q8_kernel(const float* __restrict__ R, const float* __restrict__ out,
                                                             const float* __restrict__ inj_prev,
                                                             const float* __restrict__ gamma, float eps, int n_embd,
                                                             int hc, const uint8_t* __restrict__ down, int lr,
                                                             const float* __restrict__ inject,
                                                             float* __restrict__ part, float* __restrict__ inj_out,
                                                             float* __restrict__ sc_out, int inj_stride) {
    constexpr int NS = 4 / DS;   // (streams a down block)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_in = hc * n_embd;
    const int ndb = lr / 8 * DS;   // (down blocks; the inject block after them)
    const bool injb = (int) blockIdx.x >= ndb;
    const int g = blockIdx.x / DS, p = blockIdx.x % DS;
    const int c0 = injb ? 0 : p * NS, nc = injb ? 4 : NS;
    const size_t rb = (size_t) n_in / 32 * 34;
    // the inject block: warp w takes row w % 4's lane chains, steps j (k = lane + 32 j) of half w / 4 - the first half
    // summed as it goes, the second's terms kept in registers and added onto the first's chain after it (row_dot_f32's
    // adds, in order); each warp's first 8 weight float4 loaded before the PDL wait, its half pulled into L2
    constexpr int kJh = kHcMaxHE / 4 / 32 / 2;   // (a half's steps, at most)
    const int Jh = n_in / 4 / 32 / 2, ih = warp >> 2, ir = warp & 3;
    const float4* r4 = injb && inject != nullptr ? (const float4*) (inject + (size_t) ir * n_in) + lane + 32 * ih * Jh : nullptr;
    float4 pre[8];
    if (!injb) {
        hc_prefetch_l2(down + (size_t) (g * 8 + warp) * rb + (size_t) c0 * n_embd / 32 * 34, (size_t) nc * n_embd / 32 * 34,
                       lane);
    } else if (r4 != nullptr) {
        hc_prefetch_l2((const float*) (inject + (size_t) ir * n_in) + (size_t) ih * Jh * 128, (size_t) Jh * 512, lane);
#pragma unroll
        for (int u = 0; u < 8; ++u) pre[u] = r4[32 * u];
    }
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any read of what an earlier kernel writes)
    if (injb && inject == nullptr) return;
    __shared__ __align__(16) float xs[kHcMaxHE];
    {   // column blockIdx.y of a window
        const int t = blockIdx.y;
        R += (size_t) t * hc * n_embd;
        if (out != nullptr) out += (size_t) t * n_embd;
        inj_prev += (size_t) t * inj_stride;
        part += (size_t) t * DS * lr;
        if (inj_out != nullptr) inj_out += (size_t) t * hc;
        sc_out += (size_t) t * 4;
    }
    __shared__ float sh[4][8];
    __shared__ float scs[4];
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f}, w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (out != nullptr)
#pragma unroll
        for (int c = 0; c < 4; ++c)
            if (c < nc) w[c] = 2.0f * sigmoid_f(inj_prev[c0 + c] / (float) hc);
    constexpr int kNe = kHcMaxHE / 4 / 256;   // (a thread's elements a stream, at most: unrolled, the loads in flight)
#pragma unroll
    for (int ie = 0; ie < kNe; ++ie) {
        const int e = threadIdx.x + 256 * ie;
        if (e >= n_embd) break;
        const float o = out != nullptr ? out[e] : 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= nc) break;
            const int cs = c0 + c;
            const float r = R[(size_t) cs * n_embd + e];
            if (out != nullptr) {
                const float v = r + o * w[c];
                xs[c * n_embd + e] = v;
                ss[c] += v * v;
            } else {
                xs[c * n_embd + e] = r;
                ss[c] += r * r;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c >= nc) break;
        const float v = warp_sum(ss[c]);
        if (lane == 0) sh[c][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= nc) break;
            float t = threadIdx.x < 8 ? sh[c][threadIdx.x] : 0.0f;
            t = warp_sum(t);
            if (threadIdx.x == 0) {
                const float sc = rsqrtf(t / (float) n_embd + eps);
                scs[c] = sc;
                if (!injb && g == 0) sc_out[c0 + c] = sc;
            }
        }
    }
    __syncthreads();
    if (injb) {
#pragma unroll
        for (int ie = 0; ie < kNe; ++ie) {
            const int e = threadIdx.x + 256 * ie;
            if (e >= n_embd) break;
#pragma unroll
            for (int c = 0; c < 4; ++c) xs[c * n_embd + e] = xs[c * n_embd + e] * scs[c] * gamma[(size_t) c * n_embd + e];
        }
        __syncthreads();
        __shared__ float chain[4][32];
        const float4* x4 = (const float4*) xs + lane + 32 * ih * Jh;
        float s = 0.0f, tm[kJh];
#pragma unroll
        for (int c8 = 0; c8 < kJh / 8; ++c8)
            if (c8 * 8 < Jh) {   // (Jh % 8 == 0: n_embd % 256 == 0)
                float4 a[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) a[u] = c8 == 0 ? pre[u] : r4[32 * (c8 * 8 + u)];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 b = x4[32 * (c8 * 8 + u)];
                    const float term = a[u].x * b.x + a[u].y * b.y + a[u].z * b.z + a[u].w * b.w;
                    if (ih == 0) s += term;
                    else tm[c8 * 8 + u] = term;
                }
            }
        if (ih == 0) chain[ir][lane] = s;
        __syncthreads();
        if (ih == 0) return;
        s = chain[ir][lane];
#pragma unroll
        for (int j = 0; j < kJh; ++j)
            if (j < Jh) s += tm[j];
        s = warp_sum(s);
        if (lane == 0) inj_out[ir] = s + 0.0f;
        return;
    }
    // the streams' xn, each thread's values first (n_embd <= 2560: 10 a stream), then their q8_1 over the floats
    constexpr int kNi = kHcMaxHE / 4 / 256;
    const int ni = n_embd / 256;
    float v[kNi][NS];
#pragma unroll
    for (int i = 0; i < kNi; ++i)
        if (i < ni) {
            const int e = threadIdx.x + 256 * i;
#pragma unroll
            for (int c = 0; c < NS; ++c) v[i][c] = xs[c * n_embd + e] * scs[c] * gamma[(size_t) (c0 + c) * n_embd + e];
        }
    __syncthreads();
    Q81* xq = (Q81*) xs;   // (block kb of the streams' run: kb = (c * n_embd + e) / 32, the call k's block k / 4 - k0 / 4)
#pragma unroll
    for (int i = 0; i < kNi; ++i)
        if (i < ni) {
            const int e = threadIdx.x + 256 * i;
#pragma unroll
            for (int c = 0; c < NS; ++c) q81_store_warp(v[i][c], xq + (c * n_embd + e) / 32, lane);
        }
    __syncthreads();
    const int row = g * 8 + warp, nk = n_in / 32 * 4, k0 = nk * p / DS, k1 = nk * (p + 1) / DS;
    const uint8_t* wr = down + (size_t) row * rb;
    float s = 0.0f;
    for (int k = k0 + lane; k < k1; k += 32) s += hc_q8_0_dot(wr, xq - k0 / 4, k / 4, 2 * (k % 4));
    s = warp_sum(s);
    if (lane == 0) part[(size_t) p * lr + row] = s;
}
// ---- the window's hyper-connection mix over T columns in two launches (hc4_fused_cols): q4x_mix_cols' five launches
// (hc4_combine_norm over the columns, mvn down + inject, silu_scale, mvn up, hc4_mix), each column's sums in
// mvn_kernel_f's order (the same as mv's: a warp a row, 8 weights a lane a step, then the warp's sum) - the same bits
// a: hc4_fused_a_kernel with a column a grid row (blockIdx.y; two columns a block in 80 KB of shared memory measured
// slower: 14 against 9-10 us a launch, fewer blocks in flight)
// b: block b - embedding columns e0 = 32 b .. e0 + 31 of every window column: silu(lo / hc) of the T columns into
// shared memory, each warp's 8 up rows loaded once and summed against every column (mv's order), then warp t: column
// t's R combine written, xn, the mix over the streams and its q8_1
#if defined(STRATA_USE_HIP)
// ---- the AMD path (STRATA_HIP_PATH): qwen4exp's hyper-connection tail - silu_scale_kernel, the Q8_0 up GEMV
// (glm_fast's mv_kernel_t<8>: a wave a row, row_dot<8>'s lane-strided dot_q8_0 calls, warp_sum's xor tree, then
// 1 * s + 0) and hc4_mix_kernel - in ONE launch, expression for expression, so the same bits.  A block takes 32
// embedding columns of one window column t: its 4 streams' 128 up rows (16 waves, 8 rows each), lo's silu and q8_1
// in shared memory (every block its own copy: 8 q8_1 blocks), then the mix of its 32 columns in wave 0.  On gfx1201
// a dependent launch costs ~3.7 us before its first wave (rocprofv3, Qwen4-35B-A3B decode): two fewer a mix
__global__ void __launch_bounds__(512) hc4_upmix_q8_hip_kernel(const float* __restrict__ lo, float a, int lr,
                                                                 const uint8_t* __restrict__ up,
                                                                 const float* __restrict__ xn, int n_embd, int hc,
                                                                 float* __restrict__ gate, float* __restrict__ mixed,
                                                                 Q81* __restrict__ xq) {
    __shared__ float ls[512];
    __shared__ Q81 lq[16];
    __shared__ float gs[4 * 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, e0 = blockIdx.x * 32, t = blockIdx.y;
    const int HE = hc * n_embd;
    for (int i = threadIdx.x; i < lr; i += 512) {   // (silu_scale_kernel's expression)
        const float v = lo[(size_t) t * lr + i] * a;
        ls[i] = v / (1.0f + expf(-v));
    }
    __syncthreads();
    if (warp < lr / 32) q81_store_warp(ls[warp * 32 + lane], lq + warp, lane);
    __syncthreads();
    const int nk = lr / 32 * 4;   // (row_dot<8>: n_in / 32 blocks of 4 calls)
    const size_t rb = (size_t) (lr / 32) * 34;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int rl = warp * 8 + j;   // (row rl of the block: stream rl / 32, column e0 + rl % 32)
        const int c = rl >> 5;
        if (c >= hc) break;
        const int row = c * n_embd + e0 + (rl & 31);
        const uint8_t* w = up + (size_t) row * rb;
        float s = 0.0f;
        for (int k = lane; k < nk; k += 32) s += hc_q8_0_dot(w, lq, k / 4, 2 * (k % 4));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float gv = 1.0f * s + 0.0f;
        if (lane == 0) {
            gs[rl] = gv;
            gate[(size_t) t * HE + row] = gv;
        }
    }
    __syncthreads();
    if (warp != 0) return;
    const int e = e0 + lane;   // (hc4_mix_kernel's thread e)
    const size_t b = (size_t) t * hc * n_embd + e;
    float m = 0.0f;
    for (int c = 0; c < hc; ++c) m += xn[b + (size_t) c * n_embd] * sigmoid_f(gs[c * 32 + lane]);
    m = m / (float) hc;
    mixed[(size_t) t * n_embd + e] = m;
    if (xq != nullptr) q81_store_warp(m, xq + ((size_t) t * n_embd + e) / 32, lane);
}
#endif
template<int WT>
__global__ void __launch_bounds__(512) hc4_fused_cols_b_kernel(float* __restrict__ R, const float* __restrict__ out,
                                                               const float* __restrict__ inj_prev, int inj_stride,
                                                               const float* __restrict__ gamma, int n_embd, int hc,
                                                               int T, const uint16_t* __restrict__ up, int lr,
                                                               const float* __restrict__ lo, float a,
                                                               const float* __restrict__ sc, float* __restrict__ xn,
                                                               int ds,
                                                               float* __restrict__ gate, float* __restrict__ mixed,
                                                               Q81* __restrict__ xq) {
    __shared__ __align__(16) float ls[8 * 512];
    __shared__ float gs[8 * 4 * 32];
    __shared__ Q81 lq[WT == 8 ? 8 * 16 : 1];   // (Q8_0 up: lo's q8_1 a column, silu_scale_kernel's bytes)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, e0 = blockIdx.x * 32, HE = hc * n_embd;
    const int nk = lr / 8;   // (a row's calls: BF16 8 weights, Q8_0 a quarter block - lr / 8 either way)
    uint4 w0[8], w1[8];      // (Q8_0: x, y the call's two ints, z its block's scale)
#pragma unroll
    for (int j = 0; j < 8; ++j) {   // (the weights: nothing an earlier kernel writes - loaded before the PDL wait)
        const int rl = warp * 8 + j;
        const bool ok = (rl >> 5) < hc;
        const size_t ro = (size_t) ((ok ? rl >> 5 : 0) * n_embd + e0 + (rl & 31));
        if constexpr (WT == 8) {
            const uint8_t* rb = (const uint8_t*) up + ro * (size_t) (lr / 32 * 34);
            w0[j] = make_uint4(0, 0, 0, 0);
            w1[j] = make_uint4(0, 0, 0, 0);
            if (ok && lane < nk) {
                const int k = lane, kb = k / 4, iq = 2 * (k % 4);
                w0[j] = make_uint4((unsigned) hc_int_b2(rb + kb * 34 + 2, iq), (unsigned) hc_int_b2(rb + kb * 34 + 2, iq + 1),
                                   (unsigned) *(const uint16_t*) (rb + kb * 34), 0);
            }
            if (ok && lane + 32 < nk) {
                const int k = lane + 32, kb = k / 4, iq = 2 * (k % 4);
                w1[j] = make_uint4((unsigned) hc_int_b2(rb + kb * 34 + 2, iq), (unsigned) hc_int_b2(rb + kb * 34 + 2, iq + 1),
                                   (unsigned) *(const uint16_t*) (rb + kb * 34), 0);
            }
        } else {
            const uint4* r8 = (const uint4*) (up + ro * lr);
            w0[j] = ok && lane < nk ? r8[lane] : make_uint4(0, 0, 0, 0);
            w1[j] = ok && lane + 32 < nk ? r8[lane + 32] : make_uint4(0, 0, 0, 0);
        }
    }
    STRATA_PDL_ENTRY();   // (pdl.hpp: before any read of what an earlier kernel writes)
    for (int i = threadIdx.x; i < T * lr; i += 512) {   // (silu_scale_kernel's expression)
        float l;
        if constexpr (WT == 8) {   // (lo: a's ds parts a row, [T][ds][lr] - mv_kernel_ts' sum of them, then + 0)
            const int t = i / lr, r = i % lr;
            l = 0.0f;
            for (int q = 0; q < ds; ++q) l += lo[((size_t) t * ds + q) * lr + r];
            l = l + 0.0f;
        } else {
            l = lo[i];
        }
        const float v = l * a;
        ls[(i / lr) * 512 + i % lr] = v / (1.0f + expf(-v));
    }
    __syncthreads();
    if constexpr (WT == 8) {   // (lr % 32 == 0: a q8_1 block never spans two columns, as in silu_scale's flat run)
        const int nqb = lr / 32;
        for (int pq = warp; pq < T * nqb; pq += 16)
            q81_store_warp(ls[(pq / nqb) * 512 + (pq % nqb) * 32 + lane], lq + (pq / nqb) * 16 + pq % nqb, lane);
        __syncthreads();
    }
    // (hc == 4: the 16 warps' 8 rows are the 128 rows of the 32 columns' 4 streams)
    for (int t = 0; t < T; ++t) {
        const float4* x4 = (const float4*) (ls + t * 512);
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float s = 0.0f;
            if constexpr (WT == 8) {   // (dot_q8_0: the two dp4a, then d_w d_x sumi)
                const Q81* xq = lq + t * 16;
                if (lane < nk) {
                    const int kb = lane / 4, iq = 2 * (lane % 4);
                    int sumi = __dp4a((int) w0[j].x, ((const int*) xq[kb].qs)[iq], 0);
                    sumi = __dp4a((int) w0[j].y, ((const int*) xq[kb].qs)[iq + 1], sumi);
                    s += __half2float(__ushort_as_half((unsigned short) w0[j].z)) * __low2float(xq[kb].ds) * float(sumi);
                }
                if (lane + 32 < nk) {
                    const int k = lane + 32, kb = k / 4, iq = 2 * (k % 4);
                    int sumi = __dp4a((int) w1[j].x, ((const int*) xq[kb].qs)[iq], 0);
                    sumi = __dp4a((int) w1[j].y, ((const int*) xq[kb].qs)[iq + 1], sumi);
                    s += __half2float(__ushort_as_half((unsigned short) w1[j].z)) * __low2float(xq[kb].ds) * float(sumi);
                }
            } else {
                if (lane < nk) s += hc_bf16_dot8(w0[j], x4[2 * lane], x4[2 * lane + 1]);
                if (lane + 32 < nk) s += hc_bf16_dot8(w1[j], x4[2 * (lane + 32)], x4[2 * (lane + 32) + 1]);
            }
            v[j] = s;
        }
        // the 8 rows' warp sums as a reduce-scatter: each xor step of warp_sum's butterfly (v + the partner's v) on
        // the half of the rows a lane keeps - every row's sum the same pairs in the same order, 9 shuffles, not 40
        const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
        float u[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float r = __shfl_xor_sync(0xffffffffu, h4 ? v[i] : v[4 + i], 16);
            u[i] = (h4 ? v[4 + i] : v[i]) + r;
        }
        float q[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float r = __shfl_xor_sync(0xffffffffu, h3 ? u[i] : u[2 + i], 8);
            q[i] = (h3 ? u[2 + i] : u[i]) + r;
        }
        float z;
        {
            const float r = __shfl_xor_sync(0xffffffffu, h2 ? q[0] : q[1], 4);
            z = (h2 ? q[1] : q[0]) + r;
        }
        z += __shfl_xor_sync(0xffffffffu, z, 2);
        z += __shfl_xor_sync(0xffffffffu, z, 1);
        if ((lane & 3) == 0) {
            const int j = (h4 ? 4 : 0) + (h3 ? 2 : 0) + (h2 ? 1 : 0), rl = warp * 8 + j;
            const int row = (rl >> 5) * n_embd + e0 + (rl & 31);
            const float gv = z + 0.0f;
            gs[t * 128 + rl] = gv;
            gate[(size_t) t * HE + row] = gv;
        }
    }
    __syncthreads();
    if (warp >= T) return;
    const int t = warp, e = e0 + lane;
    float m = 0.0f;
    for (int c = 0; c < hc; ++c) {
        float* r = R + (size_t) t * HE + (size_t) c * n_embd;
        float v = r[e];
        if (out != nullptr) {
            const float w = 2.0f * sigmoid_f(inj_prev[(size_t) t * inj_stride + c] / (float) hc);
            v = r[e] + out[(size_t) t * n_embd + e] * w;
            r[e] = v;
        }
        const float xv = v * sc[(size_t) t * 4 + c] * gamma[(size_t) c * n_embd + e];
        xn[(size_t) t * HE + (size_t) c * n_embd + e] = xv;
        m += xv * sigmoid_f(gs[t * 128 + c * 32 + lane]);
    }
    m = m / (float) hc;
    mixed[(size_t) t * n_embd + e] = m;
    if (xq != nullptr) q81_store_warp(m, xq + ((size_t) t * n_embd + e) / 32, lane);
}

// ---- the dense qwen35's CPU FFN hand-off (src/core/qwen35_dense_ram.cu): the request and the answer are host-mapped,
// a 64-byte header (seq, layer, columns) and the payload after it
__global__ void __launch_bounds__(512) dffn_post_kernel(const uint4* __restrict__ xq, size_t n16, unsigned int* req,
                                                        unsigned int seq, int layer, int nt) {
    uint4* dst = (uint4*) (req + 16);
    for (size_t i = threadIdx.x; i < n16; i += blockDim.x) dst[i] = xq[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        ((volatile unsigned int*) req)[1] = (unsigned int) layer;
        ((volatile unsigned int*) req)[2] = (unsigned int) nt;
        __threadfence_system();
        ((volatile unsigned int*) req)[0] = seq;
        __threadfence_system();
    }
}
__global__ void __launch_bounds__(256) dffn_wait_kernel(const unsigned int* ans, unsigned int seq, float* __restrict__ out,
                                                        int n, int add) {
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        while (((volatile const unsigned int*) ans)[0] != seq) {
            if (clock64() - t0 > (1ll << 36)) break;
        }
        __threadfence_system();
    }
    __syncthreads();
    const float* src = (const float*) (ans + 16);
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) {
#if defined(__HIPCC__)
        const float v = ((volatile const float*) src)[e];
#else
        const float v = __ldcv(src + e);
#endif
        out[e] = add ? out[e] + v : v;   // (add: the GPU's part of a split layer, then the CPU's)
    }
}
__global__ void __launch_bounds__(256) dffn_wait_cols_kernel(const unsigned int* ans, unsigned int seq,
                                                             float* __restrict__ out, int n, int cols, size_t ld) {
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        while (((volatile const unsigned int*) ans)[0] != seq) {
            if (clock64() - t0 > (1ll << 36)) break;
        }
        __threadfence_system();
    }
    __syncthreads();
    const float* src = (const float*) (ans + 16);
    const size_t all = (size_t) n * cols;
    for (size_t e = (size_t) blockIdx.x * blockDim.x + threadIdx.x; e < all; e += (size_t) gridDim.x * blockDim.x) {
#if defined(__HIPCC__)
        const float v = ((volatile const float*) src)[e];
#else
        const float v = __ldcv(src + e);
#endif
        out[(e / (size_t) n) * ld + e % (size_t) n] = v;
    }
}
}  // namespace

bool hc4_fused_ok(int n_embd, int hc, int lr, int down_type, int up_type, int inject_type) {
    constexpr int kBF16 = 30, kQ8_0 = 8;   // (ggml's GGML_TYPE_BF16 / Q8_0, glm_fast's kTypeBF16)
    if (!(hc == 4 && n_embd % 256 == 0 && hc * n_embd <= kHcMaxHE && lr % 8 == 0 && lr > 0 && lr <= 512)) return false;
    if (down_type == kBF16 && up_type == kBF16) return inject_type < 0 || inject_type == kBF16 || inject_type == 0;
    // Q8_0 down / up (unsloth UD 3.1): F32 or no inject, and mv()'s own split for these shapes - down 1, 2 or 4 warps a
    // row, up one warp (mv_kernel_t<8>); anything else (STRATA_GLM_MV_SPLIT, the generic kernel, HIP) keeps the five
    if (down_type == kQ8_0 && up_type == kQ8_0 && (inject_type < 0 || inject_type == 0) && lr % 32 == 0 &&
        n_embd % 512 == 0) {   // (the inject block's halves: whole 8-step chunks)
        const int ds = strata::kernels::glmf::mv_split_rule(kQ8_0, lr);
        return (ds == 1 || ds == 2 || ds == 4) && strata::kernels::glmf::mv_split_rule(kQ8_0, hc * n_embd) == 1;
    }
    return false;
}
void hc4_fused(float* R, const float* out, const float* inj_prev, const float* gamma, float eps, int n_embd, int hc,
               int lr, const void* down, const void* inject, const void* up, float* lo, float* inj_out, float* sc,
               float* xn, float* gate, float* x, void* xq, cudaStream_t s, bool inject_f32, int wtype, void* scratch) {
    hc4_fused_cols(R, out, inj_prev, hc, gamma, eps, n_embd, hc, lr, 1, down, inject, up, lo, inj_out, sc, xn, gate, x,
                   xq, s, inject_f32, wtype, scratch);
}
bool hc4_fused_cols_ok(int n_embd, int hc, int lr, int T, int down_type, int up_type, int inject_type) {
    return T >= 1 && T <= 8 && hc4_fused_ok(n_embd, hc, lr, down_type, up_type, inject_type);
}
void hc4_fused_cols(float* R, const float* out, const float* inj_prev, int inj_stride, const float* gamma, float eps,
                    int n_embd, int hc, int lr, int T, const void* down, const void* inject, const void* up, float* lo,
                    float* inj_out, float* sc, float* xn, float* gate, float* x, void* xq, cudaStream_t s,
                    bool inject_f32, int wtype, void* scratch) {
    if (T <= 0) return;
    if (wtype == 8) {   // (Q8_0: a's down parts in scratch, [T][ds][lr] floats)
        const int ds = strata::kernels::glmf::mv_split_rule(8, lr);
        float* part = (float*) scratch;
        const dim3 ga((unsigned) (lr / 8 * ds + (inject != nullptr ? 1 : 0)), (unsigned) T);
#define HC4_AQ(DS)                                                                                                     \
        pdl_launch(hc4_fused_a_q8_kernel<DS>, ga, 256, 0, s, R, out, inj_prev, gamma, eps, n_embd, hc,                 \
                   (const uint8_t*) down, lr, (const float*) inject, part, inj_out, sc, inj_stride)
        if (ds == 4) HC4_AQ(4);
        else if (ds == 2) HC4_AQ(2);
        else HC4_AQ(1);
#undef HC4_AQ
        check("hc4_fused_cols_a (Q8_0)");
        pdl_launch(hc4_fused_cols_b_kernel<8>, n_embd / 32, 512, 0, s, R, out, inj_prev, inj_stride, gamma, n_embd, hc,
                   T, (const uint16_t*) up, lr, (const float*) part, 1.0f / (float) hc, sc, xn, ds, gate, x, (Q81*) xq);
        check("hc4_fused_cols_b (Q8_0)");
        return;
    }
    const int rows = lr + (inject != nullptr ? hc : 0);
    pdl_launch(hc4_fused_a_kernel, dim3((unsigned) ((rows + 7) / 8), (unsigned) T), 256, 0, s,
        R, out, inj_prev, gamma, eps, n_embd, hc, (const uint16_t*) down, lr, inject, inject_f32, lo, inj_out, sc,
        inj_stride);
    check("hc4_fused_cols_a");
    pdl_launch(hc4_fused_cols_b_kernel<30>, n_embd / 32, 512, 0, s, R, out, inj_prev, inj_stride, gamma, n_embd, hc, T,
               (const uint16_t*) up, lr, lo, 1.0f / (float) hc, sc, xn, 1, gate, x, (Q81*) xq);
    check("hc4_fused_cols_b");
}

void silu(float* x, int n, cudaStream_t s) {
    if (n <= 0) return;
    silu_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, n);
    check("silu");
}
void scale(float* x, int n, float a, cudaStream_t s) {
    if (n <= 0) return;
    scale_kernel<<<(n + 255) / 256, 256, 0, s>>>(x, n, a);
    check("scale");
}
void gdn_gates(const float* alpha, const float* dt_bias, const float* ssm_a, float* beta, float* gate, int h_v,
               cudaStream_t s) {
    if (h_v <= 0) return;
    gdn_gates_kernel<<<(h_v + 127) / 128, 128, 0, s>>>(alpha, dt_bias, ssm_a, beta, gate, h_v);
    check("gdn_gates");
}
// fn(std::integral_constant<int, kv>) for a quantized cache format kv (1..3; the FP16 calls stay as they were)
template <class Fn>
static void kv_switch(int kv, Fn&& fn) {
    switch (kv) {
        case 1: fn(std::integral_constant<int, 1>{}); break;
        case 2: fn(std::integral_constant<int, 2>{}); break;
        default: fn(std::integral_constant<int, 3>{}); break;
    }
}
void attn_prep(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm, float eps,
               int n_head, int n_head_kv, int head_dim, int n_rot, float rope_base, int p, uint16_t* kc, uint16_t* vc,
               float* q, cudaStream_t s, int kv) {
    if (head_dim != kD) {
        std::fprintf(stderr, "qwen35 attn_prep: head_dim %d (the kernels take %d)\n", head_dim, kD);
        return;
    }
    if (kv != 0) {
        kv_switch(kv, [&](auto K) {
            (g_yarn ? attn_prep_q4_kernel<K(), true> : attn_prep_q4_kernel<K(), false>)
                <<<dim3((unsigned) (n_head + n_head_kv), 1), kD, 0, s>>>(
                q_full, k, v, q_norm, k_norm, eps, n_head, n_head_kv, n_rot, rope_base, (int64_t) p, kc, vc, q, mrope_table());
        });
        check("attn_prep");
        return;
    }
    pdl_launch(g_yarn ? attn_prep_kernel<true> : attn_prep_kernel<false>, n_head + n_head_kv, kD, 0, s, q_full, k, v, q_norm, k_norm, eps, n_head, n_head_kv, n_rot,
                                                       rope_base, p, kc, vc, q, mrope_table());
    check("attn_prep");
}
// attn_split_kernel over the keys < p0 + T for T rows; part holds at least kMinChunks chunks a row and head.
// false: a shape it does not take (the caller runs its old kernel)
static bool attn_split(const float* q, const uint16_t* kc, const uint16_t* vc, int n_head, int n_head_kv, int64_t p0,
                       int T, float scale, float* part, float* out, cudaStream_t s, int kv = 0) {
    static const int mode = [] { const char* v = getenv("STRATA_Q35_ATTN"); return v ? std::atoi(v) : 0; }();
    static const int chunk_env = [] { const char* v = getenv("STRATA_Q35_ATTN_CHUNK"); return v ? std::atoi(v) : 0; }();
    const int G = n_head_kv > 0 ? n_head / n_head_kv : 0;
    if (mode == 1 || G * n_head_kv != n_head || G % 8 != 0 || G > 64) return false;
    static const int pw_max = [] { const char* v = getenv("STRATA_Q35_ATTN_PW"); return v ? std::atoi(v) : 2; }();
    const int RB = std::max(1, std::min(T, pw_max * 8 / G)), PW = RB * G / 8;
    const int64_t n_keys = p0 + T;
    static const int chunk_min = [] { const char* v = getenv("STRATA_Q35_ATTN_CHUNK_MIN"); return v ? std::max(32, std::atoi(v)) : 64; }();
    // ~128 chunks a KV group (part holds kMinChunks), at least chunk_min keys each (short contexts: more blocks), a
    // multiple of 32
    const int64_t fit = (n_keys + kMinChunks - 2) / (kMinChunks - 1);   // the smallest chunk that fits part
    int chunk = chunk_env >= 32 ? chunk_env : (int) std::max<int64_t>(chunk_min, n_keys / 128);
    chunk = (int) (std::max<int64_t>(chunk, fit) + 31) / 32 * 32;
    const int n_chunks = (int) ((n_keys + chunk - 1) / chunk);
    const dim3 grid((unsigned) ((T + RB - 1) / RB), (unsigned) n_head_kv, (unsigned) n_chunks);
    switch (PW) {
#define Q35_SPLIT(n) case n: if (kv != 0) kv_switch(kv, [&](auto K) { pdl_launch(attn_split_kernel<n, K()>, grid, 256, 0, s, q, kc, vc, n_head, n_head_kv, p0, T, scale, part, n_chunks, chunk, nullptr, 0, nullptr); }); \
                              else pdl_launch(attn_split_kernel<n, 0>, grid, 256, 0, s, q, kc, vc, n_head, n_head_kv, p0, T, scale, part, n_chunks, chunk, nullptr, 0, nullptr); break;
        Q35_SPLIT(1) Q35_SPLIT(2) Q35_SPLIT(3) Q35_SPLIT(4) Q35_SPLIT(5) Q35_SPLIT(6) Q35_SPLIT(7) Q35_SPLIT(8)
#undef Q35_SPLIT
        default: return false;
    }
    pdl_launch(attn_merge_kernel, dim3((unsigned) n_head, (unsigned) T), kD, 0, s, part, n_chunks, out);
    return true;
}
// attn_split's chunk for a row over n keys (its default sizes)
static int split_chunk(int64_t n) {
    const int64_t fit = (n + kMinChunks - 2) / (kMinChunks - 1);
    return (int) ((std::max<int64_t>(std::max<int64_t>(64, n / 128), fit) + 31) / 32 * 32);
}
bool attn_split_rows(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* ids, int ld_ids, const int32_t* steps,
                     int64_t p0, int rows, int min_ids, int max_ids, int n_head, int n_head_kv, int head_dim, float scale,
                     float* part, size_t part_floats, float* out, cudaStream_t s, int kv) {
    // (a debugging size or mode in the environment: the caller's per-row path)
    static const bool plain = getenv("STRATA_Q35_ATTN") == nullptr && getenv("STRATA_Q35_ATTN_CHUNK") == nullptr &&
                              getenv("STRATA_Q35_ATTN_PW") == nullptr && getenv("STRATA_Q35_ATTN_CHUNK_MIN") == nullptr;
    if (!plain || rows < 1 || head_dim != kD || n_head_kv <= 0 || n_head != 16 * n_head_kv) return false;   // (a row a block)
    // the rows' bits are attn_decode's when each row alone would take the same chunks: more, empty ones add zeros
    const int64_t lo = ids != nullptr ? min_ids : p0 + 1, hi = ids != nullptr ? max_ids : p0 + rows;
    const int chunk = split_chunk(hi);
    if (lo < 1 || split_chunk(lo) != chunk) return false;
    const int n_chunks = (int) ((hi + chunk - 1) / chunk);
    if ((size_t) rows * n_head * n_chunks * (kD + 2) > part_floats) return false;
    const dim3 grid((unsigned) rows, (unsigned) n_head_kv, (unsigned) n_chunks);
    const auto go = [&](auto K) {
        if (ids != nullptr)
            pdl_launch(attn_split_kernel<2, K(), true>, grid, 256, 0, s, q, kc, vc, n_head, n_head_kv, p0, rows, scale, part,
                       n_chunks, chunk, ids, ld_ids, steps);
        else
            pdl_launch(attn_split_kernel<2, K()>, grid, 256, 0, s, q, kc, vc, n_head, n_head_kv, p0, rows, scale, part, n_chunks,
                       chunk, nullptr, 0, nullptr);
    };
    if (kv != 0) kv_switch(kv, go);
    else go(std::integral_constant<int, 0>{});
    pdl_launch(attn_merge_kernel, dim3((unsigned) n_head, (unsigned) rows), kD, 0, s, part, n_chunks, out);
    check("attn_split_rows");
    return true;
}
size_t attn_part_floats(int n_head, int head_dim, int max_ctx) {
    const size_t chunks = std::max<size_t>(((size_t) max_ctx + kChunk - 1) / kChunk + 1, kMinChunks);
    return (size_t) n_head * chunks * ((size_t) head_dim + 2);
}
void attn_decode(const float* q, const uint16_t* kc, const uint16_t* vc, int n_head, int n_head_kv, int head_dim,
                 int n_pos, float scale, float* part, float* out, cudaStream_t s, int kv) {
    if (head_dim != kD || n_pos <= 0 || n_head % n_head_kv != 0) {
        std::fprintf(stderr, "qwen35 attn_decode: head_dim %d, n_pos %d, heads %d / %d\n", head_dim, n_pos, n_head, n_head_kv);
        return;
    }
    if (attn_split(q, kc, vc, n_head, n_head_kv, n_pos - 1, 1, scale, part, out, s, kv)) {
        check("attn_decode");
        return;
    }
    const int n_chunks = (n_pos + kChunk - 1) / kChunk;
    if (kv != 0)
        kv_switch(kv, [&](auto K) {
            attn_part_kernel<K()><<<dim3((unsigned) n_head, (unsigned) n_chunks), kWarps * 32, 0, s>>>(
                q, kc, vc, n_head, n_head_kv, n_pos, scale, part, n_chunks);
        });
    else
    attn_part_kernel<0><<<dim3((unsigned) n_head, (unsigned) n_chunks), kWarps * 32, 0, s>>>(q, kc, vc, n_head, n_head_kv,
                                                                                            n_pos, scale, part, n_chunks);
    pdl_launch(attn_merge_kernel, n_head, kD, 0, s, part, n_chunks, out);
    check("attn_decode");
}
size_t attn_rows_part_floats(int rows, int n_head, int head_dim, int max_ids) {
    return (size_t) rows * n_head * (size_t) ((max_ids + kChunk - 1) / kChunk) * ((size_t) head_dim + 2);
}
static int rows_hpw(int G, int rows, int n_chunks) {
    static const int env = [] { const char* v = getenv("STRATA_Q35_ROWS_HPW"); return v ? std::atoi(v) : 0; }();
    // RTX 5090, 24 / 2 heads, 2,051 cells (qsa_rows_parity): a row 2 (1.2x gather + attn_decode; 6: 0.8x), 2-5 rows
    // 4 (2.1-4.4x), more 6 (5.3x at 8, 6.5x at 64)
    int want = env > 0 ? env : rows <= 1 ? 2 : rows <= 5 ? 4 : 6;
    (void) n_chunks;
    for (; want > 1; --want)
        if (want != 5 && G % want == 0) break;
    return want;
}
bool attn_decode_rows(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* ids, int ld_ids,
                      const int32_t* steps, int rows, int max_ids, int n_head, int n_head_kv, int head_dim, float scale,
                      float* part, float* out, cudaStream_t s, int hpw, int kv, bool any_group) {
    if (rows <= 0) return true;
    if (head_dim != kD || max_ids <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0) return false;
    // attn_decode's own kernel for this shape: attn_split takes G % 8 == 0 (G <= 64) unless STRATA_Q35_ATTN=1, and
    // the rows here must match attn_decode bit for bit, so those shapes stay on the caller's per-row path
    static const int mode = [] { const char* v = getenv("STRATA_Q35_ATTN"); return v ? std::atoi(v) : 0; }();
    const int G = n_head / n_head_kv;
    if (!any_group && mode != 1 && G % 8 == 0 && G <= 64) return false;
    const int n_chunks = (max_ids + kChunk - 1) / kChunk;
    // heads a block: more share a K / V row load, fewer give more blocks (a token's single row: 1 = attn_part's grid)
    if (hpw <= 0 || G % hpw != 0 || hpw == 5 || hpw > 6) hpw = rows_hpw(G, rows, n_chunks);
    const dim3 grid((unsigned) (n_head / hpw), (unsigned) n_chunks, (unsigned) rows);
#define Q35_IDS(n, KF, VF) case n: pdl_launch(attn_part_ids_kernel<n, KF, VF>, grid, kWarps * 32, 0, s, q, kc, vc, ids, ld_ids, steps, n_head, n_head_kv, scale, part, n_chunks); break;
#define Q35_IDS_ALL(KF, VF) switch (hpw) { Q35_IDS(1, KF, VF) Q35_IDS(2, KF, VF) Q35_IDS(3, KF, VF) Q35_IDS(4, KF, VF) Q35_IDS(6, KF, VF) default: return false; }
    switch (kv) {   // (the formats: kv_kf / kv_vf)
        case 0: Q35_IDS_ALL(0, 0) break;
        case 1: Q35_IDS_ALL(1, 1) break;
        case 2: Q35_IDS_ALL(2, 2) break;
        case 3: Q35_IDS_ALL(2, 1) break;
        default: return false;
    }
#undef Q35_IDS_ALL
#undef Q35_IDS
    pdl_launch(attn_merge_kernel, dim3((unsigned) n_head, (unsigned) rows), kD, 0, s, part, n_chunks, out);
    check("attn_decode_rows");
    return true;
}
void attn_merge_rows(const float* part, int rows, int n_head, int n_chunks, float* out, cudaStream_t s) {
    if (rows <= 0) return;
    pdl_launch(attn_merge_kernel, dim3((unsigned) n_head, (unsigned) rows), kD, 0, s, part, n_chunks, out);
    check("attn_merge_rows");
}
__global__ void copy_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
void copy_f32(float* dst, const float* src, int n, cudaStream_t s) {
    if (n <= 0) return;
    copy_f32_kernel<<<(n + 255) / 256, 256, 0, s>>>(dst, src, n);
    check("copy_f32");
}
__global__ void q4_step_set_kernel(int32_t* step, int32_t* pos, int s0, int s1, int s2, int s3, int p) {
    const int t = threadIdx.x;
    pos[t] = p;
    if (t == 0) {
        step[0] = s0;
        step[1] = s1;
        step[2] = s2;
        step[3] = s3;
    }
}
void q4_step_set(int32_t* step, int32_t* pos, int s0, int s1, int s2, int s3, int p, cudaStream_t s) {
    q4_step_set_kernel<<<1, 64, 0, s>>>(step, pos, s0, s1, s2, s3, p);
    check("q4_step_set");
}
void attn_gate(float* o, const float* q_full, int n_head, int head_dim, cudaStream_t s, int kv) {
    if (head_dim != kD) return;
    if (kv == 1 || kv == 3) {   // (a rotated V: the output back)
        attn_gate_q4_kernel<<<dim3((unsigned) n_head, 1), kD, 0, s>>>(o, q_full, n_head);
        check("attn_gate");
        return;
    }
    pdl_launch(attn_gate_kernel, n_head, kD, 0, s, o, q_full, n_head);
    check("attn_gate");
}
void scale_sigmoid(float* x, int n, const float* g, cudaStream_t s) {
    if (n <= 0) return;
    pdl_launch(scale_sigmoid_kernel, (n + 255) / 256, 256, 0, s, x, n, g);
    check("scale_sigmoid");
}
void scale_sigmoid_rows(float* x, int T, int n, const float* g, cudaStream_t s) {
    if (n <= 0 || T <= 0) return;
    pdl_launch(scale_sigmoid_rows_kernel, dim3((unsigned) ((n + 255) / 256), (unsigned) T), 256, 0, s, x, n, g);
    check("scale_sigmoid_rows");
}

// ---- the prompt path
void add_rms_rows(float* R, int ldr, const float* add, const float* w, float eps, int T, int n, float* x, void* x16,
                  cudaStream_t s) {
    if (T <= 0) return;
    add_rms_rows_kernel<<<T, 256, 0, s>>>(R, ldr, add, w, eps, n, x, (uint16_t*) x16);
    check("add_rms_rows");
}
void conv_rows(const float* x, int T, int C, const float* kW, int d_conv, float* conv_state, float* out,
               cudaStream_t s, float* save) {
    if (T <= 0 || C <= 0) return;
    if (d_conv < 2 || d_conv > 9) {
        std::fprintf(stderr, "qwen35 conv_rows: d_conv %d\n", d_conv);
        return;
    }
    pdl_launch(conv_rows_kernel, dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, 0, s, x, C, kW, d_conv, conv_state, out);
    pdl_launch(conv_state_rows_kernel, (C + 255) / 256, 256, 0, s, x, T, C, d_conv, conv_state, save);
    check("conv_rows");
}
void gdn_prep_rows(float* h, int T, int C, int h_k, int S, float eps, cudaStream_t s) {
    if (T <= 0 || h_k <= 0) return;
    if (S <= 0 || S > 128) {
        std::fprintf(stderr, "qwen35 gdn_prep_rows: S %d\n", S);
        return;
    }
    gdn_prep_rows_kernel<<<dim3((unsigned) T, (unsigned) (2 * h_k)), 128, 0, s>>>(h, C, h_k, S, eps,
                                                                                   1.0f / std::sqrt((float) S));
    check("gdn_prep_rows");
}
void gdn_prep_gates(float* h, int T, int C, int h_k, int S, float eps, float* alpha, float* beta, const float* dt_bias,
                    const float* ssm_a, int h_v, cudaStream_t s) {
    if (T <= 0 || h_k <= 0) return;
    if (S <= 0 || S > 128) {
        std::fprintf(stderr, "qwen35 gdn_prep_gates: S %d\n", S);
        return;
    }
    const unsigned gb = (unsigned) ((h_v + 127) / 128);
    // STRATA_Q35_PREP_F64=1: the token path's FP64 sums
    static const bool f64 = [] { const char* v = getenv("STRATA_Q35_PREP_F64"); return v != nullptr && std::atoi(v) != 0; }();
    if (!f64 && T >= 32) {
        gdn_prep_gates_f32_kernel<<<dim3((unsigned) T, (unsigned) (2 * h_k) + gb), 128, 0, s>>>(
        h, C, h_k, S, eps, 1.0f / std::sqrt((float) S), alpha, beta, dt_bias, ssm_a, h_v);
        check("gdn_prep_gates");
        return;
    }
    pdl_launch(gdn_prep_gates_kernel, dim3((unsigned) T, (unsigned) (2 * h_k) + gb), 128, 0, s,
        h, C, h_k, S, eps, 1.0f / std::sqrt((float) S), alpha, beta, dt_bias, ssm_a, h_v);
    check("gdn_prep_gates");
}
void conv_state_rows(const float* x, int T, int C, int d_conv, float* conv_state, cudaStream_t s) {
    if (T <= 0 || C <= 0 || d_conv < 2 || d_conv > 9) return;
    pdl_launch(conv_state_rows_kernel, (C + 255) / 256, 256, 0, s, x, T, C, d_conv, conv_state, (float*) nullptr);
    check("conv_state_rows");
}
void conv_silu_step(float* conv_state, const float* x, const float* kW, int C, int d_conv, float* out, cudaStream_t s) {
    if (C <= 0 || d_conv < 2) return;
    pdl_launch(conv_silu_step_kernel, (C + 255) / 256, 256, 0, s, conv_state, x, kW, out, C, d_conv);
    check("conv_silu_step");
}
void gdn_gates_rows(float* alpha, float* beta, const float* dt_bias, const float* ssm_a, int T, int h_v, cudaStream_t s) {
    const int n = T * h_v;
    if (n <= 0) return;
    gdn_gates_rows_kernel<<<(n + 255) / 256, 256, 0, s>>>(alpha, beta, dt_bias, ssm_a, n, h_v);
    check("gdn_gates_rows");
}
// (#73) the GDN kernels' scheduling barriers: on by default on HIP (STRATA_HIP_GDN_SB=0 / STRATA_HIP_GDN_CORE_SB=0: as
// before; the same bits either way), never on CUDA
static bool gdn_hip_sb(const char* name) {
#if defined(STRATA_USE_HIP)
    const char* v = std::getenv(name);
    return v == nullptr || std::atoi(v) != 0;
#else
    (void) name;
    return false;
#endif
}
void gdn_scan(float* state, const float* h, int T, int C, const float* gate, const float* beta, int S, int h_k, int h_v,
              float* o, cudaStream_t s) {
    if (T <= 0 || h_v <= 0) return;
    if (S != 128 || h_k <= 0 || h_v % h_k != 0) {
        std::fprintf(stderr, "qwen35 gdn_scan: S %d, heads %d / %d\n", S, h_k, h_v);
        return;
    }
#if !defined(STRATA_USE_HIP)
    // STRATA_Q35_GDN_ROWS=0: gdn_scan_kernel (a thread a whole state column)
    static const bool rows = [] { const char* v = getenv("STRATA_Q35_GDN_ROWS"); return v == nullptr || std::atoi(v) != 0; }();
    if (rows && T >= 32) {
        if (gdn_scan_tc(state, h, T, C, gate, beta, S, h_k, h_v, o, s)) {   // (gdn_tc.cu; STRATA_Q35_GDN_TC=0: the kernel below)
            check("gdn_scan_tc");
            return;
        }
        static const int nw = [] { const char* v = getenv("STRATA_Q35_GDN_NW"); return v != nullptr ? std::atoi(v) : 8; }();
        if (nw == 4) gdn_scan_rows_kernel<4><<<dim3((unsigned) h_v, 4), 128, 0, s>>>(state, h, T, C, gate, beta, h_k, h_v, o);
        else gdn_scan_rows_kernel<8><<<dim3((unsigned) h_v, 4), 256, 0, s>>>(state, h, T, C, gate, beta, h_k, h_v, o);
        check("gdn_scan_rows");
        return;
    }
#else
    if (T >= 32 && gdn_scan_tc(state, h, T, C, gate, beta, S, h_k, h_v, o, s)) {   // (gdn_tc.cu, gfx12; STRATA_Q35_GDN_TC=0: below)
        check("gdn_scan_tc");
        return;
    }
#endif
    static const bool sb = gdn_hip_sb("STRATA_HIP_GDN_SB");
    if (sb)
        gdn_scan_kernel<128, 16><<<h_v, 128, 0, s>>>(state, h, T, C, gate, beta, h_k, h_v, o);
    else
        gdn_scan_kernel<128><<<h_v, 128, 0, s>>>(state, h, T, C, gate, beta, h_k, h_v, o);
    check("gdn_scan");
}
void gdn_core(float* state, const float* h, int T, int C, const float* gate, const float* beta, int S, int h_k, int h_v,
              bool prep, float eps, const float* dt_bias, const float* ssm_a, const float* z, const float* ssm_norm,
              float out_eps, float* y, void* yq, cudaStream_t s, float* save) {
    if (T <= 0 || h_v <= 0) return;
    if (S != 128 || h_k <= 0 || h_v % h_k != 0) {
        std::fprintf(stderr, "qwen35 gdn_core: S %d, heads %d / %d\n", S, h_k, h_v);
        return;
    }
#if !defined(STRATA_USE_HIP)
    // STRATA_Q35_GDN_WIN=0: a window's rows through gdn_core_kernel (two walks a row)
    static const bool win = [] { const char* v = getenv("STRATA_Q35_GDN_WIN"); return v == nullptr || std::atoi(v) != 0; }();
    if (win && !prep && T >= 2 && T <= kGdnWinRows) {
        pdl_launch(gdn_core_win_kernel<128>, h_v, 128, 0, s, state, h, T, C, gate, beta, h_k, h_v, z, ssm_norm, out_eps, y,
                   (Q81*) yq, save);
        check("gdn_core (window)");
        return;
    }
#endif
    if (save != nullptr) {   // (gdn_core_saves false: a copy ahead)
        const size_t n = (size_t) S * h_v * S * sizeof(float);
        cudaMemcpyAsync(save, state, n, cudaMemcpyDeviceToDevice, s);
    }
    static const bool sb = gdn_hip_sb("STRATA_HIP_GDN_CORE_SB");
    if (sb)
        pdl_launch(gdn_core_kernel<128, 16>, h_v, 128, 0, s, state, h, T, C, gate, beta, h_k, h_v, prep, eps, 1.0f / std::sqrt((float) S),
                                             dt_bias, ssm_a, z, ssm_norm, out_eps, y, (Q81*) yq);
    else
        pdl_launch(gdn_core_kernel<128>, h_v, 128, 0, s, state, h, T, C, gate, beta, h_k, h_v, prep, eps, 1.0f / std::sqrt((float) S),
                                             dt_bias, ssm_a, z, ssm_norm, out_eps, y, (Q81*) yq);
    check("gdn_core");
}
static size_t gdn_mid_smem(int n_in, bool bf16) { return (size_t) 128 * 128 * 4 + (size_t) n_in * 4 + (size_t) 2 * n_in * (bf16 ? 2 : 4); }
bool gdn_mid_ok(int S, int h_k, int h_v, int d_conv, int n_in) {
#if defined(STRATA_USE_HIP)
    (void) S; (void) h_k; (void) h_v; (void) d_conv; (void) n_in;
    return false;
#else
    if (S != 128 || h_k <= 0 || h_v % h_k != 0 || h_v / h_k > 8 || d_conv != 4 || n_in % 8 != 0) return false;
    static int cc = -1, smem_max = 0;
    if (cc < 0) {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        cc = major;
        smem_max = optin;
        if (cc >= 9 && cudaFuncSetAttribute(gdn_mid_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - 4096) != cudaSuccess) {
            (void) cudaGetLastError();
            cc = 0;
        }
    }
    return cc >= 9 && gdn_mid_smem(n_in, false) + 4096 <= (size_t) smem_max;
#endif
}
bool gdn_mid(float* state, float* conv_state, const float* qkv, const float* conv_w, int d_conv, const float* x,
             const void* w_alpha, const void* w_beta, bool ab_bf16, int n_in, int S, int h_k, int h_v, float eps,
             const float* dt_bias, const float* ssm_a, const float* z, const float* ssm_norm, float out_eps, float* h_out,
             float* ab_out, float* y, void* yq, const void* pf, size_t pf_bytes, cudaStream_t s) {
#if defined(STRATA_USE_HIP)
    (void) state; (void) conv_state; (void) qkv; (void) conv_w; (void) d_conv; (void) x; (void) w_alpha; (void) w_beta; (void) ab_bf16;
    (void) n_in; (void) S; (void) h_k; (void) h_v; (void) eps; (void) dt_bias; (void) ssm_a; (void) z; (void) ssm_norm;
    (void) out_eps; (void) h_out; (void) ab_out; (void) y; (void) yq; (void) pf; (void) pf_bytes; (void) s;
    return false;
#else
    if (!gdn_mid_ok(S, h_k, h_v, d_conv, n_in)) return false;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(h_v);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = gdn_mid_smem(n_in, ab_bf16);
    cfg.stream = s;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = h_v / h_k;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    int na = 1;
    if (pdl_attr_ok(s)) {
        at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[1].val.programmaticStreamSerializationAllowed = 1;
        na = 2;
    }
    cfg.attrs = at;
    cfg.numAttrs = na;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, gdn_mid_kernel<128>, state, conv_state, qkv, conv_w, d_conv, x,
                                             w_alpha, w_beta, ab_bf16, n_in, h_k, h_v, eps, 1.0f / std::sqrt((float) S), dt_bias,
                                             ssm_a, z, ssm_norm, out_eps, h_out, ab_out, y, (Q81*) yq,
                                             (const uint8_t*) pf, pf_bytes);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qwen35 gdn_mid: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
#endif
}
void attn_prep_rows(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                    float eps, int n_head, int n_head_kv, int head_dim, int n_rot, float rope_base, int64_t p0, int T,
                    uint16_t* kc, uint16_t* vc, float* q, cudaStream_t s, int kv) {
    if (T <= 0) return;
    if (head_dim != kD) {
        std::fprintf(stderr, "qwen35 attn_prep_rows: head_dim %d (the kernels take %d)\n", head_dim, kD);
        return;
    }
    if (kv != 0) {
        kv_switch(kv, [&](auto K) {
            (g_yarn ? attn_prep_q4_kernel<K(), true> : attn_prep_q4_kernel<K(), false>)
                <<<dim3((unsigned) (n_head + n_head_kv), (unsigned) T), kD, 0, s>>>(
                q_full, k, v, q_norm, k_norm, eps, n_head, n_head_kv, n_rot, rope_base, p0, kc, vc, q, mrope_table());
        });
        check("attn_prep_rows");
        return;
    }
    (g_yarn ? attn_prep_rows_kernel<true> : attn_prep_rows_kernel<false>)
        <<<dim3((unsigned) (n_head + n_head_kv), (unsigned) T), kD, 0, s>>>(
        q_full, k, v, q_norm, k_norm, eps, n_head, n_head_kv, n_rot, rope_base, p0, kc, vc, q, mrope_table());
    check("attn_prep_rows");
}
// the prompt / window kernels' query-head groups: 8 warps x HW heads (HW 1, 2, 4), whole warps - up to 8 heads, an even
// count up to 16, a multiple of 4 up to 32 (the dense Qwen3.8-27B's 6, qwen4exp's 12, Ornith's 8 / 16 / 32)
static bool attn_group_ok(int G) { return G >= 1 && (G <= 8 || (G <= 16 && G % 2 == 0) || (G <= 32 && G % 4 == 0)); }
static bool g_groups_tc = false;
void attn_prompt_groups_tc(bool on) { g_groups_tc = on; }
void attn_prompt(const float* q, const uint16_t* kc, const uint16_t* vc, int n_head, int n_head_kv, int head_dim,
                 int64_t p0, int T, float scale, float* out, cudaStream_t s, int kv) {
    if (T <= 0) return;
    const int G = n_head_kv > 0 ? n_head / n_head_kv : 0;
    if (head_dim != kD || G * n_head_kv != n_head || !attn_group_ok(G)) {
        std::fprintf(stderr, "qwen35 attn_prompt: head_dim %d, heads %d / %d (a group of up to 8, 16 even or 32 by 4)\n", head_dim,
                     n_head, n_head_kv);
        return;
    }
#if defined(STRATA_USE_HIP)
    constexpr int kPmode = 2;   // (no prompt_flash_attn here: the MoE models' groups of 8 / 12 come this way for every prompt)
#else
    constexpr int kPmode = 0;
#endif
    static const int pmode = [] { const char* v = getenv("STRATA_Q35_PATTN"); return v ? std::atoi(v) : kPmode; }();
    // a group under 16 where the engine asked for it (attn_prompt_groups_tc: the dense qwen35, Qwen3.8-27B's 6), and
    // the MoE models' with STRATA_Q35_PATTN=2 (HIP's default; 0: they keep the F32 kernel): attn_prompt_tcg_kernel
    // (STRATA_Q35_PATTN=1: the F32 kernel below for all)
    if (pmode != 1 && (g_groups_tc || pmode == 2) && G < 16 && G >= 2) {
        // (the scratch and its size a device: a layer split calls this on each of its GPUs)
        static constexpr int kScrDevs = 16;
        static wh16* q16s[kScrDevs] = {};
        static size_t caps[kScrDevs] = {};
        static bool okg[4] = {false, false, false, false};
        int dev = 0;
        const bool dev_ok = cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kScrDevs;
        wh16* q16g = dev_ok ? q16s[dev] : nullptr;
        const size_t n = (size_t) T * n_head * kD, need = n + (size_t) 16 * kD;   // (+ a warp's rows past the end)
        if (dev_ok && need > caps[dev]) {
            if (q16g != nullptr) cudaFree(q16g);
            q16g = nullptr;
            caps[dev] = 0;
            if (cudaMalloc(&q16g, need * sizeof(wh16)) == cudaSuccess) {
                caps[dev] = need;
                strata::clear_now(q16g, 0, need * sizeof(wh16));
            } else {
                q16g = nullptr;
                cudaGetLastError();
            }
            q16s[dev] = q16g;
        }
        if (!okg[kv & 3]) {
            if (kv != 0)
                kv_switch(kv, [&](auto K) {
                    okg[K()] = cudaFuncSetAttribute(attn_prompt_tcg_kernel<K()>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                    (int) kPromptTcSmem) == cudaSuccess;
                });
            else
                okg[0] = cudaFuncSetAttribute(attn_prompt_tcg_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              (int) kPromptTcSmem) == cudaSuccess;
        }
        if (q16g != nullptr && okg[kv & 3]) {
            q16_scale_grp_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(q, T, n_head, G, scale, q16g);
            const int TB = (kPT * 16) / G;
            const dim3 tg((unsigned) ((T + TB - 1) / TB), (unsigned) n_head_kv);
            if (kv != 0)
                kv_switch(kv, [&](auto K) {
                    attn_prompt_tcg_kernel<K()><<<tg, 256, kPromptTcSmem, s>>>(q16g, kc, vc, n_head, n_head_kv, G, p0, T, out);
                });
            else
                attn_prompt_tcg_kernel<0><<<tg, 256, kPromptTcSmem, s>>>(q16g, kc, vc, n_head, n_head_kv, G, p0, T, out);
            check("attn_prompt");
            return;
        }
        cudaGetLastError();
    }
    if (pmode != 1 && G == 16) {
        // the scaled q in FP16 for the tensor-core kernel (a scratch kept between calls; qwen35moe runs on one GPU)
        static wh16* q16 = nullptr;
        static size_t cap = 0;
        static bool smem_ok = false, smem_okq[4] = {false, false, false, false};
        const size_t n = (size_t) T * n_head * kD;
        if (n > cap) {
            if (q16 != nullptr) cudaFree(q16);
            q16 = nullptr;
            cap = 0;
            if (cudaMalloc(&q16, n * sizeof(wh16)) == cudaSuccess) cap = n;
            else cudaGetLastError();
        }
        if (kv == 0 && !smem_ok)
            smem_ok = cudaFuncSetAttribute(attn_prompt_tc_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           (int) kPromptTcSmem) == cudaSuccess;
        if (kv != 0 && !smem_okq[kv & 3])
            kv_switch(kv, [&](auto K) {
                smem_okq[K()] = cudaFuncSetAttribute(attn_prompt_tc_kernel<K()>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     (int) kPromptTcSmem) == cudaSuccess;
            });
        if (q16 != nullptr && (kv != 0 ? smem_okq[kv & 3] : smem_ok)) {
            q16_scale_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(q, n, scale, q16);
            const dim3 tg((unsigned) ((T + kPT - 1) / kPT), (unsigned) n_head_kv);
            if (kv != 0)
                kv_switch(kv, [&](auto K) {
                    attn_prompt_tc_kernel<K()><<<tg, 256, kPromptTcSmem, s>>>(q16, kc, vc, n_head, n_head_kv, p0, T, out);
                });
            else
            attn_prompt_tc_kernel<0><<<tg, 256, kPromptTcSmem, s>>>(
                q16, kc, vc, n_head, n_head_kv, p0, T, out);
            check("attn_prompt");
            return;
        }
        cudaGetLastError();
    }
    const dim3 grid((unsigned) ((T + 3) / 4), (unsigned) n_head_kv);
    if (kv != 0) {
        kv_switch(kv, [&](auto K) {
            if (G <= 8) attn_prompt_kernel<1, K()><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, out);
            else if (G <= 16) attn_prompt_kernel<2, K()><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, out);
            else attn_prompt_kernel<4, K()><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, out);
        });
    } else if (G <= 8) attn_prompt_kernel<1, 0><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, out);
    else if (G <= 16) attn_prompt_kernel<2, 0><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, out);
    else attn_prompt_kernel<4, 0><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, out);
    check("attn_prompt");
}
size_t attn_window_floats(int n_head, int head_dim, int max_ctx, int max_rows) {
    const size_t chunks = std::max<size_t>(((size_t) max_ctx + kWinChunk - 1) / kWinChunk + 1, kMinChunks);
    return (size_t) max_rows * n_head * chunks * ((size_t) head_dim + 2);
}
bool attn_window_exact(int n_head, int n_head_kv, int64_t p0, int T) {
    static const bool plain = [] { const char* v = getenv("STRATA_Q35_ATTN"); return v == nullptr || std::atoi(v) != 1; }() &&
                              getenv("STRATA_Q35_ATTN_CHUNK") == nullptr && getenv("STRATA_Q35_ATTN_CHUNK_MIN") == nullptr;
    const int G = n_head_kv > 0 ? n_head / n_head_kv : 0;
    return plain && T > 0 && G > 0 && G * n_head_kv == n_head && G % 8 == 0 && G <= 64 &&
           split_chunk(p0 + 1) == split_chunk(p0 + T);   // (attn_split takes both calls, with the same chunks)
}
void attn_window(const float* q, const uint16_t* kc, const uint16_t* vc, int n_head, int n_head_kv, int head_dim,
                 int64_t p0, int T, float scale, float* part, float* out, cudaStream_t s, int kv) {
    if (T <= 0) return;
    const int G = n_head_kv > 0 ? n_head / n_head_kv : 0;
    if (head_dim != kD || G * n_head_kv != n_head || !attn_group_ok(G)) {
        std::fprintf(stderr, "qwen35 attn_window: head_dim %d, heads %d / %d (a group of up to 8, 16 even or 32 by 4)\n", head_dim,
                     n_head, n_head_kv);
        return;
    }
    if (attn_split(q, kc, vc, n_head, n_head_kv, p0, T, scale, part, out, s, kv)) {
        check("attn_window");
        return;
    }
    const int n_chunks = (int) ((p0 + T + kWinChunk - 1) / kWinChunk);
    const dim3 grid((unsigned) ((T + 3) / 4), (unsigned) n_head_kv, (unsigned) n_chunks);
    if (kv != 0) {
        kv_switch(kv, [&](auto K) {
            if (G <= 8) attn_window_kernel<1, K()><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, part, n_chunks);
            else if (G <= 16) attn_window_kernel<2, K()><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, part, n_chunks);
            else attn_window_kernel<4, K()><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, part, n_chunks);
        });
    } else if (G <= 8) attn_window_kernel<1, 0><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, part, n_chunks);
    else if (G <= 16) attn_window_kernel<2, 0><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, part, n_chunks);
    else attn_window_kernel<4, 0><<<grid, 256, 0, s>>>(q, kc, vc, n_head, n_head_kv, p0, T, scale, part, n_chunks);
    pdl_launch(attn_merge_kernel, dim3((unsigned) n_head, (unsigned) T), kD, 0, s, part, n_chunks, out);
    check("attn_window");
}
void attn_gate_rows(float* o, const float* q_full, int T, int n_head, int head_dim, cudaStream_t s, int kv) {
    if (T <= 0 || head_dim != kD) return;
    if (kv == 1 || kv == 3) {   // (a rotated V: the output back)
        attn_gate_q4_kernel<<<dim3((unsigned) n_head, (unsigned) T), kD, 0, s>>>(o, q_full, n_head);
        check("attn_gate_rows");
        return;
    }
    attn_gate_rows_kernel<<<dim3((unsigned) n_head, (unsigned) T), kD, 0, s>>>(o, q_full, n_head);
    check("attn_gate_rows");
}
void attn_kv_rows(const float* k, const float* v, const float* k_norm, float eps, int n_head_kv, int head_dim, int n_rot,
                  float rope_base, int64_t p0, int T, uint16_t* kc, uint16_t* vc, cudaStream_t s, int kv) {
    if (T <= 0 || head_dim != kD) return;
    if (kv != 0) {
        kv_switch(kv, [&](auto K) {
            (g_yarn ? attn_prep_q4_kernel<K(), true> : attn_prep_q4_kernel<K(), false>)
                <<<dim3((unsigned) n_head_kv, (unsigned) T), kD, 0, s>>>(
                k, k, v, k_norm, k_norm, eps, 0, n_head_kv, n_rot, rope_base, p0, kc, vc, nullptr, mrope_table());
        });
        check("attn_kv_rows");
        return;
    }
    // n_head 0: every block a KV head (the q blocks come first in attn_prep_rows_kernel's numbering)
    (g_yarn ? attn_prep_rows_kernel<true> : attn_prep_rows_kernel<false>)
        <<<dim3((unsigned) n_head_kv, (unsigned) T), kD, 0, s>>>(k, k, v, k_norm, k_norm, eps, 0,
                                                                                n_head_kv, n_rot, rope_base, p0, kc, vc,
                                                                                nullptr, mrope_table());
    check("attn_kv_rows");
}
bool top_prob_m(const float* logits, int n, const int* tok, const float* mx, float* out, cudaStream_t s) {
    if (n <= 0) return false;
    constexpr int kDevs = 64;
    static float* buf[kDevs] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDevs) return false;
    if (buf[dev] == nullptr) {
        float* p = nullptr;
        if (cudaMalloc(&p, 64) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        strata::clear_now(p, 0, 64);
        buf[dev] = p;
    }
    top_prob_m_kernel<<<8, 256, 0, s>>>(logits, n, tok, mx, out, buf[dev], (unsigned int*) (buf[dev] + 8));
    check("top_prob_m");
    return true;
}
void top_prob(const float* logits, int n, const int* tok, float* out, cudaStream_t s) {
    if (n <= 0) return;
    top_prob_kernel<<<1, 256, 0, s>>>(logits, n, tok, out);
    check("top_prob");
}
void argmax_top_prob(const float* logits, int n, int* tok, float* conf, cudaStream_t s) {
    // the drafter's pick and its probability: argmax_cols (argmax_mb's blocks, its picked value = the max) then
    // top_prob_m - the same index and the same bits as argmax + top_prob, ~18 us instead of ~58 (nsys, RTX 5090,
    // 248K vocab).
    // STRATA_Q4X_TOPP_FAST=0: argmax + top_prob
    static const bool on = [] { const char* v = getenv("STRATA_Q4X_TOPP_FAST"); return v == nullptr || std::atoi(v) != 0; }();
    constexpr int kDevs = 64;
    static float* mx[kDevs] = {};
    int dev = 0;
    if (on && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kDevs) {
        if (mx[dev] == nullptr && cudaMalloc(&mx[dev], 16) != cudaSuccess) {
            (void) cudaGetLastError();
            mx[dev] = nullptr;
        }
        if (mx[dev] != nullptr && strata::kernels::glmf::argmax_cols(logits, n, (size_t) n, 1, tok, mx[dev], s) &&
            top_prob_m(logits, n, tok, mx[dev], conf, s))
            return;
    }
    strata::kernels::glmf::argmax(logits, n, tok, s);
    top_prob(logits, n, tok, conf, s);
}
void shexp_gate_rows(const float* x, const float* w, float* ffn, int T, int n, cudaStream_t s) {
    if (T <= 0) return;
    shexp_gate_rows_kernel<<<T, 256, 0, s>>>(x, w, ffn, n);
    check("shexp_gate_rows");
}

void hc4_combine_norm(float* R, const float* out, const float* inject, int inj_stride, const float* gamma, float eps,
                      int n_embd, int hc, int T, float* xn, cudaStream_t s, void* xq) {
    if (T <= 0) return;
    if (xq != nullptr && n_embd % 256 != 0) {
        std::fprintf(stderr, "q35 hc4_combine_norm: the q8_1 output needs n_embd %% 256 == 0 (%d)\n", n_embd);
        return;
    }
#if !defined(STRATA_USE_HIP)
    // STRATA_Q4X_HC_CLUSTER (default on, sm_90+, n_embd a multiple of 256 up to 2048): a stream over a cluster of
    // n_embd / 256 blocks (hc4_combine_norm_cl_kernel, the same bits); 0: a block a stream
    static const int cl_cc = [] {
        const char* v = getenv("STRATA_Q4X_HC_CLUSTER");
        if (v != nullptr && std::atoi(v) == 0) return 0;
        int dev = 0, cc = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev);
        return cc;
    }();
    // (no PDL edge inside a captured graph: verify segments captured with one waited 30-300 us at their graph launch -
    // nsys, Qwen4-35B-A3B MTP on an RTX 5090)
    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
    const bool capturing = cudaStreamIsCapturing(s, &cst) != cudaSuccess || cst != cudaStreamCaptureStatusNone;
    // (a prompt's rows fill the GPU by themselves: there a cluster a stream only waits on its barriers - RTX 5090, 1024
    // rows: 0.033 against 0.005 ms a token over Qwen4-35B's 80 mixes; the cluster is for the decode's few rows)
    if (cl_cc >= 9 && n_embd % 256 == 0 && n_embd / 256 >= 2 && n_embd / 256 <= 8 && T <= 32) {
        const int nb = n_embd / 256;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3((unsigned) (hc * nb), (unsigned) T);
        cfg.blockDim = dim3(256);
        cfg.stream = s;
        cudaLaunchAttribute at[2];
        at[0].id = cudaLaunchAttributeClusterDimension;
        at[0].val.clusterDim.x = (unsigned) nb;
        at[0].val.clusterDim.y = 1;
        at[0].val.clusterDim.z = 1;
        int na = 1;
        if (!capturing && pdl_attr_ok(s)) {
            at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[1].val.programmaticStreamSerializationAllowed = 1;
            na = 2;
        }
        cfg.attrs = at;
        cfg.numAttrs = na;
        if (cudaLaunchKernelEx(&cfg, hc4_combine_norm_cl_kernel, R, out, inject, gamma, eps, n_embd, hc, inj_stride, xn,
                               (Q81*) xq) == cudaSuccess)
            return;
        (void) cudaGetLastError();   // (refused: the block-a-stream kernel)
    }
#endif
#if defined(STRATA_USE_HIP)
    if ((hip_path() & 4) && n_embd % 256 == 0 && n_embd <= 2048 && T <= 65535) {
        hc4_combine_norm_w_kernel<<<dim3((unsigned) hc, (unsigned) T), 1024, 0, s>>>(R, out, inject, gamma, eps, n_embd, hc,
                                                                                      inj_stride, xn, (Q81*) xq);
        check("hc4_combine_norm (1024 threads)");
        return;
    }
#endif
    pdl_launch(hc4_combine_norm_kernel, dim3((unsigned) hc, (unsigned) T), 256, 0, s, R, out, inject, gamma, eps, n_embd, hc,
                                                                            inj_stride, xn, (Q81*) xq);
    check("hc4_combine_norm");
}
void gather_rows(const uint16_t* kc, const uint16_t* vc, const int32_t* ids, int n, int row, uint16_t* ks, uint16_t* vs,
                 cudaStream_t s, int kv) {
    if (n <= 0) return;
    if (kv == 1) gather_rows_q_kernel<1, 1><<<n, 128, 0, s>>>(kc, vc, ids, row, ks, vs);
    else if (kv == 2) gather_rows_q_kernel<2, 2><<<n, 128, 0, s>>>(kc, vc, ids, row, ks, vs);
    else if (kv == 3) gather_rows_q_kernel<2, 1><<<n, 128, 0, s>>>(kc, vc, ids, row, ks, vs);
    else gather_rows_kernel<<<n, 128, 0, s>>>(kc, vc, ids, row, ks, vs);
    check("gather_rows");
}
void silu_scale(float* x, int n, float a, cudaStream_t s, void* xq) {
    if (n <= 0) return;
    if (xq != nullptr && n % 32 != 0) {
        std::fprintf(stderr, "q35 silu_scale: the q8_1 output needs n %% 32 == 0 (%d)\n", n);
        return;
    }
    pdl_launch(silu_scale_kernel, (n + 255) / 256, 256, 0, s, x, n, a, (Q81*) xq);
    check("silu_scale");
}
void hc4_combine_norm16(float* R, const float* out, const float* inject, int inj_stride, const float* gamma, float eps,
                        int n_embd, int hc, int T, uint16_t* xn, cudaStream_t s) {
    if (T <= 0) return;
    pdl_launch(hc4_combine_norm16_kernel, dim3((unsigned) hc, (unsigned) T), 256, 0, s, R, out, inject, gamma, eps, n_embd,
               hc, inj_stride, xn);
    check("hc4_combine_norm16");
}
void hc4_mix16(const uint16_t* xn, const float* gate, int n_embd, int hc, int T, float* mixed, uint16_t* mixed16,
               cudaStream_t s) {
    if (T <= 0) return;
    pdl_launch(hc4_mix16_kernel, dim3((unsigned) ((n_embd + 255) / 256), (unsigned) T), 256, 0, s, xn, gate, n_embd, hc,
               mixed, mixed16);
    check("hc4_mix16");
}
void hc4_mix(const float* xn, const float* gate, int n_embd, int hc, int T, float* mixed, cudaStream_t s, void* xq) {
    if (T <= 0) return;
    if (xq != nullptr && n_embd % 32 != 0) {
        std::fprintf(stderr, "q35 hc4_mix: the q8_1 output needs n_embd %% 32 == 0 (%d)\n", n_embd);
        return;
    }
    pdl_launch(hc4_mix_kernel, dim3((unsigned) ((n_embd + 255) / 256), (unsigned) T), 256, 0, s, xn, gate, n_embd, hc, mixed,
                                                                                       (Q81*) xq);
    check("hc4_mix");
}

#if defined(STRATA_USE_HIP)
bool hc4_upmix_hip(const float* lo, int lr, int up_type, const void* up, const float* xn, int n_embd, int hc, int T,
                   float* gate, float* mixed, cudaStream_t s, void* xq) {
    // (Q8_0 up, hc 4, lo <= 512 a multiple of 32 (hc4_mix_kernel's q8_1: whole waves), n_embd a multiple of 32)
    if (up_type != 8 || hc != 4 || lr <= 0 || lr > 512 || lr % 32 != 0 || n_embd % 32 != 0 || T <= 0 || T > 65535)
        return false;
    hc4_upmix_q8_hip_kernel<<<dim3((unsigned) (n_embd / 32), (unsigned) T), 512, 0, s>>>(
        lo, 1.0f / (float) hc, lr, (const uint8_t*) up, xn, n_embd, hc, gate, mixed, (Q81*) xq);
    check("hc4_upmix_hip");
    return true;
}
#endif

void dffn_post(const void* xq, size_t bytes, void* req, unsigned int seq, int layer, int nt, cudaStream_t s) {
    dffn_post_kernel<<<1, 512, 0, s>>>((const uint4*) xq, bytes / 16, (unsigned int*) req, seq, layer, nt);
    check("dffn_post");
}
void dffn_wait_cols(const void* ans, unsigned int seq, float* out, int n, int cols, size_t ld, cudaStream_t s) {
    const int blocks = std::max(1, std::min(64, (int) (((size_t) n * cols + 1023) / 1024)));
    dffn_wait_cols_kernel<<<blocks, 256, 0, s>>>((const unsigned int*) ans, seq, out, n, cols, ld);
    check("dffn_wait_cols");
}
void dffn_wait(const void* ans, unsigned int seq, float* out, int n, cudaStream_t s, bool add) {
    const int blocks = std::max(1, std::min(32, (n + 1023) / 1024));
    dffn_wait_kernel<<<blocks, 256, 0, s>>>((const unsigned int*) ans, seq, out, n, add ? 1 : 0);
    check("dffn_wait");
}


// ---- sensenova_loop's two residual streams (qwen35_fast.hpp: mhc2_rows).  One block of kMhcT threads a row; a thread
// keeps its kMhcV columns of both streams in registers.  The router's math: ss = |s0|^2 + |s1|^2 over the 2n flat
// values, l[k] = (w[k] . [s0 | s1]) / sqrt(ss / 2n + 1e-6) + bias[k]; pre = sigmoid(l0, l1), post = 2 sigmoid(l2, l3),
// the mix exp(Sinkhorn(l4..l7)) - rows then columns, in log space, sink iterations - the branch pre0 s0 + pre1 s1.
namespace {
constexpr int kMhcT = 512;
constexpr int kMhcV = 16;   // n <= kMhcT * kMhcV (8,192)

__device__ __forceinline__ void mhc_block_sums(float* v, int m, float (*sh)[kMhcT / 32]) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int k = 0; k < m; ++k) {
        const float r = warp_sum(v[k]);
        if (lane == 0) sh[k][wid] = r;
    }
    __syncthreads();
    for (int k = 0; k < m; ++k) {
        float r = 0.0f;
        for (int j = 0; j < kMhcT / 32; ++j) r += sh[k][j];
        v[k] = r;
    }
    __syncthreads();
}

__global__ void __launch_bounds__(kMhcT) mhc2_rows_kernel(float* __restrict__ s0, float* __restrict__ s1, int ld, int n,
                                                          const float* __restrict__ y, int op,
                                                          const float* __restrict__ pk_in, int enter,
                                                          const float* __restrict__ w, const float* __restrict__ bias,
                                                          int sink, const float* __restrict__ nw, float eps,
                                                          float* __restrict__ x, uint16_t* __restrict__ x16,
                                                          float* __restrict__ pk_out) {
    __shared__ float sh[9][kMhcT / 32];
    __shared__ float gates[8];
    const int t = blockIdx.x;
    float* a = s0 + (size_t) t * ld;
    float* b = s1 + (size_t) t * ld;
    const float* yr = y != nullptr ? y + (size_t) t * n : nullptr;
    float va[kMhcV], vb[kMhcV];
    float m00 = 0, m01 = 0, m10 = 0, m11 = 0, p0 = 0, p1 = 0;
    if (op >= 2) {
        const float* pk = pk_in + (size_t) t * 8;
        p0 = pk[0]; p1 = pk[1]; m00 = pk[2]; m01 = pk[3]; m10 = pk[4]; m11 = pk[5];
    }
    const bool keep_b = op != 3;   // (leaving: stream 1 is done with)
#pragma unroll
    for (int j = 0; j < kMhcV; ++j) {
        const int i = threadIdx.x + j * kMhcT;
        float u = 0.0f, v = 0.0f;
        if (i < n) {
            u = a[i];
            if (op == 1) {
                u += yr[i];
            } else if (op >= 2) {
                const float bv = b[i], yv = yr[i];
                const float na = m00 * u + m01 * bv + p0 * yv;
                const float nb = m10 * u + m11 * bv + p1 * yv;
                u = op == 3 ? 0.5f * (na + nb) : na;
                v = nb;
            } else if (!enter) {
                v = b[i];
            }
            if (enter) v = u;
            if (op != 0) a[i] = u;
            if ((op >= 2 && keep_b) || enter) b[i] = v;
        }
        va[j] = u;
        vb[j] = v;
    }
    float acc[9];
    if (w != nullptr) {   // the router
        for (int k = 0; k < 9; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int j = 0; j < kMhcV; ++j) {
            const int i = threadIdx.x + j * kMhcT;
            if (i >= n) continue;
            acc[8] += va[j] * va[j] + vb[j] * vb[j];
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += w[(size_t) k * 2 * n + i] * va[j] + w[(size_t) k * 2 * n + n + i] * vb[j];
        }
        mhc_block_sums(acc, 9, sh);
        if (threadIdx.x == 0) {
            const float r = rsqrtf(acc[8] / (2.0f * (float) n) + 1e-6f);
            float l[8];
            for (int k = 0; k < 8; ++k) l[k] = acc[k] * r + bias[k];
            gates[0] = 1.0f / (1.0f + expf(-l[0]));
            gates[1] = 1.0f / (1.0f + expf(-l[1]));
            gates[2] = 2.0f / (1.0f + expf(-l[2]));
            gates[3] = 2.0f / (1.0f + expf(-l[3]));
            float m[2][2] = {{l[4], l[5]}, {l[6], l[7]}};
            for (int it = 0; it < sink; ++it) {
                for (int rr = 0; rr < 2; ++rr) {
                    const float mx = fmaxf(m[rr][0], m[rr][1]);
                    const float lse = mx + logf(expf(m[rr][0] - mx) + expf(m[rr][1] - mx));
                    m[rr][0] -= lse;
                    m[rr][1] -= lse;
                }
                for (int c = 0; c < 2; ++c) {
                    const float mx = fmaxf(m[0][c], m[1][c]);
                    const float lse = mx + logf(expf(m[0][c] - mx) + expf(m[1][c] - mx));
                    m[0][c] -= lse;
                    m[1][c] -= lse;
                }
            }
            gates[4] = expf(m[0][0]);
            gates[5] = expf(m[0][1]);
            gates[6] = expf(m[1][0]);
            gates[7] = expf(m[1][1]);
            float* po = pk_out + (size_t) t * 8;
            po[0] = gates[2]; po[1] = gates[3];
            po[2] = gates[4]; po[3] = gates[5]; po[4] = gates[6]; po[5] = gates[7];
            po[6] = gates[0]; po[7] = gates[1];
        }
        __syncthreads();
        const float g0 = gates[0], g1 = gates[1];
#pragma unroll
        for (int j = 0; j < kMhcV; ++j) va[j] = g0 * va[j] + g1 * vb[j];
    }
    // x = rms(branch) * nw (the branch: the routed mix, else stream 0)
    float ss[1] = {0.0f};
#pragma unroll
    for (int j = 0; j < kMhcV; ++j) ss[0] += va[j] * va[j];
    mhc_block_sums(ss, 1, sh);
    const float inv = rsqrtf(ss[0] / (float) n + eps);
#pragma unroll
    for (int j = 0; j < kMhcV; ++j) {
        const int i = threadIdx.x + j * kMhcT;
        if (i >= n) continue;
        const float o = va[j] * inv * nw[i];
        x[(size_t) t * n + i] = o;
        if (x16 != nullptr) x16[(size_t) t * n + i] = f2h(o);
    }
}
}  // namespace

void mhc2_rows(float* s0, float* s1, int ld, int n, int T, const float* y, int op, const float* pk_in, bool enter,
               const float* w, const float* bias, int sink, const float* nw, float eps, float* x, void* x16,
               float* pk_out, cudaStream_t s) {
    if (T <= 0) return;
    if (n > kMhcT * kMhcV) {
        std::fprintf(stderr, "qwen35 mhc2_rows: n_embd %d > %d\n", n, kMhcT * kMhcV);
        return;
    }
    mhc2_rows_kernel<<<T, kMhcT, 0, s>>>(s0, s1, ld, n, y, op, pk_in, enter ? 1 : 0, w, bias, sink, nw, eps, x,
                                         (uint16_t*) x16, pk_out);
    check("mhc2_rows");
}

void set_rope_yarn(const float* freq, int half, float mscale) {
    const int on = freq != nullptr && half > 0 && half <= 128 ? 1 : 0;
    if (on) {
        cudaMemcpyToSymbol(c_yarn_freq, freq, (size_t) half * sizeof(float));
        cudaMemcpyToSymbol(c_yarn_ms, &mscale, sizeof(float));
    }
    g_yarn = on != 0;
    check("set_rope_yarn");
}

// strata/kernels/module_warm.hpp: this file's module loaded now (CUDA's lazy loading: else at its first launch)
void warm_module() {
#if !defined(__HIPCC__)
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, add_rms_rows_kernel) != cudaSuccess) cudaGetLastError();
#endif
}

}  // namespace strata::kernels::q35
