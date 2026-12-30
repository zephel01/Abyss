// src/kernels/cuda/fp4_sparse_down.cu - see include/strata/kernels/fp4_sparse_down.hpp.
//
// Adapted from Basalt (MIT, third_party/basalt): src/kernels/cuda/mxfp4_down_sparse.cuh's layout and column walk
// (sp_entry, sp_decode).  Changed: the masks come from the staged codes inside the block, one launch gives the weighted sum
// (the last block of a row chunk adds the experts' rows in plan order), the plan and a window's columns as moe_down's.
#include "strata/kernels/fp4_sparse_down.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels::fp4s {
#if !defined(STRATA_USE_HIP)
namespace {
constexpr int WARPS = 8, Q8 = 36, NGMAX = kMaxFF / 32;

template<int CH> __device__ __forceinline__ uint32_t load_col(const uint8_t* p) {
    if constexpr (CH == 1) return (uint32_t) __ldg(p);
    else return (uint32_t) __ldg((const uint16_t*) p);
}
__device__ __forceinline__ float e8m0_half(uint32_t e) {
    return e <= 1 ? __uint_as_float(e == 0 ? 0x00200000u : 0x00400000u) : __uint_as_float((e - 1u) << 23);
}
// a lane's 2 * CH rows in the order decode() gives them
__device__ __forceinline__ int row_of(int b, int lo) { return lo + 2 * (b >> 2) + ((b & 3) >> 1) + 32 * (b & 1); }
// a lane's CH bytes of a column -> the doubled E2M1 values, four int8 a word
__device__ __forceinline__ uint32_t decode(uint32_t x) {
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, x), neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, x);
    return __byte_perm(pos, neg, 0x3210u | ((x & 0x8888u) >> 1));
}

template<int CH>
__global__ void __launch_bounds__(WARPS * 32, 3) down_kernel(const Args a) {
    constexpr int R = 2 * CH, ROWS = 64 * CH;
    __shared__ __align__(16) uint8_t sq[NGMAX * Q8];
    __shared__ __align__(16) uint8_t ssc[NGMAX * ROWS];
    __shared__ float sred[WARPS][ROWS];
    __shared__ bool last;
    STRATA_PDL_ENTRY();
    const int chunk = blockIdx.x, e = blockIdx.y, col = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ng = a.n_ff >> 5, r0 = chunk * ROWS, E = a.n_embd;
    const unsigned long long* plan_ptr = a.cols != nullptr ? a.cols[col].plan_ptr : a.plan_ptr;
    const float* plan_w = a.cols != nullptr ? a.cols[col].plan_w : a.plan_w;
    float* part = a.part + ((size_t) col * a.k) * E;
    const unsigned long long ptr = plan_ptr[e];
    if (ptr != 0ull) {
        const uint8_t* wd = (const uint8_t*) ptr + a.down_off;
        const size_t gbytes = (size_t) E * 17u;
        const uint32_t* hrow = (const uint32_t*) ((const uint8_t*) a.hq + (size_t) col * a.hq_cs) + (size_t) e * ng * (Q8 / 4);
        for (int u = tid; u < ng * (Q8 / 4); u += WARPS * 32) ((uint32_t*) sq)[u] = hrow[u];
        for (int u = tid; u < ng * (ROWS / 16); u += WARPS * 32) {
            const int cg = u / (ROWS / 16), p = u % (ROWS / 16);
            ((uint4*) ssc)[u] = __ldg((const uint4*) (wd + (size_t) cg * gbytes + r0 + p * 16));
        }
        __syncthreads();
        const int cw0 = (warp * ng) / WARPS, cw1 = ((warp + 1) * ng) / WARPS;
        const uint32_t cstride = (uint32_t) (E >> 1);
        const uint8_t* colbase = wd + E + (r0 >> 1) + lane * CH;
        const int lo = ((lane * CH) >> 5) * 64 + ((lane * CH) & 31);
        float acc[R];
#pragma unroll
        for (int b = 0; b < R; ++b) acc[b] = 0.0f;
        for (int wb = cw0; wb < cw1; wb += 32) {
            uint32_t m = 0u;   // lane l: group wb + l's columns whose code is not zero
            if (wb + lane < cw1) {
                const uint32_t* q = (const uint32_t*) (sq + (wb + lane) * Q8 + 4);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t v = q[i], nz = ((v & 0x7F7F7F7Fu) + 0x7F7F7F7Fu | v) & 0x80808080u;
                    m |= ((nz >> 7) * 0x10204080u >> 28 & 15u) << (4 * i);
                }
            }
            const int pc = (__popc(m) + 3) & ~3;   // a group's items, padded: four items in a row share a group
            int P = pc;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, P, o);
                if (lane >= o) P += v;
            }
            const int T = __shfl_sync(0xffffffffu, P, 31);
            int cur = -1, isum[R];
#pragma unroll
            for (int b = 0; b < R; ++b) isum[b] = 0;
            const auto flush = [&]() {
                const float d = __low2float(*(const half2*) (sq + (wb + cur) * Q8));
#pragma unroll
                for (int b = 0; b < R; ++b) {
                    acc[b] = __fmaf_rn(__fmul_rn(e8m0_half(ssc[(wb + cur) * ROWS + row_of(b, lo)]), d), (float) isum[b], acc[b]);
                    isum[b] = 0;
                }
            };
            for (int base = 0; base < T; base += 32) {
                const int t = base + lane;   // lane j resolves item base + j: its group and column, or padding
                int k = 0;
#pragma unroll
                for (int s = 16; s >= 1; s >>= 1)
                    if (__shfl_sync(0xffffffffu, P, (k + s - 1) & 31) <= t) k += s;
                k = min(k, 31);
                const uint32_t mk = __shfl_sync(0xffffffffu, m, k);
                int r = t - (__shfl_sync(0xffffffffu, P, k) - __shfl_sync(0xffffffffu, pc, k));
                const bool real = t < T && r < __popc(mk);
                int c = 0;
                uint32_t x = mk;
#pragma unroll
                for (int s = 16; s >= 1; s >>= 1) {
                    const int cl = __popc(x & ((1u << s) - 1u));
                    if (r >= cl) { r -= cl; x >>= s; c += s; }
                }
                const int nb = min(32, T - base), k_last = __shfl_sync(0xffffffffu, k, nb - 1);
                if (t >= T) k = k_last;
                const uint32_t off = real ? (uint32_t) (wb + k) * (uint32_t) gbytes + (uint32_t) c * cstride : ~0u;
                const uint32_t q = real ? (uint32_t) sq[(wb + k) * Q8 + 4 + c] : 0u;
                const uint32_t q1 = __shfl_down_sync(0xffffffffu, q, 1), q2 = __shfl_down_sync(0xffffffffu, q, 2),
                               q3 = __shfl_down_sync(0xffffffffu, q, 3);
                const uint32_t Q = q | q1 << 8 | q2 << 16 | q3 << 24;
                uint32_t wv[32];
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const uint32_t oj = __shfl_sync(0xffffffffu, off, j);
                    wv[j] = oj != ~0u ? load_col<CH>(colbase + oj) : 0u;
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int ku = __shfl_sync(0xffffffffu, k, 4 * u), Qu = (int) __shfl_sync(0xffffffffu, Q, 4 * u);
                    if (ku != cur) {
                        if (cur >= 0) flush();
                        cur = ku;
                    }
                    const uint32_t w0 = decode(wv[4 * u]), w1 = decode(wv[4 * u + 1]), w2 = decode(wv[4 * u + 2]),
                                   w3 = decode(wv[4 * u + 3]);
                    const uint32_t p = __byte_perm(w0, w1, 0x5140u), n = __byte_perm(w2, w3, 0x5140u);
                    isum[0] = __dp4a((int) __byte_perm(p, n, 0x5410u), Qu, isum[0]);
                    isum[1] = __dp4a((int) __byte_perm(p, n, 0x7632u), Qu, isum[1]);
                    if constexpr (CH > 1) {
                        const uint32_t p2 = __byte_perm(w0, w1, 0x7362u), n2 = __byte_perm(w2, w3, 0x7362u);
                        isum[2] = __dp4a((int) __byte_perm(p2, n2, 0x5410u), Qu, isum[2]);
                        isum[3] = __dp4a((int) __byte_perm(p2, n2, 0x7632u), Qu, isum[3]);
                    }
                }
            }
            if (cur >= 0) flush();
        }
#pragma unroll
        for (int b = 0; b < R; ++b) sred[warp][row_of(b, lo)] = acc[b];
        __syncthreads();
        if (tid < ROWS) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) s += sred[w][tid];
            part[(size_t) e * E + r0 + tid] = s;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(a.cnt + (size_t) col * gridDim.x + chunk, (unsigned) a.k - 1u) == (unsigned) a.k - 1u;
    }
    __syncthreads();
    if (!last || tid >= ROWS) return;
    __threadfence();
    float s = 0.0f;
    for (int i = 0; i < a.k; ++i)
        if (plan_ptr[i] != 0ull) s += plan_w[i] * __ldcg(part + (size_t) i * E + r0 + tid);
    a.out[(size_t) col * a.out_cs + r0 + tid] = s;
}

// back to rows (ggml's MXFP4 blocks) for the prompt's product: a block writes 64 rows x 16 groups of an expert (272 bytes a
// row: whole 16-byte words) through shared memory
__global__ void __launch_bounds__(256) to_rows_kernel(const uint8_t* __restrict__ w, size_t stride, uint8_t* __restrict__ dst,
                                                      size_t dst_stride, int E, int ng, const int* __restrict__ bounds) {
    __shared__ __align__(16) uint8_t sm[64][272];
    __shared__ __align__(16) uint8_t raw[16][32][32], sc[16][64];   // [group][column][byte: two rows], the scales
    const int seg = blockIdx.x % (ng / 16), chunk = blockIdx.x / (ng / 16), e = blockIdx.y;
    if (bounds[e + 1] == bounds[e]) return;   // (no rows this chunk: never read)
    const int tid = threadIdx.x;
    const uint8_t* wd = w + (size_t) e * stride;
    const size_t cs = (size_t) E / 2, gs = (size_t) E * 17;
#pragma unroll
    for (int u = tid; u < 1024; u += 256) {
        const int g = u >> 6, c = (u >> 1) & 31, h = (u & 1) * 16;
        *(uint4*) &raw[g][c][h] = __ldg((const uint4*) (wd + (size_t) (seg * 16 + g) * gs + E + (size_t) c * cs + chunk * 32 + h));
    }
    if (tid < 64) {
        const int g = tid >> 2, h = (tid & 3) * 16;
        *(uint4*) &sc[g][h] = __ldg((const uint4*) (wd + (size_t) (seg * 16 + g) * gs + chunk * 64 + h));
    }
    __syncthreads();
#pragma unroll
    for (int u = tid; u < 512; u += 256) {   // four columns' bytes (and the four 16 on) of four lanes -> four bytes of eight rows
        const int g = u >> 5, l = ((u >> 2) & 7) * 4, q = (u & 3) * 4;
        uint32_t lo[4], hi[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a = *(const uint32_t*) &raw[g][q + i][l], b = *(const uint32_t*) &raw[g][q + i + 16][l];
            lo[i] = (a & 0x0F0F0F0Fu) | (b & 0x0F0F0F0Fu) << 4;
            hi[i] = (a >> 4 & 0x0F0F0F0Fu) | (b & 0xF0F0F0F0u);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint8_t *dl = sm[l + r] + g * 17 + 1 + q, *dh = sm[l + r + 32] + g * 17 + 1 + q;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                dl[i] = (uint8_t) (lo[i] >> (8 * r));
                dh[i] = (uint8_t) (hi[i] >> (8 * r));
            }
        }
    }
#pragma unroll
    for (int u = tid; u < 1024; u += 256) sm[u & 63][(u >> 6) * 17] = sc[u >> 6][u & 63];
    __syncthreads();
    uint8_t* d = dst + (size_t) e * dst_stride + (size_t) chunk * 64 * ng * 17 + (size_t) seg * 272;
    for (int u = threadIdx.x; u < 64 * 17; u += 256)
        *(uint4*) (d + (size_t) (u / 17) * ng * 17 + (u % 17) * 16) = ((const uint4*) sm[u / 17])[u % 17];
}
}  // namespace

bool to_rows(const void* w, size_t stride, void* dst, size_t dst_stride, int n, int n_embd, int n_ff, const int* bounds, cudaStream_t s) {
    const int ng = n_ff / 32;
    to_rows_kernel<<<dim3((unsigned) (n_embd / 64 * (ng / 16)), (unsigned) n), 256, 0, s>>>((const uint8_t*) w, stride, (uint8_t*) dst,
                                                                                         dst_stride, n_embd, ng, bounds);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "fp4_sparse_down to_rows: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}

bool supported(int d_type, int n_embd, int n_ff) {
    return d_type == 39 && n_embd % 128 == 0 && n_ff % 512 == 0 && n_ff <= kMaxFF && n_embd <= 8192;
}
bool down(const Args& a, int T, cudaStream_t s) {
    static const int ch_env = [] { const char* v = getenv("STRATA_NC_SPARSE_CH"); return v ? std::atoi(v) : 0; }();
    const int ch = ch_env == 1 || ch_env == 2 ? ch_env : 1;
    const dim3 grid((unsigned) (a.n_embd / (64 * ch)), (unsigned) a.k, (unsigned) T);
    if (ch == 1) pdl_launch(down_kernel<1>, grid, dim3(WARPS * 32), 0, s, a);
    else pdl_launch(down_kernel<2>, grid, dim3(WARPS * 32), 0, s, a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "fp4_sparse_down: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}
#else
bool supported(int, int, int) { return false; }
bool down(const Args&, int, cudaStream_t) { return false; }
bool to_rows(const void*, size_t, void*, size_t, int, int, int, const int*, cudaStream_t) { return false; }
#endif
}  // namespace strata::kernels::fp4s
