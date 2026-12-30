// src/kernels/cuda/qsa_row_attn.cu - see include/strata/kernels/qsa_row_attn.hpp (adapted from Basalt, MIT, and Infernix, Apache-2.0).
#include "strata/kernels/qsa_row_attn.hpp"

#include <cuda_fp16.h>

#include <cstdio>
#include <cstring>

namespace strata::kernels {
namespace {

#if defined(__HIPCC__)
#define STRATA_RA_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_RA_SM80 1
#else
#define STRATA_RA_SM80 0
#endif

constexpr int HD = 256, NWARP = 4, THREADS = NWARP * 32, TILE = 16;
constexpr int ROWB = HD * 2;             // bytes of an FP16 row
constexpr int TILEB = TILE * ROWB;       // bytes of a K (or V) tile
constexpr int OSTRIDE = HD + 16;         // floats of a merge row

struct Smem {
    alignas(16) unsigned char q[16 * ROWB];
    alignas(16) unsigned char stage[NWARP][2][TILEB];   // a warp's K tile and V tile; the merge's rows overlay them
    float qmax[NWARP], mw[NWARP][16], lw[NWARP][16];
};
static_assert(NWARP * 12 * OSTRIDE * 4 <= NWARP * 2 * TILEB);

// 16-byte piece c of row r lies at c ^ (r & 7): the rows one ldmatrix reads are on distinct banks
__device__ __forceinline__ int swz(int row, int c) { return row * ROWB + ((c ^ (row & 7)) << 4); }

#if STRATA_RA_SM80
__device__ __forceinline__ unsigned sa(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {   // m16n8k16, FP16 -> FP32
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void ldsm(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa(p)));
}
__device__ __forceinline__ void ldsm_t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(sa(p)));
}
__device__ __forceinline__ void ldsm_t2(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(sa(p)));
}
__device__ __forceinline__ void cp16(void* sm, const void* gm, bool ok) {   // (not ok: 16 zero bytes)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa(sm)), "l"(gm), "r"(ok ? 16 : 0));
}
#endif
__device__ __forceinline__ float ex2(float x) {
#if STRATA_RA_SM80
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int G>   // query heads a KV head
__global__ void __launch_bounds__(THREADS, 1)
qsa_row_attn_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                    const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int cap, int n_head_kv,
                    float scale_log2, float* __restrict__ out) {
#if STRATA_RA_SM80
    extern __shared__ __align__(16) unsigned char raw[];
    Smem& S = *reinterpret_cast<Smem*>(raw);
    const int kvh = blockIdx.x, qi = blockIdx.y, n_head = n_head_kv * G;
    q += ((size_t) qi * n_head + kvh * G) * HD;
    out += ((size_t) qi * n_head + kvh * G) * HD;
    ids += (size_t) qi * cap;
    const int n = steps[(size_t) qi * 4 + 3];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;

    // q times a power of two: the block's largest value near 2^14 in FP16; the heads past G are zero rows
    float qm = 0.0f;
#pragma unroll
    for (int i = t; i < G * HD / 4; i += THREADS) {
        const float4 v = reinterpret_cast<const float4*>(q)[i];
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
#pragma unroll
    for (int r = warp; r < 16; r += NWARP)
#pragma unroll
        for (int k = 0; k < HD / 32; ++k) {
            const int d = lane + 32 * k;
            const float v = r < G ? q[(size_t) r * HD + d] * qup : 0.0f;
            *reinterpret_cast<__half*>(S.q + swz(r, d >> 3) + 2 * (d & 7)) = __float2half_rn(v);
        }
    __syncthreads();

    const int n_tiles = (n + TILE - 1) / TILE, mine = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    unsigned char* const ks = S.stage[warp][0];
    unsigned char* const vs = S.stage[warp][1];
    const auto cell_of = [&](int j) -> int {   // this warp's tile j: lane's cell, -1 past the list
        const int c = (warp + j * NWARP) * TILE + (lane & 15);
        return j < mine && c < n ? ids[c] : -1;
    };
    const auto issue = [&](int cell, const uint16_t* pool, unsigned char* dst) {
#pragma unroll
        for (int row = 0; row < TILE; ++row) {
            const int c = __shfl_sync(0xffffffffu, cell, row);
            cp16(dst + swz(row, lane), pool + (c >= 0 ? ((size_t) c * n_head_kv + kvh) * HD + lane * 8 : 0), c >= 0);
        }
    };
    const auto commit = [] { asm volatile("cp.async.commit_group;\n" ::); };
    const auto wait1 = [] { asm volatile("cp.async.wait_group 1;\n" ::); };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
    int cell = cell_of(0);
    if (mine > 0) issue(cell, kc, ks);
    commit();
    if (mine > 0) issue(cell, vc, vs);
    commit();
    cell = cell_of(1);
    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    const int k_row = (lane & 7) + ((lane >> 4) << 3), k_half = (lane >> 3) & 1;
    for (int j = 0; j < mine; ++j) {
        wait1();   // this tile's K is in (its V may still be coming)
        __syncwarp();
        float sc[2][4];   // [8 cells][heads gid: cells 2 lid, + 1; heads gid + 8: the same]
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
#pragma unroll
        for (int kb = 0; kb < HD / 16; ++kb) {
            uint32_t a[4], b[4];
            ldsm(a, S.q + swz(a_row, 2 * kb + (a_mat >> 1)));
            ldsm(b, ks + swz(k_row, 2 * kb + k_half));
            mma(sc[0], a, b);
            mma(sc[1], a, b + 2);
        }
        __syncwarp();   // K is used: the next tile's comes in under the softmax and p.v
        if (j + 1 < mine) issue(cell, kc, ks);
        commit();

        float b0 = -INFINITY, b1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c = (warp + j * NWARP) * TILE + nt * 8 + 2 * lid;
            sc[nt][0] = c < n ? sc[nt][0] * qdown : -INFINITY;
            sc[nt][1] = c + 1 < n ? sc[nt][1] * qdown : -INFINITY;
            sc[nt][2] = c < n ? sc[nt][2] * qdown : -INFINITY;
            sc[nt][3] = c + 1 < n ? sc[nt][3] * qdown : -INFINITY;
            b0 = fmaxf(b0, fmaxf(sc[nt][0], sc[nt][1]));
            b1 = fmaxf(b1, fmaxf(sc[nt][2], sc[nt][3]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, x));
            b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, x));
        }
        const float n0 = fmaxf(m0, b0), n1 = fmaxf(m1, b1);
        const float al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - n0), al1 = m1 == -INFINITY ? 0.0f : ex2(m1 - n1);
        m0 = n0;
        m1 = n1;
        float p[2][4];
        l0 *= al0;
        l1 *= al1;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            p[nt][0] = ex2(sc[nt][0] - n0);
            p[nt][1] = ex2(sc[nt][1] - n0);
            p[nt][2] = ex2(sc[nt][2] - n1);
            p[nt][3] = ex2(sc[nt][3] - n1);
            l0 += p[nt][0] + p[nt][1];
            l1 += p[nt][2] + p[nt][3];
        }
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f))
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                    o[b][h][2] *= al1;
                    o[b][h][3] *= al1;
                }
        const uint32_t pa[4] = {pack_h2(p[0][0], p[0][1]), pack_h2(p[0][2], p[0][3]),
                                pack_h2(p[1][0], p[1][1]), pack_h2(p[1][2], p[1][3])};
        wait1();   // this tile's V is in
        __syncwarp();
        const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_half = lane >> 4;
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            uint32_t r[4];
            ldsm_t(r, vs + swz(v_row, 2 * b + v_half));
            mma(o[b][0], pa, r);
            mma(o[b][1], pa, r + 2);
        }
        __syncwarp();
        if (j + 1 < mine) issue(cell, vc, vs);
        commit();
        cell = cell_of(j + 2);
    }
    asm volatile("cp.async.wait_group 0;\n" ::);

    // the four partial softmaxes: each warp's maximum and sum, then its rows rescaled to the common maximum
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - M0), f1 = m1 == -INFINITY ? 0.0f : ex2(m1 - M1);
    float* const mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int d = 16 * b + 8 * h + 2 * lid;
            *reinterpret_cast<float2*>(mrg + (warp * G + gid) * OSTRIDE + d) = make_float2(o[b][h][0] * f0, o[b][h][1] * f0);
            if (gid + 8 < G)
                *reinterpret_cast<float2*>(mrg + (warp * G + gid + 8) * OSTRIDE + d) = make_float2(o[b][h][2] * f1, o[b][h][3] * f1);
        }
    __syncthreads();
#pragma unroll
    for (int i = t; i < G * HD / 4; i += THREADS) {
        const int r = i / (HD / 4), d = (i % (HD / 4)) * 4;
        float L = 0.0f, M = -INFINITY;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < NWARP; ++w) M = fmaxf(M, S.mw[w][r]);
#pragma unroll
        for (int w = 0; w < NWARP; ++w) {
            const float mw = S.mw[w][r];
            L += mw == -INFINITY ? 0.0f : S.lw[w][r] * ex2(mw - M);
            const float4 v = *reinterpret_cast<const float4*>(mrg + (w * G + r) * OSTRIDE + d);
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        const float inv = L > 0.0f ? 1.0f / L : 0.0f;
        *reinterpret_cast<float4*>(out + (size_t) r * HD + d) = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
    }
#endif
}

// Eight query heads a KV head: the cells are the products' first side (16) and the heads the second (8), so no row of a
// product is a zero row - half the products of the kernel above.  A warp has one tile buffer, K's, then V's: two blocks fit
// a unit's shared memory, and one computes while the other waits.  The probabilities turn through shared memory.
struct Smem8 {
    alignas(16) unsigned char q[8 * ROWB];
    alignas(16) unsigned char stage[NWARP][TILEB];   // (the merge's rows overlay q and stage)
    alignas(16) __half p[NWARP][16][8];              // [cell][head]
    float qmax[NWARP], mw[NWARP][8], lw[NWARP][8];
};
static_assert(NWARP * 8 * OSTRIDE * 4 <= 8 * ROWB + NWARP * TILEB);

__global__ void __launch_bounds__(THREADS, 2)
qsa_row_attn8_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                     const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int cap, int n_head_kv,
                     float scale_log2, float* __restrict__ out, int share) {   // share: blocks (8 query heads each) a KV head
#if STRATA_RA_SM80
    constexpr int G = 8;
    extern __shared__ __align__(16) unsigned char raw[];
    Smem8& S = *reinterpret_cast<Smem8*>(raw);
    const int unit = blockIdx.x, kvh = unit / share, qi = blockIdx.y, n_head = n_head_kv * share * G;
    q += ((size_t) qi * n_head + unit * G) * HD;
    out += ((size_t) qi * n_head + unit * G) * HD;
    ids += (size_t) qi * cap;
    const int n = steps[(size_t) qi * 4 + 3];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;

    float qm = 0.0f;   // (q's power of two: the kernel above)
#pragma unroll
    for (int i = t; i < G * HD / 4; i += THREADS) {
        const float4 v = reinterpret_cast<const float4*>(q)[i];
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
#pragma unroll
    for (int r = warp; r < G; r += NWARP)
#pragma unroll
        for (int k = 0; k < HD / 32; ++k) {
            const int d = lane + 32 * k;
            *reinterpret_cast<__half*>(S.q + swz(r, d >> 3) + 2 * (d & 7)) = __float2half_rn(q[(size_t) r * HD + d] * qup);
        }
    __syncthreads();

    const int n_tiles = (n + TILE - 1) / TILE, mine = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    unsigned char* const st = S.stage[warp];
    const auto cell_of = [&](int j) -> int {
        const int c = (warp + j * NWARP) * TILE + (lane & 15);
        return j < mine && c < n ? ids[c] : -1;
    };
    const auto issue = [&](int cell, const uint16_t* pool) {
#pragma unroll
        for (int row = 0; row < TILE; ++row) {
            const int c = __shfl_sync(0xffffffffu, cell, row);
            cp16(st + swz(row, lane), pool + (c >= 0 ? ((size_t) c * n_head_kv + kvh) * HD + lane * 8 : 0), c >= 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const auto wait = [] {
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncwarp();
    };

    float o[16][4];   // [16 dims b: dims gid, gid + 8][heads 2 lid, + 1]
#pragma unroll
    for (int b = 0; b < 16; ++b) o[b][0] = o[b][1] = o[b][2] = o[b][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;   // of heads 2 lid, + 1
    int cell = cell_of(0);
    if (mine > 0) issue(cell, kc);
    const int mat = lane >> 3, r8 = lane & 7;
    for (int j = 0; j < mine; ++j) {
        wait();
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};   // [cells gid, gid + 8][heads]
#pragma unroll
        for (int kb = 0; kb < HD / 16; kb += 2) {
            uint32_t b[4];
            ldsm(b, S.q + swz(r8, 2 * kb + mat));
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t a[4];
                ldsm(a, st + swz(r8 + ((mat & 1) << 3), 2 * (kb + u) + (mat >> 1)));
                mma(sc, a, b + 2 * u);
            }
        }
        __syncwarp();   // K is used: V comes in under the softmax
        issue(cell, vc);
        cell = cell_of(j + 1);

        const int c0 = (warp + j * NWARP) * TILE + gid;
        const bool in0 = c0 < n, in1 = c0 + 8 < n;
        sc[0] = in0 ? sc[0] * qdown : -INFINITY;
        sc[1] = in0 ? sc[1] * qdown : -INFINITY;
        sc[2] = in1 ? sc[2] * qdown : -INFINITY;
        sc[3] = in1 ? sc[3] * qdown : -INFINITY;
        float b0 = fmaxf(sc[0], sc[2]), b1 = fmaxf(sc[1], sc[3]);
#pragma unroll
        for (int x = 4; x < 32; x <<= 1) {
            b0 = fmaxf(b0, __shfl_xor_sync(0xffffffffu, b0, x));
            b1 = fmaxf(b1, __shfl_xor_sync(0xffffffffu, b1, x));
        }
        const float n0 = fmaxf(m0, b0), n1 = fmaxf(m1, b1);
        const float al0 = m0 == -INFINITY ? 0.0f : ex2(m0 - n0), al1 = m1 == -INFINITY ? 0.0f : ex2(m1 - n1);
        m0 = n0;
        m1 = n1;
        const float p0 = ex2(sc[0] - n0), p1 = ex2(sc[1] - n1), p2 = ex2(sc[2] - n0), p3 = ex2(sc[3] - n1);
        l0 = l0 * al0 + (p0 + p2);
        l1 = l1 * al1 + (p1 + p3);
        *reinterpret_cast<uint32_t*>(&S.p[warp][gid][2 * lid]) = pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(&S.p[warp][gid + 8][2 * lid]) = pack_h2(p2, p3);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f))
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                o[b][0] *= al0;
                o[b][1] *= al1;
                o[b][2] *= al0;
                o[b][3] *= al1;
            }
        wait();   // V is in, and p written
        uint32_t pb[2];
        ldsm_t2(pb, &S.p[warp][r8 + ((mat & 1) << 3)][0]);
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            uint32_t a[4];   // (V turned: 16 dims by 16 cells)
            ldsm_t(a, st + swz(r8 + ((mat >> 1) << 3), 2 * b + (mat & 1)));
            mma(o[b], a, pb);
        }
        __syncwarp();
        if (j + 1 < mine) issue(cell, kc);
    }

    // the four partial softmaxes, as above
#pragma unroll
    for (int x = 4; x < 32; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (gid == 0) {
        S.mw[warp][2 * lid] = m0;
        S.mw[warp][2 * lid + 1] = m1;
        S.lw[warp][2 * lid] = l0;
        S.lw[warp][2 * lid + 1] = l1;
    }
    __syncthreads();
    float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][2 * lid]);
        M1 = fmaxf(M1, S.mw[w][2 * lid + 1]);
    }
    const float f0 = m0 == -INFINITY ? 0.0f : ex2(m0 - M0), f1 = m1 == -INFINITY ? 0.0f : ex2(m1 - M1);
    float* const mrg = reinterpret_cast<float*>(raw);
#pragma unroll
    for (int b = 0; b < 16; ++b) {
        float *const r0 = mrg + (warp * G + 2 * lid) * OSTRIDE + 16 * b + gid, *const r1 = r0 + OSTRIDE;
        r0[0] = o[b][0] * f0;
        r1[0] = o[b][1] * f1;
        r0[8] = o[b][2] * f0;
        r1[8] = o[b][3] * f1;
    }
    __syncthreads();
#pragma unroll
    for (int i = t; i < G * HD / 4; i += THREADS) {
        const int r = i / (HD / 4), d = (i % (HD / 4)) * 4;
        float L = 0.0f, M = -INFINITY;
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < NWARP; ++w) M = fmaxf(M, S.mw[w][r]);
#pragma unroll
        for (int w = 0; w < NWARP; ++w) {
            const float mw = S.mw[w][r];
            L += mw == -INFINITY ? 0.0f : S.lw[w][r] * ex2(mw - M);
            const float4 v = *reinterpret_cast<const float4*>(mrg + (w * G + r) * OSTRIDE + d);
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        const float inv = L > 0.0f ? 1.0f / L : 0.0f;
        *reinterpret_cast<float4*>(out + (size_t) r * HD + d) = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
    }
#endif
}

#if defined(__HIPCC__)
// ---- RDNA4: the same block on the matrix cores (v_wmma_f32_16x16x16_f16, wave32), in place of the mma.sync / cp.async
// body above.  An operand lane l holds k 8 (l / 16) .. + 7 of row l % 16, a result lane D[8 (l / 16) + e][l % 16] (own_gemm.cu's
// gfx12 layout).  The heads are the products' first side, so a lane owns eight heads of one cell (the scores), then the
// same eight heads of one dim (the sums): the softmax's scale is the lane's own.  K and V go from memory to the operand
// registers, each byte loaded once a tile: K by cell, and V as 16-byte pieces of eight dims, the lane's row of eight
// products at once (the sums' dim order is free: product 8 b + p, lane row r is dim 128 b + 8 r + p).
typedef _Float16 rh8 __attribute__((ext_vector_type(8)));
typedef float rf8 __attribute__((ext_vector_type(8)));
constexpr int AW = 4, AT = AW * 32;

__device__ __forceinline__ rf8 mm16(rh8 a, rh8 b, rf8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    __builtin_trap();   // (the host asks for gfx12)
    return c;
#endif
}
// v of the lane N to the right in its half of the wave (a ring of 16)
template <int N>
__device__ __forceinline__ float ror16(float v) {
#if defined(__GFX12__)
    const int i = __builtin_bit_cast(int, v);
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(i, i, 0x120 + N, 0xf, 0xf, true));
#else
    return v;
#endif
}
__device__ __forceinline__ float max16(float v) {
    v = fmaxf(v, ror16<8>(v));
    v = fmaxf(v, ror16<4>(v));
    v = fmaxf(v, ror16<2>(v));
    return fmaxf(v, ror16<1>(v));
}
__device__ __forceinline__ float sum16(float v) {
    v += ror16<8>(v);
    v += ror16<4>(v);
    v += ror16<2>(v);
    return v + ror16<1>(v);
}
__device__ __forceinline__ rh8 ld8(const void* p) { return *reinterpret_cast<const rh8*>(p); }

template <int G>
__global__ void __launch_bounds__(AT) qsa_row_attn_wmma_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                                               const uint16_t* __restrict__ vc, const int32_t* __restrict__ ids,
                                                               const int32_t* __restrict__ steps, int cap, int n_head_kv,
                                                               float scale_log2, float* __restrict__ out) {
    __shared__ __align__(16) _Float16 sq[16][HD];
    __shared__ __align__(16) _Float16 sp[AW][16][16];
    __shared__ __align__(16) float mrg[16][HD];
    __shared__ float qmax[AW], sm[AW][16], sl[AW][16];
    const int kvh = blockIdx.x, qi = blockIdx.y, n_head = n_head_kv * G;
    q += ((size_t) qi * n_head + kvh * G) * HD;
    out += ((size_t) qi * n_head + kvh * G) * HD;
    ids += (size_t) qi * cap;
    const int n = steps[(size_t) qi * 4 + 3];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, r16 = lane & 15, h0 = (lane >> 4) * 8;

    // q times a power of two: the block's largest value near 2^14 in FP16; the heads past G are zero rows
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += AT) qm = fmaxf(qm, fabsf(q[i]));
    qm = max16(qm);
    qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 16));
    if (lane == 0) qmax[w] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(qmax[0], qmax[1]), fmaxf(qmax[2], qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += AT) sq[i / HD][i % HD] = (_Float16) (i < G * HD ? q[i] * qup : 0.0f);
    __syncthreads();

    rf8 o[16], m, l;
#pragma unroll
    for (int b = 0; b < 16; ++b) o[b] = 0.0f;
    m = -INFINITY;
    l = 0.0f;
    for (int c0 = w * TILE; c0 < n; c0 += AW * TILE) {
        const size_t kat = ((size_t) ids[min(c0 + r16, n - 1)] * n_head_kv + kvh) * HD + h0;
        size_t vat[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) vat[e] = ((size_t) ids[min(c0 + h0 + e, n - 1)] * n_head_kv + kvh) * HD + r16 * 8;
        rh8 kk[16];
#pragma unroll
        for (int b = 0; b < 16; ++b) kk[b] = ld8(kc + kat + 16 * b);
        rf8 s = 0.0f;   // [head h0 + e], this lane's cell
#pragma unroll
        for (int b = 0; b < 16; ++b) s = mm16(ld8(&sq[r16][16 * b + h0]), kk[b], s);
        const bool in = c0 + r16 < n;
        rf8 al;
        bool one = true;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s[e] = in ? s[e] * qdown : -INFINITY;
            const float mn = fmaxf(m[e], max16(s[e]));
            al[e] = m[e] == -INFINITY ? 0.0f : exp2f(m[e] - mn);
            one = one && al[e] == 1.0f;
            const float p = in ? exp2f(s[e] - mn) : 0.0f;
            l[e] = l[e] * al[e] + p;
            m[e] = mn;
            sp[w][h0 + e][r16] = (_Float16) p;
        }
        if (!one)
#pragma unroll
            for (int b = 0; b < 16; ++b) o[b] *= al;
        __syncwarp();
        const rh8 pa = ld8(&sp[w][r16][h0]);
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            rh8 v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = ld8(vc + vat[e] + 128 * b);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const rh8 x = {v[0][p], v[1][p], v[2][p], v[3][p], v[4][p], v[5][p], v[6][p], v[7][p]};
                o[8 * b + p] = mm16(pa, x, o[8 * b + p]);
            }
        }
        __syncwarp();   // (sp is read)
    }

    // the four partial softmaxes, each rescaled to the common maximum, added in the waves' order
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float x = sum16(l[e]);
        if (r16 == 0) {
            sm[w][h0 + e] = m[e];
            sl[w][h0 + e] = x;
        }
    }
    __syncthreads();
    rf8 f, inv;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        float M = -INFINITY, L = 0.0f;
#pragma unroll
        for (int x = 0; x < AW; ++x) M = fmaxf(M, sm[x][h0 + e]);
#pragma unroll
        for (int x = 0; x < AW; ++x) L += sm[x][h0 + e] == -INFINITY ? 0.0f : sl[x][h0 + e] * exp2f(sm[x][h0 + e] - M);
        inv[e] = L > 0.0f ? 1.0f / L : 0.0f;
        f[e] = m[e] == -INFINITY ? 0.0f : exp2f(m[e] - M);
    }
#pragma unroll
    for (int x = 0; x < AW; ++x) {
        if (x == w)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if (h0 + e < G)
#pragma unroll
                    for (int b = 0; b < 2; ++b)
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int d = 128 * b + 8 * r16 + p;
                            const float y = o[8 * b + p][e] * f[e] + (x > 0 ? mrg[h0 + e][d] : 0.0f);
                            if (x < AW - 1) mrg[h0 + e][d] = y;
                            else out[(size_t) (h0 + e) * HD + d] = y * inv[e];
                        }
        __syncthreads();
    }
}
#endif

template <int G>
bool ready() {
#if defined(__HIPCC__)
    static int state[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (state[dev] == 0) {
        hipDeviceProp_t p;
        state[dev] = hipGetDeviceProperties(&p, dev) == hipSuccess && std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? 1 : 2;
    }
    return state[dev] == 1;
#else
    static int state[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (state[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        bool ok = major >= 8;
        if constexpr (G == 8)
            ok = ok && cudaFuncSetAttribute(qsa_row_attn8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem8)) == cudaSuccess;
        else
            ok = ok && cudaFuncSetAttribute(qsa_row_attn_kernel<G>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Smem)) == cudaSuccess;
        if (!ok) cudaGetLastError();
        state[dev] = ok ? 1 : 2;
    }
    return state[dev] == 1;
#endif
}
}  // namespace

bool qsa_row_attn_ok(int n_head, int n_head_kv, int head_dim) {
    if (head_dim != HD) return false;
#if defined(__HIPCC__)
    return (n_head == 8 * n_head_kv || n_head == 12 * n_head_kv || n_head == 16 * n_head_kv) && ready<0>();
#else
    return (n_head == 12 * n_head_kv && ready<12>()) || (n_head == 8 * n_head_kv && ready<8>());
#endif
}
bool qsa_row_attn_first() {
#if defined(__HIPCC__)
    return true;
#else
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess &&
           cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 12;
#endif
}
bool qsa_row_attn(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* ids, const int32_t* steps, int cap,
                  int rows, int n_head, int n_head_kv, int head_dim, float scale, float* out, cudaStream_t s) {
    if (rows <= 0) return true;
    if (head_dim != HD || cap <= 0) return false;
    const dim3 grid((unsigned) n_head_kv, (unsigned) rows);
    const float sl2 = scale * 1.4426950408889634f;
#if defined(__HIPCC__)
    if (!qsa_row_attn_ok(n_head, n_head_kv, head_dim)) return false;
    if (n_head == 16 * n_head_kv) qsa_row_attn_wmma_kernel<16><<<grid, AT, 0, s>>>(q, kc, vc, ids, steps, cap, n_head_kv, sl2, out);
    else if (n_head == 12 * n_head_kv) qsa_row_attn_wmma_kernel<12><<<grid, AT, 0, s>>>(q, kc, vc, ids, steps, cap, n_head_kv, sl2, out);
    else qsa_row_attn_wmma_kernel<8><<<grid, AT, 0, s>>>(q, kc, vc, ids, steps, cap, n_head_kv, sl2, out);
#else
    if (n_head == 12 * n_head_kv && ready<12>())
        qsa_row_attn_kernel<12><<<grid, THREADS, sizeof(Smem), s>>>(q, kc, vc, ids, steps, cap, n_head_kv, sl2, out);
    else if (n_head == 8 * n_head_kv && ready<8>())
        qsa_row_attn8_kernel<<<grid, THREADS, sizeof(Smem8), s>>>(q, kc, vc, ids, steps, cap, n_head_kv, sl2, out, 1);
    else
        return false;
#endif
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "qsa_row_attn: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}

bool qsa_row_attn16(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* ids, const int32_t* steps, int cap,
                    int rows, int n_head, int n_head_kv, int head_dim, float scale, float* out, cudaStream_t s) {
    if (n_head != 16 * n_head_kv || head_dim != HD || cap <= 0) return false;
#if defined(__HIPCC__)
    return qsa_row_attn(q, kc, vc, ids, steps, cap, rows, n_head, n_head_kv, head_dim, scale, out, s);
#else
    if (rows <= 0) return true;
    if (!qsa_row_attn_first() || !ready<8>()) return false;
    qsa_row_attn8_kernel<<<dim3((unsigned) n_head_kv * 2, (unsigned) rows), THREADS, sizeof(Smem8), s>>>(
        q, kc, vc, ids, steps, cap, n_head_kv, scale * 1.4426950408889634f, out, 2);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "qsa_row_attn16: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
#endif
}

}  // namespace strata::kernels
