// src/kernels/cuda/qsa_row_attn.cu - see include/strata/kernels/qsa_row_attn.hpp (adapted from Basalt, MIT, and Infernix, Apache-2.0).
#include "strata/kernels/qsa_row_attn.hpp"

#include <cuda_fp16.h>

#include <cstdio>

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

template <int G>
bool ready() {
#if defined(__HIPCC__)
    return false;
#else
    static int state[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (state[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        const bool ok = major >= 8 && cudaFuncSetAttribute(qsa_row_attn_kernel<G>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                           (int) sizeof(Smem)) == cudaSuccess;
        if (!ok) cudaGetLastError();
        state[dev] = ok ? 1 : 2;
    }
    return state[dev] == 1;
#endif
}
}  // namespace

bool qsa_row_attn(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* ids, const int32_t* steps, int cap,
                  int rows, int n_head, int n_head_kv, int head_dim, float scale, float* out, cudaStream_t s) {
    if (rows <= 0) return true;
    if (head_dim != HD || cap <= 0) return false;
    const dim3 grid((unsigned) n_head_kv, (unsigned) rows);
    const float sl2 = scale * 1.4426950408889634f;
    if (n_head == 12 * n_head_kv && ready<12>())
        qsa_row_attn_kernel<12><<<grid, THREADS, sizeof(Smem), s>>>(q, kc, vc, ids, steps, cap, n_head_kv, sl2, out);
    else if (n_head == 8 * n_head_kv && ready<8>())
        qsa_row_attn_kernel<8><<<grid, THREADS, sizeof(Smem), s>>>(q, kc, vc, ids, steps, cap, n_head_kv, sl2, out);
    else
        return false;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "qsa_row_attn: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}

}  // namespace strata::kernels
