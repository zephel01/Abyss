// src/kernels/cuda/nemochonk_gdp_tc.cu - see include/strata/kernels/nemochonk_gdp_tc.hpp.
//
// Adapted from Basalt (MIT, third_party/basalt): src/models/mistral5/kernels/gdp_scan_tc.cu (both stages).  Changed: the
// rows' L2 norms, the decays (logs, never zero) and the betas are computed here from the raw projections, steps before
// heads in the rows' layout, the gate and the head's norm in a launch of their own; no tensor-parallel records.
//
// 16 tokens (48 Householder steps) a chunk.  Stage A, a block a head and chunk: the Gram matrices K K^T and Q K^T, the
// inverse of the unit triangular step matrix, in BF16 on the tensor cores.  Stage B, four blocks a head: the state
// through the chunks in order (FP32, BF16 where it enters a product).
#include "strata/kernels/nemochonk_gdp_tc.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>
#if !defined(STRATA_USE_HIP)
#include <cuda_bf16.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>

namespace strata::kernels::nc {
#if !defined(STRATA_USE_HIP)
namespace {
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 0x989680; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)),
                 "l"(src), "r"(bytes), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_noinc(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su32(b)) : "memory");
}

__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mma_bf16(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void ldsm_x4(uint32_t r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t r[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm_x2_trans(uint32_t r[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(su32(p)));
}

__device__ __forceinline__ int swz_bf16(int row, int col) { return col ^ ((row & 7) << 3); }

constexpr int kTcC = 16;          // tokens per chunk
constexpr int kTcN = 3;           // Householder steps per token
constexpr int kTcM = kTcC * kTcN; // 48 steps per chunk
constexpr int kTcVTile = 16;      // V rows per CTA (4 CTAs/head => 48 CTAs for 12 heads)
constexpr int kTcCWarps = 8;      // consumer warps (each owns 16 K-cols of S)
constexpr int kTcStages = 2;      // double-buffered Stage B input stages
constexpr int kUtLd = 56;         // 112 B: 16B-aligned and 8-row bank-conflict-free for ldmatrix
constexpr int kWallLd = 24;       // 48 B: 8B-aligned and bank-conflict-free reduction reads

// Per-(head, chunk) packed record: Q_b, K_b, 6 lower-triangular 16x16 blocks of T_s (drops 3 zero upper blocks
// and already-folded eg_end), Q_tilde, eg, beta, g_end. 21264 B (vs 22912 B full 48x48 layout).
struct alignas(16) PackedPre {
    __nv_bfloat16 Q[kTcC][kGdpD];     // 4096 B (XOR-swizzled)
    __nv_bfloat16 K[kTcM][kGdpD];     // 12288 B (XOR-swizzled)
    __nv_bfloat16 Tinv[6][16][16];    // 3072 B (L0, B10, L1, B20, B21, L2)
    __nv_bfloat16 QK[kTcC][kTcM];     // 1536 B (Q_tilde = M_QK * T^{-1})
    float eg[kTcC];                   // 64 B
    float beta[kTcM];                 // 192 B
    float g_end;                      // 4 B
    float pad[3];                     // 12 B
};                                    // Total: 21264 B per (head, chunk)
static_assert(sizeof(PackedPre) == 21264 && sizeof(PackedPre) % 16 == 0, "PackedPre must be 16B aligned");

// ---- Stage A: Embarrassingly parallel over all (head, chunk) blocks ------------------------------------------------
struct StageASmem {
    alignas(16) __nv_bfloat16 Q[kTcC][kGdpD];  // 4096 B (swizzled)
    alignas(16) __nv_bfloat16 K[kTcM][kGdpD];  // 12288 B (swizzled)
    alignas(16) __nv_bfloat16 T[kTcM][kTcM];   // 4608 B (starts -T, becomes full T^{-1})
    alignas(16) __nv_bfloat16 T2[3][16][16];   // 1536 B (inversion scratch)
    alignas(16) __nv_bfloat16 QK[kTcC][kTcM];  // 1536 B
    alignas(16) float dmat[kTcC][kTcC];        // 1024 B
    float gam[kTcC], eg[kTcC], eg_end[kTcC];   // 192 B
    float beta[kTcM];                          // 192 B
    float g_end;                               // 4 B
};                                             // Total: ~25.5 KiB (3 CTAs/SM!)

__global__ void __launch_bounds__(256)
stage_a_kernel(const float* __restrict__ conv, int64_t ld, const float* __restrict__ beta_raw, const float* __restrict__ alpha_raw,
               const float* __restrict__ dt_bias, const float* __restrict__ ssm_a, float decay_min, int rows, int heads,
               int n_chunks, PackedPre* __restrict__ pre) {
    __shared__ StageASmem sm;
    STRATA_PDL_ENTRY();
    const int tid = threadIdx.x;
    const int lane = tid & 31, wl = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int idx = (int) blockIdx.x;
    const int ci = idx / heads, h = idx % heads;
    const int r0 = ci * kTcC;
    const int bn = min(kTcC, rows - r0);
    const int qc = heads * kGdpD;

    // 1. Load Q[16][128] and K[48][128] directly from global -> convert to swizzled BF16 in SMEM.
    {
        const int rr = tid >> 4, cc = (tid & 15) << 3;
        // a row is 16 lanes' eight values: its inverse L2 norm, then BF16
        const unsigned half = (lane & 16) ? 0xffff0000u : 0x0000ffffu;
        const auto inv_norm = [&](const float4& a, const float4& b) {
            float s = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(half, s, o);
            return rsqrtf(s + 1e-6f);
        };
        uint4 qv = make_uint4(0, 0, 0, 0);
        if (rr < bn) {
            const float* src = conv + (size_t) (r0 + rr) * ld + (size_t) h * kGdpD + cc;
            const float4 f0 = *reinterpret_cast<const float4*>(src);
            const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
            const float n = inv_norm(f0, f1);
            qv = make_uint4(pack_bf16x2(f0.x * n, f0.y * n), pack_bf16x2(f0.z * n, f0.w * n),
                            pack_bf16x2(f1.x * n, f1.y * n), pack_bf16x2(f1.z * n, f1.w * n));
        }
        *reinterpret_cast<uint4*>(&sm.Q[rr][swz_bf16(rr, cc)]) = qv;
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int p = b * 16 + rr;
            const int tok = p / kTcN, j = p % kTcN;
            uint4 kv = make_uint4(0, 0, 0, 0);
            if (tok < bn) {
                const float* src = conv + (size_t) (r0 + tok) * ld + qc + ((size_t) j * heads + h) * kGdpD + cc;
                const float4 f0 = *reinterpret_cast<const float4*>(src);
                const float4 f1 = *reinterpret_cast<const float4*>(src + 4);
                const float n = inv_norm(f0, f1);
                kv = make_uint4(pack_bf16x2(f0.x * n, f0.y * n), pack_bf16x2(f0.z * n, f0.w * n),
                                pack_bf16x2(f1.x * n, f1.y * n), pack_bf16x2(f1.z * n, f1.w * n));
            }
            *reinterpret_cast<uint4*>(&sm.K[p][swz_bf16(p, cc)]) = kv;
        }
    }
    // 2. Parallel log-domain cumulative decays + betas.
    if (wl == 0 && lane < kTcC) {
        float lg = 0.0f, b0 = 0.f, b1 = 0.f, b2 = 0.f;   // (the decay is a log already)
        if (lane < bn) {
            const float a = alpha_raw[(size_t) (r0 + lane) * heads + h] + dt_bias[h];
            lg = (a > 20.0f ? a : log1pf(expf(a))) * ssm_a[h];
            if (decay_min < 0.0f) lg = fminf(fmaxf(lg, decay_min), 0.0f);
            const float* br = beta_raw + (size_t) (r0 + lane) * heads * kTcN + h;
            b0 = sigm(br[0]); b1 = sigm(br[heads]); b2 = sigm(br[2 * heads]);
        }
#pragma unroll
        for (int off = 1; off < kTcC; off <<= 1) {
            const float pl = __shfl_up_sync(0x0000ffffu, lg, off);
            if (lane >= off) lg += pl;
        }
        const float g_last = __shfl_sync(0x0000ffffu, lg, kTcC - 1);
        sm.gam[lane] = lg;
        sm.eg[lane] = __expf(lg);
        sm.eg_end[lane] = __expf(g_last - lg);
        sm.beta[lane * kTcN + 0] = b0;
        sm.beta[lane * kTcN + 1] = b1;
        sm.beta[lane * kTcN + 2] = b2;
        if (lane == kTcC - 1) sm.g_end = __expf(g_last);
    }
    __syncthreads();
    {
        const int rr = tid >> 4, ss = tid & 15;
        sm.dmat[rr][ss] = (ss <= rr) ? __expf(sm.gam[rr] - sm.gam[ss]) : 0.f;
    }
    // Clear upper triangle of T (diagonal blocks cleared in do_kk; only 3 strict upper-right 16x16 blocks needed).
    if (tid < 96) {
        const int blk = tid >> 5, rem = tid & 31;
        const int rb = (blk == 2) ? 16 : 0;
        const int cb = (blk == 0) ? 16 : 32;
        const int rr = rb + (rem >> 1), cc = cb + (rem & 1) * 8;
        *reinterpret_cast<uint4*>(&sm.T[rr][cc]) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    // 3. Lower-triangular KK^T (6 tiles of 16x16) + QK^T (3 tiles of 16x16) across 8 warps.
    auto do_kk = [&](int m0, int n0) {
        float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
        const int ar = m0 + (lane & 15), br = n0 + (lane & 7);
#pragma unroll
        for (int k0 = 0; k0 < kGdpD; k0 += 16) {
            uint32_t a[4], b0[2], b1[2];
            ldsm_x4(a, &sm.K[ar][swz_bf16(ar, k0 + ((lane >> 4) << 3))]);
            const int bc = k0 + (((lane >> 3) & 1) << 3);
            ldsm_x2(b0, &sm.K[br][swz_bf16(br, bc)]);
            ldsm_x2(b1, &sm.K[br + 8][swz_bf16(br + 8, bc)]);
            mma_bf16(d0, a, b0);
            mma_bf16(d1, a, b1);
        }
        const int r0_ = m0 + g, r1_ = m0 + g + 8;
        const int tr0 = r0_ / kTcN, tr1 = r1_ / kTcN;
        const float b0_ = sm.beta[r0_], b1_ = sm.beta[r1_];
        const int c00 = n0 + 2 * t, c01 = c00 + 1, c10 = c00 + 8, c11 = c00 + 9;
        sm.T[r0_][c00] = __float2bfloat16_rn((c00 < r0_) ? (-b0_ * sm.dmat[tr0][c00 / kTcN] * d0[0]) : 0.f);
        sm.T[r0_][c01] = __float2bfloat16_rn((c01 < r0_) ? (-b0_ * sm.dmat[tr0][c01 / kTcN] * d0[1]) : 0.f);
        sm.T[r1_][c00] = __float2bfloat16_rn((c00 < r1_) ? (-b1_ * sm.dmat[tr1][c00 / kTcN] * d0[2]) : 0.f);
        sm.T[r1_][c01] = __float2bfloat16_rn((c01 < r1_) ? (-b1_ * sm.dmat[tr1][c01 / kTcN] * d0[3]) : 0.f);
        sm.T[r0_][c10] = __float2bfloat16_rn((c10 < r0_) ? (-b0_ * sm.dmat[tr0][c10 / kTcN] * d1[0]) : 0.f);
        sm.T[r0_][c11] = __float2bfloat16_rn((c11 < r0_) ? (-b0_ * sm.dmat[tr0][c11 / kTcN] * d1[1]) : 0.f);
        sm.T[r1_][c10] = __float2bfloat16_rn((c10 < r1_) ? (-b1_ * sm.dmat[tr1][c10 / kTcN] * d1[2]) : 0.f);
        sm.T[r1_][c11] = __float2bfloat16_rn((c11 < r1_) ? (-b1_ * sm.dmat[tr1][c11 / kTcN] * d1[3]) : 0.f);
    };
    auto do_qk = [&](int n0) {
        float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
        const int ar = lane & 15, br = n0 + (lane & 7);
#pragma unroll
        for (int k0 = 0; k0 < kGdpD; k0 += 16) {
            uint32_t a[4], b0[2], b1[2];
            ldsm_x4(a, &sm.Q[ar][swz_bf16(ar, k0 + ((lane >> 4) << 3))]);
            const int bc = k0 + (((lane >> 3) & 1) << 3);
            ldsm_x2(b0, &sm.K[br][swz_bf16(br, bc)]);
            ldsm_x2(b1, &sm.K[br + 8][swz_bf16(br + 8, bc)]);
            mma_bf16(d0, a, b0);
            mma_bf16(d1, a, b1);
        }
        const int c00 = n0 + 2 * t, c01 = c00 + 1, c10 = c00 + 8, c11 = c00 + 9;
        sm.QK[g][c00]     = __float2bfloat16_rn((c00 < (g + 1) * kTcN) ? (sm.dmat[g][c00 / kTcN] * d0[0]) : 0.f);
        sm.QK[g][c01]     = __float2bfloat16_rn((c01 < (g + 1) * kTcN) ? (sm.dmat[g][c01 / kTcN] * d0[1]) : 0.f);
        sm.QK[g + 8][c00] = __float2bfloat16_rn((c00 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c00 / kTcN] * d0[2]) : 0.f);
        sm.QK[g + 8][c01] = __float2bfloat16_rn((c01 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c01 / kTcN] * d0[3]) : 0.f);
        sm.QK[g][c10]     = __float2bfloat16_rn((c10 < (g + 1) * kTcN) ? (sm.dmat[g][c10 / kTcN] * d1[0]) : 0.f);
        sm.QK[g][c11]     = __float2bfloat16_rn((c11 < (g + 1) * kTcN) ? (sm.dmat[g][c11 / kTcN] * d1[1]) : 0.f);
        sm.QK[g + 8][c10] = __float2bfloat16_rn((c10 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c10 / kTcN] * d1[2]) : 0.f);
        sm.QK[g + 8][c11] = __float2bfloat16_rn((c11 < (g + 9) * kTcN) ? (sm.dmat[g + 8][c11 / kTcN] * d1[3]) : 0.f);
    };
    switch (wl) {
        case 0: do_kk(0, 0);   break;
        case 1: do_kk(16, 0);  break;
        case 2: do_kk(16, 16); break;
        case 3: do_kk(32, 0);  break;
        case 4: do_kk(32, 16); break;
        case 5: do_kk(32, 32); break;
        case 6: do_qk(0); do_qk(16); break;
        case 7: do_qk(32); break;
    }
    __syncthreads();

    // 4. Invert the 3 diagonal 16x16 blocks of T = I - N in parallel via exact FP32 forward substitution.
    auto mm16x8 = [&](const __nv_bfloat16* A, int ldA, const __nv_bfloat16* B, int ldB, int half, float d[4]) {
        uint32_t a[4], b[2];
        ldsm_x4(a, A + (lane & 15) * ldA + ((lane >> 4) << 3));
        ldsm_x2_trans(b, B + (lane & 15) * ldB + half);
        mma_bf16(d, a, b);
    };
    auto st16x8 = [&](__nv_bfloat16* dst, int ld, int half, const float d[4]) {
        *reinterpret_cast<__nv_bfloat162*>(dst + g * ld + half + 2 * t) = __floats2bfloat162_rn(d[0], d[1]);
        *reinterpret_cast<__nv_bfloat162*>(dst + (g + 8) * ld + half + 2 * t) = __floats2bfloat162_rn(d[2], d[3]);
    };
    if (wl < 3 && lane < 16) {
        const int b0 = wl * 16;
        const int c = lane;
        float Lcol[16];
#pragma unroll
        for (int r = 0; r < 16; ++r) Lcol[r] = (r == c) ? 1.0f : 0.0f;
        for (int r = c + 1; r < 16; ++r) {
            float s = 0.0f;
            for (int m = c; m < r; ++m) s += __bfloat162float(sm.T[b0 + r][b0 + m]) * Lcol[m];
            Lcol[r] = s;
        }
        __syncwarp(0x0000ffffu);
#pragma unroll
        for (int r = 0; r < 16; ++r) sm.T[b0 + r][b0 + c] = __float2bfloat16_rn(Lcol[r]);
    }
    __syncthreads();

    // 5. Block Schur assembly of exact full 48x48 unit lower-triangular inverse T^{-1}.
    if (wl < 6) {
        const int blk = wl >> 1, half = (wl & 1) * 8;
        const int rb = (blk == 0) ? 16 : 32;
        const int cb = (blk == 1) ? 16 : 0;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[rb][cb], kTcM, &sm.T[cb][cb], kTcM, half, d);
        st16x8(&sm.T2[blk][0][0], 16, half, d);
    }
    __syncthreads();
    if (wl < 4) {
        const int blk = wl >> 1, half = (wl & 1) * 8;
        const int rb = (blk == 0) ? 16 : 32;
        const int cb = (blk == 0) ? 0 : 16;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[rb][rb], kTcM, &sm.T2[blk][0][0], 16, half, d);
        st16x8(&sm.T[rb][cb], kTcM, half, d);
    }
    __syncthreads();
    if (wl < 2) {
        const int half = (wl & 1) * 8;
        float d[4] = {0.f, 0.f, 0.f, 0.f};
        mm16x8(&sm.T[32][32], kTcM, &sm.T2[2][0][0], 16, half, d);
        mm16x8(&sm.T[32][16], kTcM, &sm.T2[0][0][0], 16, half, d);
        st16x8(&sm.T[32][0], kTcM, half, d);
    }
    __syncthreads();

    // 6. Pre-fold into T_s = diag(eg_end) * T^{-1} and Q_tilde = M_QK * T^{-1}.
    {
        __nv_bfloat16* Qtmp = &sm.T2[0][0][0];
        if (wl < 6) {
            const int blk = wl >> 1, half = (wl & 1) * 8;
            const int cb = blk * 16;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            for (int kb = cb; kb < kTcM; kb += 16)
                mm16x8(&sm.QK[0][kb], kTcM, &sm.T[kb][cb], kTcM, half, d);
            st16x8(Qtmp + cb, kTcM, half, d);
        }
        __syncthreads();
        for (int i = tid; i < kTcC * kTcM; i += 256)
            (&sm.QK[0][0])[i] = Qtmp[i];
        for (int i = tid; i < kTcM * kTcM; i += 256) {
            const int r = i / kTcM, c = i % kTcM;
            if (c <= r)
                sm.T[r][c] = __float2bfloat16_rn(__bfloat162float(sm.T[r][c]) * sm.eg_end[r / kTcN]);
        }
    }
    __syncthreads();

    // 7. Write PackedPre (packing the 6 lower-triangular 16x16 blocks of T_s) via 128-bit coalesced stores.
    PackedPre& dst = pre[(size_t) h * n_chunks + ci];
    {
        uint4* dq = reinterpret_cast<uint4*>(dst.Q);
        const uint4* sq = reinterpret_cast<const uint4*>(sm.Q);
        for (int i = tid; i < (kTcC * kGdpD) / 8; i += 256) dq[i] = sq[i];
        uint4* dk = reinterpret_cast<uint4*>(dst.K);
        const uint4* sk = reinterpret_cast<const uint4*>(sm.K);
        for (int i = tid; i < (kTcM * kGdpD) / 8; i += 256) dk[i] = sk[i];
        if (tid < 6 * 32) {
            const int blk = tid >> 5, rem = tid & 31;
            const int rblk = (blk == 0) ? 0 : (blk <= 2 ? 16 : 32);
            const int cblk = (blk == 0 || blk == 1 || blk == 3) ? 0 : ((blk == 2 || blk == 4) ? 16 : 32);
            const int rr = rem >> 1, cc = (rem & 1) * 8;
            *reinterpret_cast<uint4*>(&dst.Tinv[blk][rr][cc]) =
                *reinterpret_cast<const uint4*>(&sm.T[rblk + rr][cblk + cc]);
        }
        uint4* dqk = reinterpret_cast<uint4*>(dst.QK);
        const uint4* sqk = reinterpret_cast<const uint4*>(sm.QK);
        for (int i = tid; i < (kTcC * kTcM) / 8; i += 256) dqk[i] = sqk[i];
        if (tid < kTcC) dst.eg[tid] = sm.eg[tid];
        if (tid < kTcM) dst.beta[tid] = sm.beta[tid];
        if (tid == 0) dst.g_end = sm.g_end;
    }
}

// ---- Stage B: Recurrent across chunks (ZERO KK^T, QK^T, inv, cvt inside loop!) -------------------------------------
struct StageBStage {
    PackedPre pre;                           // 21264 B
    alignas(16) float V[kTcM][kTcVTile];     // 3072 B
};                                           // Total: 24336 B (double-buffered = 48672 B)

struct StageBWork {
    alignas(16) __nv_bfloat16 w_all[4][kTcCWarps][16][kWallLd]; // 24576 B (bank-conflict-free)
    alignas(16) __nv_bfloat16 Rb[kTcM][kTcVTile];               // 1536 B
    alignas(16) __nv_bfloat16 Ut[kTcVTile][kUtLd];              // 1792 B (bank-conflict-free)
    alignas(16) float sq[kTcC][kTcVTile];                       // 1024 B
};                                                              // Total: 28928 B

struct StageBSmem {
    alignas(16) StageBStage stg[kTcStages]; // 48672 B
    alignas(16) uint64_t full[kTcStages];   // 16 B
    alignas(16) uint64_t empty[kTcStages];  // 16 B
    alignas(16) StageBWork wk;              // 28928 B
};                                          // Total: 77632 B (75.8 KiB <= 101376 B SM120 limit)

__global__ void __launch_bounds__((kTcCWarps + 1) * 32, 1)
stage_b_kernel(const PackedPre* __restrict__ pre, const float* __restrict__ conv, int64_t ld,
                           const float* state, float* state_out, int rows, int heads,
                           int n_chunks, float* __restrict__ out) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    StageBSmem& sm = *reinterpret_cast<StageBSmem*>(smem_raw);
    STRATA_PDL_ENTRY();

    const int tid = threadIdx.x;
    const int lane = tid & 31, wl = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    constexpr int v_ctas = kGdpV / kTcVTile;
    const int h = (int) blockIdx.x / v_ctas;
    const int v0 = ((int) blockIdx.x % v_ctas) * kTcVTile;
    const int qc = heads * kGdpD, kc = heads * kTcN * kGdpD;

    constexpr int kVChunks = kTcN * (kTcVTile / 4); // 12
    constexpr int kProdArrivals = 1 + kVChunks;       // lane 0: 1 bulk_copy of PackedPre + 12 lanes V

    if (tid == 0) {
        for (int i = 0; i < kTcStages; ++i) {
            mbar_init(&sm.full[i], kProdArrivals);
            mbar_init(&sm.empty[i], kTcCWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (wl == kTcCWarps) {
        if (lane >= kProdArrivals) return;
        const PackedPre* hp = pre + (size_t) h * n_chunks;
        for (int ci = 0; ci < n_chunks; ++ci) {
            const int sl = ci & 1;
            if (ci >= kTcStages) mbar_wait(&sm.empty[sl], ((ci / kTcStages) - 1) & 1);
            StageBStage& dst = sm.stg[sl];
            if (lane == 0) {
                const uint32_t bytes = (uint32_t) sizeof(PackedPre);
                mbar_expect(&sm.full[sl], bytes);
                bulk_copy(&dst.pre, hp + ci, bytes, &sm.full[sl]);
            } else {
                const int vid = lane - 1;
                const int j = vid / (kTcVTile / 4);
                const int vo = (vid % (kTcVTile / 4)) * 4;
                const int r0 = ci * kTcC;
                const int bn = min(kTcC, rows - r0);
                const float* src = conv + (size_t) r0 * ld + qc + kc + ((size_t) j * heads + h) * kGdpV + v0 + vo;
                for (int r = 0; r < bn; ++r) {
                    cp_async16_cg(&dst.V[r * kTcN + j][vo], src);
                    src += ld;
                }
                cp_async_mbar_noinc(&sm.full[sl]);
            }
        }
        return;
    }

    const int kw0 = wl * 16;
    float s0[4], s1[4];
    {
        const int sr0 = v0 + g, sr1 = v0 + g + 8;
        const float* sptr0 = state + ((size_t) h * kGdpV + sr0) * kGdpD + kw0 + 2 * t;
        const float* sptr1 = state + ((size_t) h * kGdpV + sr1) * kGdpD + kw0 + 2 * t;
        const float2 f00 = *reinterpret_cast<const float2*>(sptr0);
        const float2 f01 = *reinterpret_cast<const float2*>(sptr1);
        const float2 f10 = *reinterpret_cast<const float2*>(sptr0 + 8);
        const float2 f11 = *reinterpret_cast<const float2*>(sptr1 + 8);
        s0[0] = f00.x; s0[1] = f00.y; s0[2] = f01.x; s0[3] = f01.y;
        s1[0] = f10.x; s1[1] = f10.y; s1[2] = f11.x; s1[3] = f11.y;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpD);

    auto mm16x8 = [&](const __nv_bfloat16* A, int ldA, const __nv_bfloat16* B, int ldB, int half, float d[4]) {
        uint32_t a[4], b[2];
        ldsm_x4(a, A + (lane & 15) * ldA + ((lane >> 4) << 3));
        ldsm_x2_trans(b, B + (lane & 15) * ldB + half);
        mma_bf16(d, a, b);
    };

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int sl = ci & 1;
        mbar_wait(&sm.full[sl], (ci / kTcStages) & 1);
        const int r0 = ci * kTcC;
        const int bn = min(kTcC, rows - r0);
        StageBStage& in = sm.stg[sl];
        StageBWork& wk = sm.wk;

        if (bn < kTcC) {
            for (int r = bn; r < kTcC; ++r)
                for (int j = 0; j < kTcN; ++j)
                    if (tid < kTcVTile) in.V[r * kTcN + j][tid] = 0.f;
            consumer_sync();
        }

        // 1. SQ^T + all 3 SK^T blocks from FP32 S[16][16] (zero shuffles) -> single reduction barrier.
        uint32_t s_hi[4];
        s_hi[0] = pack_bf16x2(s0[0], s0[1]);
        s_hi[1] = pack_bf16x2(s0[2], s0[3]);
        s_hi[2] = pack_bf16x2(s1[0], s1[1]);
        s_hi[3] = pack_bf16x2(s1[2], s1[3]);
        auto store_wall = [&](int slot, const float d0[4], const float d1[4]) {
            *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g][2 * t]) = __floats2bfloat162_rn(d0[0], d0[1]);
            *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g + 8][2 * t]) = __floats2bfloat162_rn(d0[2], d0[3]);
            *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g][8 + 2 * t]) = __floats2bfloat162_rn(d1[0], d1[1]);
            *reinterpret_cast<__nv_bfloat162*>(&wk.w_all[slot][wl][g + 8][8 + 2 * t]) = __floats2bfloat162_rn(d1[2], d1[3]);
        };
        const int br = lane & 7, bc = kw0 + (((lane >> 3) & 1) << 3);
        {
            uint32_t b0[2], b1[2];
            auto run_one = [&](int slot, const __nv_bfloat16* mat, int r_off) {
                float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};
                ldsm_x2(b0, mat + (r_off + br) * kGdpD + swz_bf16(r_off + br, bc));
                ldsm_x2(b1, mat + (r_off + br + 8) * kGdpD + swz_bf16(r_off + br + 8, bc));
                mma_bf16(d0, s_hi, b0);
                mma_bf16(d1, s_hi, b1);
                store_wall(slot, d0, d1);
            };
            run_one(0, &in.pre.Q[0][0], 0);
            run_one(1, &in.pre.K[0][0], 0);
            run_one(2, &in.pre.K[0][0], 16);
            run_one(3, &in.pre.K[0][0], 32);
        }
        consumer_sync();
        {
            const int cube = tid >> 6;
            const int ctid = tid & 63;
            const int cvr = ctid >> 2;
            const int ct4 = (ctid & 3) << 2;
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < kTcCWarps; ++w) {
                const uint2 v = *reinterpret_cast<const uint2*>(&wk.w_all[cube][w][cvr][ct4]);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                sum.x += f0.x; sum.y += f0.y; sum.z += f1.x; sum.w += f1.y;
            }
            if (cube == 0) {
                wk.sq[ct4 + 0][cvr] = in.pre.eg[ct4 + 0] * sum.x;
                wk.sq[ct4 + 1][cvr] = in.pre.eg[ct4 + 1] * sum.y;
                wk.sq[ct4 + 2][cvr] = in.pre.eg[ct4 + 2] * sum.z;
                wk.sq[ct4 + 3][cvr] = in.pre.eg[ct4 + 3] * sum.w;
            } else {
                const int pbase = (cube - 1) * 16 + ct4;
                const float* vp = &in.V[pbase][cvr];
                wk.Rb[pbase + 0][cvr] = __float2bfloat16_rn(in.pre.beta[pbase + 0] * (vp[0 * kTcVTile] - in.pre.eg[(pbase + 0) / kTcN] * sum.x));
                wk.Rb[pbase + 1][cvr] = __float2bfloat16_rn(in.pre.beta[pbase + 1] * (vp[1 * kTcVTile] - in.pre.eg[(pbase + 1) / kTcN] * sum.y));
                wk.Rb[pbase + 2][cvr] = __float2bfloat16_rn(in.pre.beta[pbase + 2] * (vp[2 * kTcVTile] - in.pre.eg[(pbase + 2) / kTcN] * sum.z));
                wk.Rb[pbase + 3][cvr] = __float2bfloat16_rn(in.pre.beta[pbase + 3] * (vp[3 * kTcVTile] - in.pre.eg[(pbase + 3) / kTcN] * sum.w));
            }
        }
        consumer_sync();

        // 2. Parallel U_scaled = T_s @ R (warps 0..5) and o_intra = Q_tilde @ R (warps 6..7) with float2 stores.
        if (wl < 6) {
            const int blk = wl >> 1, half = (wl & 1) * 8;
            const int rb = blk * 16;
            const int tb0 = (blk * (blk + 1)) >> 1;
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            for (int cbi = 0; cbi <= blk; ++cbi)
                mm16x8(&in.pre.Tinv[tb0 + cbi][0][0], 16, &wk.Rb[cbi * 16][0], kTcVTile, half, d);
            const int c0_ = half + 2 * t, c1_ = c0_ + 1;
            const int p0_ = rb + g, p1_ = rb + g + 8;
            wk.Ut[c0_][p0_] = __float2bfloat16_rn(d[0]);
            wk.Ut[c1_][p0_] = __float2bfloat16_rn(d[1]);
            wk.Ut[c0_][p1_] = __float2bfloat16_rn(d[2]);
            wk.Ut[c1_][p1_] = __float2bfloat16_rn(d[3]);
        } else {
            const int half = (wl - 6) * 8;
            float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int p0 = 0; p0 < kTcM; p0 += 16)
                mm16x8(&in.pre.QK[0][p0], kTcM, &wk.Rb[p0][0], kTcVTile, half, o);
            if (out) {
                const int c0_ = half + 2 * t;
                if (g < bn) {
                    const float2 ov = make_float2((wk.sq[g][c0_] + o[0]) * qscale, (wk.sq[g][c0_ + 1] + o[1]) * qscale);
                    *reinterpret_cast<float2*>(&out[((size_t) (r0 + g) * heads + h) * kGdpV + v0 + c0_]) = ov;
                }
                if (g + 8 < bn) {
                    const float2 ov =
                        make_float2((wk.sq[g + 8][c0_] + o[2]) * qscale, (wk.sq[g + 8][c0_ + 1] + o[3]) * qscale);
                    *reinterpret_cast<float2*>(&out[((size_t) (r0 + g + 8) * heads + h) * kGdpV + v0 + c0_]) = ov;
                }
            }
        }
        consumer_sync();

        // 3. Software-pipelined S = g_end * S + U_scaled^T @ K with bank-conflict-free Ut[16][56].
        const float ge = in.pre.g_end;
        s0[0] *= ge; s0[1] *= ge; s0[2] *= ge; s0[3] *= ge;
        s1[0] *= ge; s1[1] *= ge; s1[2] *= ge; s1[3] *= ge;
        uint32_t a[3][4], b0[3][2], b1[3][2];
#pragma unroll
        for (int s_ = 0; s_ < 3; ++s_) {
            const int p0 = s_ * 16;
            ldsm_x4(a[s_], &wk.Ut[lane & 15][p0 + ((lane >> 4) << 3)]);
            const int pr = p0 + (lane & 15);
            ldsm_x2_trans(b0[s_], &in.pre.K[pr][swz_bf16(pr, kw0)]);
            ldsm_x2_trans(b1[s_], &in.pre.K[pr][swz_bf16(pr, kw0 + 8)]);
        }
#pragma unroll
        for (int s_ = 0; s_ < 3; ++s_) {
            mma_bf16(s0, a[s_], b0[s_]);
            mma_bf16(s1, a[s_], b1[s_]);
        }
        // SM120 TMA safety invariant: fence async proxy + syncwarp before releasing empty mbarrier.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[sl]);
        consumer_sync();
    }

    // Store final FP32 S[16][128] (in-place safe).
    {
        const int sr0 = v0 + g, sr1 = v0 + g + 8;
        float* optr0 = state_out + ((size_t) h * kGdpV + sr0) * kGdpD + kw0 + 2 * t;
        float* optr1 = state_out + ((size_t) h * kGdpV + sr1) * kGdpD + kw0 + 2 * t;
        *reinterpret_cast<float2*>(optr0) = make_float2(s0[0], s0[1]);
        *reinterpret_cast<float2*>(optr1) = make_float2(s0[2], s0[3]);
        *reinterpret_cast<float2*>(optr0 + 8) = make_float2(s1[0], s1[1]);
        *reinterpret_cast<float2*>(optr1 + 8) = make_float2(s1[2], s1[3]);
    }
}

#else   // (below sm_90: never launched - gdp_tc_ok)
struct alignas(16) PackedPre { uint8_t b[21264]; };
struct StageBSmem { uint8_t b[77632]; };
constexpr int kTcC = 16, kTcN = 3, kTcVTile = 16, kTcCWarps = 8;
__global__ void stage_a_kernel(const float* __restrict__, int64_t, const float* __restrict__, const float* __restrict__,
                               const float* __restrict__, const float* __restrict__, float, int, int, int,
                               PackedPre* __restrict__) {}
__global__ void stage_b_kernel(const PackedPre* __restrict__, const float* __restrict__, int64_t, const float*, float*, int,
                               int, int, float* __restrict__) {}
#endif

// y (the reads, scaled) -> the SiLU gate and the head's RMS norm, in place; a block a token, a warp a head
__global__ void __launch_bounds__(1024) gate_norm_kernel(float* __restrict__ y, const float* __restrict__ gate_raw,
                                                         const float* __restrict__ norm_w, float eps, int H) {
    STRATA_PDL_ENTRY();
    constexpr int V = kGdpV;
    const int lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int h = threadIdx.x >> 5; h < H; h += nw) {
        const size_t yo = ((size_t) blockIdx.x * H + h) * V + lane;
        float e[2], ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            e[u] = y[yo + 32 * u] * silu(gate_raw[yo + 32 * u]);
            ss += e[u] * e[u];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float inv = rsqrtf(ss / (float) V + eps);
#pragma unroll
        for (int u = 0; u < 2; ++u) y[yo + 32 * u] = e[u] * inv * norm_w[(size_t) h * V + lane + 32 * u];
    }
}

bool device_ok() {
    static std::atomic<int> cached[64] = {};
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = cached[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0, smem = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        v = major >= 9 && (size_t) smem >= sizeof(StageBSmem) &&
                    cudaFuncSetAttribute(stage_b_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) sizeof(StageBSmem)) == cudaSuccess
                ? 1 : -1;
        cudaGetLastError();
        cached[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}
}  // namespace

bool gdp_tc_ok(int heads, int steps) { return heads > 0 && steps == kTcN && device_ok(); }

bool gdp_tc(const float* conv, int C, const float* beta_raw, const float* alpha_raw, const float* dt_bias, const float* ssm_a,
            float decay_min, const float* gate_raw, const float* norm_w, float eps, int heads, int steps, int T,
            void* scratch, size_t scratch_bytes, float* state, float* y, cudaStream_t s) {
    const int strip = (int) std::min<size_t>(scratch_bytes / ((size_t) heads * sizeof(PackedPre)), 512) * kTcC;
    if (!gdp_tc_ok(heads, steps) || T < 1 || strip < kTcC || C % 4 != 0 ||
        (((uintptr_t) conv | (uintptr_t) scratch | (uintptr_t) state | (uintptr_t) y) & 15) != 0) return false;
    PackedPre* pre = (PackedPre*) scratch;
    for (int t0 = 0; t0 < T; t0 += strip) {
        const int n = std::min(strip, T - t0), nc = (n + kTcC - 1) / kTcC;
        const float* cv = conv + (size_t) t0 * C;
        pdl_launch(stage_a_kernel, heads * nc, 256, 0, s, cv, (int64_t) C, beta_raw + (size_t) t0 * heads * steps,
                   alpha_raw + (size_t) t0 * heads, dt_bias, ssm_a, decay_min, n, heads, nc, pre);
        pdl_launch(stage_b_kernel, heads * (kGdpV / kTcVTile), (kTcCWarps + 1) * 32, sizeof(StageBSmem), s,
                   (const PackedPre*) pre, cv, (int64_t) C, (const float*) state, state, n, heads, nc,
                   y + (size_t) t0 * heads * kGdpV);
    }
    pdl_launch(gate_norm_kernel, T, 32 * std::min(heads, 32), 0, s, y, gate_raw, norm_w, eps, heads);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "nemochonk gdp_tc: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess;
}
#else
bool gdp_tc_ok(int, int) { return false; }
bool gdp_tc(const float*, int, const float*, const float*, const float*, const float*, float, const float*, const float*, float,
            int, int, int, void*, size_t, float*, float*, cudaStream_t) { return false; }
#endif
}  // namespace strata::kernels::nc
