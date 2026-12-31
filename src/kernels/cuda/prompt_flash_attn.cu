// src/kernels/cuda/prompt_flash_attn.cu - see include/strata/kernels/prompt_flash_attn.hpp.
#if defined(STRATA_USE_HIP)   // (rocWMMA's headers declare HIP's own shuffles: hip_compat's macros aside)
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
#include "strata/kernels/prompt_flash_attn.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::kernels::fpa {
namespace {

// The MMA, ldmatrix and cp.async below need sm_80; an older CUDA target compiles them to a trap (the host refuses such a
// device), AMD compiles none of it (the host returns false: the callers keep their kernels).
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#define STRATA_FPA_ON 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_FPA_ON 1
#else
#define STRATA_FPA_ON 2   // (device code for an older sm: traps)
#endif

#if STRATA_FPA_ON != 0

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if STRATA_FPA_ON != 1
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t* r, const void* p) {
#if STRATA_FPA_ON != 1
    __trap();
#else
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
#endif
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool on) {
#if STRATA_FPA_ON != 1
    __trap();
#else
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    const int n = on ? 16 : 0;   // (0: the 16 bytes zero-filled)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
#endif
}
__device__ __forceinline__ void cp_async8(void* dst, const void* src, bool on) {
#if STRATA_FPA_ON != 1
    __trap();
#else
    const unsigned d = (unsigned) __cvta_generic_to_shared(dst);
    const int n = on ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(d), "l"(src), "r"(n));
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if STRATA_FPA_ON == 1
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if STRATA_FPA_ON == 1
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

// grid (ceil(T * G / 64), n_head_kv), 128 threads (H 2: 256).  Block b of KV head g: query rows r = 64 b .. 64 b + 63 of the
// group (row r: token r / G, head g G + r % G), warp w its rows 16 w .. 16 w + 15.  The keys stream through shared
// memory in tiles of BN (two buffers, cp.async), each warp S = Q K^T on tensor cores, the masked online softmax in
// registers (a row's max / sum over the 4 lanes that hold it), O += P V with P from the S fragments.
//   D 128: q's fragments in registers;  D 256: q in shared memory, its fragments loaded a tile at a time.
//   F 2 (--kv int8, qwen35_fast.hpp's row: D / 32 FP16 scales, then the D int8 codes - 272 B a row at D 256): the
//   rows' bytes stream into one staging tile (cp.async), and the block turns them into one FP16 K / V tile - each
//   value (float) code * scale rounded to FP16, the same operands the old two-pass kernel built - before the products;
//   the next tile's bytes load while the warps work on this one.  (A single FP16 tile: D 256's two FP16 buffers, the
//   staging and q would pass the 99 KB a block of sm_120.)
//   H 2 (D 512, Gemma 4's full layers): a row's output fragments would take 256 registers, so two warps share 16 rows,
//   the first on the dims 0 .. 255 of q, K and V, the second on 256 .. 511: each multiplies its half of S = Q K^T, the
//   halves are added through shared memory (sS), then each runs the softmax and its half of P V.  Tiles of 16 keys, 64 rows
//   a block (73 KB): 32 rows read every key twice as often - Gemma 4's 37.6K prompt 13.7K against 14.7K tok/s.
template <int D, int BN, int W, int F = 0, int H = 1>
struct Cfg {
    static constexpr int BM = 16 * W / H;                      // query rows a block: a warp 16 rows of one KV group
    static constexpr int KS = D + 8;                       // a row's pitch in halves (conflict-free fragments)
    static constexpr bool QREG = D <= 128 || H == 2;
    static constexpr int RB = D / 32 * 2 + D;              // F 2: a cache row's bytes
    static constexpr int CB = RB % 16 == 0 ? 16 : 8;       // F 2: its cp.async pieces
    static constexpr size_t kv_bytes = F == 2 ? (size_t) 2 * BN * KS * 2 + (size_t) 2 * BN * RB
                                              : (size_t) 2 * 2 * BN * KS * 2;   // K, V: two buffers (F 2: one + staging)
    static constexpr size_t q_bytes = (size_t) BM * KS * 2;
    static constexpr size_t s_bytes = H == 2 ? (size_t) W * 32 * (BN / 8 * 4) * 4 : 0;   // H 2: the S halves
    static constexpr size_t smem = (QREG ? (kv_bytes > q_bytes ? kv_bytes : q_bytes) : kv_bytes + q_bytes) + s_bytes;
};

template <int D, int BN, int W, int F, int H>
__global__ void __launch_bounds__(W * 32) fpa_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                                          const __half* __restrict__ vc, int64_t ring, int n_head,
                                                          int n_kv, int G, int64_t p0, int T, int window, float qscale,
                                                          float* __restrict__ out) {
    using C = Cfg<D, BN, W, F, H>;
    constexpr int OD = D / H;   // the output dims a warp holds
    constexpr int KS = C::KS, kBM = C::BM, kWarps = W;
    extern __shared__ __align__(16) unsigned char fpa_sm[];
    __half* sKV = reinterpret_cast<__half*>(fpa_sm);   // [buf][K, V][BN][KS] (F 2: one buffer, then the staging)
    unsigned char* sRaw = fpa_sm + (size_t) 2 * BN * KS * 2;   // F 2: [K, V][BN][RB]
    __half* sQ = C::QREG ? sKV : reinterpret_cast<__half*>(fpa_sm + (C::kv_bytes + 15) / 16 * 16);  // [kBM][KS] (D 128: aliased)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int g = blockIdx.y;
    const int wr = warp % (W / H), od0 = warp / (W / H) * OD;   // the warp's 16 rows, its first output dim
    const int rows = T * G, rb = blockIdx.x * kBM;
    const int rlast = min(rb + kBM, rows) - 1;
    // the block's keys: from the first row's lo to the last row's position
    const int64_t bhi = p0 + rlast / G;
    const int64_t blo = window > 0 ? max((int64_t) 0, p0 + rb / G - window + 1) : 0;

    // q * qscale in FP16 into sQ
    for (int i = tid; i < kBM * (D / 4); i += kWarps * 32) {
        const int rr = i / (D / 4), c4 = i % (D / 4), r = rb + rr;
        float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < rows) {
            const int t = r / G, h = g * G + r % G;
            x = *reinterpret_cast<const float4*>(q + ((size_t) t * n_head + h) * D + c4 * 4);
        }
        uint2 u;
        u.x = pack_h2(x.x * qscale, x.y * qscale);
        u.y = pack_h2(x.z * qscale, x.w * qscale);
        *reinterpret_cast<uint2*>(sQ + rr * KS + c4 * 4) = u;
    }
    __syncthreads();
    const int w0 = rb + wr * 16;                         // the warp's first row
    const bool wact = w0 < rows;
    const int wl = min(w0 + 15, rows - 1);
    const int rA = w0 + gid, rB = rA + 8;                // this lane's two rows
    const int64_t hiA = rA < rows ? p0 + rA / G : -1, hiB = rB < rows ? p0 + rB / G : -1;
    const int64_t loA = window > 0 ? max((int64_t) 0, hiA - window + 1) : 0;
    const int64_t loB = window > 0 ? max((int64_t) 0, hiB - window + 1) : 0;
    const int64_t whi = p0 + wl / G, whi_min = p0 + w0 / G;   // the warp's last key; every row's keys reach whi_min
    const int64_t wlo = window > 0 ? max((int64_t) 0, p0 + w0 / G - window + 1) : 0;
    const int64_t wlo_max = window > 0 ? max((int64_t) 0, whi - window + 1) : 0;   // every row's keys start by it

    uint32_t qa[C::QREG ? OD / 16 : 1][4];
    if constexpr (C::QREG) {
#pragma unroll
        for (int kk = 0; kk < OD / 16; ++kk) {
            const __half* p = sQ + (wr * 16 + gid) * KS + od0 + kk * 16 + tig * 2;
            qa[kk][0] = *reinterpret_cast<const uint32_t*>(p);
            qa[kk][1] = *reinterpret_cast<const uint32_t*>(p + 8 * KS);
            qa[kk][2] = *reinterpret_cast<const uint32_t*>(p + 8);
            qa[kk][3] = *reinterpret_cast<const uint32_t*>(p + 8 * KS + 8);
        }
        __syncthreads();   // (sQ is the tiles' memory from here)
    }

    const int64_t kt0 = blo / BN * BN;
    const auto load = [&](int64_t kt, int buf) {
        __half* sk = sKV + (size_t) buf * 2 * BN * KS;
        __half* sv = sk + BN * KS;
#pragma unroll
        for (int i = tid; i < BN * (D / 8); i += kWarps * 32) {
            const int row = i / (D / 8), c = i % (D / 8);
            const int64_t kp = kt + row;
            const bool on = kp >= blo && kp <= bhi;
            const int64_t rr = on ? (ring > 0 ? kp % ring : kp) : 0;
            const size_t off = ((size_t) rr * n_kv + g) * D + c * 8;
            cp_async16(sk + row * KS + c * 8, kc + off, on);
            cp_async16(sv + row * KS + c * 8, vc + off, on);
        }
        cp_async_commit();
    };
    // F 2: tile kt's raw rows into the staging, then (all threads, after the wait) into the FP16 tile
    const auto load_raw = [&](int64_t kt) {
        const unsigned char* kb = reinterpret_cast<const unsigned char*>(kc);
        const unsigned char* vb = reinterpret_cast<const unsigned char*>(vc);
        constexpr int NP = C::RB / C::CB;
        for (int i = tid; i < BN * NP; i += kWarps * 32) {
            const int row = i / NP, c = i % NP;
            const int64_t kp = kt + row;
            const bool on = kp >= blo && kp <= bhi;
            const int64_t rr = on ? (ring > 0 ? kp % ring : kp) : 0;
            const size_t off = ((size_t) rr * n_kv + g) * C::RB + (size_t) c * C::CB;
            unsigned char* dk = sRaw + row * C::RB + c * C::CB;
            if constexpr (C::CB == 16) {
                cp_async16(dk, kb + off, on);
                cp_async16(dk + BN * C::RB, vb + off, on);
            } else {
                cp_async8(dk, kb + off, on);
                cp_async8(dk + BN * C::RB, vb + off, on);
            }
        }
        cp_async_commit();
    };
    // 8 codes a step into FP16 code * scale, the bits of qwen35_fast.cu's FP16((float) code * scale): the code is
    // exact in FP16 (0x6400 | (code + 128) is 1024 + code + 128, less 1152), and an FP16 product is the exact product
    // rounded once to FP16 - as the F32 product (exact: 8 x 11 bits) rounded to FP16
    const auto dequant = [&] {
        const __half2 bias = __half2half2(__ushort_as_half((unsigned short) 0x6480));   // 1152
        for (int i = tid; i < 2 * BN * (D / 8); i += kWarps * 32) {
            const int kvh = i / (BN * (D / 8)), j = i % (BN * (D / 8)), row = j / (D / 8), c = j % (D / 8);
            const unsigned char* rb = sRaw + (kvh * BN + row) * C::RB;
            const __half2 d2 = __half2half2(reinterpret_cast<const __half*>(rb)[c >> 2]);
            const uint2 w = *reinterpret_cast<const uint2*>(rb + D / 32 * 2 + c * 8);
            const uint32_t x0 = w.x ^ 0x80808080u, x1 = w.y ^ 0x80808080u;
            uint32_t pu[4] = {__byte_perm(x0, 0x64u, 0x4140), __byte_perm(x0, 0x64u, 0x4342), __byte_perm(x1, 0x64u, 0x4140),
                              __byte_perm(x1, 0x64u, 0x4342)};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                __half2 h = __hsub2(*reinterpret_cast<__half2*>(&pu[e]), bias);
                h = __hmul2(h, d2);
                pu[e] = *reinterpret_cast<uint32_t*>(&h);
            }
            *reinterpret_cast<uint4*>(sKV + (kvh * BN + row) * KS + c * 8) = make_uint4(pu[0], pu[1], pu[2], pu[3]);
        }
    };

    float o[OD / 8][4];
#pragma unroll
    for (int n = 0; n < OD / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float mA = -INFINITY, mB = -INFINITY, lA = 0.0f, lB = 0.0f;

    if constexpr (F == 2) load_raw(kt0);
    else load(kt0, 0);
    int buf = 0;
    for (int64_t kt = kt0; kt <= bhi; kt += BN, buf ^= 1) {
        if constexpr (F == 2) {
            buf = 0;
            cp_async_wait<0>();
            __syncthreads();   // (the raw tile in; every warp done with the last FP16 tile)
            dequant();
            __syncthreads();   // (the FP16 tile ready; the staging free)
            if (kt + BN <= bhi) load_raw(kt + BN);
        } else {
            if (kt + BN <= bhi) {
                load(kt + BN, buf ^ 1);
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
        }
        const __half* sk = sKV + (size_t) buf * 2 * BN * KS;
        const __half* sv = sk + BN * KS;
        const bool tact = wact && kt <= whi && kt + BN - 1 >= wlo;
        float sc[BN / 8][4];
        if (tact) {
#pragma unroll
            for (int n = 0; n < BN / 8; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < OD / 16; ++kk) {
                uint32_t a[4];
                if constexpr (C::QREG) {
                    a[0] = qa[kk][0];
                    a[1] = qa[kk][1];
                    a[2] = qa[kk][2];
                    a[3] = qa[kk][3];
                } else {
                    const __half* p = sQ + (wr * 16 + gid) * KS + kk * 16 + tig * 2;
                    a[0] = *reinterpret_cast<const uint32_t*>(p);
                    a[1] = *reinterpret_cast<const uint32_t*>(p + 8 * KS);
                    a[2] = *reinterpret_cast<const uint32_t*>(p + 8);
                    a[3] = *reinterpret_cast<const uint32_t*>(p + 8 * KS + 8);
                }
#pragma unroll
                for (int n = 0; n < BN / 8; ++n) {
                    const __half* p = sk + (n * 8 + gid) * KS + od0 + kk * 16 + tig * 2;
                    mma16816(sc[n], a, *reinterpret_cast<const uint32_t*>(p), *reinterpret_cast<const uint32_t*>(p + 8));
                }
            }
        }
        if constexpr (H == 2) {   // (S's other half: the warp that shares the rows; the same lane, the same elements)
            float4* sS = reinterpret_cast<float4*>(fpa_sm + (C::smem - C::s_bytes));
            if (tact)
#pragma unroll
                for (int n = 0; n < BN / 8; ++n) sS[n * W * 32 + tid] = make_float4(sc[n][0], sc[n][1], sc[n][2], sc[n][3]);
            __syncthreads();
            if (tact)
#pragma unroll
                for (int n = 0; n < BN / 8; ++n) {
                    const float4 x = sS[n * W * 32 + (tid + W * 32 / H) % (W * 32)];
                    sc[n][0] += x.x;
                    sc[n][1] += x.y;
                    sc[n][2] += x.z;
                    sc[n][3] += x.w;
                }
            __syncthreads();   // (read before the next tile's halves)
        }
        if (tact) {
            // the mask: only a tile that crosses a row's first or last key
            if (kt < wlo_max || kt + BN - 1 > whi_min) {
#pragma unroll
                for (int n = 0; n < BN / 8; ++n)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int64_t kp = kt + n * 8 + tig * 2 + j;
                        if (kp < loA || kp > hiA) sc[n][j] = -INFINITY;
                        if (kp < loB || kp > hiB) sc[n][2 + j] = -INFINITY;
                    }
            }
            float xA = -INFINITY, xB = -INFINITY;
#pragma unroll
            for (int n = 0; n < BN / 8; ++n) {
                xA = fmaxf(xA, fmaxf(sc[n][0], sc[n][1]));
                xB = fmaxf(xB, fmaxf(sc[n][2], sc[n][3]));
            }
            xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
            xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
            xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
            xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
            const float nA = fmaxf(mA, xA), nB = fmaxf(mB, xB);
            // (a row with no key yet: its base 0, every p 0, nothing to rescale)
            const float bA = nA == -INFINITY ? 0.0f : nA, bB = nB == -INFINITY ? 0.0f : nB;
            const float cA = exp2f(mA - bA), cB = exp2f(mB - bB);
            mA = nA;
            mB = nB;
            float sA = 0.0f, sB = 0.0f;
#pragma unroll
            for (int n = 0; n < BN / 8; ++n) {
                sc[n][0] = exp2f(sc[n][0] - bA);
                sc[n][1] = exp2f(sc[n][1] - bA);
                sc[n][2] = exp2f(sc[n][2] - bB);
                sc[n][3] = exp2f(sc[n][3] - bB);
                sA += sc[n][0] + sc[n][1];
                sB += sc[n][2] + sc[n][3];
            }
            lA = lA * cA + sA;
            lB = lB * cB + sB;
#pragma unroll
            for (int n = 0; n < OD / 8; ++n) {
                o[n][0] *= cA;
                o[n][1] *= cA;
                o[n][2] *= cB;
                o[n][3] *= cB;
            }
            // O += P V: P's A fragments are the S fragments of two key tiles; V's B fragments by ldmatrix.trans
#pragma unroll
            for (int k2 = 0; k2 < BN / 16; ++k2) {
                uint32_t a[4];
                a[0] = pack_h2(sc[2 * k2][0], sc[2 * k2][1]);
                a[1] = pack_h2(sc[2 * k2][2], sc[2 * k2][3]);
                a[2] = pack_h2(sc[2 * k2 + 1][0], sc[2 * k2 + 1][1]);
                a[3] = pack_h2(sc[2 * k2 + 1][2], sc[2 * k2 + 1][3]);
                const int mi = lane >> 3;   // the matrix this lane addresses: keys + 8 (mi & 1), dims + 8 (mi >> 1)
                const __half* vb = sv + (k2 * 16 + (mi & 1) * 8 + (lane & 7)) * KS + od0 + (mi >> 1) * 8;
#pragma unroll
                for (int nd = 0; nd < OD / 16; ++nd) {
                    uint32_t b[4];
                    ldsm_x4_trans(b, vb + nd * 16);
                    mma16816(o[2 * nd], a, b[0], b[1]);
                    mma16816(o[2 * nd + 1], a, b[2], b[3]);
                }
            }
        }
        __syncthreads();   // (the next load overwrites this buffer)
    }
    lA += __shfl_xor_sync(0xffffffffu, lA, 1);
    lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1);
    lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    const float iA = lA > 0.0f ? 1.0f / lA : 0.0f, iB = lB > 0.0f ? 1.0f / lB : 0.0f;
    if (rA < rows) {
        float* op = out + ((size_t) (rA / G) * n_head + g * G + rA % G) * D + od0 + tig * 2;
#pragma unroll
        for (int n = 0; n < OD / 8; ++n) *reinterpret_cast<float2*>(op + n * 8) = make_float2(o[n][0] * iA, o[n][1] * iA);
    }
    if (rB < rows) {
        float* op = out + ((size_t) (rB / G) * n_head + g * G + rB % G) * D + od0 + tig * 2;
#pragma unroll
        for (int n = 0; n < OD / 8; ++n) *reinterpret_cast<float2*>(op + n * 8) = make_float2(o[n][2] * iB, o[n][3] * iB);
    }
}

template <int D, int BN, int W, int F = 0, int H = 1>
bool launch(int dev, const float* q, const uint16_t* kc, const uint16_t* vc, int64_t ring, int n_head, int n_kv,
            int64_t p0, int T, int window, float scale, float* out, cudaStream_t s) {
    using C = Cfg<D, BN, W, F, H>;
    static int oks[64] = {};   // a device's: 1 set, -1 refused
    int& ok = oks[dev];
    if (ok == 0) {
        ok = cudaFuncSetAttribute(fpa_kernel<D, BN, W, F, H>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem) ==
                     cudaSuccess
                 ? 1
                 : -1;
        if (ok < 0) cudaGetLastError();
    }
    if (ok < 0) return false;
    const int G = n_head / n_kv;
    const dim3 grid((unsigned) ((T * G + C::BM - 1) / C::BM), (unsigned) n_kv);
    const float log2e = 1.4426950408889634f;
    fpa_kernel<D, BN, W, F, H><<<grid, W * 32, C::smem, s>>>(q, reinterpret_cast<const __half*>(kc),
                                                          reinterpret_cast<const __half*>(vc), ring, n_head, n_kv, G, p0,
                                                          T, window, scale * log2e, out);
    return true;
}
#endif  // STRATA_FPA_ON

#if defined(STRATA_USE_HIP)
// attn_amd: the same attention on AMD's matrix instructions (rocWMMA 16 x 16 x 16, FP16 operands, F32 sums), any heads a
// KV head, head_dim 128 / 256 / 512, a ring or not, a window or not.  A KV head's queries lie packed ([g][t * G + h]),
// 16 a group.  A block takes one KV head and 8 warps: a group a warp, or two warps a group at head_dim 512 (each half of
// the dims: the two half scores add up, each sums its half of V).  One pass over the keys, a tile at a time in shared memory.
constexpr int kAW = 8;   // warps a block
constexpr int kRel = 16, kRelPad = 64;   // Inkling's relative bias: its vectors' dims, the zero rows on either side of the table

// attn_amd_rel's extra inputs: the queries' r vectors packed as q16, the table [kRelPad + extent + kRelPad][kRel] - each an
// FP16 value and what it left out (about F32 together) - and the sinks [T][n_head]
struct ARel {
    const _Float16 *r, *rl, *b, *bl;
    const float* sink;
    int extent;
};
template <int D>
struct ACfg {
    static constexpr int DW = D > 256 ? 256 : D, NW = D / DW;   // dims a warp, warps a group
    static constexpr int PB = D > 256 ? 16 : 32;                // keys a tile
    static constexpr int KP = D + 16;                           // sK's row pitch in halves (spreads the banks)
    static constexpr int QB = kAW / NW * 16;                    // queries a block
    static constexpr size_t smem = (size_t) PB * KP * 2 + (size_t) PB * D * 2 + (size_t) kAW * 16 * PB * 4;   // (+ a warp's scratch)
};

__global__ void amd_q16_kernel(const float* __restrict__ q, int T, int n_kv, int G, int D, int qr, float scale,
                               _Float16* __restrict__ q16) {   // [T][n_kv][G][D] F32 -> [n_kv][qr][D] FP16, 0 past T * G
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n_kv * qr * D) return;
    const int d = (int) (i % D), r = (int) (i / D % qr), g = (int) (i / D / qr);
    q16[i] = r < T * G ? (_Float16) (q[(((size_t) (r / G) * n_kv + g) * G + r % G) * D + d] * scale) : (_Float16) 0.0f;
}

// 8 dims (col * 8 ..) of KV head g's cache row as FP16 (F 2: --kv int8's D / 32 scales, then D codes)
template <int F, int D>
__device__ __forceinline__ uint4 amd_kv8(const uint16_t* c, size_t head_row, int col) {
    if constexpr (F == 2) {
        const uint8_t* r = reinterpret_cast<const uint8_t*>(c) + head_row * (D / 16 + D);
        const float d = __half2float(reinterpret_cast<const __half*>(r)[col >> 2]);
        const uint2 w = *reinterpret_cast<const uint2*>(r + D / 16 + col * 8);
        const int8_t* q8 = reinterpret_cast<const int8_t*>(&w);
        uint4 u;
        _Float16* p = reinterpret_cast<_Float16*>(&u);
#pragma unroll
        for (int i = 0; i < 8; ++i) p[i] = (_Float16) ((float) q8[i] * d);
        return u;
    } else {
        return reinterpret_cast<const uint4*>(c + head_row * D)[col];
    }
}

__global__ void amd_rel_kernel(const float* __restrict__ r, int T, int n_kv, int G, int qr, const float* __restrict__ relb,
                               int extent, _Float16* __restrict__ r16, _Float16* __restrict__ rl, _Float16* __restrict__ b16,
                               _Float16* __restrict__ bl) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const auto put = [&](_Float16* hi, _Float16* lo, size_t j, float v) {
        const _Float16 h = (_Float16) v;
        hi[j] = h;
        lo[j] = (_Float16) (v - (float) h);
    };
    if (i < (size_t) n_kv * qr * kRel) {
        const int d = (int) (i % kRel), q = (int) (i / kRel % qr), g = (int) (i / kRel / qr);
        put(r16, rl, i, q < T * G ? r[(((size_t) (q / G) * n_kv + g) * G + q % G) * kRel + d] : 0.0f);
    }
    if (i < (size_t) (extent + 2 * kRelPad) * kRel) {
        const int64_t j = (int64_t) i - kRelPad * kRel;
        put(b16, bl, i, j >= 0 && j < (int64_t) extent * kRel ? relb[j] : 0.0f);
    }
}

template <int D, int F, bool REL>
__global__ void __launch_bounds__(kAW * 32) amd_kernel(const _Float16* __restrict__ q16, int qr, const uint16_t* __restrict__ kc,
                                                      const uint16_t* __restrict__ vc, int64_t ring, int n_kv, int G,
                                                      int64_t p0, int T, int window, float* __restrict__ out, ARel rel) {
    namespace wm = rocwmma;
    using h16 = _Float16;
    using C = ACfg<D>;
    constexpr int PB = C::PB, KP = C::KP, SC = REL ? 1536 : 512, DW = C::DW, NW = C::NW, NF = DW / 16, LK = PB / 2;   // (LK: keys a lane)
    extern __shared__ __align__(128) unsigned char amd_sm[];
    h16* sK = (h16*) amd_sm;                 // [PB][KP]
    h16* sV = sK + PB * KP;                  // [PB][D]
    float* sS = (float*) (sV + PB * D);      // [warp][16][PB]
    h16* sP = (h16*) (sS + kAW * 16 * PB);   // [warp][SC]: P [16][PB], or the sums while they are scaled, or the biases
    const int g = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int b0 = blockIdx.x * C::QB, q0 = b0 + warp / NW * 16, half = warp % NW;   // the block's, the group's first query
    const int nq = T * G;
    const bool active = q0 < nq;
    // the keys: the block's [kbeg (a tile's start), kend), the group's [glo, glim], this lane's query's [lo, lim]
    const auto low = [&](int t) { return window > 0 ? max((int64_t) 0, p0 + t - window + 1) : (int64_t) 0; };
    const int64_t kend = p0 + min(T - 1, (b0 + C::QB - 1) / G) + 1, kbeg = low(b0 / G) / PB * PB;
    const int64_t glo = low(q0 / G), glim = p0 + min(T - 1, (q0 + 15) / G);
    const int r = lane >> 1, hf = lane & 1, qi = q0 + r;   // the softmax: a query a lane pair, LK keys a lane
    const int64_t lo = low(qi / G), lim = qi < nq ? p0 + qi / G : -1;
    float* wS = sS + warp * 16 * PB;
    const float* oS = sS + (warp ^ (NW - 1)) * 16 * PB;   // (the group's other half)
    h16* wP = sP + warp * SC;
    wm::fragment<wm::matrix_a, 16, 16, 16, h16, wm::row_major> qf[NF];
    if (active) {
        const h16* qa = q16 + ((size_t) g * qr + q0) * D + half * DW;
#pragma unroll
        for (int k = 0; k < NF; ++k) wm::load_matrix_sync(qf[k], qa + k * 16, D);
    }
    wm::fragment<wm::matrix_a, 16, 16, 16, h16, wm::row_major> rf, rlf;
    if constexpr (REL)
        if (active) {
            wm::load_matrix_sync(rf, rel.r + ((size_t) g * qr + q0) * kRel, kRel);
            wm::load_matrix_sync(rlf, rel.rl + ((size_t) g * qr + q0) * kRel, kRel);
        }
    const auto load_tile = [&](int64_t kt) {
        const int64_t rb = ring > 0 ? kt % ring : kt;
#pragma unroll
        for (int it = 0; it < PB * (D / 8) / (kAW * 32); ++it) {
            const int idx = it * kAW * 32 + tid, row = idx / (D / 8), col = idx % (D / 8);
            const bool in = kt + row < kend;
            int64_t rr = rb + row;
            if (ring > 0 && rr >= ring) rr -= ring;
            const size_t hr = (size_t) rr * n_kv + g;
            const uint4 z = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sK + row * KP + col * 8) = in ? amd_kv8<F, D>(kc, hr, col) : z;
            *reinterpret_cast<uint4*>(sV + row * D + col * 8) = in ? amd_kv8<F, D>(vc, hr, col) : z;
        }
    };
    const auto scores = [&] {   // the warp's dims of Q K^T over the tile into wS
#pragma unroll
        for (int n = 0; n < PB / 16; ++n) {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < NF; ++k) {
                wm::fragment<wm::matrix_b, 16, 16, 16, h16, wm::col_major> b;
                wm::load_matrix_sync(b, sK + n * 16 * KP + half * DW + k * 16, KP);
                wm::mma_sync(acc, qf[k], b, acc);
            }
            wm::store_matrix_sync(wS + n * 16, acc, PB, wm::mem_row_major);
        }
    };
    const auto score = [&](int j) {
        const int i = r * PB + hf * LK + j;
        return NW == 1 ? wS[i] : wS[i] + oS[i];
    };
    // One pass: P = exp(score - ref) with ref a score the query has met; a key more than kGrow above it moves ref, and the
    // sums so far are scaled down (through shared memory: a fragment's element order is not specified).  P <= e^kGrow
    // fits FP16
    constexpr float kGrow = 8.0f;
    float ref = -INFINITY, l = 0.0f;
    wm::fragment<wm::accumulator, 16, 16, 16, float> of[NF];
#pragma unroll
    for (int n = 0; n < NF; ++n) wm::fill_fragment(of[n], 0.0f);
    for (int64_t kt = kbeg; kt < kend; kt += PB) {
        __syncthreads();
        load_tile(kt);
        __syncthreads();
        const bool on = active && kt <= glim && kt + PB > glo;
        if (on) scores();
        __syncthreads();
        if (!on) continue;
        float sv[LK], mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < LK; ++j) {
            const int64_t kp = kt + hf * LK + j;
            sv[j] = kp <= lim && kp >= lo ? score(j) : -INFINITY;
        }
        if constexpr (REL) {   // + r . table[distance]: the group's and the tile's 47 distances from d0 on
            const int64_t d0 = p0 + q0 / G - (kt + PB - 1);
            if (d0 < rel.extent) {   // (past the table all zeros; a masked key's distance may be under 0: the padding)
                float* wT = reinterpret_cast<float*>(wP);
#pragma unroll
                for (int n = 0; n < 3; ++n) {
                    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
                    wm::fragment<wm::matrix_b, 16, 16, 16, h16, wm::col_major> b, bl;
                    const size_t at = (size_t) (d0 + kRelPad + n * 16) * kRel;
                    wm::fill_fragment(acc, 0.0f);
                    wm::load_matrix_sync(b, rel.b + at, kRel);
                    wm::load_matrix_sync(bl, rel.bl + at, kRel);
                    wm::mma_sync(acc, rf, b, acc);
                    wm::mma_sync(acc, rlf, b, acc);
                    wm::mma_sync(acc, rf, bl, acc);
                    wm::store_matrix_sync(wT + n * 16, acc, 48, wm::mem_row_major);
                }
                const int u0 = (int) (p0 + qi / G - (kt + hf * LK) - d0);
#pragma unroll
                for (int j = 0; j < LK; ++j) sv[j] += wT[r * 48 + u0 - j];
            }
        }
#pragma unroll
        for (int j = 0; j < LK; ++j) mx = fmaxf(mx, sv[j]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        const bool grow = mx > ref + kGrow;   // (ref -inf: the query's first keys)
        const bool scale_sums = grow && ref != -INFINITY;
        if (__ballot_sync(0xffffffffu, scale_sums) != 0) {
            const float f = scale_sums ? expf(ref - mx) : 1.0f;
            float* wT = reinterpret_cast<float*>(wP);
            l *= f;
#pragma unroll
            for (int n = 0; n < NF; ++n) {
                wm::store_matrix_sync(wT, of[n], 16, wm::mem_row_major);
#pragma unroll
                for (int j = 0; j < 8; ++j) wT[r * 16 + hf * 8 + j] *= f;
                wm::load_matrix_sync(of[n], wT, 16, wm::mem_row_major);
            }
        }
        if (grow) ref = mx;
        float sum = 0.0f;
        const float rf = ref == -INFINITY ? 0.0f : ref;   // (none of the query's keys so far)
#pragma unroll
        for (int j = 0; j < LK; ++j) {
            const float p = expf(sv[j] - rf);
            sum += p;
            wP[r * PB + hf * LK + j] = (h16) p;
        }
        l += sum + __shfl_xor_sync(0xffffffffu, sum, 1);
        wm::fragment<wm::matrix_a, 16, 16, 16, h16, wm::row_major> pa[PB / 16];
#pragma unroll
        for (int kk = 0; kk < PB / 16; ++kk) wm::load_matrix_sync(pa[kk], wP + kk * 16, PB);
#pragma unroll
        for (int n = 0; n < NF; ++n)
#pragma unroll
            for (int kk = 0; kk < PB / 16; ++kk) {
                wm::fragment<wm::matrix_b, 16, 16, 16, h16, wm::row_major> vb;
                wm::load_matrix_sync(vb, sV + kk * 16 * D + half * DW + n * 16, D);
                wm::mma_sync(of[n], pa[kk], vb, of[n]);
            }
    }
    if constexpr (REL)
        if (qi < nq) l += expf(rel.sink[((size_t) (qi / G) * n_kv + g) * G + qi % G] - ref);   // (the sink: no value)
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    // the sums through shared memory (a group's queries are no even stride apart in out)
    float* op = qi < nq ? out + (((size_t) (qi / G) * n_kv + g) * G + qi % G) * D + half * DW : nullptr;
#pragma unroll
    for (int n = 0; n < NF; ++n) {
        __syncthreads();
        if (active) wm::store_matrix_sync(wS, of[n], 16, wm::mem_row_major);
        __syncthreads();
        if (op != nullptr)
#pragma unroll
            for (int j = 0; j < 8; j += 4) {
                const float4 v = *reinterpret_cast<const float4*>(wS + r * 16 + hf * 8 + j);
                *reinterpret_cast<float4*>(op + n * 16 + hf * 8 + j) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            }
    }
}

template <int D, int F, bool REL>
bool amd_launch(const _Float16* q16, int qr, const uint16_t* kc, const uint16_t* vc, int64_t ring, int n_kv, int G,
                int64_t p0, int T, int window, float* out, const ARel& rel, cudaStream_t s) {
    constexpr size_t smem = ACfg<D>::smem + (size_t) kAW * (REL ? 3072 : 1024);
    static_assert(smem <= 65536, "past a workgroup's shared memory");
    static const bool ok = cudaFuncSetAttribute(amd_kernel<D, F, REL>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                (int) smem) == cudaSuccess;
    if (!ok) return false;
    const dim3 grid((unsigned) ((T * G + ACfg<D>::QB - 1) / ACfg<D>::QB), (unsigned) n_kv);
    amd_kernel<D, F, REL><<<grid, kAW * 32, smem, s>>>(q16, qr, kc, vc, ring, n_kv, G, p0, T, window, out, rel);
    return true;
}

// a scratch kept between calls, a device its own (slot 0: the queries, 1: the bias's)
_Float16* amd_scratch(int slot, size_t n) {
    static constexpr int kDevs = 16;
    static _Float16* bufs[2][kDevs] = {};
    static size_t caps[2][kDevs] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kDevs) return nullptr;
    _Float16*& b = bufs[slot][dev];
    if (n > caps[slot][dev]) {
        if (b != nullptr) (void) cudaFree(b);
        b = nullptr;
        caps[slot][dev] = 0;
        if (cudaMalloc(&b, n * sizeof(_Float16)) != cudaSuccess) {
            b = nullptr;
            (void) cudaGetLastError();
            return nullptr;
        }
        caps[slot][dev] = n;
    }
    return b;
}
bool amd_on() {
    static const bool on = [] { const char* v = getenv("STRATA_AMD_PATTN"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}
#endif  // STRATA_USE_HIP

}  // namespace

bool attn_amd(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t ring, int n_head, int n_head_kv,
              int head_dim, int64_t p0, int T, int window, float scale, float* out, cudaStream_t s, int kv) {
#if defined(STRATA_USE_HIP)
    if (!amd_on() || T <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || (kv != 0 && kv != 2) || (ring > 0 && ring < 64) ||
        (head_dim != 128 && head_dim != 256 && head_dim != 512))
        return false;
    const int G = n_head / n_head_kv, qr = (T * G + 15) / 16 * 16;
    const size_t n = (size_t) n_head_kv * qr * head_dim;
    _Float16* b = amd_scratch(0, n);
    if (b == nullptr) return false;
    amd_q16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(q, T, n_head_kv, G, head_dim, qr, scale, b);
    const ARel no{};
    const auto go = [&](auto F) {
        constexpr int f = decltype(F)::value;
        return head_dim == 128   ? amd_launch<128, f, false>(b, qr, kc, vc, ring, n_head_kv, G, p0, T, window, out, no, s)
               : head_dim == 256 ? amd_launch<256, f, false>(b, qr, kc, vc, ring, n_head_kv, G, p0, T, window, out, no, s)
                                 : amd_launch<512, f, false>(b, qr, kc, vc, ring, n_head_kv, G, p0, T, window, out, no, s);
    };
    return kv == 2 ? go(std::integral_constant<int, 2>{}) : go(std::integral_constant<int, 0>{});
#else
    (void) q, (void) kc, (void) vc, (void) ring, (void) n_head, (void) n_head_kv, (void) head_dim, (void) p0, (void) T;
    (void) window, (void) scale, (void) out, (void) s, (void) kv;
    return false;
#endif
}

bool attn_amd_rel(const float* q, const float* r, const float* sink, const float* rel_bias, int extent, const uint16_t* kc,
                  const uint16_t* vc, int64_t ring, int n_head, int n_head_kv, int64_t p0, int T, int window, float scale,
                  float* out, cudaStream_t s, int kv) {
#if defined(STRATA_USE_HIP)
    if (!amd_on() || T <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || (kv != 0 && kv != 2) || (ring > 0 && ring < 64))
        return false;
    const int G = n_head / n_head_kv, qr = (T * G + 15) / 16 * 16;
    const size_t n = (size_t) n_head_kv * qr * 128, nr = (size_t) n_head_kv * qr * kRel;
    const size_t nb = (size_t) (extent + 2 * kRelPad) * kRel;
    _Float16 *b = amd_scratch(0, n), *x = amd_scratch(1, 2 * (nr + nb));
    if (b == nullptr || x == nullptr) return false;
    amd_q16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(q, T, n_head_kv, G, 128, qr, scale, b);
    amd_rel_kernel<<<(unsigned) ((std::max(nr, nb) + 255) / 256), 256, 0, s>>>(r, T, n_head_kv, G, qr, rel_bias, extent, x,
                                                                              x + nr, x + 2 * nr, x + 2 * nr + nb);
    const ARel rel{x, x + nr, x + 2 * nr, x + 2 * nr + nb, sink, extent};
    return kv == 2 ? amd_launch<128, 2, true>(b, qr, kc, vc, ring, n_head_kv, G, p0, T, window, out, rel, s)
                   : amd_launch<128, 0, true>(b, qr, kc, vc, ring, n_head_kv, G, p0, T, window, out, rel, s);
#else
    (void) q, (void) r, (void) sink, (void) rel_bias, (void) extent, (void) kc, (void) vc, (void) ring, (void) n_head;
    (void) n_head_kv, (void) p0, (void) T, (void) window, (void) scale, (void) out, (void) s, (void) kv;
    return false;
#endif
}

bool attn(const float* q, const uint16_t* kc, const uint16_t* vc, int64_t ring, int n_head, int n_head_kv,
          int head_dim, int64_t p0, int T, int window, float scale, float* out, cudaStream_t s, int kv) {
#if STRATA_FPA_ON == 0
    (void) q, (void) kc, (void) vc, (void) ring, (void) n_head, (void) n_head_kv, (void) head_dim, (void) p0, (void) T;
    (void) window, (void) scale, (void) out, (void) s, (void) kv;
    return false;
#else
    static const bool old = [] {
        const char* v = getenv("STRATA_PROMPT_FA_OLD");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (old || T <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0 || (kv != 0 && kv != 2)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    static int cc_major[64] = {};
    if (cc_major[dev] == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            major = -1;
        }
        cc_major[dev] = major;
    }
    if (cc_major[dev] < 8) return false;
    // (key tiles of 32: Laguna's 60K prompt attention 0.079 ms a token against 0.097 with 64; 8 warps a block 0.076-0.079)
    if (kv == 2) {
        if (head_dim == 128) return launch<128, 32, 4, 2>(dev, q, kc, vc, ring, n_head, n_head_kv, p0, T, window, scale, out, s);
        if (head_dim == 256) return launch<256, 32, 4, 2>(dev, q, kc, vc, ring, n_head, n_head_kv, p0, T, window, scale, out, s);
        return false;
    }
    if (head_dim == 128) return launch<128, 32, 4>(dev, q, kc, vc, ring, n_head, n_head_kv, p0, T, window, scale, out, s);
    if (head_dim == 256) return launch<256, 32, 4>(dev, q, kc, vc, ring, n_head, n_head_kv, p0, T, window, scale, out, s);
    if (head_dim == 512) return launch<512, 16, 8, 0, 2>(dev, q, kc, vc, ring, n_head, n_head_kv, p0, T, window, scale, out, s);
    return false;
#endif
}

// strata/kernels/module_warm.hpp: this file's module loaded now (CUDA's lazy loading: else at its first launch)
void warm_module() {
#if !defined(__HIPCC__)
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, fpa_kernel<128, 32, 4, 0, 1>) != cudaSuccess) cudaGetLastError();
#endif
}

}  // namespace strata::kernels::fpa
