// The gated delta net's recurrence for a prompt's rows on tensor cores (sm_80+, CUDA only): q35::gdn_scan's outputs and
// state, 32 rows a chunk.  Ported from Strata v0.2.37's src/prefill/gdn_tc.cuh (MIT, Copyright (c) 2026 Niko1221 and the
// Strata contributors; see LICENSE): its prep and its 8-column scan with three-pass products, the head count a template
// argument here, the output unscaled as gdn_scan's.
//
// With S0 [128 x 128] a v head's state before a chunk, K / Q / V the chunk's rows, gamma_t the running sum of its gates:
//   A_ti = beta_t exp(gamma_t - gamma_i) k_t.k_i (i < t),  T = (I + A)^-1,  P_ti = exp(gamma_t - gamma_i) q_t.k_i (i <= t)
//   X = K S0,  D = T (beta (V - e^gamma X)),  O = e^gamma Q S0 + P D,  S = e^gammaL S0 + K^T (e^(gammaL - gamma) D)
// The prep (a block a chunk and k head) writes T, P and the k / q rows as FP16 images; the scan (NTL blocks a v head, a
// warp 8 state columns in registers) walks the chunks.  An operand is split x = hi + lo in FP16 at a power-of-two scale
// that keeps lo normal, a product is hi.hi + hi.lo + lo.hi with FP32 sums: within 3 x 2^-22 |a||b| of exact, so FP32's
// level (gdn_scan_rows_kernel differs from it by ~1e-6 relative; q4x_prompt_parity holds both to FP64).
#include "gdn_tc.hpp"

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace strata::kernels::q35 {
namespace {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define GTC_SM80 1
#else
#define GTC_SM80 0   // (device code for older cards traps: gdn_scan_tc never launches it there)
#endif
constexpr int S = 128, HK = 16, L = 32;      // state side, k heads, rows a chunk
constexpr int KP = S + 8, PP = L + 8;        // FP16 row strides in shared memory: ldmatrix's 8 rows on 8 distinct 16-B lanes
constexpr int kSuper = 512, NB = kSuper / L; // rows a prep + scan pair (the scratch's size), its chunks

// ---- PTX (fragments: PTX ISA, "Matrix Fragments for mma.m16n8k16"; lane = 4 gid + tig)
__device__ __forceinline__ void cp16(void* smem, const void* gmem) {
#if GTC_SM80
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    (void) smem; (void) gmem; __trap();
#endif
}
__device__ __forceinline__ void cp4(void* smem, const void* gmem) {
#if GTC_SM80
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    (void) smem; (void) gmem; __trap();
#endif
}
__device__ __forceinline__ void cp_commit() {
#if GTC_SM80
    asm volatile("cp.async.commit_group;" ::);
#endif
}
__device__ __forceinline__ void cp_wait() {
#if GTC_SM80
    asm volatile("cp.async.wait_all;" ::);
#endif
}
template <bool TRANS>
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* smem) {
#if GTC_SM80
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem);
    if constexpr (TRANS)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem; __trap();
#endif
}
__device__ __forceinline__ uint32_t movm(uint32_t x) {
#if GTC_SM80
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    (void) x; __trap(); return 0u;
#endif
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if GTC_SM80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1; __trap();
#endif
}
__device__ __forceinline__ float4 lds4(const float4* p) {   // (read again where it is used: kept, it cost 24 registers)
    float4 v;
#if GTC_SM80
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
#else
    v = *p;
#endif
    return v;
}
// the warp's largest of non-negative floats (their bits order as unsigned integers)
__device__ __forceinline__ float warp_max(float v) {
#if GTC_SM80
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
    return v;
#endif
}
__device__ __forceinline__ float pow2(int e) { return __int_as_float((e + 127) << 23); }   // |e| < 127
// e with m 2^e in [2^14, 2^15): FP16 hi does not overflow and lo stays normal down to 2^-17 of the largest entry
__device__ __forceinline__ int scale_exp(float m) {
    if (m == 0.0f) return 0;
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}
// two floats as packed FP16 hi (x0 in the low half) and lo = FP16(x - hi)
__device__ __forceinline__ void split2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    union { __half2 h; uint32_t u; } c;
    c.h = __floats2half2_rn(x0, x1);
    hi = c.u;
    const float2 r = __half22float2(c.h);
    c.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = c.u;
}
__device__ __forceinline__ void split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    split2(v.x * scale, v.y * scale, h0, l0);
    split2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}
template <int N>
__device__ __forceinline__ float abs_max(const float (&t)[N][4]) {
    float m[4] = {};
#pragma unroll
    for (int i = 0; i < N; ++i)
#pragma unroll
        for (int q = 0; q < 4; ++q) m[q] = fmaxf(m[q], fabsf(t[i][q]));
    return warp_max(fmaxf(fmaxf(m[0], m[1]), fmaxf(m[2], m[3])));
}
// a C tile [16 x 8] x sc as the next product's B operand (hi and lo)
struct Frag { uint32_t h0, h1, l0, l1; };
__device__ __forceinline__ Frag frag(const float (&t)[4], float sc) {
    uint32_t h0, l0, h1, l1;
    split2(t[0] * sc, t[1] * sc, h0, l0);
    split2(t[2] * sc, t[3] * sc, h1, l1);
    return {movm(h0), movm(h1), movm(l0), movm(l1)};
}
// c += A B, A's tile from its hi / lo images: the small terms first
template <bool TRANS>
__device__ __forceinline__ void mma3(float (&c)[4], const uint16_t* ah_, const uint16_t* al_, const Frag& b) {
    uint32_t ah[4], al[4];
    ldsm4<TRANS>(ah, ah_);
    ldsm4<TRANS>(al, al_);
    mma(c, ah, b.l0, b.l1);
    mma(c, al, b.h0, b.h1);
    mma(c, ah, b.h0, b.h1);
}
// out += M in, M [32 x 32] lower triangular (T or P): the tile above the diagonal is skipped
__device__ __forceinline__ void mul_tri(float (&out)[2][4], const uint16_t* mh, const uint16_t* ml, const float (&in)[2][4], float sc) {
    const int lane = threadIdx.x & 31, off = (8 * ((lane >> 3) & 1) + (lane & 7)) * PP + 8 * (lane >> 4);
    const Frag b0 = frag(in[0], sc), b1 = frag(in[1], sc);
    mma3<false>(out[0], mh + off, ml + off, b0);
    mma3<false>(out[1], mh + off + 16 * PP, ml + off + 16 * PP, b0);
    mma3<false>(out[1], mh + off + 16 * PP + 16, ml + off + 16 * PP + 16, b1);
}

// ---- the scratch of kSuper rows: T's images [chunk][v head][hi, lo][L][L] and their scale 2^-et, a row's (beta, e^gamma,
// e^(gammaL - gamma), gamma), the k and q images [chunk][k head][k hi, k lo, q hi, q lo][L][S] x 2^8, P's as T's x 2^8
struct Scratch { uint16_t* ti; float4* sc; uint16_t* kq; uint16_t* pi; float* te; };
constexpr size_t tri_bytes(int hv) { return (size_t) NB * hv * 2 * L * L * 2; }
constexpr size_t sc_bytes(int hv) { return (size_t) NB * hv * L * 16; }
constexpr size_t kKqBytes = (size_t) NB * HK * 4 * L * S * 2;
constexpr size_t scratch_bytes(int hv) { return 2 * tri_bytes(hv) + sc_bytes(hv) + kKqBytes + (size_t) NB * hv * 4; }

// ---- the prep: a block (chunk, k head)
constexpr size_t kPrepSmem = (size_t) 4 * L * KP * 2 + 2 * L * (L + 1) * 4;
template <int HV>
__global__ void __launch_bounds__(256) gdn_tc_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                          const float* __restrict__ beta, Scratch o, int t0, int T) {
    constexpr int C = (2 * HK + HV) * S, VPK = HV / HK, GP = L + 1;
    static_assert(2 * VPK <= 8 && VPK * L * GP * 4 <= 4 * L * KP * 2);
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);   // [k hi, k lo, q hi, q lo][L][KP], x 2^8
    float* skk = gsm + 4 * L * KP / 2;                 // [L][GP] k_t.k_i
    float* sqk = skk + L * GP;                         // [L][GP] q_t.k_i
    float* sa = gsm;                                   // [VPK][L][GP] A (over the images, read by then)
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int tb = t0 + ch * L, n = min(L, T - tb);
    // after the Gram products warps j and VPK + j take v head j, a lane a row (past the end: gate 0, beta 0)
    const int j = warp % VPK, vh = qh + j * HK, i = lane;
    const bool pv = warp < 2 * VPK && i < n;
    const float b = pv ? beta[(size_t) (tb + i) * HV + vh] : 0.0f;
    float gam = pv ? gate[(size_t) (tb + i) * HV + vh] : 0.0f;
    uint16_t* img = o.kq + ((size_t) ch * HK + qh) * 4 * L * S;
    constexpr int NP = L * S / 4 / 256;
    float4 kv[NP], qv[NP];
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int m = 0; m < NP; ++m) {
        const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
        const float* row = h + (size_t) (tb + t) * C + qh * S + r;
        kv[m] = t < n ? *reinterpret_cast<const float4*>(row + HK * S) : zero;
        qv[m] = t < n ? *reinterpret_cast<const float4*>(row) : zero;
    }
#pragma unroll
    for (int m = 0; m < NP; ++m) {
        const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4, a = t * KP + r, g = t * S + r;
        split_store4(im + a, im + L * KP + a, kv[m], 256.0f);
        split_store4(im + 2 * L * KP + a, im + 3 * L * KP + a, qv[m], 256.0f);
        split_store4(img + g, img + L * S + g, kv[m], 256.0f);
        split_store4(img + 2 * L * S + g, img + 3 * L * S + g, qv[m], 256.0f);
    }
    __syncthreads();
    {   // warp: product w >> 2 (k.k, q.k), rows 16 ((w >> 1) & 1).., columns 16 (w & 1).. in two tiles of 8; x 2^16
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t* pa = im + 2 * pr * L * KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * KP + 8 * (lane >> 4);
        const uint16_t* pb = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            uint32_t ah[4], al[4], bh[4], bl[4];
            ldsm4<false>(ah, pa + 16 * kk);
            ldsm4<false>(al, pa + L * KP + 16 * kk);
            ldsm4<false>(bh, pb + 16 * kk);
            ldsm4<false>(bl, pb + L * KP + 16 * kk);
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                mma(c[x], al, bh[2 * x], bh[2 * x + 1]);
                mma(c[x], ah, bl[2 * x], bl[2 * x + 1]);
                mma(c[x], ah, bh[2 * x], bh[2 * x + 1]);
            }
        }
        float* g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
        for (int x = 0; x < 2; ++x)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1), c1 = 16 * np + 8 * x + 2 * tig + (q & 1);
                g[t * GP + c1] = c1 <= t ? c[x][q] * pow2(-16) : 0.0f;
            }
    }
    __syncthreads();
    if (warp >= 2 * VPK) return;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {   // gamma: the gates' running sum
        const float u = __shfl_up_sync(0xffffffffu, gam, d);
        if (lane >= d) gam += u;
    }
    const size_t cv = (size_t) ch * HV + vh;
    if (warp >= VPK) {
        uint16_t *ph = o.pi + cv * 2 * L * L, *pl = ph + L * L;
#pragma unroll
        for (int t = 0; t < L; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float p = (i <= t ? expf(gt - gam) * sqk[t * GP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(p);
            ph[t * L + i] = __half_as_ushort(hi);
            pl[t * L + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
        }
        const float gL = __shfl_sync(0xffffffffu, gam, L - 1);
        o.sc[cv * L + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float* a = sa + j * L * GP;
#pragma unroll
    for (int t = 0; t < L; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GP + i] = i < t ? bt * expf(gt - gam) * skk[t * GP + i] : 0.0f;
    }
    __syncwarp();
    float tv[L];   // T's column i by forward substitution
    tv[0] = i == 0 ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < L; ++t) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    float mx[4] = {};
#pragma unroll
    for (int t = 0; t < L; ++t) mx[t & 3] = fmaxf(mx[t & 3], fabsf(tv[t]));
    const int et = scale_exp(warp_max(fmaxf(fmaxf(mx[0], mx[1]), fmaxf(mx[2], mx[3]))));
    const float sT = pow2(et);
    uint16_t *th = o.ti + cv * 2 * L * L, *tl = th + L * L;
#pragma unroll
    for (int t = 0; t < L; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        th[t * L + i] = __half_as_ushort(hi);
        tl[t * L + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) o.te[cv] = pow2(-et);
}

// ---- the scan: NTL blocks a v head, each S / NTL columns, a warp 8 of them.  k / q and the row scalars are double-buffered;
// v, T and P (one buffer) are staged for the next chunk after this one's last read of them
template <int NTL>
constexpr size_t kScanSmem = 2 * (4 * L * KP * 2 + L * 16) + L * (S / NTL + 8) * 4 + 4 * L * PP * 2 + 16;
template <int HV, int NTL>
__global__ void __launch_bounds__(S / 8 / NTL * 32, 1) gdn_tc_scan_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                         Scratch in, float* __restrict__ out, int t0, int nch, int T) {
    constexpr int C = (2 * HK + HV) * S, NT = S / 8 / NTL * 32, W = S / NTL, VP = W + 8;
    static_assert((L * S / 8) % NT == 0 && (L * W / 4) % NT == 0 && (2 * L * L / 8) % NT == 0 && NT % (S / 8) == 0);
    extern __shared__ __align__(16) unsigned char sm[];
    uint16_t* kh = reinterpret_cast<uint16_t*>(sm);                  // [k hi, k lo, q hi, q lo][2][L][KP]
    float* sv = reinterpret_cast<float*>(kh + 8 * L * KP);           // [L][VP] v
    uint16_t* th = reinterpret_cast<uint16_t*>(sv + L * VP);         // [L][PP] T hi, T lo, P hi, P lo
    uint16_t *tl = th + L * PP, *ph = tl + L * PP, *pl = ph + L * PP;
    float4* sc = reinterpret_cast<float4*>(pl + L * PP);             // [2][L]
    float* ste = reinterpret_cast<float*>(sc + 2 * L);               // [2]
    const int vh = blockIdx.x / NTL, qh = vh % HK, cb = (blockIdx.x % NTL) * W;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) HV * S;
    const auto stage_kq = [&](int ch, int b) {
        const uint16_t* img = in.kq + ((size_t) ch * HK + qh) * 4 * L * S;
        const int t1 = tid / (S / 8), r = (tid % (S / 8)) * 8;
#pragma unroll
        for (int im = 0; im < 4; ++im)
#pragma unroll
            for (int m = 0; m < L * S / 8 / NT; ++m) {
                const int t = t1 + NT / (S / 8) * m;
                cp16(kh + ((im * 2 + b) * L + t) * KP + r, img + (size_t) (im * L + t) * S + r);
            }
        const size_t cv = (size_t) ch * HV + vh;
        if (tid < L) cp16(sc + b * L + tid, in.sc + cv * L + tid);
        if (tid == 0) cp4(ste + b, in.te + cv);
        cp_commit();
    };
    const auto stage_vtp = [&](int ch) {
        const int c0 = t0 + ch * L, n = min(L, T - c0);
        const size_t cv = (size_t) ch * HV + vh;
#pragma unroll
        for (int m = 0; m < L * W / 4 / NT; ++m) {
            const int p = tid + NT * m, t = p / (W / 4), r = (p % (W / 4)) * 4;
            if (t < n) cp16(sv + t * VP + r, h + (size_t) (c0 + t) * C + (2 * HK + vh) * S + cb + r);
            else *reinterpret_cast<float4*>(sv + t * VP + r) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int m = 0; m < 2 * L * L / 8 / NT; ++m) {
            const int p = tid + NT * m, t = p / (L / 8), i = (p % (L / 8)) * 8;   // (t over hi's rows, then lo's)
            cp16(th + t * PP + i, in.ti + (cv * 2 * L + t) * L + i);
            cp16(ph + t * PP + i, in.pi + (cv * 2 * L + t) * L + i);
        }
        cp_commit();
    };
    float s[S / 16][4];   // the warp's state [128][8] as C tiles of 16 rows
    float* col = state + (size_t) gid * rs + (size_t) vh * S + cb + 8 * warp + 2 * tig;
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        const float *p0 = col + (size_t) (16 * kk) * rs, *p1 = p0 + 8 * rs;
        s[kk][0] = p0[0]; s[kk][1] = p0[1]; s[kk][2] = p1[0]; s[kk][3] = p1[1];
    }
    const int kr = (8 * ((lane >> 3) & 1) + (lane & 7)) * KP + 8 * (lane >> 4);    // a tile of K or Q
    const int kt = (8 * (lane >> 4) + (lane & 7)) * KP + 8 * ((lane >> 3) & 1);    // a tile of K^T (ldmatrix.trans)
    stage_kq(0, 0);
    stage_vtp(0);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1, n = min(L, T - t0 - ch * L);
        cp_wait();
        __syncthreads();
        if (ch + 1 < nch) stage_kq(ch + 1, b ^ 1);
        const uint16_t *bkh = kh + b * L * KP, *bkl = bkh + 2 * L * KP, *bqh = bkh + 4 * L * KP, *bql = bkh + 6 * L * KP;
        const float4* bs = sc + b * L;
        // X = K S and Y0 = Q S, x 2^(8 + es)
        const int es = scale_exp(abs_max(s));
        float x[2][4] = {}, y0[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            const Frag f = frag(s[kk], pow2(es));
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int a = kr + 16 * m * KP + 16 * kk;
                mma3<false>(x[m], bkh + a, bkl + a, f);
                mma3<false>(y0[m], bqh + a, bql + a, f);
            }
        }
        // Y = beta (V - e^gamma X), D = T Y
        const float ie = pow2(-(8 + es));
        float y[2][4], d[2][4] = {};
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int t = 16 * m + 8 * u + gid;
                const float4 r = lds4(bs + t);
                const float2 v = *reinterpret_cast<const float2*>(sv + t * VP + 8 * warp + 2 * tig);
                y[m][2 * u] = r.x * fmaf(-(r.y * ie), x[m][2 * u], v.x);
                y[m][2 * u + 1] = r.x * fmaf(-(r.y * ie), x[m][2 * u + 1], v.y);
            }
        const int ey = scale_exp(abs_max(y));
        mul_tri(d, th, tl, y, pow2(ey));
        const float iy = pow2(-ey) * ste[b];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[m][q] *= iy;
        // O = e^gamma Y0 + P D, x 2^(8 + ed)
        const int ed = scale_exp(abs_max(d));
        const float sD = pow2(ed), iD = pow2(-(ed + 8)), eO = pow2(ed - es);
        float o[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int q = 0; q < 4; ++q) o[m][q] = y0[m][q] * (lds4(bs + 16 * m + 8 * (q >> 1) + gid).y * eO);
        mul_tri(o, ph, pl, d, sD);
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int t = 16 * m + 8 * u + gid;
                if (t < n)
                    *reinterpret_cast<float2*>(out + (size_t) (t0 + ch * L + t) * rs + (size_t) vh * S + cb + 8 * warp + 2 * tig) =
                        make_float2(o[m][2 * u] * iD, o[m][2 * u + 1] * iD);
            }
        __syncthreads();
        if (ch + 1 < nch) stage_vtp(ch + 1);
        // S = e^gammaL S + K^T (e^(gammaL - gamma) D)
        const float g0 = lds4(bs + L - 1).y * pow2(ed + 8);
        float dd[2][4];
#pragma unroll
        for (int m = 0; m < 2; ++m)
#pragma unroll
            for (int q = 0; q < 4; ++q) dd[m][q] = d[m][q] * (lds4(bs + 16 * m + 8 * (q >> 1) + gid).z * sD);
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= g0;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const Frag f = frag(dd[ks], 1.0f);
#pragma unroll
            for (int m = 0; m < S / 16; ++m) {
                const int a = kt + 16 * ks * KP + 16 * m;
                mma3<true>(s[m], bkh + a, bkl + a, f);
            }
        }
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= iD;
    }
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        float *p0 = col + (size_t) (16 * kk) * rs, *p1 = p0 + 8 * rs;
        p0[0] = s[kk][0]; p0[1] = s[kk][1]; p1[0] = s[kk][2]; p1[1] = s[kk][3];
    }
}

// a device's scratch, allocated at the first use and kept; `ev` marks its last use (another stream waits for it)
struct Dev { int state = 0; int sms = 0; int hv = 0; unsigned char* buf = nullptr; cudaEvent_t ev = nullptr; cudaStream_t last = nullptr; };
std::mutex g_mu;
Dev g_dev[64];

template <int HV>
bool set_smem() {
    return cudaFuncSetAttribute(gdn_tc_prep_kernel<HV>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kPrepSmem) == cudaSuccess &&
           cudaFuncSetAttribute(gdn_tc_scan_kernel<HV, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kScanSmem<4>) == cudaSuccess &&
           cudaFuncSetAttribute(gdn_tc_scan_kernel<HV, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kScanSmem<2>) == cudaSuccess;
}
template <int HV>
void launch(float* state, const float* h, int T, const float* gate, const float* beta, float* o, const Scratch& sc, int tiles, cudaStream_t s) {
    for (int t0 = 0; t0 < T; t0 += kSuper) {
        const int nch = (std::min(kSuper, T - t0) + L - 1) / L;
        gdn_tc_prep_kernel<HV><<<dim3((unsigned) nch, HK), 256, kPrepSmem, s>>>(h, gate, beta, sc, t0, T);
        if (tiles == 4) gdn_tc_scan_kernel<HV, 4><<<HV * 4, 128, kScanSmem<4>, s>>>(state, h, sc, o, t0, nch, T);
        else gdn_tc_scan_kernel<HV, 2><<<HV * 2, 256, kScanSmem<2>, s>>>(state, h, sc, o, t0, nch, T);
    }
}
}  // namespace

bool gdn_scan_tc(float* state, const float* h, int T, int C, const float* gate, const float* beta, int S_, int h_k, int h_v,
                 float* o, cudaStream_t s) {
    static const int want = [] { const char* v = std::getenv("STRATA_Q35_GDN_TC"); return v != nullptr ? std::atoi(v) : -1; }();
    if (want == 0 || S_ != S || h_k != HK || (h_v != 32 && h_v != 48) || C != (2 * HK + h_v) * S) return false;
    if (((reinterpret_cast<uintptr_t>(h) | reinterpret_cast<uintptr_t>(o)) & 15u) != 0) return false;   // (16-B copies)
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    Dev& d = g_dev[dev];
    if (d.state == 0) {
        int cc = 0, smem = 0, sms = 0;
        cudaFuncAttributes fa{};   // (this binary's code for the card: Turing's traps)
        const bool ok = cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && cc >= 8 &&
                        cudaFuncGetAttributes(&fa, gdn_tc_scan_kernel<32, 4>) == cudaSuccess && fa.binaryVersion >= 80 &&
                        (size_t) smem >= std::max(kScanSmem<2>, kPrepSmem) && set_smem<32>() && set_smem<48>() &&
                        cudaEventCreateWithFlags(&d.ev, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) cudaGetLastError();
        d.state = ok ? 1 : -1;
        d.sms = sms;
    }
    if (d.state < 0) return false;
    if (d.buf == nullptr || d.hv < h_v) {
        if (d.buf != nullptr) { cudaEventSynchronize(d.ev); cudaFree(d.buf); d.buf = nullptr; }
        if (cudaMalloc(&d.buf, scratch_bytes(h_v)) != cudaSuccess) {   // no room: the FP32 kernel from here on
            cudaGetLastError();
            d.buf = nullptr;
            d.state = -1;
            return false;
        }
        d.hv = h_v;
    }
    if (d.last != s) cudaStreamWaitEvent(s, d.ev, 0);
    d.last = s;
    Scratch sc;
    unsigned char* p = d.buf;
    sc.ti = reinterpret_cast<uint16_t*>(p); p += tri_bytes(h_v);
    sc.pi = reinterpret_cast<uint16_t*>(p); p += tri_bytes(h_v);
    sc.kq = reinterpret_cast<uint16_t*>(p); p += kKqBytes;
    sc.sc = reinterpret_cast<float4*>(p); p += sc_bytes(h_v);
    sc.te = reinterpret_cast<float*>(p);
    // 4 blocks a v head where they all fit the card at once, else 2 (STRATA_Q35_GDN_TC=2 / 4 asks)
    const int tiles = want == 2 || want == 4 ? want : d.sms >= 4 * h_v ? 4 : 2;
    if (h_v == 32) launch<32>(state, h, T, gate, beta, o, sc, tiles, s);
    else launch<48>(state, h, T, gate, beta, o, sc, tiles, s);
    cudaEventRecord(d.ev, s);
    return true;
}
}  // namespace strata::kernels::q35
#else
namespace strata::kernels::q35 {
bool gdn_scan_tc(float*, const float*, int, int, const float*, const float*, int, int, int, float*, cudaStream_t) { return false; }
}
#endif
