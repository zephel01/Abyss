// src/kernels/cuda/hc4_gate_mix.cu - qwen4exp's hyper-connection: the up product and the mix in one launch, FP16 weights
// (qwen35_fast.hpp's hc4_gate_mix16).  The gates (4 n_embd FP32 a row) stay in registers: written and read back they
// were ~5x the product's own time on Qwen3.8-Flash-Next (n_embd 2560).
//
// A block takes 128 rows x 32 columns of all four streams; a warp 32 rows x 16 columns.  The tile layout - the stage of
// three K steps, the column order that gives a lane four adjacent columns - follows Basalt's gr_up_mix_kernel (MIT,
// Copyright (c) 2026 Jesús Gulfo; src/models/qwen4exp/prefill/kernels_body_hc.inc); the arithmetic is hc4_mix16_kernel's.
#include "strata/kernels/qwen35_fast.hpp"

#include <cuda_fp16.h>

#include <cstdio>
#include <cstring>

namespace strata::kernels::q35 {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
namespace {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_GM_SM80 1
#else
#define STRATA_GM_SM80 0
#endif
constexpr int HC = 4, BM = 128, BD = 32, BN = HC * BD, BK = 32, ST = 3, NT = 256;
constexpr int SMEM = ST * (BM + BN) * BK * 2;

// a tile row of 32 values is four 16-byte pieces, their index XORed with the row's bits 1-2: an ldmatrix's eight rows
// are on distinct banks
__device__ __forceinline__ int at(int row, int ch) { return row * BK + ((ch ^ ((row >> 1) & 3)) << 3); }
// the column d a stage row j holds: a lane's two pairs (tiles db = 0, 1) are the adjacent 4 q .. 4 q + 3
__device__ __forceinline__ int col(int j) {
    const int c = j & 7;
    return (j & 16) + 4 * (c >> 1) + 2 * ((j >> 3) & 1) + (c & 1);
}
__device__ __forceinline__ void cp16(void* sm, const void* gm, bool ok) {
#if STRATA_GM_SM80
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((unsigned) __cvta_generic_to_shared(sm)), "l"(gm), "r"(ok ? 16 : 0));
#endif
}
__device__ __forceinline__ void ldsm(uint32_t* r, const void* p) {
#if STRATA_GM_SM80
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned) __cvta_generic_to_shared(p)));
#endif
}
__device__ __forceinline__ void mma(float* d, const uint32_t* a, const uint32_t* b) {
#if STRATA_GM_SM80
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
__device__ __forceinline__ uint32_t h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void __launch_bounds__(NT, 2) hc4_gate_mix16_kernel(const uint16_t* __restrict__ W, const uint16_t* __restrict__ lo,
                                                             int LR, const uint16_t* __restrict__ xn, int E, int T,
                                                             float* __restrict__ mixed, uint16_t* __restrict__ mixed16) {
#if STRATA_GM_SM80
    extern __shared__ __align__(16) uint16_t raw[];
    uint16_t* const As = raw;                    // [ST][BM][BK] rows of lo
    uint16_t* const Bs = raw + ST * BM * BK;     // [ST][BN][BK] row c * BD + j: W's row c * E + d0 + col(j)
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, wm = wp & 3, wn = wp >> 2;
    const int t0 = blockIdx.y * BM, d0 = blockIdx.x * BD, KT = LR / BK;
    const auto load = [&](int kt) {
        const int st = kt % ST;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * NT, r = id >> 2, ch = id & 3;
            const bool ok = t0 + r < T;
            cp16(As + st * BM * BK + at(r, ch), lo + (ok ? (size_t) (t0 + r) * LR + kt * BK + ch * 8 : 0), ok);
            cp16(Bs + st * BN * BK + at(r, ch), W + ((size_t) (r / BD) * E + d0 + col(r % BD)) * LR + kt * BK + ch * 8, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[2][HC][2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int b = 0; b < 2; ++b) acc[m][c][b][0] = acc[m][c][b][1] = acc[m][c][b][2] = acc[m][c][b][3] = 0.0f;
    load(0);
    load(1);
    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        if (kt + 2 < KT) load(kt + 2);
        else asm volatile("cp.async.commit_group;\n" ::);
        const uint16_t *as = As + (kt % ST) * BM * BK, *bs = Bs + (kt % ST) * BN * BK;
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            uint32_t a[2][4], b[HC][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) ldsm(a[m], as + at(wm * 32 + m * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < HC; ++c)
                ldsm(b[c], bs + at(c * BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int m = 0; m < 2; ++m)
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    mma(acc[m][c][0], a[m], b[c]);
                    mma(acc[m][c][1], a[m], b[c] + 2);
                }
        }
    }
    const int g = lane >> 2, d = d0 + wn * 16 + 4 * (lane & 3);
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = t0 + wm * 32 + m * 16 + h * 8 + g;
            if (t >= T) continue;
            float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const uint2 u = *reinterpret_cast<const uint2*>(xn + ((size_t) t * HC + c) * E + d);
                const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), x1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                const float x[4] = {x0.x, x0.y, x1.x, x1.y};
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] += x[j] * (1.0f / (1.0f + expf(-acc[m][c][j >> 1][h * 2 + (j & 1)])));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] /= (float) HC;
            const size_t o = (size_t) t * E + d;
            *reinterpret_cast<float4*>(mixed + o) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<uint2*>(mixed16 + o) = make_uint2(h2(v[0], v[1]), h2(v[2], v[3]));
        }
#endif
}
}  // namespace

bool hc4_gate_mix16_ok(int n_embd, int hc, int lr) {
    if (hc != HC || n_embd % BD != 0 || lr % BK != 0 || lr < 2 * BK) return false;
    static int state[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (state[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        const bool ok = major >= 8 && cudaFuncSetAttribute(hc4_gate_mix16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
        if (!ok) cudaGetLastError();
        state[dev] = ok ? 1 : 2;
    }
    return state[dev] == 1;
}
void hc4_gate_mix16(const uint16_t* W, const uint16_t* lo, int lr, const uint16_t* xn, int n_embd, int T, float* mixed,
                    uint16_t* mixed16, cudaStream_t s) {
    if (T <= 0) return;
    hc4_gate_mix16_kernel<<<dim3((unsigned) (n_embd / BD), (unsigned) ((T + BM - 1) / BM)), NT, SMEM, s>>>(W, lo, lr, xn, n_embd, T, mixed, mixed16);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "hc4_gate_mix16: %s\n", cudaGetErrorString(e));
}
#else
// ---- RDNA4: the same launch on the matrix cores (v_wmma_f32_16x16x16_f16, wave32).  An operand lane l holds k 8 (l / 16) ..
// + 7 of row l % 16, a result lane D[8 (l / 16) + e][l % 16] (own_gemm.cu's gfx12 layout): the weights are the products'
// first side, so a lane ends with eight adjacent dims of one row, all four gates.  A block keeps WM x 16 rows of lo in
// shared memory; its GW waves take 16 dims each, GI times, the weights straight from memory (R9700, 1,024 rows of
// n_embd 2048: 98 us; both sides from memory 112-120).
namespace {
typedef _Float16 gh8 __attribute__((ext_vector_type(8)));
typedef float gf8 __attribute__((ext_vector_type(8)));
constexpr int HC = 4, WM = 4, GW = 8, GI = 2, LRM = 320;   // (LRM: the widest low rank, 40 KB of shared memory)

__device__ __forceinline__ gf8 gm_mm16(gh8 a, gh8 b, gf8 c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();   // (the host asks for gfx12)
    return c;
#endif
}

__global__ void __launch_bounds__(GW * 32) hc4_gate_mix16_wmma_kernel(const uint16_t* __restrict__ W,
                                                                      const uint16_t* __restrict__ lo, int LR,
                                                                      const uint16_t* __restrict__ xn, int E, int T,
                                                                      float* __restrict__ mixed, uint16_t* __restrict__ mixed16) {
    __shared__ __align__(16) uint16_t sl[WM * 16][LRM];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, r16 = lane & 15, h8 = (lane >> 4) * 8;
    const int t0 = blockIdx.y * WM * 16;
    for (int i = threadIdx.x; i < WM * 16 * LR / 8; i += GW * 32) {
        const int r = i / (LR / 8), c = i % (LR / 8) * 8;   // (past T: the last row again, its result not written)
        *reinterpret_cast<gh8*>(&sl[r][c]) = *reinterpret_cast<const gh8*>(lo + (size_t) min(t0 + r, T - 1) * LR + c);
    }
    __syncthreads();
    for (int it = 0; it < GI; ++it) {
        const int d0 = ((blockIdx.x * GI + it) * GW + w) * 16, d = d0 + h8;
        if (d0 >= E) return;   // (no barrier below)
        const uint16_t* wp[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) wp[c] = W + ((size_t) c * E + d0 + r16) * LR + h8;
        gf8 acc[WM][HC];
#pragma unroll
        for (int m = 0; m < WM; ++m)
#pragma unroll
            for (int c = 0; c < HC; ++c) acc[m][c] = 0.0f;
        for (int k = 0; k < LR; k += 16) {
            gh8 a[HC], b[WM];
#pragma unroll
            for (int c = 0; c < HC; ++c) a[c] = *reinterpret_cast<const gh8*>(wp[c] + k);
#pragma unroll
            for (int m = 0; m < WM; ++m) b[m] = *reinterpret_cast<const gh8*>(&sl[m * 16 + r16][k + h8]);
#pragma unroll
            for (int m = 0; m < WM; ++m)
#pragma unroll
                for (int c = 0; c < HC; ++c) acc[m][c] = gm_mm16(a[c], b[m], acc[m][c]);
        }
#pragma unroll
        for (int m = 0; m < WM; ++m) {
            const int t = t0 + m * 16 + r16;
            if (t >= T) continue;
            gf8 v = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const gf8 x = __builtin_convertvector(*reinterpret_cast<const gh8*>(xn + ((size_t) t * HC + c) * E + d), gf8);
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] += x[e] * (1.0f / (1.0f + expf(-acc[m][c][e])));
            }
            v = v * (1.0f / (float) HC);
            const size_t o = (size_t) t * E + d;
            *reinterpret_cast<gf8*>(mixed + o) = v;
            *reinterpret_cast<gh8*>(mixed16 + o) = __builtin_convertvector(v, gh8);
        }
    }
}
}  // namespace

bool hc4_gate_mix16_ok(int n_embd, int hc, int lr) {
    if (hc != HC || n_embd % 16 != 0 || lr % 16 != 0 || lr < 16 || lr > LRM) return false;
    static int state[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (state[dev] == 0) {
        hipDeviceProp_t p;
        state[dev] = hipGetDeviceProperties(&p, dev) == hipSuccess && std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? 1 : 2;
    }
    return state[dev] == 1;
}
void hc4_gate_mix16(const uint16_t* W, const uint16_t* lo, int lr, const uint16_t* xn, int n_embd, int T, float* mixed,
                    uint16_t* mixed16, cudaStream_t s) {
    if (T <= 0) return;
    const dim3 grid((unsigned) ((n_embd / 16 + GW * GI - 1) / (GW * GI)), (unsigned) ((T + WM * 16 - 1) / (WM * 16)));
    hc4_gate_mix16_wmma_kernel<<<grid, GW * 32, 0, s>>>(W, lo, lr, xn, n_embd, T, mixed, mixed16);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "hc4_gate_mix16: %s\n", cudaGetErrorString(e));
}
#endif
}  // namespace strata::kernels::q35
