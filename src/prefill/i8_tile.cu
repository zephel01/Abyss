// src/prefill/i8_tile.cu - see include/strata/prefill/i8_tile.hpp (adapted from Basalt, MIT, and ninfer, Apache-2.0).
#include "strata/prefill/i8_tile.hpp"

#include <cstdio>

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>

namespace strata::prefill::i8t {
namespace {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
#define I8T_SM90 1
#else
#define I8T_SM90 0
#endif
constexpr int BK = 128;                        // values a stage
constexpr int WB = 128 * BK + 128 * 2;         // a weight tile: 128 rows of 128 int8, then the rows' scales here as FP16 parts of the row's largest
constexpr int XB = 128 * BK + 128 * 4;         // an activation tile: the same and its rows' scales
constexpr int BT = 128, BR = 256, ST = 2, WT = 2, WR = 4, NT = WT * WR * 32;
constexpr int WTOK = BT / WT, WROW = BR / WR, MT = WTOK / 16, MR = WROW / 8;
constexpr int STAGE = XB + 2 * WB, SMEM = ST * STAGE + ST * 16;

// row r's byte b inside a tile: 16-byte pieces XORed with the row, so an ldmatrix's eight rows are on distinct banks
__device__ __forceinline__ int sw(int r, int b) { return r * BK + (b ^ ((r & 7) << 4)); }

template <class In> __device__ __forceinline__ float ld(const In* p);
template <> __device__ __forceinline__ float ld<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float ld<uint16_t>(const uint16_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }
__device__ __forceinline__ signed char code(float v, float inv) { return (signed char) max(-127, min(127, __float2int_rn(v * inv))); }

// a block a row; fine: a scale a 128 values, else the row's (their parts 1)
__global__ void __launch_bounds__(256) pack_w_kernel(const uint16_t* __restrict__ w, int r0, int N, int K, uint8_t* __restrict__ dst, int fine) {
    __shared__ float sh[8];
    const uint16_t* src = w + (size_t) blockIdx.x * K;
    const int r = r0 + blockIdx.x, KT = K / BK;
    float m = 0.0f;
    for (int k = threadIdx.x; k < K; k += 256) m = fmaxf(m, fabsf(ld(src + k)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, sh[i]);
    if (threadIdx.x == 0) reinterpret_cast<float*>(dst + (size_t) ((N + 127) / 128) * KT * WB)[r] = m / 127.0f;
    // the row's largest is kept once, FP32; each 128 values' own as an FP16 part of it, rounded up (no code past 127)
    uint8_t* const row = dst + (size_t) (r / 128) * KT * WB;
    const int lane = threadIdx.x & 31;
    for (int kt = threadIdx.x >> 5; kt < KT; kt += 8) {
        float v[4], a = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = ld(src + kt * BK + lane * 4 + i);
            a = fmaxf(a, fabsf(v[i]));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const __half part = __float2half_ru(!fine ? 1.0f : m > 0.0f ? a / m : 0.0f);
        const float sc = __half2float(part) * m, inv = sc > 0.0f ? 127.0f / sc : 0.0f;
        uint8_t* const tile = row + (size_t) kt * WB;
        *reinterpret_cast<char4*>(tile + sw(r & 127, lane * 4)) = char4{code(v[0], inv), code(v[1], inv), code(v[2], inv), code(v[3], inv)};
        if (lane == 0) reinterpret_cast<__half*>(tile + 128 * BK)[r & 127] = part;
    }
}
// a block a row, a warp 128 values at a time, each with its own scale
template <class In>
__global__ void __launch_bounds__(256) pack_x_kernel(const In* __restrict__ x, int64_t ldx, int K, uint8_t* __restrict__ dst) {
    const int t = blockIdx.x, lane = threadIdx.x & 31, KT = K / BK;
    const In* src = x + (size_t) t * ldx;
    uint8_t* const row = dst + (size_t) (t / 128) * KT * XB;
    for (int kt = threadIdx.x >> 5; kt < KT; kt += 8) {
        float v[4], m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = ld(src + kt * BK + lane * 4 + j);
            m = fmaxf(m, fabsf(v[j]));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float inv = m > 0.0f ? 127.0f / m : 0.0f;
        uint8_t* const tile = row + (size_t) kt * XB;
        *reinterpret_cast<char4*>(tile + sw(t & 127, lane * 4)) = char4{code(v[0], inv), code(v[1], inv), code(v[2], inv), code(v[3], inv)};
        if (lane == 0) reinterpret_cast<float*>(tile + 128 * BK)[t & 127] = m / 127.0f;
    }
}

__device__ __forceinline__ unsigned su(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
#if I8T_SM90
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#endif
}
__device__ __forceinline__ void mma_s8(int (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
#if I8T_SM90
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
#if I8T_SM90
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
#endif
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
#if I8T_SM90
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1;\n@!d bra w_%=;\n}\n"
                 ::"r"(su(b)), "r"(phase) : "memory");
#endif
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
#if I8T_SM90
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void bulk(void* dst, const void* src, unsigned bytes, unsigned long long* bar) {
#if I8T_SM90
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 ::"r"(su(dst)), "l"(src), "r"(bytes), "r"(su(bar)) : "memory");
#endif
}

// GLU: the block's first 128 weight rows are the gate's n0 .., the other 128 the up's; a warp holds 32 of each.
// Else the 256 rows n0 .. (past N: nothing copied, nothing stored).
template <bool GLU, bool FINE>
__global__ void __launch_bounds__(NT, 1) i8_tile_kernel(const uint8_t* __restrict__ W, const uint8_t* __restrict__ Wu,
                                                       const uint8_t* __restrict__ X, void* __restrict__ out, int64_t ldo, int N, int K,
                                                       int T, int group) {
#if I8T_SM90
    extern __shared__ __align__(128) unsigned char raw[];
    unsigned long long* full = reinterpret_cast<unsigned long long*>(raw + ST * STAGE);
    int* done = reinterpret_cast<int*>(full + ST);   // [ST]: the warps through with a slot's stage
    constexpr int NR = GLU ? 128 : BR;   // output rows a block
    const int KT = K / BK, row_tiles = (N + NR - 1) / NR, tok_tiles = (T + BT - 1) / BT;
    // `group` token tiles at a time, tokens fastest, then the next row tile: the blocks that run together read a weight
    // tile once from memory and find the group's activations in the L2 cache
    const int b = blockIdx.x, first = b / (group * row_tiles) * group, gsz = min(group, tok_tiles - first), in = b - first * row_tiles;
    const int n0 = in / gsz * NR, tt = first + in % gsz, t0 = tt * BT;
    const uint8_t* const xg = X + (size_t) tt * KT * XB;
    const uint8_t* const w0 = W + (size_t) (n0 / 128) * KT * WB;
    const uint8_t* const w1 = GLU ? Wu + (size_t) (n0 / 128) * KT * WB : w0 + (size_t) KT * WB;
    const bool two = GLU || n0 + 128 < N;
    const auto issue = [&](int kt) {   // (one thread) stage kt's copies into its slot
        const int st = kt % ST;
        mb_expect(full + st, XB + (two ? 2 : 1) * WB);
        unsigned char* d = raw + st * STAGE;
        bulk(d, xg + (size_t) kt * XB, XB, full + st);
        bulk(d + XB, w0 + (size_t) kt * WB, WB, full + st);
        if (two) bulk(d + XB + WB, w1 + (size_t) kt * WB, WB, full + st);
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < ST; ++i) {
            mb_init(full + i, 1);
            done[i] = 0;
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int kt = 0; kt < min(ST, KT); ++kt) issue(kt);
    }
    __syncthreads();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wt = warp / WR, wr = warp % WR;
    const int a_row = lane & 15, a_col = (lane >> 4) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, q = lane & 3;
    // tile row of the warp's fragment pair p (16 rows)
    const auto row_of = [&](int p) { return GLU ? wr * 32 + (p & 1) * 16 + (p >> 1) * 128 : wr * WROW + p * 16; };
    float acc[MT][MR][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < MR; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    for (int kt = 0; kt < KT; ++kt) {
        const int st = kt % ST;
        mb_wait(full + st, (kt / ST) & 1u);
        const unsigned char *as = raw + st * STAGE, *bs = as + XB;
        const float* sc = reinterpret_cast<const float*>(as + 128 * BK);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            unsigned a[4][4];
#pragma unroll
            for (int ks = 0; ks < 4; ++ks)
                ldsm4(a[ks][0], a[ks][1], a[ks][2], a[ks][3], su(as + sw(wt * WTOK + mt * 16 + a_row, ks * 32 + a_col)));
            const float s0 = sc[wt * WTOK + mt * 16 + g], s1 = sc[wt * WTOK + mt * 16 + g + 8];
#pragma unroll
            for (int p = 0; p < MR / 2; ++p) {
                int c[2][4] = {};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    unsigned f[2][2];
                    ldsm4(f[0][0], f[0][1], f[1][0], f[1][1], su(bs + (row_of(p) >> 7) * WB + sw((row_of(p) & 127) + b_row, ks * 32 + b_col)));
                    mma_s8(c[0], a[ks], f[0]);
                    mma_s8(c[1], a[ks], f[1]);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float* o = acc[mt][2 * p + h];
                    const float2 w = !FINE ? make_float2(1.0f, 1.0f) : __half22float2(*reinterpret_cast<const __half2*>(bs + (row_of(p) >> 7) * WB + 128 * BK +
                                                                                      2 * ((row_of(p) & 127) + h * 8 + 2 * q)));
                    o[0] = fmaf((float) c[h][0], s0 * w.x, o[0]);
                    o[1] = fmaf((float) c[h][1], s0 * w.y, o[1]);
                    o[2] = fmaf((float) c[h][2], s1 * w.x, o[2]);
                    o[3] = fmaf((float) c[h][3], s1 * w.y, o[3]);
                }
            }
        }
        // the last warp through a stage refills its slot (no producer warp: a ninth warp takes the registers of four)
        __syncwarp();
        if (lane == 0) {
            __threadfence_block();
            if (atomicAdd(done + st, 1) == WT * WR - 1) {
                done[st] = 0;
                __threadfence_block();
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // (the stage's reads before the refill)
                if (kt + ST < KT) issue(kt + ST);
            }
        }
    }
    const float* ws = reinterpret_cast<const float*>(W + (size_t) ((N + 127) / 128) * KT * WB);
    const float* wsu = GLU ? reinterpret_cast<const float*>(Wu + (size_t) ((N + 127) / 128) * KT * WB) : nullptr;
#pragma unroll
    for (int j = 0; j < (GLU ? MR / 2 : MR); ++j) {
        const int n = n0 + (GLU ? wr * 32 : wr * WROW) + j * 8 + 2 * q;
        if (n >= N) continue;
        const float2 w = *reinterpret_cast<const float2*>(ws + n);
        const float2 u = GLU ? *reinterpret_cast<const float2*>(wsu + n) : make_float2(0.0f, 0.0f);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = t0 + wt * WTOK + mt * 16 + h * 8 + g;
                if (t >= T) continue;
                const float x = acc[mt][j][2 * h] * w.x, y = acc[mt][j][2 * h + 1] * w.y;
                if constexpr (GLU) {
                    const float ux = acc[mt][j + MR / 2][2 * h] * u.x, uy = acc[mt][j + MR / 2][2 * h + 1] * u.y;
                    *reinterpret_cast<__half2*>(static_cast<uint16_t*>(out) + (size_t) t * ldo + n) =
                        __floats2half2_rn(x / (1.0f + expf(-x)) * ux, y / (1.0f + expf(-y)) * uy);
                } else
                    *reinterpret_cast<float2*>(static_cast<float*>(out) + (size_t) t * ldo + n) = make_float2(x, y);
            }
    }
#endif
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "i8 tile: %s: %s\n", what, cudaGetErrorString(e));
}
template <bool GLU, bool FINE>
void run(const void* W, const void* Wu, int64_t N, int64_t K, const void* X, int64_t T, void* out, int64_t ldo, cudaStream_t s) {
    if (T <= 0) return;
    const unsigned nb = (unsigned) (((N + (GLU ? 128 : BR) - 1) / (GLU ? 128 : BR)) * ((T + BT - 1) / BT));
    i8_tile_kernel<GLU, FINE><<<nb, NT, SMEM, s>>>((const uint8_t*) W, (const uint8_t*) Wu, (const uint8_t*) X, out, ldo, (int) N, (int) K, (int) T, 16);
    check("product");
}
}  // namespace

bool ok() {
    static int state[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (state[dev] == 0) {
        int cc = 0, sm = 0;
        cudaFuncAttributes fa{};
        const bool y = cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && cc >= 9 &&
                       cudaDeviceGetAttribute(&sm, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && sm >= SMEM &&
                       cudaFuncGetAttributes(&fa, i8_tile_kernel<false, false>) == cudaSuccess && fa.binaryVersion >= 90 &&
                       cudaFuncSetAttribute(i8_tile_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
                       cudaFuncSetAttribute(i8_tile_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess &&
                       cudaFuncSetAttribute(i8_tile_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) == cudaSuccess;
        if (!y) cudaGetLastError();
        state[dev] = y ? 1 : 2;
    }
    return state[dev] == 1;
}
bool usable(int64_t N, int64_t K) { return N > 0 && K > 0 && N % 128 == 0 && K % 128 == 0; }
size_t w_bytes(int64_t N, int64_t K) { return (size_t) ((N + 127) / 128) * (size_t) (K / BK) * WB + (size_t) N * 4; }
size_t x_bytes(int64_t T, int64_t K) { return (size_t) ((T + 127) / 128) * (size_t) (K / BK) * XB; }
void pack_w(const uint16_t* w, int64_t r0, int64_t n, int64_t N, int64_t K, void* dst, cudaStream_t s, bool fine) {
    if (n <= 0) return;
    pack_w_kernel<<<(unsigned) n, 256, 0, s>>>(w, (int) r0, (int) N, (int) K, (uint8_t*) dst, fine ? 1 : 0);
    check("weights");
}
void pack_x(const float* x, int64_t T, int64_t K, int64_t ldx, void* dst, cudaStream_t s) {
    if (T <= 0) return;
    pack_x_kernel<float><<<(unsigned) T, 256, 0, s>>>(x, ldx, (int) K, (uint8_t*) dst);
    check("activations");
}
void pack_x(const uint16_t* x, int64_t T, int64_t K, int64_t ldx, void* dst, cudaStream_t s) {
    if (T <= 0) return;
    pack_x_kernel<uint16_t><<<(unsigned) T, 256, 0, s>>>(x, ldx, (int) K, (uint8_t*) dst);
    check("activations");
}
void gemm(const void* W, int64_t N, int64_t K, const void* X, int64_t T, float* Y, int64_t ldy, cudaStream_t s, bool fine) {
    if (fine) run<false, true>(W, nullptr, N, K, X, T, Y, ldy, s);
    else run<false, false>(W, nullptr, N, K, X, T, Y, ldy, s);
}
void gate_up(const void* Wg, const void* Wu, int64_t N, int64_t K, const void* X, int64_t T, uint16_t* h, int64_t ldh, cudaStream_t s) {
    run<true, false>(Wg, Wu, N, K, X, T, h, ldh, s);
}
}  // namespace strata::prefill::i8t
#else
namespace strata::prefill::i8t {
bool ok() { return false; }
bool usable(int64_t, int64_t) { return false; }
size_t w_bytes(int64_t, int64_t) { return 0; }
size_t x_bytes(int64_t, int64_t) { return 0; }
void pack_w(const uint16_t*, int64_t, int64_t, int64_t, int64_t, void*, cudaStream_t, bool) {}
void pack_x(const float*, int64_t, int64_t, int64_t, void*, cudaStream_t) {}
void pack_x(const uint16_t*, int64_t, int64_t, int64_t, void*, cudaStream_t) {}
void gemm(const void*, int64_t, int64_t, const void*, int64_t, float*, int64_t, cudaStream_t, bool) {}
void gate_up(const void*, const void*, int64_t, int64_t, const void*, int64_t, uint16_t*, int64_t, cudaStream_t) {}
}  // namespace strata::prefill::i8t
#endif
