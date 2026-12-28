// src/prefill/q8_dense.cu - see include/strata/prefill/q8_dense.hpp.
//
// A block is 8 warps and takes 128 weight rows x 128 tokens: a warp 32 rows (two m16 fragments) x 64 tokens (eight n8
// groups), 64 FP32 sums a thread. K goes in steps of 128 values through two shared-memory buffers filled by cp.async.
// The int32 sums of a 32-value block start from 0x4B400000 (12582912.0f as an integer), so their bits read as a float
// are 12582912 + sum, exact for |sum| < 2^22 (32 x 127 x 127 = 516,128): a subtraction instead of a slower conversion.
#include "strata/prefill/q8_dense.hpp"

#include <cuda_fp16.h>

#include <cstdio>

namespace strata::prefill::q8d {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
namespace {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_Q8D_SM80 1
#else
#define STRATA_Q8D_SM80 0
#endif
constexpr int NW = 8, NT = NW * 32, TL = kTile;

// An operand is stored in the order the tiles read it: [row tile][step of 128 values][row of the tile][9 x 16 bytes] - a
// row's 128 int8 and its four FP32 scales, a step of a tile 18 KB in one piece.  (Read row by row from a plain [N][K] a
// copy instruction touched 32 cache lines for 512 bytes: 196 TOPS whatever the arithmetic around it.)
// The int8 words: block i's word w (values 4 w .. 4 w + 3) at (w & 3) * 8 + i * 2 + (w >> 2) - thread t of an m16n8k32
// reads its words of all four blocks in two 16-byte loads.
constexpr int RW = 9;   // 16-byte words of a row's step
__device__ __forceinline__ uint4* step_at(uint4* p, int64_t row, int steps, int h) {
    return p + (((row / TL) * steps + h) * TL + row % TL) * RW;
}
__device__ __forceinline__ int wpos(int w, int i) { return (w & 3) * 8 + i * 2 + (w >> 2); }

__global__ void unpack_kernel(const uint8_t* __restrict__ src, uint4* __restrict__ dst, int64_t blocks, int bpr, int64_t N,
                              int hc) {
    const int64_t i = (int64_t) blockIdx.x * (blockDim.x / 8) + (threadIdx.x >> 3);
    const int w = threadIdx.x & 7;
    if (i >= blocks) return;
    int64_t row = i / bpr;
    const int b = (int) (i - row * bpr);
    if (hc > 1) {   // (gate_mix's order: a tile holds TL / hc consecutive columns of every stream)
        const int64_t E = N / hc, c = row / E, e = row % E;
        const int P = TL / hc;
        row = e / P * TL + c * P + e % P;
    }
    uint32_t* d = reinterpret_cast<uint32_t*>(step_at(dst, row, bpr / 4, b >> 2));
    const uint8_t* q = src + i * 34;
    const uint16_t* v = reinterpret_cast<const uint16_t*>(q + 2 + 4 * w);
    d[wpos(w, b & 3)] = (uint32_t) v[0] | (uint32_t) v[1] << 16;
    if (w == 0) reinterpret_cast<float*>(d)[32 + (b & 3)] = __half2float(*reinterpret_cast<const __half*>(q));
}
// the activations as own::quantize's: d = max|x| / 127 over 32 values, q = round(x * (127 / max|x|)); a warp 128 values
template <class In>
__global__ void quantize_kernel(const In* __restrict__ x, uint4* __restrict__ dst, int K, int64_t ld, int64_t T) {
    const int64_t wi = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31, steps = K / 128;
    const int64_t r = wi / steps;
    if (r >= T) return;
    const int h = (int) (wi - r * steps);
    const In* p = x + r * ld + (int64_t) h * 128 + lane * 4;
    float v[4];
    if constexpr (sizeof(In) == 4) {
        const float4 f = *reinterpret_cast<const float4*>(p);
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(p);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) w |= (uint32_t) (__float2int_rn(v[i] * inv) & 255) << (8 * i);
    uint32_t* d = reinterpret_cast<uint32_t*>(step_at(dst, r, steps, h));
    d[wpos(lane & 7, lane >> 3)] = w;
    if ((lane & 7) == 0) reinterpret_cast<float*>(d)[32 + (lane >> 3)] = m / 127.0f;
}

__device__ __forceinline__ void cp16(void* sm, const void* gm) {
#if STRATA_Q8D_SM80
    const unsigned s = (unsigned) __cvta_generic_to_shared(sm);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gm));
#else
    __trap();
#endif
}
__device__ __forceinline__ void mma32(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if STRATA_Q8D_SM80
    int r[4];
    const int z = 0x4B400000;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(z));
#pragma unroll
    for (int i = 0; i < 4; ++i) c[i] = __int_as_float(r[i]) - 12582912.0f;
#else
    __trap();
#endif
}
__device__ __forceinline__ float fl(uint32_t x) { return __uint_as_float(x); }

constexpr int HC = 4, HP = TL / HC;   // gate_mix: streams, and their columns a tile
struct Smem {
    uint4 w[2][TL][RW], x[2][TL][RW];   // (the odd stride: no bank conflicts between a warp's rows)
};
// MIX: the product is not written: y = the gates of qwen4exp's hyper-connection, Y[t][e] = (1 / HC) sum_c xn[t][c][e]
// sigmoid(y[t][c][e]) (hc4_mix16_kernel's arithmetic) and Y16 its FP16
template <bool MIX>
__global__ void __launch_bounds__(NT, 1) gemm_kernel(const uint4* __restrict__ W, const uint4* __restrict__ X, int N,
                                                    int nh, int T, float* __restrict__ Y, int64_t ldy,
                                                    const uint16_t* __restrict__ xn, uint16_t* __restrict__ Y16) {
    extern __shared__ uint4 raw[];
    Smem& S = *reinterpret_cast<Smem*>(raw);
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wr = wp >> 1, wt = wp & 1;   // the warp's 32 rows and 64 tokens
    const int n0 = blockIdx.y * TL, t0 = blockIdx.x * TL;
    const uint4 *wt0 = W + (int64_t) blockIdx.y * nh * TL * RW, *xt0 = X + (int64_t) blockIdx.x * nh * TL * RW;
    const auto issue = [&](int h) {   // the step's 2 x 1152 words, nine a thread, a warp's in one piece
#pragma unroll
        for (int i = 0; i < 2 * RW; ++i) {
            const int k = tid + i * NT;
            if (k < TL * RW) {
                cp16(&S.w[h & 1][0][0] + k, wt0 + (int64_t) h * TL * RW + k);
                cp16(&S.x[h & 1][0][0] + k, xt0 + (int64_t) h * TL * RW + k);
            }
        }
#if STRATA_Q8D_SM80
        asm volatile("cp.async.commit_group;\n" ::);
#endif
    };
    float acc[2][8][4];
#pragma unroll
    for (int f = 0; f < 2; ++f)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[f][j][0] = acc[f][j][1] = acc[f][j][2] = acc[f][j][3] = 0.0f;
    issue(0);
    for (int h = 0; h < nh; ++h) {
#if STRATA_Q8D_SM80
        asm volatile("cp.async.wait_group 0;\n" ::);
#endif
        __syncthreads();
        if (h + 1 < nh) issue(h + 1);
        uint32_t a[2][4][4];
        float sa[2][4][2];
#pragma unroll
        for (int f = 0; f < 2; ++f) {
            const uint4* p0 = S.w[h & 1][wr * 32 + f * 16 + g];
            const uint4* p1 = S.w[h & 1][wr * 32 + f * 16 + g + 8];
            const uint4 l0 = p0[2 * t], h0 = p0[2 * t + 1], l1 = p1[2 * t], h1 = p1[2 * t + 1], s0 = p0[8], s1 = p1[8];
            // (block i: lo word, hi word) of the rows g and g + 8
            a[f][0][0] = l0.x; a[f][0][2] = l0.y; a[f][1][0] = l0.z; a[f][1][2] = l0.w;
            a[f][2][0] = h0.x; a[f][2][2] = h0.y; a[f][3][0] = h0.z; a[f][3][2] = h0.w;
            a[f][0][1] = l1.x; a[f][0][3] = l1.y; a[f][1][1] = l1.z; a[f][1][3] = l1.w;
            a[f][2][1] = h1.x; a[f][2][3] = h1.y; a[f][3][1] = h1.z; a[f][3][3] = h1.w;
            sa[f][0][0] = fl(s0.x); sa[f][1][0] = fl(s0.y); sa[f][2][0] = fl(s0.z); sa[f][3][0] = fl(s0.w);
            sa[f][0][1] = fl(s1.x); sa[f][1][1] = fl(s1.y); sa[f][2][1] = fl(s1.z); sa[f][3][1] = fl(s1.w);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint4* px = S.x[h & 1][wt * 64 + j * 8 + g];
            const uint4 l = px[2 * t], u = px[2 * t + 1];
            const uint4 e0 = S.x[h & 1][wt * 64 + j * 8 + 2 * t][8], e1 = S.x[h & 1][wt * 64 + j * 8 + 2 * t + 1][8];
            const uint32_t b[4][2] = {{l.x, l.y}, {l.z, l.w}, {u.x, u.y}, {u.z, u.w}};
            const float x0[4] = {fl(e0.x), fl(e0.y), fl(e0.z), fl(e0.w)}, x1[4] = {fl(e1.x), fl(e1.y), fl(e1.z), fl(e1.w)};
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float c[4];
                    mma32(c, a[f][i], b[i][0], b[i][1]);
                    float* o = acc[f][j];
                    o[0] = fmaf(c[0] * sa[f][i][0], x0[i], o[0]);
                    o[1] = fmaf(c[1] * sa[f][i][0], x1[i], o[1]);
                    o[2] = fmaf(c[2] * sa[f][i][1], x0[i], o[2]);
                    o[3] = fmaf(c[3] * sa[f][i][1], x1[i], o[3]);
                }
        }
        __syncthreads();
    }
    if constexpr (MIX) {
        // the gates through shared memory (the last step's buffers are read by now): [stream][token][column]
        float (*G)[TL][HP] = reinterpret_cast<float (*)[TL][HP]>(raw);
        static_assert(sizeof(float) * HC * TL * HP <= sizeof(Smem) && NW == 2 * HC);
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int k = 0; k < 2; ++k)
#pragma unroll
                for (int f = 0; f < 2; ++f)
#pragma unroll
                    for (int r = 0; r < 2; ++r) G[wr][wt * 64 + j * 8 + 2 * t + k][f * 16 + r * 8 + g] = acc[f][j][r * 2 + k];
        __syncthreads();
        const int64_t E = N / HC, e0 = (int64_t) blockIdx.y * HP + (tid & 3) * 8;
#pragma unroll
        for (int q = 0; q < TL / (NT / 4); ++q) {   // (a thread eight columns of a token)
            const int tl = (tid >> 2) + q * (NT / 4), tok = t0 + tl;
            if (tok >= T) break;
            float m[8] = {};
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const uint4 u = *reinterpret_cast<const uint4*>(xn + ((int64_t) tok * HC + c) * E + e0);
                const uint32_t us[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&us[i]));
                    m[2 * i] += x.x / (1.0f + expf(-G[c][tl][(tid & 3) * 8 + 2 * i]));
                    m[2 * i + 1] += x.y / (1.0f + expf(-G[c][tl][(tid & 3) * 8 + 2 * i + 1]));
                }
            }
            uint32_t h[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                m[2 * i] *= 1.0f / HC;
                m[2 * i + 1] *= 1.0f / HC;
                const __half2 v = __floats2half2_rn(m[2 * i], m[2 * i + 1]);
                h[i] = *reinterpret_cast<const uint32_t*>(&v);
            }
            float4* o = reinterpret_cast<float4*>(Y + (int64_t) tok * ldy + e0);
            o[0] = make_float4(m[0], m[1], m[2], m[3]);
            o[1] = make_float4(m[4], m[5], m[6], m[7]);
            *reinterpret_cast<uint4*>(Y16 + (int64_t) tok * ldy + e0) = make_uint4(h[0], h[1], h[2], h[3]);
        }
        return;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int tok = t0 + wt * 64 + j * 8 + 2 * t + k;
            if (tok >= T) continue;
            float* y = Y + (int64_t) tok * ldy + n0 + wr * 32 + g;
#pragma unroll
            for (int f = 0; f < 2; ++f)
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    if (n0 + wr * 32 + f * 16 + r * 8 + g < N) y[f * 16 + r * 8] = acc[f][j][r * 2 + k];
        }
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) std::fprintf(stderr, "q8_dense: %s: %s\n", what, cudaGetErrorString(e));
}
}  // namespace

bool available() {
    static int state[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (state[dev] == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        const bool ok = major >= 8 && cudaFuncSetAttribute(gemm_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                           (int) sizeof(Smem)) == cudaSuccess &&
                        cudaFuncSetAttribute(gemm_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             (int) sizeof(Smem)) == cudaSuccess;
        if (!ok) cudaGetLastError();
        state[dev] = ok ? 1 : 2;
    }
    return state[dev] == 1;
}
void unpack(const void* q8_0, int64_t N, int64_t K, void* w, cudaStream_t s, int hc) {
    const int64_t blocks = N * (K / 32);
    unpack_kernel<<<(unsigned) ((blocks + 31) / 32), 256, 0, s>>>((const uint8_t*) q8_0, (uint4*) w, blocks, (int) (K / 32), N, hc);
    check("unpack");
}
void quantize(const float* x, int64_t K, int64_t ld, int64_t T, void* xq, cudaStream_t s) {
    if (T <= 0) return;
    quantize_kernel<float><<<(unsigned) ((T * (K / 128) + 7) / 8), 256, 0, s>>>(x, (uint4*) xq, (int) K, ld, T);
    check("quantize");
}
void quantize(const uint16_t* x, int64_t K, int64_t ld, int64_t T, void* xq, cudaStream_t s) {
    if (T <= 0) return;
    quantize_kernel<uint16_t><<<(unsigned) ((T * (K / 128) + 7) / 8), 256, 0, s>>>(x, (uint4*) xq, (int) K, ld, T);
    check("quantize");
}
void gemm(const void* w, int64_t N, int64_t K, const void* xq, int64_t T, float* Y, int64_t ldy, cudaStream_t s) {
    if (T <= 0 || N <= 0) return;
    const dim3 grid((unsigned) ((T + TL - 1) / TL), (unsigned) ((N + TL - 1) / TL));
    gemm_kernel<false><<<grid, NT, sizeof(Smem), s>>>((const uint4*) w, (const uint4*) xq, (int) N, (int) (K / 128), (int) T, Y, ldy,
                                                      nullptr, nullptr);
    check("gemm");
}
void gate_mix(const void* w, int64_t N, int64_t K, const void* xq, int64_t T, const uint16_t* xn, float* x, uint16_t* x16,
              cudaStream_t s) {
    if (T <= 0 || N <= 0) return;
    const dim3 grid((unsigned) ((T + TL - 1) / TL), (unsigned) (N / TL));
    gemm_kernel<true><<<grid, NT, sizeof(Smem), s>>>((const uint4*) w, (const uint4*) xq, (int) N, (int) (K / 128), (int) T, x,
                                                     N / HC, xn, x16);
    check("gate_mix");
}
#else
bool available() { return false; }
void unpack(const void*, int64_t, int64_t, void*, cudaStream_t, int) {}
void gate_mix(const void*, int64_t, int64_t, const void*, int64_t, const uint16_t*, float*, uint16_t*, cudaStream_t) {}
void quantize(const float*, int64_t, int64_t, int64_t, void*, cudaStream_t) {}
void quantize(const uint16_t*, int64_t, int64_t, int64_t, void*, cudaStream_t) {}
void gemm(const void*, int64_t, int64_t, const void*, int64_t, float*, int64_t, cudaStream_t) {}
#endif
}  // namespace strata::prefill::q8d
