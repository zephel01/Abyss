// src/kernels/cuda/ling_fitq2_dense.cu - FITQ 2.0 dense inference for Ling-3.3-flash on CUDA.
//
// Ported from TensorFold (cantkow/TensorFold, branch feat/ling33-dense4-cuda, commit f829d19):
//   zig/kernels/cuda/ling_fitq2_dense.cuh, ling_fitq2_codes.cuh, common/qmm_frag.cuh
// TensorFold is Apache-2.0; the FITQ 2.0 format is CC BY 4.0 (codec Apache-2.0, Morrowmake).
// TensorFold's device tables, decoders and FWHT are kept in ling_fitq2_codes.cuh as-is.  This file keeps
// the same rot_in -> stage1/MMA -> epilogue arithmetic, adding a BF16-rounded FP32/FP16 source load and
// an FP32 output with TF's BF16 rounding so Abyss's existing float buffers need no conversion pass.
#include "strata/kernels/ling_fitq2_dense.hpp"
#include "strata/kernels/ling_fitq2_moe.hpp"

#if !defined(STRATA_USE_HIP)

#include "ling_fitq2_codes.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

namespace strata::kernels::fitq {
namespace {

namespace qmm_frag {
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
#endif
}
}  // namespace qmm_frag

template <int SRC>
__device__ __forceinline__ float load_bf16(const void* __restrict__ x, size_t i) {
    float v = 0.0f;
    if constexpr (SRC == 0) {
        v = static_cast<const float*>(x)[i];
    } else if constexpr (SRC == 1) {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(x)[i]);
    } else {
        v = __half2float(static_cast<const __half*>(x)[i]);
    }
    return __bfloat162float(__float2bfloat16_rn(v));
}

// Input rotation: x (rows x ldx, F32/BF16/F16) + sign_in -> FP32 [rows][K] (via BF16-rounded values).
template <int SRC>
__global__ void __launch_bounds__(128)
fitq_dense_rot_in_kernel(const void* __restrict__ x, const uint32_t* __restrict__ sign_in,
                         float* __restrict__ y, int rows, int K, int ldx, int rot_in) {
    using namespace ::ling_fitq2;
    const uint32_t r = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if ((int) r >= rows || K <= 0 || ldx < K || rot_in <= 0) return;
    if (rot_in == 1) {
        const uint32_t col = blockIdx.x * 128u + tid;
        if ((int) col < K) y[(size_t) r * K + col] = load_bf16<SRC>(x, (size_t) r * ldx + col);
        return;
    }
    const uint32_t col = blockIdx.x * (uint32_t) rot_in;
    if ((int) col >= K) return;
    const size_t xbase = (size_t) r * ldx + col;
    const size_t ybase = (size_t) r * K + col;
    if (rot_in == 128) {
        __shared__ float sm[128];
        const float v = apply_sign(load_bf16<SRC>(x, xbase + tid), sign_bit(sign_in, col + tid));
        y[ybase + tid] = fwht128(v, sm, tid) * inv_sqrt_pow2(128u);
        return;
    }
    __shared__ float sm[512];
    const float inv_r = inv_sqrt_pow2((uint32_t) rot_in);
    for (uint32_t j = tid; j < (uint32_t) rot_in; j += 128u)
        sm[j] = apply_sign(load_bf16<SRC>(x, xbase + j), sign_bit(sign_in, col + j));
    __syncthreads();
    fwht_subblocks(sm, (uint32_t) rot_in, (uint32_t) rot_in, tid, 128u);
    for (uint32_t j = tid; j < (uint32_t) rot_in; j += 128u) y[ybase + j] = sm[j] * inv_r;
}

// Stage 1: specialized fq4/fq6 plus the generic 16-code path; grid (N / 32, ceil(rows / 6)), block (256).
template <int SpecCode>
__device__ __forceinline__ void stage1_body(const uint8_t* __restrict__ wb, const float* __restrict__ x_rot,
                                            float* __restrict__ part_out, int rows, int N, int K, int code) {
    using namespace ::ling_fitq2;
    const uint32_t tid = threadIdx.x;
    const uint32_t tile_n0 = blockIdx.x << 1;
    const uint32_t r0 = blockIdx.y * 6u;
    if ((int) (tile_n0 << 4) >= N || (int) r0 >= rows || code < 0 || code > 15) return;
    const uint32_t nm = ((uint32_t) rows - r0 < 6u) ? ((uint32_t) rows - r0) : 6u;
    const uint32_t k_lane = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_sub = lane >> 4;
    const uint32_t local_r = lane & 15u;
    const uint32_t tile_n = tile_n0 + n_sub;
    const uint32_t row = (tile_n0 << 4) + lane;
    const uint32_t k_tiles = (uint32_t) K >> 4;
    const size_t n_tiles = (uint32_t) N >> 4;
    const uint32_t half_base = tid & 16u;
    const float centre = (SpecCode == 14) ? 120.0f : ((SpecCode == 10) ? 28.5f : kCentre[code]);

    __shared__ float red[8][32];
    const float* xp0 = x_rot + (size_t) r0 * K;
    const float* xp1 = (nm > 1u) ? (x_rot + (size_t) (r0 + 1u) * K) : xp0;
    const float* xp2 = (nm > 2u) ? (x_rot + (size_t) (r0 + 2u) * K) : xp0;
    const float* xp3 = (nm > 3u) ? (x_rot + (size_t) (r0 + 3u) * K) : xp0;
    const float* xp4 = (nm > 4u) ? (x_rot + (size_t) (r0 + 4u) * K) : xp0;
    const float* xp5 = (nm > 5u) ? (x_rot + (size_t) (r0 + 5u) * K) : xp0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
    if constexpr (SpecCode == 14) {
        const size_t k_step = n_tiles * 48u * 8u;
        const uint32_t* gt = reinterpret_cast<const uint32_t*>(wb) + ((size_t) k_lane * n_tiles + tile_n) * 48u;
        uint32_t w_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
        uint32_t f0_c = (k_lane < k_tiles) ? gt[16u + 2u * local_r] : 0u;
        uint32_t f1_c = (k_lane < k_tiles) ? gt[17u + 2u * local_r] : 0u;
        for (uint32_t tk = k_lane; tk < k_tiles; tk += 8u) {
            const uint32_t* gt_n = gt + k_step;
            const bool has_n = (tk + 8u < k_tiles);
            const uint32_t w_n = has_n ? gt_n[local_r] : 0u;
            const uint32_t f0_n = has_n ? gt_n[16u + 2u * local_r] : 0u;
            const uint32_t f1_n = has_n ? gt_n[17u + 2u * local_r] : 0u;
            const uint4 q = decode_fq6_words(w_c, f0_c, f1_c, local_r, half_base);
            const size_t ko = (size_t) tk * 16u;
            a0 = dot16_f32(q, 120.0f, xp0 + ko, a0);
            if (nm > 1u) a1 = dot16_f32(q, 120.0f, xp1 + ko, a1);
            if (nm > 2u) a2 = dot16_f32(q, 120.0f, xp2 + ko, a2);
            if (nm > 3u) a3 = dot16_f32(q, 120.0f, xp3 + ko, a3);
            if (nm > 4u) a4 = dot16_f32(q, 120.0f, xp4 + ko, a4);
            if (nm > 5u) a5 = dot16_f32(q, 120.0f, xp5 + ko, a5);
            w_c = w_n; f0_c = f0_n; f1_c = f1_n; gt = gt_n;
        }
    } else if constexpr (SpecCode == 10) {
        const size_t k_step = n_tiles * 32u * 8u;
        const uint32_t* gt = reinterpret_cast<const uint32_t*>(wb) + ((size_t) k_lane * n_tiles + tile_n) * 32u;
        uint32_t w_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
        uint32_t f0_c = (k_lane < k_tiles) ? gt[16u + local_r] : 0u;
        for (uint32_t tk = k_lane; tk < k_tiles; tk += 8u) {
            const uint32_t* gt_n = gt + k_step;
            const bool has_n = (tk + 8u < k_tiles);
            const uint32_t w_n = has_n ? gt_n[local_r] : 0u;
            const uint32_t f0_n = has_n ? gt_n[16u + local_r] : 0u;
            const uint4 q = decode_fq4_words(w_c, f0_c, local_r, half_base);
            const size_t ko = (size_t) tk * 16u;
            a0 = dot16_f32(q, 28.5f, xp0 + ko, a0);
            if (nm > 1u) a1 = dot16_f32(q, 28.5f, xp1 + ko, a1);
            if (nm > 2u) a2 = dot16_f32(q, 28.5f, xp2 + ko, a2);
            if (nm > 3u) a3 = dot16_f32(q, 28.5f, xp3 + ko, a3);
            if (nm > 4u) a4 = dot16_f32(q, 28.5f, xp4 + ko, a4);
            if (nm > 5u) a5 = dot16_f32(q, 28.5f, xp5 + ko, a5);
            w_c = w_n; f0_c = f0_n; gt = gt_n;
        }
    } else {
        for (uint32_t tk = k_lane; tk < k_tiles; tk += 8u) {
            const uint4 q = load_row16_any(wb, (uint32_t) code, (uint32_t) N, (uint32_t) K, tk, tile_n, tid);
            const size_t ko = (size_t) tk * 16u;
            a0 = dot16_f32(q, centre, xp0 + ko, a0);
            if (nm > 1u) a1 = dot16_f32(q, centre, xp1 + ko, a1);
            if (nm > 2u) a2 = dot16_f32(q, centre, xp2 + ko, a2);
            if (nm > 3u) a3 = dot16_f32(q, centre, xp3 + ko, a3);
            if (nm > 4u) a4 = dot16_f32(q, centre, xp4 + ko, a4);
            if (nm > 5u) a5 = dot16_f32(q, centre, xp5 + ko, a5);
        }
    }
    for (uint32_t m = 0u; m < nm; ++m) {
        const float v = (m == 0u) ? a0 : ((m == 1u) ? a1 : ((m == 2u) ? a2 : ((m == 3u) ? a3 : ((m == 4u) ? a4 : a5))));
        red[k_lane][lane] = v;
        __syncthreads();
        if (k_lane == 0u) {
            const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                              ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
            part_out[(size_t) (r0 + m) * N + row] = sum;
        }
        if (m + 1u < nm) __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
fitq_dense_fq4_kernel(const uint8_t* __restrict__ wb, const float* __restrict__ x_rot,
                      float* __restrict__ part_out, int rows, int N, int K, int code) {
    stage1_body<10>(wb, x_rot, part_out, rows, N, K, code);
}
__global__ void __launch_bounds__(256)
fitq_dense_fq6_kernel(const uint8_t* __restrict__ wb, const float* __restrict__ x_rot,
                      float* __restrict__ part_out, int rows, int N, int K, int code) {
    stage1_body<14>(wb, x_rot, part_out, rows, N, K, code);
}
__global__ void __launch_bounds__(256)
fitq_dense_any_kernel(const uint8_t* __restrict__ wb, const float* __restrict__ x_rot,
                      float* __restrict__ part_out, int rows, int N, int K, int code) {
    stage1_body<0>(wb, x_rot, part_out, rows, N, K, code);
}

// MMA prefill: BF16 mma.sync m16n8k16, tile 32 rows x 64 cols, grid (N / 64, ceil(rows / 32)), block (128).
namespace fitq_mma_pack {
__device__ __forceinline__ uint32_t pack_centered_pair(uint32_t w, uint32_t shift, float centre) {
    const float a = static_cast<float>((w >> shift) & 0xFFu) - centre;
    const float b = static_cast<float>((w >> (shift + 8u)) & 0xFFu) - centre;
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void store_centered_bf16(uint4 q, float centre, __nv_bfloat16* dst) {
    uint32_t* p = reinterpret_cast<uint32_t*>(dst);
    p[0] = pack_centered_pair(q.x, 0u, centre);
    p[1] = pack_centered_pair(q.x, 16u, centre);
    p[2] = pack_centered_pair(q.y, 0u, centre);
    p[3] = pack_centered_pair(q.y, 16u, centre);
    p[4] = pack_centered_pair(q.z, 0u, centre);
    p[5] = pack_centered_pair(q.z, 16u, centre);
    p[6] = pack_centered_pair(q.w, 0u, centre);
    p[7] = pack_centered_pair(q.w, 16u, centre);
}
}  // namespace fitq_mma_pack

__global__ void __launch_bounds__(128)
fitq_dense_mma_kernel(const uint8_t* __restrict__ wb, const float* __restrict__ x_rot,
                      float* __restrict__ part_out, int rows, int N, int K, int code) {
    using namespace ::ling_fitq2;
    const uint32_t blk_n = blockIdx.x;
    const uint32_t r0 = blockIdx.y * 32u;
    if ((N & 63) != 0 || (K & 31) != 0 || (int) (blk_n * 64u) >= N || (int) r0 >= rows || code < 0 || code > 15) return;

    __shared__ __align__(16) __nv_bfloat16 s_a[32][40];
    __shared__ __align__(16) __nv_bfloat16 s_b[4][2][16][24];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t half = lane >> 4;
    const uint32_t rn = lane & 15u;
    const uint32_t tile_n = blk_n * 4u + warp;
    const uint32_t k_tiles = (uint32_t) K >> 4;
    const uint32_t nm = ((uint32_t) rows - r0 < 32u) ? ((uint32_t) rows - r0) : 32u;
    const float centre = kCentre[code];

    const uint32_t a_row = tid >> 2;
    const uint32_t a_col = (tid & 3u) << 3;
    const uint32_t r_in = r0 + ((a_row < nm) ? a_row : 0u);
    const float* xp_a = x_rot + (size_t) r_in * K;

    float acc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

    for (uint32_t tk = 0u; tk < k_tiles; tk += 2u) {
        const float4 v0 = *reinterpret_cast<const float4*>(xp_a + (size_t) tk * 16u + a_col);
        const float4 v1 = *reinterpret_cast<const float4*>(xp_a + (size_t) tk * 16u + a_col + 4u);
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(v0.x, v0.y);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(v0.z, v0.w);
        const __nv_bfloat162 h2 = __floats2bfloat162_rn(v1.x, v1.y);
        const __nv_bfloat162 h3 = __floats2bfloat162_rn(v1.z, v1.w);
        uint4 pack_a;
        pack_a.x = *reinterpret_cast<const uint32_t*>(&h0);
        pack_a.y = *reinterpret_cast<const uint32_t*>(&h1);
        pack_a.z = *reinterpret_cast<const uint32_t*>(&h2);
        pack_a.w = *reinterpret_cast<const uint32_t*>(&h3);
        *reinterpret_cast<uint4*>(&s_a[a_row][a_col]) = pack_a;

        const uint4 q = load_row16_any(wb, (uint32_t) code, (uint32_t) N, (uint32_t) K, tk + half, tile_n, lane);
        fitq_mma_pack::store_centered_bf16(q, centre, &s_b[warp][half][rn][0]);
        __syncthreads();

#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t k_off = ks * 16u;
            const uint32_t* sb0 = reinterpret_cast<const uint32_t*>(&s_b[warp][ks][g][0]);
            const uint32_t* sb1 = reinterpret_cast<const uint32_t*>(&s_b[warp][ks][g + 8u][0]);
            const uint32_t b0_0 = sb0[t], b0_1 = sb0[t + 4u];
            const uint32_t b1_0 = sb1[t], b1_1 = sb1[t + 4u];
#pragma unroll
            for (uint32_t mi = 0u; mi < 2u; ++mi) {
                const uint32_t r_a0 = mi * 16u + g;
                const uint32_t* sa0 = reinterpret_cast<const uint32_t*>(&s_a[r_a0][k_off]);
                const uint32_t* sa1 = reinterpret_cast<const uint32_t*>(&s_a[r_a0 + 8u][k_off]);
                const uint32_t a[4] = {sa0[t], sa1[t], sa0[t + 4u], sa1[t + 4u]};
                qmm_frag::mma(acc[mi][0], a, b0_0, b0_1);
                qmm_frag::mma(acc[mi][1], a, b1_0, b1_1);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t mi = 0u; mi < 2u; ++mi) {
        const uint32_t mr0 = mi * 16u + g;
        const uint32_t mr1 = mr0 + 8u;
#pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni) {
            const uint32_t col0 = tile_n * 16u + ni * 8u + 2u * t;
            if (mr0 < nm) {
                const size_t base0 = (size_t) (r0 + mr0) * N + col0;
                part_out[base0] = acc[mi][ni][0];
                part_out[base0 + 1u] = acc[mi][ni][1];
            }
            if (mr1 < nm) {
                const size_t base1 = (size_t) (r0 + mr1) * N + col0;
                part_out[base1] = acc[mi][ni][2];
                part_out[base1 + 1u] = acc[mi][ni][3];
            }
        }
    }
}

// Epilogue: scale + rot_out FWHT + out_signs -> BF16 value widened to FP32 (plus alpha / bias).
__device__ __forceinline__ void fitq_store_float(float* __restrict__ out, size_t at, float v, float alpha,
                                                 const float* __restrict__ bias, uint32_t col) {
    const float rounded = __bfloat162float(__float2bfloat16_rn(v));
    out[at] = alpha * rounded + (bias != nullptr ? bias[col] : 0.0f);
}

__global__ void __launch_bounds__(128)
fitq_dense_epilogue_kernel(const float* __restrict__ part, const float* __restrict__ s_row,
                           const uint32_t* __restrict__ out_signs, float* __restrict__ out, int rows, int N,
                           int code, float unit, int rot_out, int block_n, int ldy, float alpha,
                           const float* __restrict__ bias) {
    using namespace ::ling_fitq2;
    const uint32_t first = blockIdx.x * (uint32_t) block_n;
    const uint32_t r = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if ((int) first >= N || (int) r >= rows || code < 0 || code > 15) return;

    if (block_n == 128 && (rot_out == 128 || rot_out == 1)) {
        const uint32_t col = first + tid;
        float v = scale_row(part[(size_t) r * N + col], (uint32_t) code, unit, s_row[col]);
        if (rot_out == 128) {
            __shared__ float sm[128];
            v = apply_sign(fwht128(v, sm, tid) * inv_sqrt_pow2(128u), sign_bit(out_signs, col));
        }
        fitq_store_float(out, (size_t) r * ldy + col, v, alpha, bias, col);
        return;
    }

    __shared__ float sm[512];
    const float inv_r = inv_sqrt_pow2((uint32_t) rot_out);
    for (uint32_t k = tid; k < (uint32_t) block_n; k += 128u) {
        const uint32_t col = first + k;
        sm[k] = scale_row(part[(size_t) r * N + col], (uint32_t) code, unit, s_row[col]);
    }
    __syncthreads();
    fwht_subblocks(sm, (uint32_t) block_n, (uint32_t) rot_out, tid, 128u);
    for (uint32_t k = tid; k < (uint32_t) block_n; k += 128u) {
        const uint32_t col = first + k;
        const float v = (rot_out > 1) ? apply_sign(sm[k] * inv_r, sign_bit(out_signs, col)) : sm[k];
        fitq_store_float(out, (size_t) r * ldy + col, v, alpha, bias, col);
    }
}

struct Scratch {
    int max_rows = 0, max_k = 0, max_n = 0;
    float* xrot = nullptr;
    float* part = nullptr;
};

std::mutex g_mu;
std::map<int, Scratch> g_scratch;

int cur_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    return dev;
}

Scratch* get_scratch(int dev, int need_rows, int need_k, int need_n) {
    std::lock_guard<std::mutex> lk(g_mu);
    Scratch& sc = g_scratch[dev];
    if (sc.max_rows >= need_rows && sc.max_k >= need_k && sc.max_n >= need_n) return &sc;
    int rows = sc.max_rows > 0 ? sc.max_rows : need_rows;
    int k = sc.max_k > 0 ? sc.max_k : need_k;
    int n = sc.max_n > 0 ? sc.max_n : need_n;
    if (rows < need_rows) rows = need_rows;
    if (k < need_k) k = need_k;
    if (n < need_n) n = need_n;
    float* xr = nullptr;
    float* pt = nullptr;
    if (cudaMalloc((void**) &xr, (size_t) rows * (size_t) k * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &pt, (size_t) rows * (size_t) n * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        if (xr != nullptr) cudaFree(xr);
        if (pt != nullptr) cudaFree(pt);
        return nullptr;
    }
    if (sc.xrot != nullptr) cudaFree(sc.xrot);
    if (sc.part != nullptr) cudaFree(sc.part);
    sc.max_rows = rows;
    sc.max_k = k;
    sc.max_n = n;
    sc.xrot = xr;
    sc.part = pt;
    return &sc;
}

bool power2_le512(int x) { return x > 0 && x <= 512 && (x & (x - 1)) == 0; }
int cdiv_i(int a, int b) { return (a + b - 1) / b; }

// ---- FITQ 2.0 routed-expert decode kernels (port of TensorFold ling_fitq2.cuh, addressed by the engine's route plan)

template <int CodeMode>
__device__ __forceinline__ void moe_stage1_one(const uint8_t* __restrict__ wb, uint32_t code, float centre,
                                               const float* __restrict__ xp, float* __restrict__ out_row,
                                               uint32_t n_dim, uint32_t k_dim, uint32_t tile_n0, uint32_t tid,
                                               float (&red)[8][32]) {
    using namespace ::ling_fitq2;
    const uint32_t k_lane = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t n_sub = lane >> 4;
    const uint32_t local_r = lane & 15u;
    const uint32_t tile_n = tile_n0 + n_sub;
    const uint32_t row = (tile_n0 << 4) + lane;
    const uint32_t k_tiles = k_dim >> 4;
    const size_t n_tiles = n_dim >> 4;
    const uint32_t half_base = tid & 16u;

    const uint32_t b0 = (local_r == 0u) ? 618u : (40u * local_r - 22u);
    const uint32_t j0 = b0 >> 5, r0 = b0 & 31u;
    const uint32_t j1 = (j0 == 19u) ? 0u : (j0 + 1u);
    const uint32_t j2 = (j1 == 19u) ? 0u : (j1 + 1u);
    const int sh0_lo = (int) (half_base | (j0 & 15u)), sh0_hi = (int) (half_base | (j0 & 3u));
    const int sh1_lo = (int) (half_base | (j1 & 15u)), sh1_hi = (int) (half_base | (j1 & 3u));
    const int sh2_lo = (int) (half_base | (j2 & 15u)), sh2_hi = (int) (half_base | (j2 & 3u));
    const bool lo0 = j0 < 16u, lo1 = j1 < 16u, lo2 = j2 < 16u;

    float a0 = 0.0f;
    if constexpr (CodeMode == 7) {
        const size_t k_step = n_tiles * 20u * 8u;
        const uint32_t* gt = reinterpret_cast<const uint32_t*>(wb) + ((size_t) k_lane * n_tiles + tile_n) * 20u;
        uint32_t wlo_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
        uint32_t whi_c = (k_lane < k_tiles && local_r < 4u) ? gt[16u + local_r] : 0u;
        for (uint32_t tk = k_lane; tk < k_tiles; tk += 8u) {
            const uint32_t* gt_n = gt + k_step;
            const bool has_n = (tk + 8u < k_tiles);
            const uint32_t wlo_n = has_n ? gt_n[local_r] : 0u;
            const uint32_t whi_n = (has_n && local_r < 4u) ? gt_n[16u + local_r] : 0u;
            const uint4 q = decode_c7_words(wlo_c, whi_c, sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo,
                                            sh2_hi, lo2, r0);
            a0 = dot16_f32(q, 22.5f, xp + (size_t) tk * 16u, a0);
            wlo_c = wlo_n;
            whi_c = whi_n;
            gt = gt_n;
        }
    } else {
        for (uint32_t tk = k_lane; tk < k_tiles; tk += 8u) {
            const uint4 q = load_row16_any(wb, code, n_dim, k_dim, tk, tile_n, tid);
            a0 = dot16_f32(q, centre, xp + (size_t) tk * 16u, a0);
        }
    }
    red[k_lane][lane] = a0;
    __syncthreads();
    if (k_lane == 0u) {
        const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                          ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
        out_row[row] = sum;
    }
}

template <int CodeMode>
__global__ void __launch_bounds__(256)
fitq_moe_gu_kernel(const float* __restrict__ x_rot, const unsigned long long* __restrict__ plan_ptr,
                   float* __restrict__ part_gu, int k, int inter, int hidden, size_t gate_w_off, size_t up_w_off,
                   int code_g, int code_u) {
    using namespace ::ling_fitq2;
    const uint32_t tile_n0 = blockIdx.x << 1;
    const uint32_t j = blockIdx.y;
    const uint32_t which = blockIdx.z;
    if ((inter & 31) != 0 || (int) (tile_n0 << 4) >= inter || (int) j >= k || which > 1u) return;
    const unsigned long long ptr = plan_ptr[j];
    if (ptr == 0ull) return;
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(ptr) + (which == 0u ? gate_w_off : up_w_off);
    const uint32_t code = (which == 0u) ? (uint32_t) code_g : (uint32_t) code_u;
    __shared__ float red[8][32];
    const float centre = (CodeMode == 7) ? 22.5f : kCentre[code];
    moe_stage1_one<CodeMode>(wb, code, centre, x_rot, part_gu + ((size_t) j * 2u + which) * (size_t) inter,
                             (uint32_t) inter, (uint32_t) hidden, tile_n0, threadIdx.x, red);
}

template <int CodeMode>
__global__ void __launch_bounds__(256)
fitq_moe_dn_kernel(const float* __restrict__ act_rot, const unsigned long long* __restrict__ plan_ptr,
                   float* __restrict__ part_dn, int k, int hidden, int inter, size_t down_w_off, int code) {
    using namespace ::ling_fitq2;
    const uint32_t tile_n0 = blockIdx.x << 1;
    const uint32_t j = blockIdx.y;
    if ((hidden & 31) != 0 || (int) (tile_n0 << 4) >= hidden || (int) j >= k) return;
    const unsigned long long ptr = plan_ptr[j];
    if (ptr == 0ull) return;
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(ptr) + down_w_off;
    __shared__ float red[8][32];
    const float centre = (CodeMode == 7) ? 22.5f : kCentre[(uint32_t) code];
    moe_stage1_one<CodeMode>(wb, (uint32_t) code, centre, act_rot + (size_t) j * (size_t) inter,
                             part_dn + (size_t) j * (size_t) hidden, (uint32_t) hidden, (uint32_t) inter, tile_n0,
                             threadIdx.x, red);
}

// Gate/up epilogue: scale + rot_out FWHT + out_signs, clamped SwiGLU (BF16-rounded as TF), down rot_in FWHT -> act_rot.
__global__ void __launch_bounds__(128)
fitq_moe_gu_epilogue_kernel(const float* __restrict__ part_gu, const unsigned long long* __restrict__ plan_ptr,
                            float* __restrict__ act_rot, const uint32_t* __restrict__ dn_sign_in, int k, int inter,
                            int block_n, float limit, size_t gate_s_off, size_t gate_os_off, size_t up_s_off,
                            size_t up_os_off, int code_g, int code_u, float unit_g, float unit_u, int rot_g,
                            int rot_u, int rot_di) {
    using namespace ::ling_fitq2;
    const uint32_t first = blockIdx.x * (uint32_t) block_n;
    const uint32_t j = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if ((int) first >= inter || (int) j >= k) return;
    const unsigned long long ptr = plan_ptr[j];
    if (ptr == 0ull) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(ptr);
    const float* sr_g = reinterpret_cast<const float*>(blob + gate_s_off);
    const float* sr_u = reinterpret_cast<const float*>(blob + up_s_off);
    const uint32_t* os_g = reinterpret_cast<const uint32_t*>(blob + gate_os_off);
    const uint32_t* os_u = reinterpret_cast<const uint32_t*>(blob + up_os_off);
    const size_t row_base = (size_t) j * (size_t) 2u * (size_t) inter;
    const size_t act_base = (size_t) j * (size_t) inter;

    if (block_n == 128 && (rot_g == 128 || rot_g == 1) && (rot_u == 128 || rot_u == 1) &&
        (rot_di == 128 || rot_di == 1)) {
        const uint32_t row = first + tid;
        const float sg = sr_g[row];
        const float su = sr_u[row];
        const uint32_t sgn_g = (rot_g > 1) ? sign_bit(os_g, row) : 0u;
        const uint32_t sgn_u = (rot_u > 1) ? sign_bit(os_u, row) : 0u;
        const uint32_t sgn_d = (rot_di > 1) ? sign_bit(dn_sign_in, row) : 0u;
        const float inv128 = inv_sqrt_pow2(128u);
        __shared__ float sm[128];
        float vg = scale_row(part_gu[row_base + row], (uint32_t) code_g, unit_g, sg);
        float vu = scale_row(part_gu[row_base + (size_t) inter + row], (uint32_t) code_u, unit_u, su);
        if (rot_g == 128) {
            vg = apply_sign(fwht128(vg, sm, tid) * inv128, sgn_g);
            __syncthreads();
        }
        if (rot_u == 128) {
            vu = apply_sign(fwht128(vu, sm, tid) * inv128, sgn_u);
            __syncthreads();
        }
        const float gv = rbf(vg);
        float uv = rbf(vu);
        const float ex = expf(-fabsf(gv));
        float silu = rbf((gv < 0.0f ? gv * ex : gv) / (1.0f + ex));
        if (limit > 0.0f) {
            if (silu > limit) silu = limit;
            if (uv > limit) uv = limit;
            else if (uv < -limit) uv = -limit;
        }
        const float act_bf = rbf(__fmul_rn(silu, uv));
        float out_v = act_bf;
        if (rot_di == 128) out_v = fwht128(apply_sign(act_bf, sgn_d), sm, tid) * inv128;
        act_rot[act_base + row] = out_v;
        return;
    }

    __shared__ float sm_g[512];
    __shared__ float sm_u[512];
    const float inv_g = inv_sqrt_pow2((uint32_t) rot_g);
    const float inv_u = inv_sqrt_pow2((uint32_t) rot_u);
    const float inv_d = inv_sqrt_pow2((uint32_t) rot_di);
    for (uint32_t kk = tid; kk < (uint32_t) block_n; kk += 128u) {
        const uint32_t row = first + kk;
        sm_g[kk] = scale_row(part_gu[row_base + row], (uint32_t) code_g, unit_g, sr_g[row]);
        sm_u[kk] = scale_row(part_gu[row_base + (size_t) inter + row], (uint32_t) code_u, unit_u, sr_u[row]);
    }
    __syncthreads();
    fwht_subblocks(sm_g, (uint32_t) block_n, (uint32_t) rot_g, tid, 128u);
    fwht_subblocks(sm_u, (uint32_t) block_n, (uint32_t) rot_u, tid, 128u);
    for (uint32_t kk = tid; kk < (uint32_t) block_n; kk += 128u) {
        const uint32_t row = first + kk;
        const float vg = (rot_g > 1) ? apply_sign(sm_g[kk] * inv_g, sign_bit(os_g, row)) : sm_g[kk];
        const float vu = (rot_u > 1) ? apply_sign(sm_u[kk] * inv_u, sign_bit(os_u, row)) : sm_u[kk];
        const float gv = rbf(vg);
        float uv = rbf(vu);
        const float ex = expf(-fabsf(gv));
        float silu = rbf((gv < 0.0f ? gv * ex : gv) / (1.0f + ex));
        if (limit > 0.0f) {
            if (silu > limit) silu = limit;
            if (uv > limit) uv = limit;
            else if (uv < -limit) uv = -limit;
        }
        const float act_bf = rbf(__fmul_rn(silu, uv));
        sm_g[kk] = (rot_di > 1) ? apply_sign(act_bf, sign_bit(dn_sign_in, row)) : act_bf;
    }
    __syncthreads();
    fwht_subblocks(sm_g, (uint32_t) block_n, (uint32_t) rot_di, tid, 128u);
    for (uint32_t kk = tid; kk < (uint32_t) block_n; kk += 128u) {
        const uint32_t row = first + kk;
        act_rot[act_base + row] = (rot_di > 1) ? (sm_g[kk] * inv_d) : sm_g[kk];
    }
}

// Down epilogue: scale + rot_out FWHT + out_signs -> BF16-rounded expert output (as TF's BF16 ey).
template <bool Rot128>
__global__ void __launch_bounds__(128)
fitq_moe_dn_epilogue_kernel(float* __restrict__ part_dn, const unsigned long long* __restrict__ plan_ptr, int k,
                            int hidden, int block_n, size_t down_s_off, size_t down_os_off, int code_d, float unit_d,
                            int rot_d) {
    using namespace ::ling_fitq2;
    const uint32_t first = blockIdx.x * (uint32_t) block_n;
    const uint32_t j = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if ((int) first >= hidden || (int) j >= k) return;
    const unsigned long long ptr = plan_ptr[j];
    if (ptr == 0ull) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(ptr);
    const float* sr_d = reinterpret_cast<const float*>(blob + down_s_off);
    const uint32_t* os_d = reinterpret_cast<const uint32_t*>(blob + down_os_off);
    float* row_out = part_dn + (size_t) j * (size_t) hidden;

    if constexpr (Rot128) {
        if (block_n == 128 && (rot_d == 128 || rot_d == 1)) {
            const uint32_t col = first + tid;
            const float sd = sr_d[col];
            const uint32_t sgn_d = (rot_d > 1) ? sign_bit(os_d, col) : 0u;
            const float inv128 = inv_sqrt_pow2(128u);
            __shared__ float sm[128];
            float v = scale_row(row_out[col], (uint32_t) code_d, unit_d, sd);
            if (rot_d == 128) v = apply_sign(fwht128(v, sm, tid) * inv128, sgn_d);
            row_out[col] = __bfloat162float(__float2bfloat16_rn(v));
            return;
        }
    }
    __shared__ float sm[512];
    const float inv_d = inv_sqrt_pow2((uint32_t) rot_d);
    for (uint32_t kk = tid; kk < (uint32_t) block_n; kk += 128u) {
        const uint32_t col = first + kk;
        sm[kk] = scale_row(row_out[col], (uint32_t) code_d, unit_d, sr_d[col]);
    }
    __syncthreads();
    fwht_subblocks(sm, (uint32_t) block_n, (uint32_t) rot_d, tid, 128u);
    for (uint32_t kk = tid; kk < (uint32_t) block_n; kk += 128u) {
        const uint32_t col = first + kk;
        const float v = (rot_d > 1) ? apply_sign(sm[kk] * inv_d, sign_bit(os_d, col)) : sm[kk];
        row_out[col] = __bfloat162float(__float2bfloat16_rn(v));
    }
}

// Weighted combine in plan order + shared expert, rounded as TensorFold's combine (BF16), widened to F32 for Abyss.
__global__ void __launch_bounds__(256)
fitq_moe_combine_kernel(const float* __restrict__ part_dn, const unsigned long long* __restrict__ plan_ptr,
                        const float* __restrict__ plan_w, const float* __restrict__ sh_out,
                        float* __restrict__ out, int k, int n_embd) {
    using namespace ::ling_fitq2;
    const int col = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (col >= n_embd) return;
    float a = 0.0f;
    for (int i = 0; i < k; ++i) {
        if (plan_ptr[i] == 0ull) continue;
        a = __fadd_rn(a, __fmul_rn(plan_w[i], part_dn[(size_t) i * (size_t) n_embd + (size_t) col]));
    }
    float v = rbf(a);
    if (sh_out != nullptr) v = __fadd_rn(v, sh_out[col]);
    out[col] = rbf(v);
}

// ---- FITQ 2.0 prompt (prefill) kernels: one expert's rows, a port of TensorFold's ling_fitq2_mma.cuh ----

__global__ void __launch_bounds__(128)
fitq_prompt_rot_gather_kernel(const float* __restrict__ x, int x_stride, const int* __restrict__ row_tok,
                              const uint32_t* __restrict__ sign_in, float* __restrict__ y, int rows, int K) {
    using namespace ::ling_fitq2;
    const uint32_t r = blockIdx.y, tid = threadIdx.x;
    if ((int) r >= rows) return;
    const uint32_t col = blockIdx.x * 128u;
    if ((int) col >= K) return;
    const int tok = row_tok[r];
    __shared__ float sm[128];
    const float v = apply_sign(__bfloat162float(__float2bfloat16_rn(x[(size_t) tok * x_stride + col + tid])),
                               sign_bit(sign_in, col + tid));
    y[(size_t) r * K + col + tid] = fwht128(v, sm, tid) * inv_sqrt_pow2(128u);
}

// Code-7 BF16 MMA for one expert's rows: grid (n_dim/64, ceil(rows/m_chunk), grid_z), block 128.  out_mul 2: gate/up
// part layout [row][which][n_dim]; out_mul 1: down layout [row][n_dim].
__global__ void __launch_bounds__(128)
fitq_prompt_mma_kernel(const float* __restrict__ xrot, const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
                       float* __restrict__ part, int rows, int k_dim, int n_dim, int out_mul, int m_chunk) {
    using namespace ::ling_fitq2;
    const uint32_t blk_n = blockIdx.x, which = blockIdx.z;
    if ((n_dim & 63) != 0 || (k_dim & 31) != 0 || (int) (blk_n * 64u) >= n_dim) return;
    const uint32_t m_begin = blockIdx.y * (uint32_t) m_chunk;
    if ((int) m_begin >= rows) return;
    const uint8_t* wb = (out_mul == 2 && which == 1u) ? w1 : w0;

    __shared__ __align__(16) __nv_bfloat16 s_a[32][40];
    __shared__ __align__(16) __nv_bfloat16 s_b[4][2][16][24];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint32_t half = lane >> 4;
    const uint32_t rn = lane & 15u;
    const uint32_t tile_n = blk_n * 4u + warp;
    const uint32_t k_tiles = (uint32_t) k_dim >> 4;
    const uint32_t a_row = tid >> 2;
    const uint32_t a_col = (tid & 3u) << 3;

    const uint32_t m_end = (m_begin + (uint32_t) m_chunk < (uint32_t) rows) ? m_begin + (uint32_t) m_chunk : (uint32_t) rows;
    for (uint32_t m0 = m_begin; m0 < m_end; m0 += 32u) {
        const uint32_t nm = (rows - (int) m0 < 32) ? (uint32_t) (rows - (int) m0) : 32u;
        const uint32_t r_in = m0 + (a_row < nm ? a_row : 0u);
        const float* xp_a = xrot + (size_t) r_in * k_dim;
        float acc[2][2][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.0f;

        for (uint32_t tk = 0u; tk < k_tiles; tk += 2u) {
            const float4 v0 = *reinterpret_cast<const float4*>(xp_a + (size_t) tk * 16u + a_col);
            const float4 v1 = *reinterpret_cast<const float4*>(xp_a + (size_t) tk * 16u + a_col + 4u);
            const __nv_bfloat162 h0 = __floats2bfloat162_rn(v0.x, v0.y);
            const __nv_bfloat162 h1 = __floats2bfloat162_rn(v0.z, v0.w);
            const __nv_bfloat162 h2 = __floats2bfloat162_rn(v1.x, v1.y);
            const __nv_bfloat162 h3 = __floats2bfloat162_rn(v1.z, v1.w);
            uint4 pack_a;
            pack_a.x = *reinterpret_cast<const uint32_t*>(&h0);
            pack_a.y = *reinterpret_cast<const uint32_t*>(&h1);
            pack_a.z = *reinterpret_cast<const uint32_t*>(&h2);
            pack_a.w = *reinterpret_cast<const uint32_t*>(&h3);
            *reinterpret_cast<uint4*>(&s_a[a_row][a_col]) = pack_a;

            const uint4 q = load_row16_any(wb, 7u, (uint32_t) n_dim, (uint32_t) k_dim, tk + half, tile_n, lane);
            fitq_mma_pack::store_centered_bf16(q, 22.5f, &s_b[warp][half][rn][0]);
            __syncthreads();

#pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t k_off = ks * 16u;
                const uint32_t* sb0 = reinterpret_cast<const uint32_t*>(&s_b[warp][ks][g][0]);
                const uint32_t* sb1 = reinterpret_cast<const uint32_t*>(&s_b[warp][ks][g + 8u][0]);
                const uint32_t b0_0 = sb0[t], b0_1 = sb0[t + 4u];
                const uint32_t b1_0 = sb1[t], b1_1 = sb1[t + 4u];
#pragma unroll
                for (uint32_t mi = 0u; mi < 2u; ++mi) {
                    const uint32_t r_a0 = mi * 16u + g;
                    const uint32_t* sa0 = reinterpret_cast<const uint32_t*>(&s_a[r_a0][k_off]);
                    const uint32_t* sa1 = reinterpret_cast<const uint32_t*>(&s_a[r_a0 + 8u][k_off]);
                    const uint32_t a[4] = {sa0[t], sa1[t], sa0[t + 4u], sa1[t + 4u]};
                    qmm_frag::mma(acc[mi][0], a, b0_0, b0_1);
                    qmm_frag::mma(acc[mi][1], a, b1_0, b1_1);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t mr0 = mi * 16u + g;
            const uint32_t mr1 = mr0 + 8u;
#pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                const uint32_t col0 = tile_n * 16u + ni * 8u + 2u * t;
                if (mr0 < nm) {
                    const size_t base0 = ((size_t) (m0 + mr0) * out_mul + which) * n_dim + col0;
                    part[base0] = acc[mi][ni][0];
                    part[base0 + 1u] = acc[mi][ni][1];
                }
                if (mr1 < nm) {
                    const size_t base1 = ((size_t) (m0 + mr1) * out_mul + which) * n_dim + col0;
                    part[base1] = acc[mi][ni][2];
                    part[base1 + 1u] = acc[mi][ni][3];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128)
fitq_prompt_gu_epi_kernel(const float* __restrict__ part, float* __restrict__ act, const float* __restrict__ gate_s,
                          const float* __restrict__ up_s, const uint32_t* __restrict__ gate_os,
                          const uint32_t* __restrict__ up_os, const uint32_t* __restrict__ dn_sign, int rows, int inter,
                          float unit, float limit) {
    using namespace ::ling_fitq2;
    const uint32_t r = blockIdx.y, first = blockIdx.x * 128u, tid = threadIdx.x;
    if ((int) r >= rows || (int) first >= inter) return;
    const uint32_t row = first + tid;
    const float* pg = part + ((size_t) r * 2u) * inter;
    const float* pu = pg + inter;
    const float sg = gate_s[row], su = up_s[row];
    const uint32_t sgn_g = sign_bit(gate_os, row), sgn_u = sign_bit(up_os, row), sgn_d = sign_bit(dn_sign, row);
    const float inv128 = inv_sqrt_pow2(128u);
    __shared__ float sm[128];
    float vg = scale_row(pg[row], 7u, unit, sg);
    float vu = scale_row(pu[row], 7u, unit, su);
    vg = apply_sign(fwht128(vg, sm, tid) * inv128, sgn_g);
    __syncthreads();
    vu = apply_sign(fwht128(vu, sm, tid) * inv128, sgn_u);
    __syncthreads();
    const float gv = rbf(vg);
    float uv = rbf(vu);
    const float ex = expf(-fabsf(gv));
    float silu = rbf((gv < 0.0f ? gv * ex : gv) / (1.0f + ex));
    if (limit > 0.0f) {
        if (silu > limit) silu = limit;
        if (uv > limit) uv = limit;
        else if (uv < -limit) uv = -limit;
    }
    const float act_bf = rbf(__fmul_rn(silu, uv));
    act[(size_t) r * inter + row] = fwht128(apply_sign(act_bf, sgn_d), sm, tid) * inv128;
}

__global__ void __launch_bounds__(128)
fitq_prompt_dn_epi_kernel(const float* __restrict__ part, const float* __restrict__ down_s,
                          const uint32_t* __restrict__ down_os, float* __restrict__ out, int rows, int n_embd,
                          int out_ld, float unit) {
    using namespace ::ling_fitq2;
    const uint32_t r = blockIdx.y, first = blockIdx.x * 128u, tid = threadIdx.x;
    if ((int) r >= rows || (int) first >= n_embd) return;
    const uint32_t col = first + tid;
    const float inv128 = inv_sqrt_pow2(128u);
    __shared__ float sm[128];
    float v = scale_row(part[(size_t) r * n_embd + col], 7u, unit, down_s[col]);
    v = apply_sign(fwht128(v, sm, tid) * inv128, sign_bit(down_os, col));
    out[(size_t) r * out_ld + col] = __bfloat162float(__float2bfloat16_rn(v));
}

struct PromptScratch {
    int max_rows = 0, k = 0, nff = 0;
    float *xrot = nullptr, *pg = nullptr, *act = nullptr, *pd = nullptr;
};
std::map<int, PromptScratch> g_prompt_scratch;

struct MoeScratch {
    int max_k = 0, max_embd = 0, max_ff = 0;
    float* xrot = nullptr;
    float* part_gu = nullptr;
    float* act_rot = nullptr;
    float* part_dn = nullptr;
};

std::map<int, MoeScratch> g_moe_scratch;

void free_moe_scratch(MoeScratch& sc) {
    if (sc.xrot != nullptr) cudaFree(sc.xrot);
    if (sc.part_gu != nullptr) cudaFree(sc.part_gu);
    if (sc.act_rot != nullptr) cudaFree(sc.act_rot);
    if (sc.part_dn != nullptr) cudaFree(sc.part_dn);
    sc = MoeScratch{};
}

MoeScratch* moe_scratch_for(int dev) {
    auto it = g_moe_scratch.find(dev);
    return it == g_moe_scratch.end() ? nullptr : &it->second;
}

}  // namespace

bool prepare(int max_rows, int max_k, int max_n) {
    if (max_rows <= 0 || max_k <= 0 || max_n <= 0) return false;
    const int dev = cur_device();
    std::lock_guard<std::mutex> lk(g_mu);
    Scratch& sc = g_scratch[dev];
    if (sc.max_rows >= max_rows && sc.max_k >= max_k && sc.max_n >= max_n) return true;
    const int rows = sc.max_rows > 0 ? sc.max_rows : max_rows;
    const int k = sc.max_k > 0 ? sc.max_k : max_k;
    const int n = sc.max_n > 0 ? sc.max_n : max_n;
    const int r2 = rows < max_rows ? max_rows : rows;
    const int k2 = k < max_k ? max_k : k;
    const int n2 = n < max_n ? max_n : n;
    float* xr = nullptr;
    float* pt = nullptr;
    if (cudaMalloc((void**) &xr, (size_t) r2 * (size_t) k2 * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &pt, (size_t) r2 * (size_t) n2 * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        if (xr != nullptr) cudaFree(xr);
        if (pt != nullptr) cudaFree(pt);
        return false;
    }
    if (sc.xrot != nullptr) cudaFree(sc.xrot);
    if (sc.part != nullptr) cudaFree(sc.part);
    sc.max_rows = r2;
    sc.max_k = k2;
    sc.max_n = n2;
    sc.xrot = xr;
    sc.part = pt;
    return true;
}

bool dense_run(const DenseWeight& w, const void* x, int ldx, int rows, float* y, int ldy, float alpha,
               const float* bias, Input src, cudaStream_t s) {
    if (rows <= 0 || w.n <= 0 || w.k <= 0 || w.n % 128 != 0 || w.k % 128 != 0) return false;
    if (w.code < 0 || w.code > 15 || !power2_le512(w.rot_in) || !power2_le512(w.rot_out)) return false;
    if (w.rot_in <= 0 || w.rot_out <= 0 || w.k % w.rot_in != 0 || w.n % w.rot_out != 0) return false;
    if ((w.rot_in > 1 && w.sign_in == nullptr) || (w.rot_out > 1 && w.out_signs == nullptr)) return false;
    if (w.w == nullptr || w.s_row == nullptr || x == nullptr || y == nullptr) return false;
    if (ldx < w.k || ldy < w.n) return false;
    const int dev = cur_device();
    Scratch* sc = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_scratch.find(dev);
        if (it != g_scratch.end() && it->second.max_rows > 0) sc = &it->second;
    }
    if (sc == nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (s != nullptr && cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            std::fprintf(stderr, "fitq dense: scratch was not prepared before graph capture\n");
            return false;
        }
        sc = get_scratch(dev, 256, w.k, w.n);
        if (sc == nullptr) return false;
    } else if (sc->max_k < w.k || sc->max_n < w.n || sc->max_rows <= 0) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (s != nullptr && cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            std::fprintf(stderr, "fitq dense: scratch for k %d n %d was not prepared before graph capture\n",
                         w.k, w.n);
            return false;
        }
        sc = get_scratch(dev, 256, w.k, w.n);
        if (sc == nullptr) return false;
    }
    const size_t elem = src == Input::F32 ? 4u : 2u;
    const int blk_n = w.rot_out > 128 ? w.rot_out : 128;
    bool ok = true;
    for (int r0 = 0; r0 < rows && ok; r0 += sc->max_rows) {
        const int rn = rows - r0 < sc->max_rows ? rows - r0 : sc->max_rows;
        const void* xin = (const uint8_t*) x + (size_t) r0 * (size_t) ldx * elem;
        float* yout = y + (size_t) r0 * (size_t) ldy;
        const dim3 g_rot(w.rot_in > 1 ? cdiv_i(w.k, w.rot_in) : cdiv_i(w.k, 128), (unsigned) rn);
        if (src == Input::F32)
            fitq_dense_rot_in_kernel<0><<<g_rot, 128, 0, s>>>(xin, w.sign_in, sc->xrot, rn, w.k, ldx, w.rot_in);
        else if (src == Input::BF16)
            fitq_dense_rot_in_kernel<1><<<g_rot, 128, 0, s>>>(xin, w.sign_in, sc->xrot, rn, w.k, ldx, w.rot_in);
        else
            fitq_dense_rot_in_kernel<2><<<g_rot, 128, 0, s>>>(xin, w.sign_in, sc->xrot, rn, w.k, ldx, w.rot_in);
        const bool mma = rn > 6 && (w.code == 10 || w.code == 14 || w.code == 15) && w.n % 64 == 0 && w.k % 32 == 0;
        if (mma) {
            const dim3 g_mma((unsigned) (w.n / 64), (unsigned) cdiv_i(rn, 32));
            fitq_dense_mma_kernel<<<g_mma, 128, 0, s>>>(w.w, sc->xrot, sc->part, rn, w.n, w.k, w.code);
        } else {
            const dim3 g_st((unsigned) (w.n / 32), (unsigned) cdiv_i(rn, 6));
            if (w.code == 10)
                fitq_dense_fq4_kernel<<<g_st, 256, 0, s>>>(w.w, sc->xrot, sc->part, rn, w.n, w.k, w.code);
            else if (w.code == 14)
                fitq_dense_fq6_kernel<<<g_st, 256, 0, s>>>(w.w, sc->xrot, sc->part, rn, w.n, w.k, w.code);
            else
                fitq_dense_any_kernel<<<g_st, 256, 0, s>>>(w.w, sc->xrot, sc->part, rn, w.n, w.k, w.code);
        }
        const dim3 g_epi((unsigned) (w.n / blk_n), (unsigned) rn);
        fitq_dense_epilogue_kernel<<<g_epi, 128, 0, s>>>(sc->part, w.s_row, w.out_signs, yout, rn, w.n, w.code,
                                                         w.unit, w.rot_out, blk_n, ldy, alpha, bias);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "fitq dense (%s): %s\n", "dense_run", cudaGetErrorString(e));
            ok = false;
        }
    }
    return ok;
}

bool prepare_moe(int max_k, int max_n_embd, int max_n_ff) {
    if (max_k <= 0 || max_n_embd <= 0 || max_n_ff <= 0) return false;
    const int dev = cur_device();
    std::lock_guard<std::mutex> lk(g_mu);
    MoeScratch& sc = g_moe_scratch[dev];
    if (sc.max_k >= max_k && sc.max_embd >= max_n_embd && sc.max_ff >= max_n_ff) return true;
    const int k = std::max(sc.max_k, max_k);
    const int embd = std::max(sc.max_embd, max_n_embd);
    const int ff = std::max(sc.max_ff, max_n_ff);
    float *xr = nullptr, *pg = nullptr, *ar = nullptr, *pd = nullptr;
    if (cudaMalloc((void**) &xr, (size_t) embd * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &pg, (size_t) k * 2u * (size_t) ff * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &ar, (size_t) k * (size_t) ff * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &pd, (size_t) k * (size_t) embd * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        if (xr != nullptr) cudaFree(xr);
        if (pg != nullptr) cudaFree(pg);
        if (ar != nullptr) cudaFree(ar);
        if (pd != nullptr) cudaFree(pd);
        return false;
    }
    free_moe_scratch(sc);
    sc.max_k = k;
    sc.max_embd = embd;
    sc.max_ff = ff;
    sc.xrot = xr;
    sc.part_gu = pg;
    sc.act_rot = ar;
    sc.part_dn = pd;
    return true;
}

namespace {
bool moe_layout_ok(const MoeArgs& a) {
    if (a.k <= 0 || a.n_embd <= 0 || a.n_ff <= 0 || a.plan_ptr == nullptr || a.plan_w == nullptr) return false;
    const auto& L = a.lay;
    if (L.blob_bytes == 0 || L.w_bytes[0] == 0 || L.w_bytes[1] == 0 || L.w_bytes[2] == 0) return false;
    if (L.n[0] != a.n_ff || L.k[0] != a.n_embd || L.n[1] != a.n_ff || L.k[1] != a.n_embd ||
        L.n[2] != a.n_embd || L.k[2] != a.n_ff)
        return false;
    if (L.n[0] % 32 != 0 || L.n[2] % 32 != 0) return false;
    for (int r = 0; r < 3; ++r) {
        if (L.code[r] < 0 || L.code[r] > 15 || !power2_le512(L.rot_in[r]) || !power2_le512(L.rot_out[r]))
            return false;
        if (L.k[r] % L.rot_in[r] != 0 || L.n[r] % L.rot_out[r] != 0) return false;
        if (L.rot_in[r] > 1 && (r < 2 ? a.gu_sign_in == nullptr : a.dn_sign_in == nullptr)) return false;
        if (L.rot_out[r] > 1 && L.os_bytes[r] == 0) return false;
        if (L.w_off[r] + L.w_bytes[r] > L.blob_bytes || L.s_off[r] + L.s_bytes[r] > L.blob_bytes ||
            (L.os_bytes[r] > 0 && L.os_off[r] + L.os_bytes[r] > L.blob_bytes))
            return false;
    }
    return true;
}
}  // namespace

bool moe_gate_up(const MoeArgs& a, const float* x, cudaStream_t s) {
    if (!moe_layout_ok(a) || x == nullptr) return false;
    const auto& L = a.lay;
    const int ep_gu = std::max(128, std::max(L.rot_out[0], std::max(L.rot_out[1], L.rot_in[2])));
    if (ep_gu > 512 || L.n[0] % ep_gu != 0) {
        std::fprintf(stderr, "fitq moe gate/up: bad epilogue block %d for n_ff %d\n", ep_gu, L.n[0]);
        return false;
    }
    const int dev = cur_device();
    std::lock_guard<std::mutex> lk(g_mu);
    MoeScratch* sc = moe_scratch_for(dev);
    if (sc == nullptr || sc->max_k < a.k || sc->max_embd < a.n_embd || sc->max_ff < a.n_ff) {
        std::fprintf(stderr, "fitq moe gate/up: scratch was not prepared (k %d embd %d ff %d)\n", a.k, a.n_embd,
                     a.n_ff);
        return false;
    }
    const dim3 g_rot((unsigned) (L.rot_in[0] > 1 ? cdiv_i(a.n_embd, L.rot_in[0]) : cdiv_i(a.n_embd, 128)), 1);
    fitq_dense_rot_in_kernel<0><<<g_rot, 128, 0, s>>>(x, a.gu_sign_in, sc->xrot, 1, a.n_embd, a.n_embd,
                                                     L.rot_in[0]);
    const dim3 g_gu((unsigned) (a.n_ff / 32), (unsigned) a.k, 2u);
    if (L.code[0] == 7 && L.code[1] == 7)
        fitq_moe_gu_kernel<7><<<g_gu, 256, 0, s>>>(sc->xrot, a.plan_ptr, sc->part_gu, a.k, a.n_ff, a.n_embd,
                                                   L.w_off[0], L.w_off[1], L.code[0], L.code[1]);
    else
        fitq_moe_gu_kernel<0><<<g_gu, 256, 0, s>>>(sc->xrot, a.plan_ptr, sc->part_gu, a.k, a.n_ff, a.n_embd,
                                                   L.w_off[0], L.w_off[1], L.code[0], L.code[1]);
    const dim3 g_epi((unsigned) (a.n_ff / ep_gu), (unsigned) a.k);
    fitq_moe_gu_epilogue_kernel<<<g_epi, 128, 0, s>>>(sc->part_gu, a.plan_ptr, sc->act_rot, a.dn_sign_in, a.k,
                                                      a.n_ff, ep_gu, a.limit, L.s_off[0], L.os_off[0], L.s_off[1],
                                                      L.os_off[1], L.code[0], L.code[1], L.unit[0], L.unit[1],
                                                      L.rot_out[0], L.rot_out[1], L.rot_in[2]);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fitq moe gate/up: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

bool moe_down(const MoeArgs& a, const float* sh_out, float* out, cudaStream_t s) {
    if (!moe_layout_ok(a) || out == nullptr) return false;
    const auto& L = a.lay;
    const int ep_dn = std::max(128, L.rot_out[2]);
    if (ep_dn > 512 || L.n[2] % ep_dn != 0) {
        std::fprintf(stderr, "fitq moe down: bad epilogue block %d for n_embd %d\n", ep_dn, L.n[2]);
        return false;
    }
    const int dev = cur_device();
    std::lock_guard<std::mutex> lk(g_mu);
    MoeScratch* sc = moe_scratch_for(dev);
    if (sc == nullptr || sc->max_k < a.k || sc->max_embd < a.n_embd || sc->max_ff < a.n_ff) {
        std::fprintf(stderr, "fitq moe down: scratch was not prepared (k %d embd %d ff %d)\n", a.k, a.n_embd,
                     a.n_ff);
        return false;
    }
    const dim3 g_dn((unsigned) (a.n_embd / 32), (unsigned) a.k);
    if (L.code[2] == 7)
        fitq_moe_dn_kernel<7><<<g_dn, 256, 0, s>>>(sc->act_rot, a.plan_ptr, sc->part_dn, a.k, a.n_embd, a.n_ff,
                                                   L.w_off[2], L.code[2]);
    else
        fitq_moe_dn_kernel<0><<<g_dn, 256, 0, s>>>(sc->act_rot, a.plan_ptr, sc->part_dn, a.k, a.n_embd, a.n_ff,
                                                   L.w_off[2], L.code[2]);
    const dim3 g_epi((unsigned) (a.n_embd / ep_dn), (unsigned) a.k);
    fitq_moe_dn_epilogue_kernel<true><<<g_epi, 128, 0, s>>>(sc->part_dn, a.plan_ptr, a.k, a.n_embd, ep_dn,
                                                            L.s_off[2], L.os_off[2], L.code[2], L.unit[2],
                                                            L.rot_out[2]);
    const dim3 g_comb((unsigned) cdiv_i(a.n_embd, 256), 1u);
    fitq_moe_combine_kernel<<<g_comb, 256, 0, s>>>(sc->part_dn, a.plan_ptr, a.plan_w, sh_out, out, a.k, a.n_embd);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fitq moe down: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
}

bool prompt_expert(const float* x_tokens, int x_stride, const int* row_tok, int rows, const PromptExpert& e, float* out,
                   int out_ld, cudaStream_t s) {
    if (x_tokens == nullptr || row_tok == nullptr || out == nullptr || rows <= 0 || e.n_embd <= 0 || e.n_ff <= 0)
        return false;
    if (e.n_embd % 128 != 0 || e.n_ff % 128 != 0 || x_stride < e.n_embd || out_ld < e.n_embd) return false;
    if (e.w[0] == nullptr || e.w[1] == nullptr || e.w[2] == nullptr || e.s[0] == nullptr || e.s[1] == nullptr ||
        e.s[2] == nullptr || e.os[0] == nullptr || e.os[1] == nullptr || e.os[2] == nullptr ||
        e.gu_sign_in == nullptr || e.dn_sign_in == nullptr)
        return false;
    constexpr int kPromptRows = 512;
    const int dev = cur_device();
    PromptScratch* sc = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        PromptScratch& p = g_prompt_scratch[dev];
        if (p.max_rows < kPromptRows || p.k < e.n_embd || p.nff < e.n_ff) {
            float *xr = nullptr, *pg = nullptr, *ac = nullptr, *pd = nullptr;
            if (cudaMalloc((void**) &xr, (size_t) kPromptRows * (size_t) e.n_embd * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**) &pg, (size_t) kPromptRows * 2u * (size_t) e.n_ff * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**) &ac, (size_t) kPromptRows * (size_t) e.n_ff * sizeof(float)) != cudaSuccess ||
                cudaMalloc((void**) &pd, (size_t) kPromptRows * (size_t) e.n_embd * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                if (xr) cudaFree(xr);
                if (pg) cudaFree(pg);
                if (ac) cudaFree(ac);
                if (pd) cudaFree(pd);
                return false;
            }
            if (p.xrot) cudaFree(p.xrot);
            if (p.pg) cudaFree(p.pg);
            if (p.act) cudaFree(p.act);
            if (p.pd) cudaFree(p.pd);
            p.xrot = xr;
            p.pg = pg;
            p.act = ac;
            p.pd = pd;
            p.max_rows = kPromptRows;
            p.k = e.n_embd;
            p.nff = e.n_ff;
        }
        sc = &p;
    }
    const int E = e.n_embd, I = e.n_ff;
    static const int m_chunk = [] {
        const char* v = getenv("STRATA_FITQ_PROMPT_M");
        const int m = v != nullptr ? std::atoi(v) : 32;
        return m == 16 || m == 32 || m == 64 || m == 128 ? m : 32;
    }();
    for (int r0 = 0; r0 < rows; r0 += kPromptRows) {
        const int slice = std::min(kPromptRows, rows - r0);
        fitq_prompt_rot_gather_kernel<<<dim3((unsigned) (E / 128), (unsigned) slice), 128, 0, s>>>(
            x_tokens, x_stride, row_tok + r0, e.gu_sign_in, sc->xrot, slice, E);
        if (cudaGetLastError() != cudaSuccess) return false;
        fitq_prompt_mma_kernel<<<dim3((unsigned) (I / 64), (unsigned) cdiv_i(slice, m_chunk), 2u), 128, 0, s>>>(
            sc->xrot, e.w[0], e.w[1], sc->pg, slice, E, I, 2, m_chunk);
        if (cudaGetLastError() != cudaSuccess) return false;
        fitq_prompt_gu_epi_kernel<<<dim3((unsigned) (I / 128), (unsigned) slice), 128, 0, s>>>(
            sc->pg, sc->act, e.s[0], e.s[1], e.os[0], e.os[1], e.dn_sign_in, slice, I, e.unit[0], e.limit);
        if (cudaGetLastError() != cudaSuccess) return false;
        fitq_prompt_mma_kernel<<<dim3((unsigned) (E / 64), (unsigned) cdiv_i(slice, m_chunk), 1u), 128, 0, s>>>(
            sc->act, e.w[2], e.w[2], sc->pd, slice, I, E, 1, m_chunk);
        if (cudaGetLastError() != cudaSuccess) return false;
        fitq_prompt_dn_epi_kernel<<<dim3((unsigned) (E / 128), (unsigned) slice), 128, 0, s>>>(
            sc->pd, e.s[2], e.os[2], out + (size_t) r0 * (size_t) out_ld, slice, E, out_ld, e.unit[2]);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

}  // namespace strata::kernels::fitq

#else  // STRATA_USE_HIP (no FITQ dense kernels in the AMD build yet)

namespace strata::kernels::fitq {
bool prepare(int, int, int) { return true; }
bool dense_run(const DenseWeight&, const void*, int, int, float*, int, float, const float*, Input, cudaStream_t) {
    return false;
}
bool prepare_moe(int, int, int) { return false; }
bool moe_gate_up(const MoeArgs&, const float*, cudaStream_t) { return false; }
bool moe_down(const MoeArgs&, const float*, float*, cudaStream_t) { return false; }
bool prompt_expert(const float*, int, const int*, int, const PromptExpert&, float*, int, cudaStream_t) { return false; }
}  // namespace strata::kernels::fitq

#endif  // STRATA_USE_HIP
