// src/kernels/cuda/ling_fitq2_dense.cu - FITQ 2.0 dense inference for Ling-3.3-flash on CUDA.
//
// Ported from TensorFold (cantkow/TensorFold, branch feat/ling33-dense4-cuda, commit f829d19):
//   zig/kernels/cuda/ling_fitq2_dense.cuh, ling_fitq2_codes.cuh, common/qmm_frag.cuh
// TensorFold is Apache-2.0; the FITQ 2.0 format is CC BY 4.0 (codec Apache-2.0, Morrowmake).
// TensorFold's device tables, decoders and FWHT are kept in ling_fitq2_codes.cuh as-is.  This file keeps
// the same rot_in -> stage1/MMA -> epilogue arithmetic, adding a BF16-rounded FP32/FP16 source load and
// an FP32 output with TF's BF16 rounding so Abyss's existing float buffers need no conversion pass.
#include "strata/kernels/ling_fitq2_dense.hpp"

#if !defined(STRATA_USE_HIP)

#include "ling_fitq2_codes.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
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

}  // namespace strata::kernels::fitq

#else  // STRATA_USE_HIP (no FITQ dense kernels in the AMD build yet)

namespace strata::kernels::fitq {
bool prepare(int, int, int) { return true; }
bool dense_run(const DenseWeight&, const void*, int, int, float*, int, float, const float*, Input, cudaStream_t) {
    return false;
}
}  // namespace strata::kernels::fitq

#endif  // STRATA_USE_HIP
