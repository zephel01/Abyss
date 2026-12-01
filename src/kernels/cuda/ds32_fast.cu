// src/kernels/cuda/ds32_fast.cu - see include/strata/kernels/ds32_fast.hpp.
#include "strata/kernels/ds32_fast.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdio>

namespace strata::kernels::ds32 {
namespace {

std::atomic<int> g_errors{0};
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "ds32_fast %s: %s\n", what, cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// a block's sum (blockDim.x a multiple of 32); every thread gets it, in a fixed order
__device__ __forceinline__ float block_sum(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    float t = 0.0f;
    if (warp == 0) {
        t = lane < nw ? sred[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sred[0] = t;
    }
    __syncthreads();
    t = sred[0];
    __syncthreads();
    return t;
}

// a block a head and 8 output dims, a warp a dim: the 512-long dot in float4s
__global__ void mla_out_kernel(const float* __restrict__ ctx, const float* __restrict__ v_b, float* __restrict__ o) {
    const int h = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v = blockIdx.y * 8 + warp;
    const float4* w = reinterpret_cast<const float4*>(v_b + ((size_t) h * kV + v) * kLat);
    const float4* x = reinterpret_cast<const float4*>(ctx + (size_t) h * kLat);
    float d = 0.0f;
#pragma unroll
    for (int i = 0; i < kLat / 128; ++i) {
        const float4 a = w[lane + 32 * i], b = x[lane + 32 * i];
        d += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    d = warp_sum(d);
    if (lane == 0) o[(size_t) h * kV + v] = d;
}

// block 0: the key (kIdxKey threads); blocks 1..: a query head each
__global__ void idx_prep_kernel(float* iq, const float* __restrict__ kraw, const float* __restrict__ nw,
                                const float* __restrict__ nb, float eps, const float2* __restrict__ cs,
                                uint16_t* __restrict__ row) {
    __shared__ float sred[32];
    __shared__ float kn[kIdxKey];
    const int tid = threadIdx.x, half = kRot / 2;
    if (blockIdx.x == 0) {
        const float x = kraw[tid];
        const float mean = block_sum(x, sred) / (float) kIdxKey;
        const float d = x - mean;
        const float var = block_sum(d * d, sred) / (float) kIdxKey;
        kn[tid] = d * rsqrtf(var + eps) * nw[tid] + nb[tid];
        __syncthreads();
        float v = kn[tid];
        if (tid < half) {
            const float2 c = cs[tid];
            v = kn[tid] * c.x - kn[tid + half] * c.y;
        } else if (tid < kRot) {
            const float2 c = cs[tid - half];
            v = kn[tid] * c.x + kn[tid - half] * c.y;
        }
        row[tid] = __half_as_ushort(__float2half(v));
        return;
    }
    if (tid >= half) return;
    float* q = iq + (size_t) (blockIdx.x - 1) * kIdxKey;
    const float2 c = cs[tid];
    const float x0 = q[tid], x1 = q[tid + half];
    q[tid] = x0 * c.x - x1 * c.y;
    q[tid + half] = x1 * c.x + x0 * c.y;
}

}  // namespace

void mla_out(const float* ctx, const float* v_b, int n_head, float* o, cudaStream_t s) {
    mla_out_kernel<<<dim3(n_head, kV / 8), 256, 0, s>>>(ctx, v_b, o);
    check("mla_out");
}

void idx_prep(float* iq, int n_heads, const float* kraw, const float* w, const float* b, float eps, const float2* cs,
              uint16_t* key_row, cudaStream_t s) {
    idx_prep_kernel<<<1 + (iq != nullptr ? n_heads : 0), kIdxKey, 0, s>>>(iq, kraw, w, b, eps, cs, key_row);
    check("idx_prep");
}

int launch_errors() { return g_errors.load(); }

}  // namespace strata::kernels::ds32
