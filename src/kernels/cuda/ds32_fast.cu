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

// value i of a key whose first kRot dims are roped: pairs (j, j + kRot / 2), or (2j, 2j + 1) interleaved
__device__ __forceinline__ float roped(const float* k, const float2* cs, int i, int interleave) {
    if (i >= kRot) return k[i];
    if (interleave) {
        const float2 c = cs[i >> 1];
        return (i & 1) == 0 ? k[i] * c.x - k[i + 1] * c.y : k[i] * c.x + k[i - 1] * c.y;
    }
    const int half = kRot / 2;
    const float2 c = cs[i < half ? i : i - half];
    return i < half ? k[i] * c.x - k[i + half] * c.y : k[i] * c.x + k[i - half] * c.y;
}

// block 0: the key (kIdxKey threads); blocks 1..: a query head each
__global__ void idx_prep_kernel(float* iq, const float* __restrict__ kraw, const float* __restrict__ nw,
                                const float* __restrict__ nb, float eps, const float2* __restrict__ cs,
                                uint16_t* __restrict__ row, int interleave) {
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
        row[tid] = __half_as_ushort(__float2half(roped(kn, cs, tid, interleave)));
        return;
    }
    if (tid >= half) return;
    float* q = iq + (size_t) (blockIdx.x - 1) * kIdxKey;
    const float2 c = cs[tid];
    const int i0 = interleave ? 2 * tid : tid, i1 = interleave ? 2 * tid + 1 : tid + half;
    const float x0 = q[i0], x1 = q[i1];
    q[i0] = x0 * c.x - x1 * c.y;
    q[i1] = x1 * c.x + x0 * c.y;
}

// a row a block (kIdxKey threads): idx_prep_kernel's block 0 with the row's own table
__global__ void idx_keys_rows_kernel(const float* __restrict__ kraw, const float* __restrict__ nw,
                                     const float* __restrict__ nb, float eps, const double* __restrict__ freq,
                                     int64_t p0, uint16_t* __restrict__ keys, int interleave) {
    __shared__ float sred[32];
    __shared__ float kn[kIdxKey];
    __shared__ float2 cs[kRot / 2];
    const int tid = threadIdx.x, half = kRot / 2;
    const size_t t = blockIdx.x;
    if (tid < half) {
        const double th = (double) (p0 + (int64_t) t) * freq[tid];
        cs[tid] = make_float2((float) cos(th), (float) sin(th));
    }
    const float x = kraw[t * kIdxKey + tid];
    const float mean = block_sum(x, sred) / (float) kIdxKey;
    const float d = x - mean;
    const float var = block_sum(d * d, sred) / (float) kIdxKey;
    kn[tid] = d * rsqrtf(var + eps) * nw[tid] + nb[tid];
    __syncthreads();
    keys[t * kIdxKey + tid] = __half_as_ushort(__float2half(roped(kn, cs, tid, interleave)));
}

// ---- glm-loop
// q rows [H][nope | rot] -> [H][kPack | rot] in place of the shared kernels' layout (they read a head's rope part
// alone), the nope part apart: a head and row a block
__global__ void split_q_kernel(const float* __restrict__ q, int H, int nope, float* __restrict__ qn, float* __restrict__ qr) {
    const size_t i = (size_t) blockIdx.x;   // (row * H + head)
    const float* src = q + i * (size_t) (nope + kRot);
    for (int d = threadIdx.x; d < nope; d += blockDim.x) qn[i * (size_t) nope + d] = src[d];
    if (threadIdx.x < kRot) qr[i * (size_t) (kPack + kRot) + kPack + threadIdx.x] = src[nope + threadIdx.x];
}
// y[h][r] = W[h][r] . x[h]: grid (H, n_out / 8), 8 warps, a warp a row (FP16, n_in a multiple of 64)
__global__ void head_mv_kernel(const float* __restrict__ x, const __half* __restrict__ W, int n_in, int n_out,
                               float* __restrict__ y) {
    const int h = blockIdx.x, r = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const __half2* w = reinterpret_cast<const __half2*>(W + ((size_t) h * n_out + r) * n_in);
    const float2* v = reinterpret_cast<const float2*>(x + (size_t) h * n_in);
    float d = 0.0f;
    for (int i = lane; i < n_in / 2; i += 32) {
        const float2 a = __half22float2(w[i]);
        d += a.x * v[i].x + a.y * v[i].y;
    }
    d = warp_sum(d);
    if (lane == 0) y[(size_t) h * n_out + r] = d;
}
// a query head's rope over rows, interleaved pairs (giga_fast's idx_q_rope_rows is the half-split form)
__global__ void idx_q_rope_il_kernel(float* iq, int heads, const double* __restrict__ freq, int64_t p0) {
    __shared__ float2 cs[kRot / 2];
    const int tid = threadIdx.x, half = kRot / 2;
    const size_t t = blockIdx.x;
    if (tid < half) {
        const double th = (double) (p0 + (int64_t) t) * freq[tid];
        cs[tid] = make_float2((float) cos(th), (float) sin(th));
    }
    __syncthreads();
    for (int i = tid; i < heads * half; i += blockDim.x) {
        const int h = i / half, j = i - h * half;
        float* q = iq + (t * (size_t) heads + (size_t) h) * kIdxKey + 2 * j;
        const float x0 = q[0], x1 = q[1];
        q[0] = x0 * cs[j].x - x1 * cs[j].y;
        q[1] = x1 * cs[j].x + x0 * cs[j].y;
    }
}
// the second pass' rows a prompt row attends: its first pass' positions (sel, or every one up to its own while they
// are at most k), then its window's rows in the second bank (bank + position % ring)
__global__ void loop_rows_kernel(const int* __restrict__ sel, int k, int64_t p0, int sel_row0, int win, int64_t bank,
                                 int64_t ring, int* __restrict__ out, int* __restrict__ cnt) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int64_t p = p0 + t;
    const bool pick = sel != nullptr && p + 1 > (int64_t) k;
    const int n1 = pick ? k : (int) (p + 1), n2 = (int) (p + 1 < (int64_t) win ? p + 1 : (int64_t) win);
    int* o = out + (size_t) t * (size_t) (k + win);
    const int* ps = pick ? sel + (size_t) (t - sel_row0) * (size_t) k : nullptr;
    for (int i = tid; i < n1; i += blockDim.x) o[i] = pick ? ps[i] : i;
    for (int i = tid; i < n2; i += blockDim.x) o[n1 + i] = (int) (bank + (p + 1 - n2 + i) % ring);
    if (tid == 0) cnt[t] = n1 + n2;
}
// the loop's gate: enter - R += y (y null: as it is), keep = R, beta = sigmoid(w . rms(R) + b);
// leave - R += y, R = keep + (R - keep) * beta.  a row a block
__global__ void loop_enter_kernel(float* R, int ldr, const float* __restrict__ y, const float* __restrict__ w,
                                  const float* __restrict__ b, float eps, int n, float* keep, int ldk,
                                  float* beta, int ldb) {
    __shared__ float sred[32];
    const size_t t = blockIdx.x;
    float* r = R + t * (size_t) ldr;
    float ss = 0.0f, d = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = y != nullptr ? r[i] + y[t * (size_t) n + i] : r[i];
        r[i] = v;
        keep[t * (size_t) ldk + i] = v;
        ss += v * v;
        d += v * w[i];
    }
    ss = block_sum(ss, sred);
    d = block_sum(d, sred);
    if (threadIdx.x == 0) beta[t * (size_t) ldb] = 1.0f / (1.0f + expf(-(d * rsqrtf(ss / (float) n + eps) + b[0])));
}
__global__ void loop_leave_kernel(float* R, int ldr, const float* __restrict__ y, int n, const float* keep, int ldk,
                                  const float* beta, int ldb) {
    const size_t t = blockIdx.x;
    float* r = R + t * (size_t) ldr;
    const float a = beta[t * (size_t) ldb];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float c = keep[t * (size_t) ldk + i];
        r[i] = c + (r[i] + y[t * (size_t) n + i] - c) * a;
    }
}

// a row a block (kLat threads)
__global__ void lat_rows_kernel(const float* __restrict__ kv, int kv_ld, const float* __restrict__ w, float eps,
                                float* __restrict__ lat) {
    __shared__ float sred[32];
    const int tid = threadIdx.x;
    const size_t t = blockIdx.x;
    const float x = kv[t * (size_t) kv_ld + tid];
    const float ss = block_sum(x * x, sred);
    lat[t * kLat + tid] = x * rsqrtf(ss / (float) kLat + eps) * w[tid];
}

}  // namespace

void idx_keys_rows(const float* kraw, const float* w, const float* b, float eps, const double* freq, int64_t p0,
                   int rows, uint16_t* keys, cudaStream_t s, bool interleave) {
    if (rows < 1) return;
    idx_keys_rows_kernel<<<rows, kIdxKey, 0, s>>>(kraw, w, b, eps, freq, p0, keys, interleave ? 1 : 0);
    check("idx_keys_rows");
}

void lat_rows(const float* kv, int kv_ld, const float* w, float eps, int rows, float* lat, cudaStream_t s) {
    if (rows < 1) return;
    lat_rows_kernel<<<rows, kLat, 0, s>>>(kv, kv_ld, w, eps, lat);
    check("lat_rows");
}

void mla_out(const float* ctx, const float* v_b, int n_head, float* o, cudaStream_t s) {
    mla_out_kernel<<<dim3(n_head, kV / 8), 256, 0, s>>>(ctx, v_b, o);
    check("mla_out");
}

void idx_prep(float* iq, int n_heads, const float* kraw, const float* w, const float* b, float eps, const float2* cs,
              uint16_t* key_row, cudaStream_t s, bool interleave) {
    idx_prep_kernel<<<1 + (iq != nullptr ? n_heads : 0), kIdxKey, 0, s>>>(iq, kraw, w, b, eps, cs, key_row, interleave ? 1 : 0);
    check("idx_prep");
}

void split_q(const float* q, int rows, int n_head, int nope, float* qn, float* qr, cudaStream_t s) {
    if (rows < 1) return;
    split_q_kernel<<<rows * n_head, 64, 0, s>>>(q, n_head, nope, qn, qr);
    check("split_q");
}

void head_mv(const float* x, const uint16_t* W, int n_head, int n_in, int n_out, float* y, cudaStream_t s) {
    head_mv_kernel<<<dim3(n_head, n_out / 8), 256, 0, s>>>(x, (const __half*) W, n_in, n_out, y);
    check("head_mv");
}

void idx_q_rope_rows_il(float* iq, int n_heads, const double* freq, int64_t p0, int rows, cudaStream_t s) {
    if (rows < 1) return;
    idx_q_rope_il_kernel<<<rows, 256, 0, s>>>(iq, n_heads, freq, p0);
    check("idx_q_rope_rows_il");
}

void loop_rows(const int* sel, int k, int64_t p0, int sel_row0, int rows, int win, int64_t bank, int64_t ring, int* out,
               int* cnt, cudaStream_t s) {
    if (rows < 1) return;
    loop_rows_kernel<<<rows, 256, 0, s>>>(sel, k, p0, sel_row0, win, bank, ring, out, cnt);
    check("loop_rows");
}

void loop_enter(float* R, int ldr, const float* y, const float* w, const float* b, float eps, int n, int rows,
                float* keep, int ldk, float* beta, int ldb, cudaStream_t s) {
    if (rows < 1) return;
    loop_enter_kernel<<<rows, 256, 0, s>>>(R, ldr, y, w, b, eps, n, keep, ldk, beta, ldb);
    check("loop_enter");
}

void loop_leave(float* R, int ldr, const float* y, int n, int rows, const float* keep, int ldk, const float* beta,
                int ldb, cudaStream_t s) {
    if (rows < 1) return;
    loop_leave_kernel<<<rows, 256, 0, s>>>(R, ldr, y, n, keep, ldk, beta, ldb);
    check("loop_leave");
}

int launch_errors() { return g_errors.load(); }

}  // namespace strata::kernels::ds32
