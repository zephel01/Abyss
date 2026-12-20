// src/kernels/cuda/nemotron_fast.cu - see include/strata/kernels/nemotron_fast.hpp.
#include "strata/kernels/nemotron_fast.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>

namespace strata::kernels::nh {
namespace {
std::atomic<int> g_errors{0};
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "nemotron_fast %s: %s\n", what, cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
// (ggml_compute_softplus_f32)
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }

// a thread a (row, channel): the window's taps from the state (the rows before x's first) or x
__global__ void conv_silu_rows_kernel(const float* __restrict__ x, int ldx, const float* __restrict__ state,
                                      const float* __restrict__ w, const float* __restrict__ b, int C, int d_conv,
                                      int T, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    const int h = d_conv - 1;
    float sum = 0.0f;
    for (int k = 0; k < d_conv; ++k) {
        const int j = t + k;   // (the row in [state | x])
        const float v = j < h ? state[(size_t) c * h + j] : x[(size_t) (j - h) * ldx + c];
        sum += v * w[(size_t) c * d_conv + k];
    }
    if (b != nullptr) sum += b[c];
    out[(size_t) t * C + c] = silu(sum);
}

// a thread a channel: its last d_conv - 1 inputs, read whole before any is written
__global__ void conv_state_rows_kernel(const float* __restrict__ x, int ldx, int C, int d_conv, int T, float* state) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int h = d_conv - 1;
    float v[kMaxConv];
    for (int k = 0; k < h; ++k) {
        const int j = T + k;
        v[k] = j < h ? state[(size_t) c * h + j] : x[(size_t) (j - h) * ldx + c];
    }
    for (int k = 0; k < h; ++k) state[(size_t) c * h + k] = v[k];
}

// a thread a value i of the inner width (head i / hd, group head / (heads / groups)): its kState states in order, a
// row after another.  state [kState][inner]: a warp's lanes read neighbours
__global__ void scan_rows_kernel(const float* __restrict__ xbc, int C, const float* __restrict__ z,
                                 const float* __restrict__ dt, int ldz, const float* __restrict__ dt_bias,
                                 const float* __restrict__ A, const float* __restrict__ D, int inner, int heads,
                                 int groups, int T, float* __restrict__ state, float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= inner) return;
    const int h = i / (inner / heads), g = h / (heads / groups);
    const float a = A[h], d = D[h], db = dt_bias[h];
    for (int t = 0; t < T; ++t) {
        const float* row = xbc + (size_t) t * C;
        const float* Bg = row + inner + (size_t) g * kState;
        const float* Cg = row + inner + (size_t) (groups + g) * kState;
        const float dsp = softplus(dt[(size_t) t * ldz + h] + db);
        const float dA = expf(dsp * a);
        const float xv = row[i], xdt = xv * dsp;
        float sum = 0.0f;
#pragma unroll 8
        for (int c = 0; c < kState; ++c) {
            float* sp = state + (size_t) c * inner + i;
            const float v = __fmaf_rn(*sp, dA, Bg[c] * xdt);
            *sp = v;
            sum = __fmaf_rn(v, Cg[c], sum);
        }
        y[(size_t) t * inner + i] = (sum + xv * d) * silu(z[(size_t) t * ldz + i]);
    }
}

// a block a (group, row)
__global__ void __launch_bounds__(1024) group_norm_rows_kernel(const float* y, const float* __restrict__ w, float eps,
                                                               int inner, int gs, float* out) {
    __shared__ float sred[32];
    const int g = blockIdx.x, t = blockIdx.y;
    const size_t base = (size_t) t * inner + (size_t) g * gs;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < gs; i += blockDim.x) ss += y[base + i] * y[base + i];
    ss = warp_sum(ss);
    if (lane == 0) sred[warp] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < nw; ++k) tot += sred[k];
    const float inv = rsqrtf(tot / (float) gs + eps);
    for (int i = threadIdx.x; i < gs; i += blockDim.x) out[base + i] = y[base + i] * inv * w[(size_t) g * gs + i];
}

__global__ void relu2_kernel(const float* in, float* out, int n) {   // (in place allowed)
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = fmaxf(in[i], 0.0f);
    out[i] = t * t;
}
}  // namespace

void conv_silu_rows(const float* x, int ldx, const float* state, const float* w, const float* b, int C, int d_conv,
                    int T, float* out, cudaStream_t s) {
    if (T <= 0) return;
    conv_silu_rows_kernel<<<dim3((unsigned) ((C + 255) / 256), (unsigned) T), 256, 0, s>>>(x, ldx, state, w, b, C,
                                                                                         d_conv, T, out);
    check("conv_silu_rows");
}

void conv_state_rows(const float* x, int ldx, int C, int d_conv, int T, float* state, cudaStream_t s) {
    if (T <= 0 || d_conv < 2 || d_conv > kMaxConv) return;
    conv_state_rows_kernel<<<(C + 255) / 256, 256, 0, s>>>(x, ldx, C, d_conv, T, state);
    check("conv_state_rows");
}

void scan_rows(const float* xbc, int C, const float* z, const float* dt, int ldz, const float* dt_bias, const float* A,
               const float* D, int inner, int heads, int groups, int T, float* state, float* y, cudaStream_t s) {
    if (T <= 0) return;
    scan_rows_kernel<<<(inner + 127) / 128, 128, 0, s>>>(xbc, C, z, dt, ldz, dt_bias, A, D, inner, heads, groups, T,
                                                         state, y);
    check("scan_rows");
}

void group_norm_rows(const float* y, const float* w, float eps, int inner, int groups, int T, float* out,
                     cudaStream_t s) {
    if (T <= 0) return;
    const int gs = inner / groups;
    const int bd = gs >= 1024 ? 1024 : ((gs + 31) / 32) * 32;
    group_norm_rows_kernel<<<dim3((unsigned) groups, (unsigned) T), bd, 0, s>>>(y, w, eps, inner, gs, out);
    check("group_norm_rows");
}

void relu2(const float* in, float* out, int n, cudaStream_t s) {
    relu2_kernel<<<(n + 255) / 256, 256, 0, s>>>(in, out, n);
    check("relu2");
}

int launch_errors() { return g_errors.load(); }

}  // namespace strata::kernels::nh
