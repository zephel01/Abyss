// src/kernels/cuda/muse_fast.cu - see include/strata/kernels/muse_fast.hpp.
#include "strata/kernels/muse_fast.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdio>

namespace strata::kernels::muse {
namespace {

std::atomic<int> g_errors{0};
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g_errors.fetch_add(1);
        std::fprintf(stderr, "muse_fast %s: %s\n", what, cudaGetErrorString(e));
    }
}

constexpr int kThreads = 1024;

// block t: row t.  The sum of squares as a thread's strided partials, the warps' sums, then the 32 warp sums in order
__global__ void __launch_bounds__(kThreads) norm_rows_kernel(float* __restrict__ y, const float* __restrict__ w,
                                                             float eps, int n) {
    __shared__ float sred[kThreads / 32];
    float* r = y + (size_t) blockIdx.x * n;
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < n; i += kThreads) ss += r[i] * r[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) sred[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) tot += sred[i];
    const float inv = rsqrtf(tot / (float) n + eps);
    for (int i = tid; i < n; i += kThreads) r[i] = w != nullptr ? r[i] * inv * w[i] : r[i] * inv;
}

__global__ void sigmoid_gate_kernel(float* __restrict__ o, const float* __restrict__ g, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    o[i] *= 1.0f / (1.0f + expf(-g[i]));
}

}  // namespace

void norm_rows(float* y, const float* w, float eps, int T, int n, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    norm_rows_kernel<<<T, kThreads, 0, s>>>(y, w, eps, n);
    check("norm_rows");
}

void sigmoid_gate(float* o, const float* g, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    sigmoid_gate_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(o, g, n);
    check("sigmoid_gate");
}

int launch_errors() { return g_errors.load(); }

// strata/kernels/module_warm.hpp: this file's module loaded now (CUDA's lazy loading: else at its first launch)
void warm_module() {
#if !defined(__HIPCC__)
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, norm_rows_kernel) != cudaSuccess) cudaGetLastError();
#endif
}

}  // namespace strata::kernels::muse
