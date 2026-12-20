// src/kernels/cuda/nemotron_fast.cu - see include/strata/kernels/nemotron_fast.hpp.
#include "strata/kernels/nemotron_fast.hpp"

#include <cuda_fp16.h>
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
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
struct Q81 {   // glm_fast.cu's block_q8_1
    __half2 ds;
    int8_t qs[32];
};
// glm_fast.cu's q8_1_store_warp, the same arithmetic (the products read the bits quantize_q8_1 would write)
__device__ __forceinline__ void q81_store(float v, Q81* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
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

// a warp a value i of the inner width (head i / hd, group head / (heads / groups)): a lane holds 4 of its kState
// states (c = 4 lane + k) in registers over the T rows, the row's sum over the warp.  state [kState][inner]
__global__ void __launch_bounds__(256) scan_rows_kernel(const float* __restrict__ xbc, int C,
                                                        const float* __restrict__ z, const float* __restrict__ dt,
                                                        int ldz, const float* __restrict__ dt_bias,
                                                        const float* __restrict__ A, const float* __restrict__ D,
                                                        int inner, int heads, int groups, int T,
                                                        float* __restrict__ state, float* __restrict__ y) {
    const int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= inner) return;
    const int h = i / (inner / heads), g = h / (heads / groups);
    const float a = A[h], d = D[h], db = dt_bias[h];
    float S[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) S[k] = state[(size_t) (lane * 4 + k) * inner + i];
    for (int t = 0; t < T; ++t) {
        const float* row = xbc + (size_t) t * C;
        const float* Bg = row + inner + (size_t) g * kState + lane * 4;
        const float* Cg = row + inner + (size_t) (groups + g) * kState + lane * 4;
        const float dsp = softplus(dt[(size_t) t * ldz + h] + db);
        const float dA = expf(dsp * a);
        const float xv = row[i], xdt = xv * dsp;
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            S[k] = __fmaf_rn(S[k], dA, Bg[k] * xdt);
            sum = __fmaf_rn(S[k], Cg[k], sum);
        }
        sum = warp_sum(sum);
        if (lane == 0) y[(size_t) t * inner + i] = (sum + xv * d) * silu(z[(size_t) t * ldz + i]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) state[(size_t) (lane * 4 + k) * inner + i] = S[k];
}

// The token's mixer between the projections in two launches.
// mamba_token_scan_kernel, a block a head (8 hd threads, hd = inner / heads): the conv + SiLU of its hd x channels
// (and their state's shift) and of its group's B and C rows (read only: the group's 8 heads share them - the norm
// kernel shifts their state after), then the scan - thread (value, part) holds kState / 8 of the value's states -,
// + D x, x SiLU(z).  A head a block: the states' 2 MB a layer over many SMs (8 blocks of a group each took 30 us)
constexpr int kParts = 8;
__global__ void __launch_bounds__(1024) mamba_token_scan_kernel(const float* __restrict__ zx,
                                                                float* __restrict__ cstate,
                                                                const float* __restrict__ w,
                                                                const float* __restrict__ b,
                                                                const float* __restrict__ dt_bias,
                                                                const float* __restrict__ A,
                                                                const float* __restrict__ D, int inner, int heads,
                                                                int groups, int d_conv, float* __restrict__ state,
                                                                float* __restrict__ y) {
    __shared__ float s_x[128], s_B[kState], s_C[kState], s_sum[1024];
    const int h = blockIdx.x, tid = threadIdx.x, hd = inner / heads, g = h / (heads / groups);
    const int C = inner + 2 * groups * kState;
    const float* xbc = zx + inner;
    {
        const int r = tid - hd;
        const int c = tid < hd ? h * hd + tid
                    : r < kState ? inner + g * kState + r
                    : r < 2 * kState ? inner + (groups + g) * kState + (r - kState) : -1;
        if (c >= 0) {
            const int hl = d_conv - 1;
            float v[kMaxConv];
            for (int k = 0; k < hl; ++k) v[k] = cstate[(size_t) c * hl + k];
            v[hl] = xbc[c];
            float sum = 0.0f;
            for (int k = 0; k < d_conv; ++k) sum += v[k] * w[(size_t) c * d_conv + k];
            if (b != nullptr) sum += b[c];
            const float o = silu(sum);
            if (tid < hd) {
                for (int k = 0; k < hl; ++k) cstate[(size_t) c * hl + k] = v[k + 1];
                s_x[tid] = o;
            } else if (r < kState) {
                s_B[r] = o;
            } else {
                s_C[r - kState] = o;
            }
        }
    }
    __syncthreads();
    const int il = tid % hd, part = tid / hd, i = h * hd + il;
    const float xv = s_x[il];
    {
        const float dsp = softplus(zx[inner + C + h] + dt_bias[h]);
        const float dA = expf(dsp * A[h]);
        const float xdt = xv * dsp;
        constexpr int N = kState / kParts;
        const int c0 = part * N;
        // (every load before the first store: the loads go out back to back)
        float v[N], sum = 0.0f;
        float* sp = state + (size_t) c0 * inner + i;
#pragma unroll
        for (int c = 0; c < N; ++c) v[c] = sp[(size_t) c * inner];
#pragma unroll
        for (int c = 0; c < N; ++c) {
            v[c] = __fmaf_rn(v[c], dA, s_B[c0 + c] * xdt);
            sum = __fmaf_rn(v[c], s_C[c0 + c], sum);
        }
#pragma unroll
        for (int c = 0; c < N; ++c) sp[(size_t) c * inner] = v[c];
        s_sum[tid] = sum;
    }
    __syncthreads();
    if (tid >= hd) return;
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < kParts; ++k) tot += s_sum[k * hd + tid];
    y[i] = (tot + xv * D[h]) * silu(zx[i]);
}

// mamba_token_norm_kernel, a block a group (gs = inner / groups threads): the group's RMS norm x norm_w in place, its
// q8_1 row, and the shift of the group's B and C channels' conv state
__global__ void __launch_bounds__(1024) mamba_token_norm_kernel(const float* __restrict__ zx,
                                                                float* __restrict__ cstate,
                                                                const float* __restrict__ nw, float eps, int inner,
                                                                int groups, int d_conv, float* __restrict__ y,
                                                                Q81* __restrict__ yq) {
    __shared__ float sred[32];
    const int g = blockIdx.x, tid = threadIdx.x, lane = tid & 31, gs = inner / groups, i = g * gs + tid;
    if (tid < 2 * kState) {
        const int c = tid < kState ? inner + g * kState + tid : inner + (groups + g) * kState + (tid - kState);
        const int hl = d_conv - 1;
        float v[kMaxConv];
        for (int k = 1; k < hl; ++k) v[k] = cstate[(size_t) c * hl + k];
        v[hl] = zx[inner + c];
        for (int k = 0; k < hl; ++k) cstate[(size_t) c * hl + k] = v[k + 1];
    }
    const float yv = y[i];
    const float ss = warp_sum(yv * yv);
    if (lane == 0) sred[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (int k = 0; k < gs / 32; ++k) tot += sred[k];
    const float o = yv * rsqrtf(tot / (float) gs + eps) * nw[i];
    y[i] = o;
    if (yq != nullptr) q81_store(o, yq + i / 32, lane);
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
// (n a multiple of 32: whole warps)
__global__ void relu2_q8_kernel(const float* in, float* out, Q81* q, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = fmaxf(in[i], 0.0f);
    const float o = t * t;
    out[i] = o;
    q81_store(o, q + i / 32, threadIdx.x & 31);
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
    scan_rows_kernel<<<(inner + 7) / 8, 256, 0, s>>>(xbc, C, z, dt, ldz, dt_bias, A, D, inner, heads, groups, T, state,
                                                     y);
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

bool mamba_token(const float* zx, float* conv_state, const float* w, const float* b, const float* dt_bias,
                 const float* A, const float* D, const float* norm_w, float eps, int inner, int heads, int groups,
                 int d_conv, float* state, float* y, void* yq, cudaStream_t s) {
    if (groups <= 0 || heads <= 0 || inner % groups != 0 || heads % groups != 0 || inner % heads != 0) return false;
    const int gs = inner / groups, hd = inner / heads;
    if (gs > 1024 || gs % 32 != 0 || gs < 2 * kState || hd > 128 || hd % 32 != 0 || hd * kParts < hd + 2 * kState ||
        d_conv < 2 || d_conv > kMaxConv)
        return false;
    mamba_token_scan_kernel<<<heads, hd * kParts, 0, s>>>(zx, conv_state, w, b, dt_bias, A, D, inner, heads, groups,
                                                          d_conv, state, y);
    check("mamba_token_scan");
    mamba_token_norm_kernel<<<groups, gs, 0, s>>>(zx, conv_state, norm_w, eps, inner, groups, d_conv, y, (Q81*) yq);
    check("mamba_token_norm");
    return true;
}

void relu2_q8(const float* in, float* out, void* q, int n, cudaStream_t s) {
    relu2_q8_kernel<<<(n + 255) / 256, 256, 0, s>>>(in, out, (Q81*) q, n);
    check("relu2_q8");
}

void relu2(const float* in, float* out, int n, cudaStream_t s) {
    relu2_kernel<<<(n + 255) / 256, 256, 0, s>>>(in, out, n);
    check("relu2");
}

int launch_errors() { return g_errors.load(); }

}  // namespace strata::kernels::nh
