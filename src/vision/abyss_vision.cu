// src/vision/abyss_vision.cu - abyss-vision: Abyss's own image encoders, on the GPU with cuBLAS - no llama.cpp, no
// ggml.  The mmproj's projector type picks one: "ling3vl" (Ling-3.2-air, inclusionAI's BailingMoeV3VL; also
// "qwen3vl_merger", Qwen4-35B-A3B's tower - the same blocks, its merger norm v.post_ln, mean / std 0.5), "inkling2v"
// (Inkling 2 Mini, Thinking Machines' Inkling2VisionModel; ggml-org's mmproj-Inkling-2-Mini-BF16.gguf), or
// "deepseek41v" (DeepSeek-V4.1-Flash 1214; the native tower ported from Project Maya's src/ds4/ds4_vision.cu,
// MIT, Copyright (c) 2026 Peasant Smith and the Project Maya contributors - src/vision/dsv41_vision.cu).
// On HIP the MMProj weights are converted to BF16 at load and streamed through the same pinned staging slots.
//
// It speaks strata-vision's protocol (serve/server.py's Vision class starts either), so the server, the engine's
// GENI requests and the embeddings file stay the same:
//
//   abyss-vision --mmproj <mmproj.gguf> [--model <ignored>] [--gpu] [--max-tokens N] [--no-warmup] [--measure]
//   -> "READY <n_embd>", then per stdin line
//      ENC <picture> <output>  ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//      QUIT
//
// <picture> is the server's prepared picture (Vision.prepare, serve/server.py): int32 {'LVI1', width, height} then
// width x height x 3 bytes RGB, already resized the HF processor's way (ling3vl: smart_resize to multiples of 32 within
// the token cap, PIL bicubic; inkling2v: as it is, scaled down only past the cap) - the resize stays in Python with
// Pillow, where the reference does it too.  The output is
// strata-vision's record: int32 {'SVE1', n_tokens, nx, ny, n_embd} then float32 [n_tokens][n_embd], row i at the
// merged grid's (x = i % nx, y = i / nx).
//
// ling3vl (tools/vision/ling3vl_ref.py is its float64 numpy reference, written from the HF code):
//   (x / 255 - mean) / std -> 16x16 patches; the 3-D patch conv on one frame repeated twice = the two time slices'
//   kernels both applied (two GEMMs into one sum) + bias + the 48 x 48 learned position grid resampled bilinearly,
//   corners aligned -> 27 blocks: LayerNorm (eps from the file), qkv + bias, 2-D rotary (head_dim 72, NEOX halves of
//   36: frequencies 0..17 by the patch row, 18..35 by its column, theta 10000^(-2j/36)), full attention (scale
//   72^-0.5), out proj + bias; LayerNorm, fc1 + bias, GELU (tanh), fc2 + bias -> the merger's LayerNorm per patch ->
//   each 2x2 block's four patches side by side (row-major) -> Linear 4608 -> 2560 + bias, GELU (erf), Linear 2560 ->
//   2560 + bias.
// The projections run as FP16 x FP16 GEMMs with F32 accumulation (the weights are the file's FP16; the activations
// are rounded to FP16 for the GEMM only); the residual stream, LayerNorms, rotary and attention stay in F32.
//
// inkling2v (tools/vision/inkling2v_ref.py is its float64 reference, written from the HF code): the picture comes as
// it is and is padded here at the right and bottom to multiples of 40 with -1 on the 0-255 scale; (x / 255 - 0.5) /
// 0.5 -> 20x20 patches in merge-block order (each image token's 2x2 patches row-major, the tokens in raster order) ->
// Linear 1200 -> 1024 without bias (the file keeps it as a conv kernel) + the learned 32 x 32 position table resampled
// bilinearly with half-pixel centres (the border clamped) -> a class token in front (class_embd +
// class_position_embd) -> pre LayerNorm -> 23 blocks: x += ls1 * out(attn(LN1 x)), x += ls2 * fc2(GELU-erf(fc1(LN2
// x))), the projections with biases, full attention over the class token and the patches (16 heads of 64, scale
// 1/8), q and k rotated in interleaved pairs - pairs 0..15 by the patch's column, 16..31 by its row (1-based; the
// class token at (0, 0)), theta 10000^(-2j/32) -> the class token dropped, a token's four patch rows side by side ->
// mm.1 (4096 -> 4096), GELU-erf, mm.2 (4096 -> 2304), neither with a bias.  The file's BF16 weights are held as FP16
// (their magnitudes are checked: FP16 holds every BF16 value of that range to within its own rounding), the GEMMs as
// ling3vl's.
//
// deepseek41v (DeepSeek-V4.1-Flash 1214; native tower ported from Project Maya's src/ds4/ds4_vision.cu): input is the
// server's prepared LVI1 picture; output is the full prompt span (start marker + each grid row and newline + end
// marker, n = 2 + n_h * (n_w + 1), nx = n, ny = 1). Its GPU work room (~476 MiB at 1024 tokens) is borrowed for each
// encode and released immediately (--measure keeps it until exit); the BF16 weights stay in host RAM.
//
// --measure: allocate everything for the largest picture (the token cap), encode one, print
// "MEM <bytes> <base> <total>" (this process's GPU memory, what the device had in use before, the device total), end.
// All buffers are sized for the cap at start, so what --measure reports is what an encode uses.
#include "strata/artifact/gguf_reader.hpp"
#include "dsv41_vision.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kPatch = 16, kMerge = 2, kSide = 48;   // patch, spatial merge, the learned position grid's side
constexpr int kHeadDim = 72;
constexpr int kInkPatch = 20, kInkToken = 40, kInkGrid = 32, kInkHeadDim = 64;   // inkling2v
// ling3vl's processor: CLIP's mean / std; qwen3vl_merger (Qwen4) writes its own into the mmproj (0.5 / 0.5)
constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kClipStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

struct Fail {
    std::string msg;
};
[[noreturn]] void fail(const std::string& m) { throw Fail{m}; }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(e));
}
void ckb(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) fail(std::string(what) + ": cuBLAS status " + std::to_string((int) s));
}
void launched(const char* what) { ck(cudaGetLastError(), what); }

// ------------------------------------------------------------------------------------------------ kernels
__device__ __forceinline__ float block_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}

// patches: rgb [h][w][3] -> P [gy * gw + gx][c * 256 + ky * 16 + kx] FP16 (normalized)
__global__ void patchify_kernel(const uint8_t* __restrict__ rgb, int w, int gw, __half* __restrict__ P, float3 mean,
                                float3 stdv) {
    const float mu[3] = {mean.x, mean.y, mean.z}, sd[3] = {stdv.x, stdv.y, stdv.z};
    const int p = blockIdx.x, gy = p / gw, gx = p % gw;
    for (int i = threadIdx.x; i < 3 * kPatch * kPatch; i += blockDim.x) {
        const int c = i / (kPatch * kPatch), ky = (i / kPatch) % kPatch, kx = i % kPatch;
        const int y = gy * kPatch + ky, x = gx * kPatch + kx;
        const float v = (float) rgb[((size_t) y * w + x) * 3 + c] / 255.0f;
        P[(size_t) p * 3 * kPatch * kPatch + i] = __float2half((v - mu[c]) / sd[c]);
    }
}

// h [n][C] += bias + the position grid resampled (bilinear, corners aligned: src = i * (side - 1) / (n - 1))
__global__ void embed_add_kernel(float* __restrict__ h, const float* __restrict__ bias, const float* __restrict__ pe,
                                 int gh, int gw, int C) {
    const int p = blockIdx.x, gy = p / gw, gx = p % gw;
    const float sy = gh > 1 ? (float) gy * (float) (kSide - 1) / (float) (gh - 1) : 0.0f;
    const float sx = gw > 1 ? (float) gx * (float) (kSide - 1) / (float) (gw - 1) : 0.0f;
    const int y0 = (int) sy, x0 = (int) sx;
    const int y1 = min(y0 + 1, kSide - 1), x1 = min(x0 + 1, kSide - 1);
    const float dy = sy - (float) y0, dx = sx - (float) x0;
    const float w00 = (1.0f - dy) * (1.0f - dx), w01 = (1.0f - dy) * dx, w10 = dy * (1.0f - dx), w11 = dy * dx;
    const float* r00 = pe + (size_t) (y0 * kSide + x0) * C;
    const float* r01 = pe + (size_t) (y0 * kSide + x1) * C;
    const float* r10 = pe + (size_t) (y1 * kSide + x0) * C;
    const float* r11 = pe + (size_t) (y1 * kSide + x1) * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
        h[(size_t) p * C + c] += bias[c] + (r00[c] * w00 + r01[c] * w01 + r10[c] * w10 + r11[c] * w11);
}

// one row a block: LayerNorm of x [C] -> FP16 y (and optionally F32 yf)
__global__ void layer_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                  float eps, int C, __half* __restrict__ y, float* __restrict__ yf) {
    __shared__ float sh[32];
    const float* r = x + (size_t) blockIdx.x * C;
    float s = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) s += r[c];
    const float mean = block_sum(s, sh) / (float) C;
    float v = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float d = r[c] - mean;
        v += d * d;
    }
    const float inv = rsqrtf(block_sum(v, sh) / (float) C + eps);
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float o = (r[c] - mean) * inv * w[c] + b[c];
        if (y) y[(size_t) blockIdx.x * C + c] = __float2half(o);
        if (yf) yf[(size_t) blockIdx.x * C + c] = o;
    }
}

// qkv [n][3C] += bias, then q and k rotated: pair (i, i + 36) of each head, frequency j = i % 18, by the row (i < 18)
// or the column
__global__ void qkv_rope_kernel(float* __restrict__ qkv, const float* __restrict__ bias, int gw, int C, int n_head) {
    const int p = blockIdx.x, gy = p / gw, gx = p % gw;
    float* r = qkv + (size_t) p * 3 * C;
    for (int c = threadIdx.x; c < 3 * C; c += blockDim.x) r[c] += bias[c];
    __syncthreads();
    constexpr int half = kHeadDim / 2, nf = half / 2;
    for (int t = threadIdx.x; t < 2 * n_head * half; t += blockDim.x) {
        const int which = t / (n_head * half), hh = (t / half) % n_head, i = t % half;
        const int j = i % nf;
        const float pos = (float) (i < nf ? gy : gx);
        const double th = (double) pos * pow(10000.0, -2.0 * (double) j / (double) half);
        const float cs = (float) cos(th), sn = (float) sin(th);
        float* v = r + (size_t) which * C + (size_t) hh * kHeadDim;
        const float a = v[i], bb = v[i + half];
        v[i] = a * cs - bb * sn;
        v[i + half] = bb * cs + a * sn;
    }
}

// a column of scores (one query against all n keys) a block: softmax(scale * s)
__global__ void softmax_kernel(float* __restrict__ s, int n, float scale) {
    __shared__ float sh[32];
    float* r = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, r[i]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __shared__ float mw[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) mw[w] = m;
    __syncthreads();
    m = -INFINITY;
    for (int i = 0; i < (int) ((blockDim.x + 31) >> 5); ++i) m = fmaxf(m, mw[i]);
    float t = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf((r[i] - m) * scale);
        r[i] = e;
        t += e;
    }
    const float inv = 1.0f / block_sum(t, sh);
    for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] *= inv;
}

__global__ void to_half_kernel(const float* __restrict__ x, __half* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}

__global__ void add_bias_kernel(float* __restrict__ x, const float* __restrict__ b, int C, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += b[i % C];
}

// x [n][C] + bias -> GELU -> FP16 (tanh form for the ViT's MLP, erf form for the projector)
__global__ void bias_gelu_kernel(const float* __restrict__ x, const float* __restrict__ b, int C, size_t n, int erf_form,
                                 __half* __restrict__ y) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i] + (b ? b[i % C] : 0.0f);
    float g;
    if (erf_form) g = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
    else g = 0.5f * v * (1.0f + tanhf(0.79788456080286536f * (v + 0.044715f * v * v * v)));
    y[i] = __float2half(g);
}

// the merger's input: block (by, bx) of the merged grid -> its four patches (dy, dx row-major) side by side, FP16
__global__ void merge_kernel(const float* __restrict__ x, int gw, int C, __half* __restrict__ y) {
    const int r = blockIdx.x, mw = gw / kMerge, by = r / mw, bx = r % mw;
    for (int i = threadIdx.x; i < 4 * C; i += blockDim.x) {
        const int s = i / C, c = i % C, dy = s / 2, dx = s % 2;
        const int p = (by * kMerge + dy) * gw + bx * kMerge + dx;
        y[(size_t) r * 4 * C + i] = __float2half(x[(size_t) p * C + c]);
    }
}

// ---- inkling2v
// patch p (merge-block order: token t = p / 4 in raster order over nx tokens a row, (p % 4) row-major inside) -> its
// row and column on the patch grid
__device__ __forceinline__ void ink_patch_rc(int p, int nx, int& r, int& c) {
    const int t = p >> 2, in = p & 3;
    r = (t / nx) * 2 + (in >> 1);
    c = (t % nx) * 2 + (in & 1);
}

// rgb [h][w][3] -> P [p][c * 400 + ky * 20 + kx] F32, normalized; pixels past the picture are the padding (-1)
__global__ void ink_patchify_kernel(const uint8_t* __restrict__ rgb, int w, int h, int nx, float* __restrict__ P) {
    const int p = blockIdx.x;
    int r, c;
    ink_patch_rc(p, nx, r, c);
    constexpr int K = 3 * kInkPatch * kInkPatch;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const int ch = i / (kInkPatch * kInkPatch), ky = (i / kInkPatch) % kInkPatch, kx = i % kInkPatch;
        const int y = r * kInkPatch + ky, x = c * kInkPatch + kx;
        const float v = (y < h && x < w) ? (float) rgb[((size_t) y * w + x) * 3 + ch] : -1.0f;
        P[(size_t) p * K + i] = (v / 255.0f - 0.5f) / 0.5f;
    }
}

// one axis' bilinear taps (half-pixel centres, the border clamped), as F.interpolate(align_corners=False)
__device__ __forceinline__ void ink_taps(int i, int n, int& t0, int& t1, float& w0, float& w1) {
    const float src = ((float) i + 0.5f) * (float) kInkGrid / (float) n - 0.5f;
    const float f = floorf(src);
    t0 = min(max((int) f, 0), kInkGrid - 1);
    t1 = min(max((int) f + 1, 0), kInkGrid - 1);
    w0 = fmaxf(0.0f, 1.0f - fabsf(src - f));
    w1 = fmaxf(0.0f, 1.0f - fabsf(src - f - 1.0f));
}

// h [1 + n][C]: row 0 = the class token (class_embd + class_position_embd); row 1 + p += the position table resampled
// to the gh x gw patch grid
__global__ void ink_embed_kernel(float* __restrict__ h, const float* __restrict__ cls, const float* __restrict__ cls_pos,
                                 const float* __restrict__ pe, int nx, int gh, int gw, int C) {
    const int row = blockIdx.x;
    if (row == 0) {
        for (int c = threadIdx.x; c < C; c += blockDim.x) h[c] = cls[c] + cls_pos[c];
        return;
    }
    int r, cc;
    ink_patch_rc(row - 1, nx, r, cc);
    int y0, y1, x0, x1;
    float wy0, wy1, wx0, wx1;
    ink_taps(r, gh, y0, y1, wy0, wy1);
    ink_taps(cc, gw, x0, x1, wx0, wx1);
    const float* r00 = pe + (size_t) (y0 * kInkGrid + x0) * C;
    const float* r01 = pe + (size_t) (y0 * kInkGrid + x1) * C;
    const float* r10 = pe + (size_t) (y1 * kInkGrid + x0) * C;
    const float* r11 = pe + (size_t) (y1 * kInkGrid + x1) * C;
    const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
    float* o = h + (size_t) row * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x)
        o[c] += r00[c] * w00 + r01[c] * w01 + r10[c] * w10 + r11[c] * w11;
}

// qkv [S][3C] += the three biases, then q and k rotated: pair j (dims 2j, 2j + 1) of each head by the column (j < 16)
// or the row (j >= 16), frequency f = j % 16, 10000^(-2f/32); the class token (row 0) at (0, 0), patches 1-based
__global__ void ink_qkv_rope_kernel(float* __restrict__ qkv, const float* __restrict__ bq, const float* __restrict__ bk,
                                    const float* __restrict__ bv, int nx, int C, int n_head) {
    const int row = blockIdx.x;
    float* r = qkv + (size_t) row * 3 * C;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        r[c] += bq[c];
        r[C + c] += bk[c];
        r[2 * C + c] += bv[c];
    }
    __syncthreads();
    int py = 0, px = 0;
    if (row > 0) {
        ink_patch_rc(row - 1, nx, py, px);
        ++py;
        ++px;
    }
    constexpr int pairs = kInkHeadDim / 2, nf = pairs / 2;
    for (int t = threadIdx.x; t < 2 * n_head * pairs; t += blockDim.x) {
        const int which = t / (n_head * pairs), hh = (t / pairs) % n_head, j = t % pairs;
        const int f = j % nf;
        const double th = (double) (j < nf ? px : py) * pow(10000.0, -2.0 * (double) f / (double) pairs);
        const float cs = (float) cos(th), sn = (float) sin(th);
        float* v = r + (size_t) which * C + (size_t) hh * kInkHeadDim + 2 * j;
        const float a = v[0], b = v[1];
        v[0] = a * cs - b * sn;
        v[1] = b * cs + a * sn;
    }
}

// h [n][C] += scale * (y + bias): a block's layer-scaled branch into the residual
__global__ void scaled_residual_kernel(float* __restrict__ h, const float* __restrict__ y, const float* __restrict__ b,
                                       const float* __restrict__ scale, int C, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] += scale[i % C] * (y[i] + b[i % C]);
}

unsigned blocks(size_t n, unsigned t = 256) { return (unsigned) ((n + t - 1) / t); }

// ------------------------------------------------------------------------------------------------ the model
struct Dev {
    void* p = nullptr;
    size_t bytes = 0;
    Dev() = default;
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { if (p) cudaFree(p); }
    void alloc(size_t n) {
        if (p) cudaFree(p);
        p = nullptr;
        bytes = n;
        ck(cudaMalloc(&p, n ? n : 16), "cudaMalloc");
    }
    template <class T> T* as() const { return static_cast<T*>(p); }
};

// the mmproj's projector type ("clip.projector_type", or "clip.vision.projector_type" as ggml-org's files write it)
std::string projector_type(const strata::GgufFile& f) {
    for (const char* k : {"clip.projector_type", "clip.vision.projector_type"})
        if (const strata::MetaValue* v = f.get(k); v && !v->s.empty()) return v->s;
    return "";
}

// what main() needs of an encoder; the shared parts (the file, cuBLAS, the GEMM, the attention) below
class Encoder {
public:
    Encoder(const std::string& mmproj, int cap, bool make_blas = true) : f_(mmproj), cap_(cap) {
        if (make_blas) ckb(cublasCreate(&blas_), "cublasCreate");
    }
    virtual ~Encoder() { if (blas_) cublasDestroy(blas_); }
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;
    virtual int n_embd() const = 0;
    virtual int token_px() const = 0;   // an image token's side in pixels (the warm-up's picture)
    // rgb [h][w][3] -> the rows (host), the merged grid nx x ny
    virtual const float* encode(const uint8_t* rgb, int w, int h, int& nx, int& ny) = 0;
    // A grey picture valid for this encoder's warm-up at `cap` (Dsv41's span adds markers, so the generic
    // spatial grid needs a native override there).
    virtual bool warmup_picture(int cap, std::vector<uint8_t>& rgb, int& w, int& h) {
        if (token_px() <= 0) return false;
        const int tw = std::max(1, (int) std::sqrt((double) cap)), th = std::max(1, cap / tw);
        w = tw * token_px();
        h = th * token_px();
        rgb.assign((size_t) w * h * 3, 128);
        return true;
    }
    // --measure: some encoders allocate their per-picture room only during encode (Maya/Strata style); keep it
    // alive so MEM reports the encoder's footprint instead of only its process context.
    virtual void set_measure(bool) {}

protected:
    double num(const char* key) const {
        const strata::MetaValue* v = f_.get(key);
        if (!v || !v->is_num()) fail(std::string("the mmproj has no ") + key);
        return v->num();
    }

    // a tensor to the GPU: as FP16 (as_half: the file's F16 weights; BF16 and F32 converted, their range checked) or
    // F32 (F32 vectors / tables, F16 / BF16 widened)
    void up(Dev& d, const std::string& name, int as_half, size_t want) {
        const strata::TensorInfo* t = f_.find(name);
        if (!t) fail("the mmproj has no " + name);
        if (t->elements() != want) fail(name + ": unexpected size");
        const uint8_t* src = f_.tensor_data(*t);
        if (as_half && t->type == 1) {
            d.alloc(want * 2);
            ck(cudaMemcpy(d.p, src, want * 2, cudaMemcpyHostToDevice), name.c_str());
            return;
        }
        std::vector<float> v(want);
        if (t->type == 0) {
            std::memcpy(v.data(), src, want * 4);
        } else if (t->type == 1) {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < want; ++i) {
                __half hv;
                std::memcpy(&hv, &s[i], 2);
                v[i] = __half2float(hv);
            }
        } else if (t->type == 30) {   // BF16: the high half of an F32
            const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < want; ++i) {
                const uint32_t u = (uint32_t) s[i] << 16;
                std::memcpy(&v[i], &u, 4);
            }
        } else {
            fail(name + ": expected F32, F16 or BF16");
        }
        if (as_half) {
            if (!half_ok_) fail(name + ": expected F16 (an F16 mmproj file)");
            std::vector<__half> hv(want);
            for (size_t i = 0; i < want; ++i) {
                if (!(std::fabs(v[i]) < 65504.0f)) fail(name + ": a weight outside FP16's range");
                hv[i] = __float2half(v[i]);
            }
            d.alloc(want * 2);
            ck(cudaMemcpy(d.p, hv.data(), want * 2, cudaMemcpyHostToDevice), name.c_str());
            return;
        }
        d.alloc(want * 4);
        ck(cudaMemcpy(d.p, v.data(), want * 4, cudaMemcpyHostToDevice), name.c_str());
    }

    // y [n][m] (F32, row-major, rows ldy apart) = x [n][k] (FP16) . W^T, W [m][k] (FP16, row-major); beta 1 adds to y
    void gemm(const Dev& W, const __half* x, float* y, int m, int n, int k, float beta, int ldy = 0) {
        const float alpha = 1.0f;
        ckb(cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, W.p, CUDA_R_16F, k, x, CUDA_R_16F, k, &beta, y,
                         CUDA_R_32F, ldy ? ldy : m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            "a projection GEMM");
    }

    // o [n][C] = softmax(q k^T / sqrt(hd)) v per head, F32, from qkv [n][3C], the queries in chunks of qc (s: the
    // scores, H * n * qc floats)
    void attention(const float* qkv, float* o, float* s, int n, int C, int H, int hd, int qc) {
        const int ld = 3 * C;
        const float* q = qkv;
        const float* k = q + C;
        const float* v = q + 2 * C;
        const float one = 1.0f, zero = 0.0f;
        for (int q0 = 0; q0 < n; q0 += qc) {
            const int qn = std::min(qc, n - q0);
            // S_h (n keys x qn queries, column-major) = K_h^T Q_h
            ckb(cublasSgemmStridedBatched(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, qn, hd, &one, k, ld, hd,
                                          q + (size_t) q0 * ld, ld, hd, &zero, s, n, (long long) n * qn, H),
                "attention scores");
            softmax_kernel<<<H * qn, 256>>>(s, n, 1.0f / std::sqrt((float) hd));
            launched("softmax");
            // O_h (hd x qn) = V_h P_h
            ckb(cublasSgemmStridedBatched(blas_, CUBLAS_OP_N, CUBLAS_OP_N, hd, qn, n, &one, v, ld, hd, s, n,
                                          (long long) n * qn, &zero, o + (size_t) q0 * C, C, hd, H),
                "attention values");
        }
    }

    // the queries a chunk of the scores takes: all heads at once within ~256 MB (and at least 64 queries)
    static int query_chunk(size_t n, int H) {
        return (int) std::max<size_t>(64, std::min<size_t>(n, ((size_t) 256 << 20) / ((size_t) H * n * 4)));
    }

    strata::GgufFile f_;
    int cap_;
    bool half_ok_ = false;   // up(as_half) may convert F32 / BF16 weights (inkling2v); ling3vl's must be F16
    cublasHandle_t blas_ = nullptr;
};

struct Layer {
    Dev ln1_w, ln1_b, ln2_w, ln2_b, qkv_w, qkv_b, out_w, out_b, up_w, up_b, down_w, down_b;
};

class LingEncoder : public Encoder {
public:
    LingEncoder(const std::string& mmproj, int cap) : Encoder(mmproj, cap) {
        const std::string pt = projector_type(f_);
        // ling3vl: Ling-3.x (F16 mmproj, the merger's norm mm.input_norm.*); qwen3vl_merger: Qwen4-35B-A3B's tower,
        // the same blocks (BF16 mmproj, held as FP16; the norm v.post_ln.*; mean / std from the file)
        const bool qwen = pt == "qwen3vl_merger";
        if (pt != "ling3vl" && !qwen)
            fail("this encoder reads Ling-3.x's (ling3vl) or Qwen4's (qwen3vl_merger) mmproj, not '" + pt + "'");
        half_ok_ = qwen;
        if (qwen) {
            if (const strata::MetaValue* d = f_.get("clip.vision.is_deepstack_layers"))
                for (const strata::MetaValue& it : d->items)
                    if (it.num() != 0) fail("DeepStack layers are not implemented (this mmproj has some)");
        }
        float mu[3], sd[3];
        for (int c = 0; c < 3; ++c) mu[c] = kClipMean[c], sd[c] = kClipStd[c];
        for (auto [key, dst] : {std::pair<const char*, float*>{"clip.vision.image_mean", mu},
                                {"clip.vision.image_std", sd}}) {
            const strata::MetaValue* m = f_.get(key);
            if (m && m->items.size() == 3)
                for (int c = 0; c < 3; ++c) dst[c] = (float) m->items[(size_t) c].num();
            else if (qwen)
                fail(std::string("the mmproj has no ") + key);
        }
        mean_ = make_float3(mu[0], mu[1], mu[2]);
        std_ = make_float3(sd[0], sd[1], sd[2]);
        C_ = (int) num("clip.vision.embedding_length");
        F_ = (int) num("clip.vision.feed_forward_length");
        L_ = (int) num("clip.vision.block_count");
        H_ = (int) num("clip.vision.attention.head_count");
        E_ = (int) num("clip.vision.projection_dim");
        eps_ = (float) num("clip.vision.attention.layer_norm_epsilon");
        if ((int) num("clip.vision.patch_size") != kPatch || C_ / H_ != kHeadDim || C_ % H_ != 0)
            fail("unexpected vision geometry (patch 16, head_dim 72 are what this encoder implements)");
        if (const strata::MetaValue* m = f_.get("clip.vision.spatial_merge_size"); m && (int) m->num() != kMerge)
            fail("unexpected spatial merge size");
        up(patch0_, "v.patch_embd.weight", 1, (size_t) C_ * 3 * kPatch * kPatch);
        up(patch1_, "v.patch_embd.weight.1", 1, (size_t) C_ * 3 * kPatch * kPatch);
        up(patch_b_, "v.patch_embd.bias", 0, C_);
        up(pos_, "v.position_embd.weight", 0, (size_t) kSide * kSide * C_);
        layers_.reset(new Layer[(size_t) L_]);
        for (int l = 0; l < L_; ++l) {
            Layer& y = layers_[(size_t) l];
            const std::string p = "v.blk." + std::to_string(l) + ".";
            up(y.ln1_w, p + "ln1.weight", 0, C_);
            up(y.ln1_b, p + "ln1.bias", 0, C_);
            up(y.ln2_w, p + "ln2.weight", 0, C_);
            up(y.ln2_b, p + "ln2.bias", 0, C_);
            up(y.qkv_w, p + "attn_qkv.weight", 1, (size_t) 3 * C_ * C_);
            up(y.qkv_b, p + "attn_qkv.bias", 0, (size_t) 3 * C_);
            up(y.out_w, p + "attn_out.weight", 1, (size_t) C_ * C_);
            up(y.out_b, p + "attn_out.bias", 0, C_);
            up(y.up_w, p + "ffn_up.weight", 1, (size_t) F_ * C_);
            up(y.up_b, p + "ffn_up.bias", 0, F_);
            up(y.down_w, p + "ffn_down.weight", 1, (size_t) C_ * F_);
            up(y.down_b, p + "ffn_down.bias", 0, C_);
        }
        up(mnorm_w_, qwen ? "v.post_ln.weight" : "mm.input_norm.weight", 0, C_);
        up(mnorm_b_, qwen ? "v.post_ln.bias" : "mm.input_norm.bias", 0, C_);
        M_ = (int) (f_.find("mm.0.weight")->shape.size() > 1 ? f_.find("mm.0.weight")->shape[1] : 0);
        if (M_ <= 0 || (int) f_.find("mm.0.weight")->shape[0] != 4 * C_) fail("unexpected mm.0.weight");
        up(mm0_w_, "mm.0.weight", 1, (size_t) M_ * 4 * C_);
        up(mm0_b_, "mm.0.bias", 0, M_);
        up(mm2_w_, "mm.2.weight", 1, (size_t) E_ * M_);
        up(mm2_b_, "mm.2.bias", 0, E_);
        // the work buffers, for the largest picture (cap tokens = 4 cap patches)
        const size_t n = (size_t) cap_ * 4, Cs = (size_t) C_;
        rgb_.alloc(n * kPatch * kPatch * 3);
        h_.alloc(n * Cs * 4);
        half_.alloc(n * std::max<size_t>({(size_t) 3 * kPatch * kPatch, (size_t) F_, Cs, (size_t) M_}) * 2);   // per patch
        qkv_.alloc(n * 3 * Cs * 4);
        o_.alloc(n * Cs * 4);
        mlp_.alloc(n * (size_t) F_ * 4);
        // scores: all heads at once for a chunk of queries, within ~256 MB (and at least 64 queries)
        qc_ = query_chunk(n, H_);
        sc_.alloc((size_t) H_ * n * (size_t) qc_ * 4);
        mid_.alloc((size_t) cap_ * (size_t) M_ * 4);
        out_.alloc((size_t) cap_ * (size_t) E_ * 4);
        host_out_.resize((size_t) cap_ * (size_t) E_);
    }

    int n_embd() const override { return E_; }
    int token_px() const override { return kPatch * kMerge; }

    // rgb [h][w][3] (multiples of 32) -> the rows (host), the merged grid nx x ny
    const float* encode(const uint8_t* rgb, int w, int h, int& nx, int& ny) override {
        if (w % (kPatch * kMerge) || h % (kPatch * kMerge) || w <= 0 || h <= 0)
            fail("the picture's sides must be multiples of 32 (" + std::to_string(w) + "x" + std::to_string(h) + ")");
        const int gw = w / kPatch, gh = h / kPatch, n = gw * gh;
        if (n / 4 > cap_)
            fail("the picture has " + std::to_string(n / 4) + " tokens, more than the cap " + std::to_string(cap_));
        nx = gw / kMerge;
        ny = gh / kMerge;
        const int C = C_, K = 3 * kPatch * kPatch;
        ck(cudaMemcpy(rgb_.p, rgb, (size_t) w * h * 3, cudaMemcpyHostToDevice), "the picture to the GPU");
        __half* hb = half_.as<__half>();
        float* hs = h_.as<float>();
        patchify_kernel<<<n, 256>>>(rgb_.as<uint8_t>(), w, gw, hb, mean_, std_);
        launched("patchify");
        gemm(patch0_, hb, hs, C, n, K, 0.0f);
        gemm(patch1_, hb, hs, C, n, K, 1.0f);
        embed_add_kernel<<<n, 256>>>(hs, patch_b_.as<float>(), pos_.as<float>(), gh, gw, C);
        launched("embed");
        for (int l = 0; l < L_; ++l) {
            const Layer& y = layers_[(size_t) l];
            layer_norm_kernel<<<n, 256>>>(hs, y.ln1_w.as<float>(), y.ln1_b.as<float>(), eps_, C, hb, nullptr);
            launched("ln1");
            gemm(y.qkv_w, hb, qkv_.as<float>(), 3 * C, n, C, 0.0f);
            qkv_rope_kernel<<<n, 256>>>(qkv_.as<float>(), y.qkv_b.as<float>(), gw, C, H_);
            launched("qkv");
            attention(qkv_.as<float>(), o_.as<float>(), sc_.as<float>(), n, C, H_, kHeadDim, qc_);
            to_half_kernel<<<blocks((size_t) n * C), 256>>>(o_.as<float>(), hb, (size_t) n * C);
            launched("attn to half");
            gemm(y.out_w, hb, hs, C, n, C, 1.0f);
            add_bias_kernel<<<blocks((size_t) n * C), 256>>>(hs, y.out_b.as<float>(), C, (size_t) n * C);
            launched("out bias");
            layer_norm_kernel<<<n, 256>>>(hs, y.ln2_w.as<float>(), y.ln2_b.as<float>(), eps_, C, hb, nullptr);
            launched("ln2");
            gemm(y.up_w, hb, mlp_.as<float>(), F_, n, C, 0.0f);
            bias_gelu_kernel<<<blocks((size_t) n * F_), 256>>>(mlp_.as<float>(), y.up_b.as<float>(), F_,
                                                                (size_t) n * F_, 0, hb);
            launched("fc1");
            gemm(y.down_w, hb, hs, C, n, F_, 1.0f);
            add_bias_kernel<<<blocks((size_t) n * C), 256>>>(hs, y.down_b.as<float>(), C, (size_t) n * C);
            launched("fc2 bias");
        }
        // the merger: LayerNorm per patch (F32 into o_), 2x2 blocks side by side, the projector
        layer_norm_kernel<<<n, 256>>>(hs, mnorm_w_.as<float>(), mnorm_b_.as<float>(), eps_, C, nullptr, o_.as<float>());
        launched("merger norm");
        const int T = n / 4;
        merge_kernel<<<T, 256>>>(o_.as<float>(), gw, C, hb);
        launched("merge");
        gemm(mm0_w_, hb, mid_.as<float>(), M_, T, 4 * C, 0.0f);
        bias_gelu_kernel<<<blocks((size_t) T * M_), 256>>>(mid_.as<float>(), mm0_b_.as<float>(), M_, (size_t) T * M_, 1,
                                                           hb);
        launched("mm0");
        gemm(mm2_w_, hb, out_.as<float>(), E_, T, M_, 0.0f);
        add_bias_kernel<<<blocks((size_t) T * E_), 256>>>(out_.as<float>(), mm2_b_.as<float>(), E_, (size_t) T * E_);
        launched("mm2");
        ck(cudaMemcpy(host_out_.data(), out_.p, (size_t) T * E_ * 4, cudaMemcpyDeviceToHost), "the rows back");
        return host_out_.data();
    }

private:
    int C_ = 0, F_ = 0, L_ = 0, H_ = 0, E_ = 0, M_ = 0, qc_ = 0;
    float eps_ = 1e-6f;
    float3 mean_{}, std_{};
    Dev patch0_, patch1_, patch_b_, pos_, mnorm_w_, mnorm_b_, mm0_w_, mm0_b_, mm2_w_, mm2_b_;
    std::unique_ptr<Layer[]> layers_;
    Dev rgb_, h_, half_, qkv_, o_, mlp_, sc_, mid_, out_;
    std::vector<float> host_out_;
};

struct InkLayer {
    Dev ln1_w, ln1_b, ln2_w, ln2_b, ls1, ls2, q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b, up_w, up_b, down_w, down_b;
};

class InkEncoder : public Encoder {
public:
    InkEncoder(const std::string& mmproj, int cap) : Encoder(mmproj, cap) {
        const std::string pt = projector_type(f_);
        if (pt != "inkling2v")
            fail("this encoder reads Inkling 2's mmproj (projector type inkling2v), not '" + pt + "'");
        half_ok_ = true;
        C_ = (int) num("clip.vision.embedding_length");
        F_ = (int) num("clip.vision.feed_forward_length");
        L_ = (int) num("clip.vision.block_count");
        H_ = (int) num("clip.vision.attention.head_count");
        E_ = (int) num("clip.vision.projection_dim");
        eps_ = (float) num("clip.vision.attention.layer_norm_epsilon");
        if ((int) num("clip.vision.patch_size") != kInkPatch || C_ % H_ != 0 || C_ / H_ != kInkHeadDim)
            fail("unexpected vision geometry (patch 20, head_dim 64 are what this encoder implements)");
        if ((int) num("clip.vision.spatial_merge_size") != 2) fail("unexpected spatial merge size");
        constexpr size_t K = 3 * kInkPatch * kInkPatch;
        up(patch_, "v.patch_embd.weight", 0, (size_t) C_ * K);
        up(pos_, "v.position_embd.weight", 0, (size_t) kInkGrid * kInkGrid * C_);
        up(cls_, "v.class_embd", 0, C_);
        up(cls_pos_, "v.class_position_embd.weight", 0, C_);
        up(pre_w_, "v.pre_ln.weight", 0, C_);
        up(pre_b_, "v.pre_ln.bias", 0, C_);
        layers_.reset(new InkLayer[(size_t) L_]);
        for (int l = 0; l < L_; ++l) {
            InkLayer& y = layers_[(size_t) l];
            const std::string p = "v.blk." + std::to_string(l) + ".";
            up(y.ln1_w, p + "ln1.weight", 0, C_);
            up(y.ln1_b, p + "ln1.bias", 0, C_);
            up(y.ln2_w, p + "ln2.weight", 0, C_);
            up(y.ln2_b, p + "ln2.bias", 0, C_);
            up(y.ls1, p + "ls1.weight", 0, C_);
            up(y.ls2, p + "ls2.weight", 0, C_);
            up(y.q_w, p + "attn_q.weight", 1, (size_t) C_ * C_);
            up(y.q_b, p + "attn_q.bias", 0, C_);
            up(y.k_w, p + "attn_k.weight", 1, (size_t) C_ * C_);
            up(y.k_b, p + "attn_k.bias", 0, C_);
            up(y.v_w, p + "attn_v.weight", 1, (size_t) C_ * C_);
            up(y.v_b, p + "attn_v.bias", 0, C_);
            up(y.out_w, p + "attn_out.weight", 1, (size_t) C_ * C_);
            up(y.out_b, p + "attn_out.bias", 0, C_);
            up(y.up_w, p + "ffn_up.weight", 1, (size_t) F_ * C_);
            up(y.up_b, p + "ffn_up.bias", 0, F_);
            up(y.down_w, p + "ffn_down.weight", 1, (size_t) C_ * F_);
            up(y.down_b, p + "ffn_down.bias", 0, C_);
        }
        const strata::TensorInfo* m1 = f_.find("mm.1.weight");
        if (!m1 || m1->shape.size() != 2 || (int) m1->shape[0] != 4 * C_) fail("unexpected mm.1.weight");
        M_ = (int) m1->shape[1];
        up(mm1_w_, "mm.1.weight", 1, (size_t) M_ * 4 * C_);
        up(mm2_w_, "mm.2.weight", 1, (size_t) E_ * M_);
        // the work buffers, for the largest picture: cap tokens = 4 cap patches + the class token
        const size_t S = (size_t) cap_ * 4 + 1, Cs = (size_t) C_;
        rgb_.alloc((size_t) cap_ * kInkToken * kInkToken * 3);
        pf_.alloc((size_t) cap_ * 4 * K * 4);
        h_.alloc(S * Cs * 4);
        half_.alloc(S * std::max<size_t>({(size_t) F_, 4 * Cs, (size_t) M_}) * 2);
        qkv_.alloc(S * 3 * Cs * 4);
        o_.alloc(S * Cs * 4);
        t_.alloc(S * Cs * 4);
        mlp_.alloc(S * std::max<size_t>((size_t) F_, (size_t) M_) * 4);
        qc_ = query_chunk(S, H_);
        sc_.alloc((size_t) H_ * S * (size_t) qc_ * 4);
        out_.alloc((size_t) cap_ * (size_t) E_ * 4);
        host_out_.resize((size_t) cap_ * (size_t) E_);
    }

    int n_embd() const override { return E_; }
    int token_px() const override { return kInkToken; }

    // rgb [h][w][3], any size (padded here to multiples of 40) -> the rows (host), the token grid nx x ny
    const float* encode(const uint8_t* rgb, int w, int h, int& nx, int& ny) override {
        if (w <= 0 || h <= 0) fail("an empty picture");
        nx = (w + kInkToken - 1) / kInkToken;
        ny = (h + kInkToken - 1) / kInkToken;
        const int T = nx * ny, n = 4 * T, S = n + 1, C = C_;
        if (T > cap_)
            fail("the picture has " + std::to_string(T) + " tokens, more than the cap " + std::to_string(cap_));
        if ((size_t) w * h * 3 > rgb_.bytes) rgb_.alloc((size_t) w * h * 3);   // (within the cap, never larger: kept safe)
        ck(cudaMemcpy(rgb_.p, rgb, (size_t) w * h * 3, cudaMemcpyHostToDevice), "the picture to the GPU");
        constexpr int K = 3 * kInkPatch * kInkPatch;
        __half* hb = half_.as<__half>();
        float* hs = h_.as<float>();
        float* tb = t_.as<float>();
        ink_patchify_kernel<<<n, 256>>>(rgb_.as<uint8_t>(), w, h, nx, pf_.as<float>());
        launched("patchify");
        {   // the patch embedding in F32 (the pixels and the file's F32 kernel): rows 1.. of h
            const float one = 1.0f, zero = 0.0f;
            ckb(cublasSgemm(blas_, CUBLAS_OP_T, CUBLAS_OP_N, C, n, K, &one, patch_.as<float>(), K, pf_.as<float>(), K,
                            &zero, hs + C, C),
                "the patch embedding");
        }
        ink_embed_kernel<<<S, 256>>>(hs, cls_.as<float>(), cls_pos_.as<float>(), pos_.as<float>(), nx, 2 * ny, 2 * nx, C);
        launched("embed");
        layer_norm_kernel<<<S, 256>>>(hs, pre_w_.as<float>(), pre_b_.as<float>(), eps_, C, nullptr, tb);
        launched("pre norm");
        ck(cudaMemcpyAsync(hs, tb, (size_t) S * C * 4, cudaMemcpyDeviceToDevice), "pre norm");
        float* qkv = qkv_.as<float>();
        for (int l = 0; l < L_; ++l) {
            const InkLayer& y = layers_[(size_t) l];
            layer_norm_kernel<<<S, 256>>>(hs, y.ln1_w.as<float>(), y.ln1_b.as<float>(), eps_, C, hb, nullptr);
            launched("ln1");
            gemm(y.q_w, hb, qkv, C, S, C, 0.0f, 3 * C);
            gemm(y.k_w, hb, qkv + C, C, S, C, 0.0f, 3 * C);
            gemm(y.v_w, hb, qkv + 2 * C, C, S, C, 0.0f, 3 * C);
            ink_qkv_rope_kernel<<<S, 256>>>(qkv, y.q_b.as<float>(), y.k_b.as<float>(), y.v_b.as<float>(), nx, C, H_);
            launched("qkv");
            attention(qkv, o_.as<float>(), sc_.as<float>(), S, C, H_, kInkHeadDim, qc_);
            to_half_kernel<<<blocks((size_t) S * C), 256>>>(o_.as<float>(), hb, (size_t) S * C);
            launched("attn to half");
            gemm(y.out_w, hb, tb, C, S, C, 0.0f);
            scaled_residual_kernel<<<blocks((size_t) S * C), 256>>>(hs, tb, y.out_b.as<float>(), y.ls1.as<float>(), C,
                                                                    (size_t) S * C);
            launched("attn residual");
            layer_norm_kernel<<<S, 256>>>(hs, y.ln2_w.as<float>(), y.ln2_b.as<float>(), eps_, C, hb, nullptr);
            launched("ln2");
            gemm(y.up_w, hb, mlp_.as<float>(), F_, S, C, 0.0f);
            bias_gelu_kernel<<<blocks((size_t) S * F_), 256>>>(mlp_.as<float>(), y.up_b.as<float>(), F_,
                                                                (size_t) S * F_, 1, hb);
            launched("fc1");
            gemm(y.down_w, hb, tb, C, S, F_, 0.0f);
            scaled_residual_kernel<<<blocks((size_t) S * C), 256>>>(hs, tb, y.down_b.as<float>(), y.ls2.as<float>(), C,
                                                                    (size_t) S * C);
            launched("mlp residual");
        }
        // the projector: the class token dropped; a token's four patch rows are consecutive (merge-block order)
        to_half_kernel<<<blocks((size_t) n * C), 256>>>(hs + C, hb, (size_t) n * C);
        launched("merge");
        gemm(mm1_w_, hb, mlp_.as<float>(), M_, T, 4 * C, 0.0f);
        bias_gelu_kernel<<<blocks((size_t) T * M_), 256>>>(mlp_.as<float>(), nullptr, M_, (size_t) T * M_, 1, hb);
        launched("mm1");
        gemm(mm2_w_, hb, out_.as<float>(), E_, T, M_, 0.0f);
        ck(cudaMemcpy(host_out_.data(), out_.p, (size_t) T * E_ * 4, cudaMemcpyDeviceToHost), "the rows back");
        return host_out_.data();
    }

private:
    int C_ = 0, F_ = 0, L_ = 0, H_ = 0, E_ = 0, M_ = 0, qc_ = 0;
    float eps_ = 1e-5f;
    Dev patch_, pos_, cls_, cls_pos_, pre_w_, pre_b_, mm1_w_, mm2_w_;
    std::unique_ptr<InkLayer[]> layers_;
    Dev rgb_, pf_, h_, half_, qkv_, o_, t_, mlp_, sc_, out_;
    std::vector<float> host_out_;
};

// ---- DeepSeek-V4.1-Flash 1214, native tower ported from Project Maya's src/ds4/ds4_vision.cu ---------------
using abyss::vision::Dsv41Geometry;
using abyss::vision::Dsv41Tower;

uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float f16_to_f32_host(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3ffu;
            f = sign | ((uint32_t) (e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7f800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

class Dsv41Encoder : public Encoder {
public:
    Dsv41Encoder(const std::string& mmproj, int cap) : Encoder(mmproj, cap, false) {
        if (projector_type(f_) != "deepseek41v")
            fail("this encoder reads DeepSeek V4.1's deepseek41v mmproj, not '" + projector_type(f_) + "'");
        Dsv41Geometry g;
        g.layers = (int) num("clip.vision.block_count");
        g.dim = (int) num("clip.vision.embedding_length");
        g.heads = (int) num("clip.vision.attention.head_count");
        g.inter = (int) num("clip.vision.feed_forward_length");
        g.patch = (int) num("clip.vision.patch_size");
        g.merge = (int) num("clip.vision.projector.scale_factor");
        g.out = (int) num("clip.vision.projection_dim");
        if (const strata::MetaValue* e = f_.get("clip.vision.attention.layer_norm_epsilon"); e && e->is_num())
            g.eps = (float) e->num();
        g.theta = 10000.0f;
        g.max_tokens = std::min(cap, 1024);   // DeepSeek's own max_image_tokens; larger spans do not fit the tower
        if (g.patch != 14 || g.merge != 3 || g.dim != 1024 || g.heads != 16 || g.inter != 2816 || g.out != 5120 ||
            g.layers <= 0)
            fail("unexpected DeepSeek V4.1 vision geometry");
        g_ = g;
        E_ = g.out;
        build_sources();
        load_markers();
        std::string err;
        if (!tower_.load(g, 0, [this](const std::string& name, std::vector<int64_t>& shape, void* dst) {
                return read_source(name, shape, dst);
            }, err))
            fail(err);
    }
    ~Dsv41Encoder() override { if (held_room_) cudaFree(held_room_); }
    int n_embd() const override { return E_; }
    int token_px() const override { return 0; }
    void set_measure(bool on) override { hold_room_ = on; }
    bool warmup_picture(int cap, std::vector<uint8_t>& rgb, int& w, int& h) override {
        const int lim = std::min(cap, g_.max_tokens);
        int side = 1;
        for (int k = 1; k * (k + 1) + 2 <= lim; ++k) side = k;
        w = h = side * g_.merge * g_.patch;
        rgb.assign((size_t) w * h * 3, 128);
        return true;
    }
    const float* encode(const uint8_t* rgb, int w, int h, int& nx, int& ny) override {
        if (w <= 0 || h <= 0 || w % g_.patch != 0 || h % g_.patch != 0)
            fail("vision: prepared image sides must be multiples of " + std::to_string(g_.patch));
        // Maya's tower holds no VRAM between pictures: borrow its ~476 MiB room (at the 1024-token cap) for this
        // encode and give it back before returning (the weights stay in host RAM).  --measure keeps it until the
        // process exits so the server's footprint probe sees it.
        uint8_t* room = nullptr;
        bool owned = false;
        if (hold_room_) {
            if (held_room_ == nullptr) {
                void* p = nullptr;
                ck(cudaMalloc(&p, tower_.room_bytes()), "vision: work room");
                held_room_ = static_cast<uint8_t*>(p);
            }
            room = held_room_;
        } else {
            void* p = nullptr;
            ck(cudaMalloc(&p, tower_.room_bytes()), "vision: work room");
            room = static_cast<uint8_t*>(p);
            owned = true;
        }
        std::vector<uint16_t> rows;
        int nh = 0, nw = 0;
        std::string err;
        const bool ok = tower_.encode(rgb, w, h, room, rows, nh, nw, err);
        if (owned) cudaFree(room);
        if (!ok) fail(err);
        const int span = nh * (nw + 1) + 2;
        if (span > g_.max_tokens) fail("vision: image is more than the token cap");
        const size_t E = (size_t) E_;
        host_out_.assign((size_t) span * E, 0.0f);
        auto put_marker = [&](int row, const std::vector<float>& m) {
            std::memcpy(host_out_.data() + (size_t) row * E, m.data(), E * sizeof(float));
        };
        auto put_bf16 = [&](int row, const uint16_t* src) {
            float* dst = host_out_.data() + (size_t) row * E;
            for (size_t k = 0; k < E; ++k) {
                const uint32_t u = (uint32_t) src[k] << 16;
                std::memcpy(&dst[k], &u, sizeof(float));
            }
        };
        put_marker(0, mark_[0]);
        int row = 1;
        for (int i = 0; i < nh; ++i) {
            for (int j = 0; j < nw; ++j) put_bf16(row++, rows.data() + (size_t) (i * nw + j) * E);
            put_marker(row++, mark_[1]);
        }
        put_marker(row++, mark_[2]);
        if (row != span) fail("vision: internal row count mismatch");
        nx = span;
        ny = 1;
        return host_out_.data();
    }

private:
    struct Source {
        std::vector<std::string> tensors;
        std::vector<int64_t> shape;
    };
    bool read_source(const std::string& name, std::vector<int64_t>& shape, void* dst) {
        auto it = sources_.find(name);
        if (it == sources_.end()) return false;
        const Source& s = it->second;
        shape = s.shape;
        size_t expect = 1;
        for (int64_t d : s.shape) expect *= (size_t) d;
        if (dst == nullptr) {
            size_t total = 0;
            for (const auto& tn : s.tensors) {
                const strata::TensorInfo* t = f_.find(tn);
                if (!t) return false;
                total += (size_t) t->elements();
            }
            if (total != expect) fail("vision: " + name + ": source element count mismatch");
            return true;
        }
        uint16_t* out = static_cast<uint16_t*>(dst);
        for (const auto& tn : s.tensors) {
            const strata::TensorInfo* t = f_.find(tn);
            if (!t) return false;
            const size_t n = (size_t) t->elements();
            copy_bf16(*t, tn, out, n);
            out += n;
        }
        return true;
    }
    void copy_bf16(const strata::TensorInfo& t, const std::string& tn, uint16_t* dst, size_t n) {
        const uint8_t* src = f_.tensor_data(t);
        if (t.type == 30) {   // BF16
            std::memcpy(dst, src, n * sizeof(uint16_t));
            return;
        }
        if (t.type == 0) {    // F32
            const float* s = reinterpret_cast<const float*>(src);
            for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_host(s[i]);
            return;
        }
        if (t.type == 1) {    // F16
            const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_host(f16_to_f32_host(s[i]));
            return;
        }
        if (t.type == 8) {    // Q8_0: 32 values in 34 bytes (fp16 scale, 32 int8)
            if (n % 32 != 0) fail("vision: " + tn + ": Q8_0 size is not a multiple of 32");
            const size_t blocks = n / 32;
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t* bp = src + b * 34;
                const uint16_t d_bits = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
                const float d = f16_to_f32_host(d_bits);
                for (int j = 0; j < 32; ++j) {
                    const int8_t q = (int8_t) bp[2 + j];
                    dst[b * 32 + (size_t) j] = f32_to_bf16_host(d * (float) q);
                }
            }
            return;
        }
        fail("vision: " + tn + " is " + t.type_name() + "; use a Q8_0, BF16, F16 or F32 mmproj");
    }
    void add_source(const std::string& canonical, std::vector<std::string> tensors, std::vector<int64_t> shape) {
        sources_[canonical] = Source{std::move(tensors), std::move(shape)};
    }
    void build_sources() {
        const int D = g_.dim, I = g_.inter, P = g_.patch, M = g_.merge, O = g_.out;
        add_source("vision.patch_embed.proj.weight", {"v.patch_embd.weight"}, {D, (int64_t) 3 * P * P});
        add_source("vision.patch_embed.proj.bias", {"v.patch_embd.bias"}, {D});
        add_source("vision.norm.weight", {"v.post_ln.weight"}, {D});
        add_source("aligner.w1.weight", {"mm.1.weight"}, {O, (int64_t) D * M * M});
        add_source("aligner.w1.bias", {"mm.1.bias"}, {O});
        add_source("aligner.w2.weight", {"mm.2.weight"}, {O, O});
        add_source("aligner.w2.bias", {"mm.2.bias"}, {O});
        for (int l = 0; l < g_.layers; ++l) {
            const std::string c = "vision.blocks." + std::to_string(l) + ".";
            const std::string m = "v.blk." + std::to_string(l) + ".";
            add_source(c + "norm1.weight", {m + "ln1.weight"}, {D});
            add_source(c + "norm2.weight", {m + "ln2.weight"}, {D});
            add_source(c + "attn.wqkv.weight", {m + "attn_qkv.weight"}, {3 * D, D});
            add_source(c + "attn.wqkv.bias", {m + "attn_qkv.bias"}, {3 * D});
            add_source(c + "attn.wo.weight", {m + "attn_out.weight"}, {D, D});
            add_source(c + "attn.wo.bias", {m + "attn_out.bias"}, {D});
            add_source(c + "mlp.w1.weight", {m + "ffn_gate.weight", m + "ffn_up.weight"}, {2 * I, D});
            add_source(c + "mlp.w2.weight", {m + "ffn_down.weight"}, {D, I});
        }
    }
    void load_markers() {
        const char* names[3] = {"v.token_embd.img_start", "v.image_newline", "v.token_embd.img_end"};
        for (int i = 0; i < 3; ++i) {
            const strata::TensorInfo* t = f_.find(names[i]);
            if (!t) fail(std::string("vision: the mmproj has no ") + names[i]);
            if (t->elements() != (uint64_t) E_) fail(std::string("vision: ") + names[i] + ": unexpected size");
            const uint8_t* raw = f_.tensor_data(*t);
            mark_[i].resize((size_t) E_);
            if (t->type == 0) {
                std::memcpy(mark_[i].data(), raw, (size_t) E_ * 4);
            } else if (t->type == 30) {
                const uint16_t* s = reinterpret_cast<const uint16_t*>(raw);
                for (int k = 0; k < E_; ++k) {
                    const uint32_t u = (uint32_t) s[k] << 16;
                    std::memcpy(&mark_[i][(size_t) k], &u, 4);
                }
            } else if (t->type == 1) {
                const uint16_t* s = reinterpret_cast<const uint16_t*>(raw);
                for (int k = 0; k < E_; ++k) mark_[i][(size_t) k] = f16_to_f32_host(s[k]);
            } else {
                fail(std::string("vision: ") + names[i] + " is " + t->type_name() + " (F32/BF16/F16 expected)");
            }
        }
    }
    Dsv41Geometry g_;
    int E_ = 0;
    Dsv41Tower tower_;
    uint8_t* held_room_ = nullptr;
    bool hold_room_ = false;
    std::map<std::string, Source> sources_;
    std::vector<float> mark_[3];
    std::vector<float> host_out_;
};

// the encoder the mmproj's projector type names
std::unique_ptr<Encoder> open_encoder(const std::string& mmproj, int cap) {
    std::string pt;
    {
        strata::GgufFile f(mmproj);
        pt = projector_type(f);
    }
    if (pt == "inkling2v") return std::make_unique<InkEncoder>(mmproj, cap);
    if (pt == "ling3vl" || pt == "qwen3vl_merger") return std::make_unique<LingEncoder>(mmproj, cap);
    if (pt == "deepseek41v") return std::make_unique<Dsv41Encoder>(mmproj, cap);
    fail("abyss-vision reads Ling-3.x's (ling3vl), Qwen4's (qwen3vl_merger), Inkling 2's (inkling2v) and "
         "DeepSeek V4.1's (deepseek41v) mmproj files, not '" + pt + "'");
}

bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

// the server's prepared picture: int32 {'LVI1', w, h} + RGB bytes
bool read_picture(const std::string& path, std::vector<uint8_t>& rgb, int& w, int& h, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot read the picture " + path; return false; }
    int32_t hdr[3] = {0, 0, 0};
    const bool ok = std::fread(hdr, sizeof hdr, 1, f) == 1 && hdr[0] == 0x3149564C && hdr[1] > 0 && hdr[2] > 0 &&
                    hdr[1] <= 65536 && hdr[2] <= 65536;
    if (!ok) {
        std::fclose(f);
        err = "not a prepared picture (abyss-vision reads the server's LVI1 files; the server resizes the image)";
        return false;
    }
    w = hdr[1];
    h = hdr[2];
    rgb.resize((size_t) w * h * 3);
    const bool full = std::fread(rgb.data(), 1, rgb.size(), f) == rgb.size();
    std::fclose(f);
    if (!full) { err = "short picture file " + path; return false; }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj;
    int cap = 4096;
    bool warm = true, measure = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model" || a == "--threads") (void) next();   // (strata-vision's; not needed here)
        else if (a == "--gpu" || a == "--no-flash-attn") {}           // always on the GPU, full-precision attention
        else if (a == "--max-tokens") cap = std::atoi(next().c_str());
        else if (a == "--no-warmup") warm = false;
        else if (a == "--measure") measure = true;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty() || cap < 4) {
        std::fprintf(stderr, "usage: abyss-vision --mmproj <mmproj.gguf> [--max-tokens N] [--measure] [--no-warmup]\n");
        return 2;
    }
    size_t free0 = 0, total0 = 0;
    std::unique_ptr<Encoder> enc;
    try {
        ck(cudaSetDevice(0), "the GPU");
        ck(cudaFree(nullptr), "the GPU context");
        ck(cudaMemGetInfo(&free0, &total0), "the GPU's memory");
        enc = open_encoder(mmproj, cap);
        enc->set_measure(measure);
        if (warm || measure) {   // the largest picture once: the work buffers and cuBLAS's workspace in use now
            std::vector<uint8_t> grey;
            int side_w = 0, side_h = 0;
            if (!enc->warmup_picture(cap, grey, side_w, side_h))
                fail("this encoder has no valid warm-up picture");
            int nx = 0, ny = 0;
            enc->encode(grey.data(), side_w, side_h, nx, ny);
            std::fprintf(stderr, "abyss-vision: warmed up at %d image tokens\n", nx * ny);
        }
    } catch (const Fail& e) {
        std::printf("ERR %s\n", e.msg.c_str());
        std::fflush(stdout);
        return 1;
    } catch (const std::exception& e) {
        std::printf("ERR %s\n", e.what());
        std::fflush(stdout);
        return 1;
    }
    if (measure) {
        size_t free1 = 0, total1 = 0;
        cudaMemGetInfo(&free1, &total1);
        // (this process's context is in free0 already: base is what the device had in use, this context included)
        std::printf("MEM %zu %zu %zu\n", free0 > free1 ? free0 - free1 : (size_t) 0, total0 - free0, total0);
        std::fflush(stdout);
        return 0;
    }
    std::printf("READY %d\n", enc->n_embd());
    std::fflush(stdout);
    std::string line;
    std::vector<uint8_t> rgb;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, out, err;
        if (!parse_enc(line, img, out)) { std::printf("ERR expected: ENC <picture> <output>\n"); std::fflush(stdout); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        int w = 0, h = 0, nx = 0, ny = 0;
        const float* rows = nullptr;
        if (read_picture(img, rgb, w, h, err)) {
            try {
                rows = enc->encode(rgb.data(), w, h, nx, ny);
            } catch (const Fail& e) {
                err = e.msg;
            }
        }
        if (err.empty()) {
            const int n = nx * ny, E = enc->n_embd();
            std::FILE* f = std::fopen(out.c_str(), "wb");
            if (!f) err = "cannot write " + out;
            if (f) {
                const int32_t hdr[5] = {0x31455653, n, nx, ny, E};
                const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                                std::fwrite(rows, sizeof(float) * (size_t) E, (size_t) n, f) == (size_t) n;
                std::fclose(f);
                if (!ok) err = "short write to " + out;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (ok) std::printf("OK %d %d %d %.0f\n", n, nx, ny, ms);
            }
        }
        if (!err.empty()) std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
    }
    return 0;
}
