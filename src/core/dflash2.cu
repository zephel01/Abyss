// src/core/dflash2.cu - DFlash 2, Qwen3.8-Flash-Next's block drafter (nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF,
// arch dflash), loaded with STRATA_Q4X_DFLASH=<the GGUF> on a qwen4exp target.  Five small dense layers read the
// target's residual entering layers 6/16/26/36/46 and propose up to 5 tokens of a verify window at once.  The arithmetic
// (worklog/2026-11-04_dflash2-survey.md; the numpy reference is Abyss-tools bench/dflash2/dfl2_probe.py, taken from
// llama.cpp's src/models/dflash.cpp and common/speculative.cpp):
//   * the context: feat[p] = [h6; h16; h26; h36; h46], h_L the mean of the 4 streams entering layer L at position p;
//     g = rms(fc feat) * enc.output_norm; each drafter layer's K = rope_p(rms_head(wk g) * k_norm), V = wv g, kept in a
//     ring of kRing positions (FP16, positions mod kRing); a draft reads the last kRing of them;
//   * the block: [y, mask x n] (y the pending token, the mask token's embedding after it, both the TARGET's
//     token_embd) at positions pos .. pos + n.  A layer: attn_norm -> the conv's side 0 (dyn = attn_conv_proj xn,
//     w[side][tap][c] = base[side][tap][c] + dyn[side][tap][c / 16], out[t] = w0 x[t] + w1 x[t - 1] inside the block)
//     -> q / k / v, the per-head q / k norms, NEOX RoPE over 128 dims (base 1e4) -> attention over the context and the
//     whole block (no mask; 32 q heads over 8 kv heads) -> wo -> the conv's side 1 (the same dyn) -> the residual; the
//     FFN the same shape (ffn_norm, ffn_conv_proj, SwiGLU 7680).  output_norm, the TARGET's output head: row i
//     proposes the token at position pos + i (DSpark's row i proposes pos + i + 1);
//   * the selector: each row's top-16 logits are its candidates, score = logit + sum_r succ[cand][r] pred[prev][r]
//     gate_i[r] (gate = selector_hidden hn, prev the row before's pick, row 1's y), a greedy walk; a row whose pick
//     has confidence 1 / sum exp(s - s_max) below STRATA_Q4X_DFLASH_PMIN (default 0.9) ends the drafts.
// The context follows the sequence as DSpark's does: the token path, the verify window (the kept columns, at
// spec_rewind) and the prompt path (a chunk's last kRing rows) leave their features, dflash_commit turns them into
// ring rows.
// The dense qwen35 (Qwen3.8-27B, 2026-11-18): STRATA_Q35_DFLASH=<z-lab's Qwen3.8-27B-DFlash2 GGUF> - the same layers at
// the target's width (5120, ff 17408, Q4_K / Q6_K weights, a Q4_K selector, RoPE base 1e7, mask token from the GGUF),
// the features the one residual entering layers 6/20/34/48/62 (token path, verify window, prompt chunks), up to 7
// drafts a step with no confidence floor (the decode cuts the width, generate.cpp), the products on MMQ (dmm), and the
// NextN block kept beside it (dfl_pick_: the decode picks a step's drafter).
#include "glm_fast_state.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/core/knobs.hpp"
#include "strata/kernels/dsv4_fast.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include "strata/qtypes.hpp"

#include <functional>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(STRATA_USE_HIP)
#include <nvtx3/nvToolsExt.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

namespace gf = strata::kernels::glmf;
namespace ds = strata::kernels::dsv4;

namespace {
constexpr size_t kQ8 = 36;     // bytes of a q8_1 block (32 values)
constexpr int kL = 5;          // drafter layers = feature layers
constexpr int kRing = 2048;    // the context window (the GGUF's sliding_window), positions mod kRing
constexpr int kCh = 256;       // the commit's rows a pass
constexpr int kHD = 128, kNH = 32, kNKV = 8, kRank = 256, kTopK = 16, kGrp = 16;   // (kNH / kNKV: Flash-Next's)
constexpr int kNbMax = 8;      // y + 7 masks (the GGUF's block_size; Flash-Next's default 5 drafts, the 27B's 7)
constexpr int kTkCh = 64;      // the top-k's chunks a row
constexpr int kQ8_0 = 8, kF32 = 0;

// a draft's step values the kernels read on the device (so one captured graph serves every draft)
struct DflPar {
    long long pos, lo;   // y's position, the context's first
    int n_ctx, pad;
};

struct DflLayer {
    WSlot q, k, v, o, gate, up, down, acp, fcp;
    float *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *acb = nullptr,
          *fcb = nullptr;
    __half *rk = nullptr, *rv = nullptr;   // [kRing][kNKV * kHD]
};

struct DflState {
    std::unique_ptr<strata::GgufFile> gguf;
    DflLayer L[kL];
    WSlot fc, sel_h;
    const uint8_t *sel_pred = nullptr, *sel_succ = nullptr;   // Q8_0 rows [V][256]
    float *enc_norm = nullptr, *out_norm = nullptr, *emb_mask = nullptr;
    int cap[kL] = {6, 16, 26, 36, 46};
    int n_max = 5, nb = 6, mask = 248077, ff = 7680, sel_type = 8;
    int nh = kNH, nkv = kNKV, causal = 0;   // (Qwen4-35B-A3B's: 16 / 2, causal - the GGUF's keys)
    bool feat_x = false;   // the features: the layer's mixed input (dflash_capture_x), not the streams' mean
    bool dense = false;   // the dense qwen35 target (Qwen3.8-27B): one residual stream, not qwen4exp's 4
    // the dense target's drafter: its products (and the head's) on the int8 tensor cores (MMQ) instead of mvn - at 8
    // columns mvn's Q4_K / Q8_0 dot products were compute-bound (the head 1.54 ms for 1.35 GB, gate / up 0.6 TB/s);
    // the drafts are only proposals (the verify window decides), so another sum order changes nothing kept.
    // STRATA_Q35_DFLASH_MMQ=0: mvn as Flash-Next's
    std::unique_ptr<strata::prefill::mmq::Context> mq;
    void* mq_x = nullptr;              // the q8_1 activations
    int32_t *mq_ids = nullptr, *mq_bounds = nullptr;   // the identity; {0, r} at 2 r
    bool warm = false;                 // (a first draft ran outside the graph: MMQ's scratch pool allocated)
    bool primed = false;               // (dflash_reset's warm-up drafts ran)
    float p_min = 0.9f, eps = 1e-6f, rope_base = 10000.0f;   // (0.9: list +4%, code even against 0.75 on an RTX 5090)
    // features: the token's / the window's columns ([kVerifyMax][5 E]) and a prompt chunk's last rows ([kRing][5 E])
    float *feat = nullptr, *feat_p = nullptr;
    void* featq = nullptr;
    // the dense target's decode rows waiting for their commit ([kCh][5 E]): one pass when a draft needs them or the
    // buffer is full, not a pass a step (Qwen3.8-27B ja at 128K: the steps' own commits cost 1.1% with the NextN
    // block drafting nearly every step)
    float* pend = nullptr;
    std::vector<uint8_t> cjk;   // (the dense target's vocab: 1 a piece with kana / CJK ideographs / CJK punctuation)
    int pend_n = 0, pend_h = 0, pend_off = 0;   // (a ring: pend_h its oldest row; pend_off the commit's first row)
    int64_t pend_p0 = 0;
    bool from_pend = false;
    float *gpre = nullptr, *gv = nullptr, *kk = nullptr, *vv = nullptr;   // the commit's pass
    void* gq = nullptr;
    // the draft
    float *x = nullptr, *xn = nullptr, *dyn = nullptr, *xc = nullptr, *q = nullptr, *kb = nullptr, *vb = nullptr,
          *o = nullptr, *a = nullptr, *gt = nullptr, *up = nullptr, *f = nullptr, *hn = nullptr, *logits = nullptr,
          *gate = nullptr, *tk_v = nullptr, *res_conf_d = nullptr;
    void *xnq = nullptr, *xcq = nullptr, *oq = nullptr, *gq2 = nullptr, *hnq = nullptr;
    int *tk_i = nullptr, *res_d = nullptr;
    int *y_h = nullptr, *y_d = nullptr, *res_h = nullptr;
    float *res_conf_h = nullptr, *emb_h = nullptr;
    float2 *rope_d = nullptr, *rope_c = nullptr;   // the RoPE angles: the draft's rows, a commit pass's rows
    DflPar *par_h = nullptr, *par_d = nullptr;
    // the draft as one CUDA graph (STRATA_Q4X_DFLASH_GRAPH=0: launched kernel by kernel)
    bool graph_on = true;
    // STRATA_Q4X_DFLASH_HEAD2 (default 1): the drafts' logits through a 2-bit copy of a Q8_0 / Q6_K output head, the best rows
    // exact (glmf::head2) - the drafts only propose, the verify window decides every token
    void* head2 = nullptr;
    bool head2_made = false;
    cudaStream_t gs = nullptr;
    cudaGraphExec_t gexec = nullptr;
    size_t att_smem = 0;
    std::vector<void*> allocs;
    size_t bytes = 0;
    FILE* dump = nullptr;
    int launch_err0 = 0;
    int64_t ctx_lo = 0, ctx_end = 0, win_p0 = -1;
    int win_T = 0;
    uint64_t drafts = 0, drafted = 0, commits = 0;
    double ms_draft = 0.0;
    uint64_t hist[kNbMax + 1] = {};
};

// ------------------------------------------------------------------------------------------------ kernels
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// a block's sum (blockDim a multiple of 32, <= 1024); every thread gets it
__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = lane < nw ? sh[lane] : 0.0f;
    r = warp_sum(r);
    return r;
}
__device__ float block_max(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float r = lane < nw ? sh[lane] : -INFINITY;
    r = warp_max(r);
    return r;
}

// a q8_1 block (glm_fast's layout: the scale and the sum as FP16, 32 int8) from 32 values held one per lane - the
// arithmetic of gf::quantize_q8_1's kernel, so the activations the GEMVs read are the same bytes
struct Q81 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == kQ8, "q8_1 block");
__device__ __forceinline__ void q81_store_warp(float v, Q81* dst, int lane) {
    const float amax = warp_max(fabsf(v));
    const float sum = warp_sum(v);
    const float d = fminf(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f ? 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds = make_half2(d, fmaxf(-65504.0f, fminf(65504.0f, sum)));
}

// y[row] = rms(x[row]) * w (rows ldx / ldy floats apart; 256 threads, E a multiple of 256, <= 256 kRmsPer), and the
// row as q8_1 blocks into yq (E / 32 blocks a row; null: none) - a warp's 32 values a block
constexpr int kRmsPer = 32;
__global__ void __launch_bounds__(256) k_rms(const float* __restrict__ x, int ldx, const float* __restrict__ w,
                                             float eps, int E, float* __restrict__ y, int ldy, Q81* __restrict__ yq) {
    __shared__ float sh[32];
    const float* xr = x + (size_t) blockIdx.x * ldx;
    float xv[kRmsPer], wv[kRmsPer];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kRmsPer; ++k) {   // (w's reads go out with x's, ahead of the sum)
        const int i = threadIdx.x + k * 256;
        if (i < E) {
            xv[k] = xr[i];
            wv[k] = w[i];
        }
    }
#pragma unroll
    for (int k = 0; k < kRmsPer; ++k)
        if (threadIdx.x + k * 256 < E) ss += xv[k] * xv[k];
    ss = block_sum(ss, sh);
    const float r = rsqrtf(ss / (float) E + eps);
    float* yr = y + (size_t) blockIdx.x * ldy;
    Q81* qr = yq != nullptr ? yq + (size_t) blockIdx.x * (E / 32) : nullptr;
#pragma unroll
    for (int k = 0; k < kRmsPer; ++k) {
        const int i = threadIdx.x + k * 256;
        if (i < E) {
            const float v = xv[k] * r * wv[k];
            yr[i] = v;
            if (qr != nullptr) q81_store_warp(v, qr + i / 32, threadIdx.x & 31);
        }
    }
}

// the two-tap conv over the block's rows: w_tap[c] = base[tap][c] + dyn[t][off + tap * G + c / grp], out[t] = w0 x[t] +
// w1 x[t - 1] (x[-1] = 0); res != null: res[t] += out[t] instead of out
// (out's rows also as q8_1 blocks into outq when not null: E a multiple of 32)
__global__ void k_conv(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_ld, int off, int G, int grp,
                       const float* __restrict__ base, int E, float* __restrict__ out, float* __restrict__ res,
                       Q81* __restrict__ outq) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= E) return;
    const float* d = dyn + (size_t) t * dyn_ld + off;
    const float w0 = base[c] + d[c / grp], w1 = base[E + c] + d[G + c / grp];
    const float prev = t > 0 ? x[(size_t) (t - 1) * E + c] : 0.0f;
    const float v = w0 * x[(size_t) t * E + c] + w1 * prev;
    if (res != nullptr) {
        res[(size_t) t * E + c] += v;
    } else {
        out[(size_t) t * E + c] = v;
        if (outq != nullptr) q81_store_warp(v, outq + ((size_t) t * E + c) / 32, threadIdx.x & 31);
    }
}

// the RoPE angles of rows pos0 .. pos0 + rows - 1, once for every head and layer: tab[row][i] = (cos, sin) of
// (pos0 + row) * base^(-2 i / 128), in double as k_norm_rope computed them a head (the same floats)
__global__ void k_rope_tab(long long pos0, const DflPar* __restrict__ par, int rows, float base,
                           float2* __restrict__ tab) {
    if (par != nullptr) pos0 = par->pos;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= rows * (kHD / 2)) return;
    const int row = k / (kHD / 2), i = k % (kHD / 2);
    const double inv = pow((double) base, -2.0 * (double) i / (double) kHD);
    double sn, cs;
    sincos((double) (pos0 + row) * inv, &sn, &cs);
    tab[k] = make_float2((float) cs, (float) sn);
}

// per head (blockIdx.x) of row blockIdx.y: rms * w (w null: none), NEOX RoPE from tab (row blockIdx.y's angles; null:
// none); the result in place (ring null) or as FP16 into ring row (pos0 + row) % ring_n.  Heads nh0 and up are a
// second tensor's (x2 / w2 / ld2: the draft's k beside its q, one launch)
__global__ void k_norm_rope(float* __restrict__ x, int ld, const float* __restrict__ w, float eps, long long pos0,
                            const float2* __restrict__ tab, __half* __restrict__ ring, int ring_n, int ring_ld,
                            int nh0, float* __restrict__ x2, int ld2, const float* __restrict__ w2) {
    __shared__ float sh[32];
    __shared__ float buf[kHD];
    const int d = threadIdx.x, row = blockIdx.y;
    int h = blockIdx.x;
    if (h >= nh0) {
        h -= nh0;
        x = x2;
        ld = ld2;
        w = w2;
    }
    float* xr = x + (size_t) row * ld + (size_t) h * kHD;
    float v = xr[d];
    if (w != nullptr) {
        const float ss = block_sum(v * v, sh);
        v = v * rsqrtf(ss / (float) kHD + eps) * w[d];
    }
    buf[d] = v;
    __syncthreads();
    const long long pos = pos0 + row;
    if (tab != nullptr) {
        const int i = d & (kHD / 2 - 1);
        const float2 cs = tab[(size_t) row * (kHD / 2) + i];
        const float a = buf[i], b = buf[i + kHD / 2];
        v = d < kHD / 2 ? a * cs.x - b * cs.y : a * cs.y + b * cs.x;
    }
    if (ring != nullptr) ring[(size_t) (pos % ring_n) * ring_ld + (size_t) h * kHD + d] = __float2half(v);
    else xr[d] = v;
}

// attention of block row blockIdx.y for the 4 q heads of kv head blockIdx.x over the context's n_ctx ring rows
// (positions par->lo ..) and the block's nb rows (kb / vb, [nb][kNKV * kHD] floats); kAttT = 512 threads, the 4 heads'
// scores in dynamic shared memory ([4][n_ctx + nb]).  Each head's arithmetic is the one-head 128-thread kernel's: a
// dot is 32 lanes' 4-term partials summed by the xor butterfly (16, 8, 4, 2, 1 - here the 4 heads' butterflies share
// their shuffles, each pair added as there), times the scale; the softmax sum over 128 threads at stride 128 and its
// 4 warps' block sum; the values summed in order j = 0 .. - the same floats.  The ring's K / V rows come in chunks of
// kAttCh through shared memory (16-byte loads of the whole block, the next chunk's in flight while this one is used),
// read once for the 4 heads; thread (g, d) = (threadIdx.x / 128, threadIdx.x % 128) sums head g's values at dim d
// HIP: 64-row chunks - an AMD workgroup has 64 KB of LDS, and 128 rows (32 KB static) + the ring's scores (4 heads
// x (2048 + block) floats, 32.1 KB dynamic) went over it: the drafter was refused at load on every Radeon
// ("not loaded - the pinned buffers").  The rows are summed in the same order j = 0 .. either way
#if defined(STRATA_USE_HIP)
constexpr int kAttCh = 64;
#else
constexpr int kAttCh = 128;
#endif
constexpr int kAttT = 512, kAttPer = kAttCh * kHD / 8 / kAttT;   // (16-byte pieces a thread a chunk)
constexpr int kHpk = 4;   // q heads a block (a kv head's 4 - Flash-Next's 32 / 8 - or a quarter of Qwen4's 8: 16 / 2)
static_assert(kHpk == 4 && kAttT == kHpk * kHD, "the attention's layout");
__device__ __forceinline__ void attn_chunk_load(const __half* __restrict__ ring, int64_t ring0, int ring_n, int kvh,
                                                int c0, int n_ctx, int KVD, uint4 (&r)[kAttPer]) {
#pragma unroll
    for (int u = 0; u < kAttPer; ++u) {
        const int piece = u * kAttT + threadIdx.x, row = piece / (kHD / 8), col = piece % (kHD / 8);
        const int j = c0 + row;
        if (j < n_ctx) {
            int64_t rr = ring0 + j;
            if (rr >= ring_n) rr -= ring_n;
            r[u] = *reinterpret_cast<const uint4*>(ring + (size_t) rr * KVD + (size_t) kvh * kHD + col * 8);
        } else {
            r[u] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}
__device__ __forceinline__ void attn_chunk_store(__half* __restrict__ buf, const uint4 (&r)[kAttPer]) {
#pragma unroll
    for (int u = 0; u < kAttPer; ++u) reinterpret_cast<uint4*>(buf)[u * kAttT + threadIdx.x] = r[u];
}
// the 4 heads' dots of one K row (kv: this lane's 4 dims; qv[g]: head g's): each the xor butterfly of the lanes'
// partials, the 4 sharing shuffles - lanes 0-7 end with head 0's, 8-15 head 2's, 16-23 head 1's, 24-31 head 3's
__device__ __forceinline__ float attn_dot4(const float4 (&qv)[kHpk], const float4 kv, int lane) {
    float p[kHpk];
#pragma unroll
    for (int g = 0; g < kHpk; ++g) p[g] = qv[g].x * kv.x + qv[g].y * kv.y + qv[g].z * kv.z + qv[g].w * kv.w;
    const bool hi = (lane & 16) != 0, m8 = (lane & 8) != 0;
    // o = 16: the low half keeps heads 0 / 2, the high half heads 1 / 3
    const float r1 = __shfl_xor_sync(0xffffffffu, hi ? p[0] : p[1], 16);
    const float r2 = __shfl_xor_sync(0xffffffffu, hi ? p[2] : p[3], 16);
    const float x = (hi ? p[1] : p[0]) + r1, y = (hi ? p[3] : p[2]) + r2;
    // o = 8: lanes without bit 8 keep x (heads 0 / 1), with it y (heads 2 / 3)
    const float r3 = __shfl_xor_sync(0xffffffffu, m8 ? x : y, 8);
    float z = (m8 ? y : x) + r3;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    return z;
}
__global__ void __launch_bounds__(kAttT) k_attn(const float* __restrict__ q, const __half* __restrict__ rk,
                                                const __half* __restrict__ rv, const DflPar* __restrict__ par, int ring_n,
                                                const float* __restrict__ kb, const float* __restrict__ vb, int nb,
                                                float scale, float* __restrict__ out, Q81* __restrict__ outq, int nh,
                                                int nkv, int causal) {
    extern __shared__ float sc[];
    __shared__ float sh[32], sh2[32];
    __shared__ float lsum[kHpk], mx[kHpk];
    __shared__ __align__(16) __half cb[kAttCh * kHD];
    constexpr int kW = kAttT / 32;
    // block blockIdx.x: q heads 4 x .. 4 x + 3 over their kv head; causal: row t reads block rows 0 .. t alone
    const int h0 = blockIdx.x * kHpk, kvh = h0 / (nh / nkv), t = blockIdx.y;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const long long lo = par->lo;
    const int n_ctx = par->n_ctx;
    if (causal) nb = t + 1;
    const int S = n_ctx + nb, KVD = nkv * kHD;
    // which head this lane's dot result is (attn_dot4's layout)
    const int my_g = ((lane >> 4) & 1) | (((lane >> 3) & 1) << 1);
    const bool writer = (lane & 7) == 0;
    float4 qv[kHpk];
#pragma unroll
    for (int g = 0; g < kHpk; ++g)
        qv[g] = *reinterpret_cast<const float4*>(q + (size_t) t * nh * kHD + (size_t) (h0 + g) * kHD + lane * 4);
    const int64_t ring0 = lo % ring_n;   // the context's first ring row; row j at (ring0 + j) mod ring_n
    uint4 pf[kAttPer];
    // ---- the scores over the ring's rows, a chunk at a time; warp wp takes the chunk's rows wp, wp + kW, ..
    if (n_ctx > 0) attn_chunk_load(rk, ring0, ring_n, kvh, 0, n_ctx, KVD, pf);
    for (int c0 = 0; c0 < n_ctx; c0 += kAttCh) {
        __syncthreads();   // (the last chunk's reads done)
        attn_chunk_store(cb, pf);
        __syncthreads();
        if (c0 + kAttCh < n_ctx) attn_chunk_load(rk, ring0, ring_n, kvh, c0 + kAttCh, n_ctx, KVD, pf);
        const int n = min(kAttCh, n_ctx - c0);
        for (int i = wp; i < n; i += kW) {
            const __half* kp = cb + (size_t) i * kHD + lane * 4;
            const __half2 k01 = *reinterpret_cast<const __half2*>(kp), k23 = *reinterpret_cast<const __half2*>(kp + 2);
            const float2 f01 = __half22float2(k01), f23 = __half22float2(k23);
            const float dot = attn_dot4(qv, make_float4(f01.x, f01.y, f23.x, f23.y), lane);
            if (writer) sc[(size_t) my_g * S + c0 + i] = dot * scale;
        }
    }
    // the block's own rows
    for (int j = n_ctx + wp; j < S; j += kW) {
        const float4 kv = *reinterpret_cast<const float4*>(kb + (size_t) (j - n_ctx) * KVD + (size_t) kvh * kHD + lane * 4);
        const float dot = attn_dot4(qv, kv, lane);
        if (writer) sc[(size_t) my_g * S + j] = dot * scale;
    }
    // (the V chunks' first loads go out before the softmax)
    if (n_ctx > 0) attn_chunk_load(rv, ring0, ring_n, kvh, 0, n_ctx, KVD, pf);
    __syncthreads();
    // ---- the softmax: head g on threads g * 128 .. + 127, as one 128-thread block
    const int g = threadIdx.x >> 7, tg = threadIdx.x & 127;
    float* sr = sc + (size_t) g * S;
    float m = -INFINITY;
    for (int j = tg; j < S; j += 128) m = fmaxf(m, sr[j]);
    m = warp_max(m);
    if (lane == 0) sh[wp] = m;
    __syncthreads();
    if (tg == 0) mx[g] = fmaxf(fmaxf(sh[4 * g], sh[4 * g + 1]), fmaxf(sh[4 * g + 2], sh[4 * g + 3]));
    __syncthreads();
    m = mx[g];
    float l = 0.0f;
    for (int j = tg; j < S; j += 128) {
        const float e = __expf(sr[j] - m);
        sr[j] = e;
        l += e;
    }
    l = warp_sum(l);
    if (lane == 0) sh2[wp] = l;
    __syncthreads();
    if ((wp & 3) == 0) {   // (block_sum's last step for a 128-thread block: lanes 0..3 its warps' sums)
        float r = lane < 4 ? sh2[wp + lane] : 0.0f;
        r = warp_sum(r);
        if (lane == 0) lsum[g] = r;
    }
    // ---- the values, in order j = 0 ..: thread (g, d)
    const int d = tg;
    float acc = 0.0f;
    for (int c0 = 0; c0 < n_ctx; c0 += kAttCh) {
        __syncthreads();   // (also: the e's and lsum before the reads)
        attn_chunk_store(cb, pf);
        __syncthreads();
        if (c0 + kAttCh < n_ctx) attn_chunk_load(rv, ring0, ring_n, kvh, c0 + kAttCh, n_ctx, KVD, pf);
        const int n = min(kAttCh, n_ctx - c0);
        const float* sp = sr + c0;
        if (n == kAttCh) {
#pragma unroll 16
            for (int i = 0; i < kAttCh; ++i) acc += sp[i] * __half2float(cb[(size_t) i * kHD + d]);
        } else {
            for (int i = 0; i < n; ++i) acc += sp[i] * __half2float(cb[(size_t) i * kHD + d]);
        }
    }
    __syncthreads();
    for (int jj = 0; jj < nb; ++jj) acc += sr[n_ctx + jj] * vb[(size_t) jj * KVD + (size_t) kvh * kHD + d];
    const size_t o = (size_t) t * nh * kHD + (size_t) (h0 + g) * kHD + d;
    const float v = acc / lsum[g];
    out[o] = v;
    q81_store_warp(v, outq + o / 32, lane);
}

// (and g as q8_1 blocks into gq: n a multiple of 32)
__global__ void k_swiglu(float* __restrict__ g, const float* __restrict__ u, int n, Q81* __restrict__ gq) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = g[i];
        const float v = a / (1.0f + __expf(-a)) * u[i];
        g[i] = v;
        q81_store_warp(v, gq + i / 32, threadIdx.x & 31);
    }
}

// rows [r][V] -> each chunk's top kTopK (value, index) - the chunk's floats in shared memory, kTopK block argmaxes
__global__ void __launch_bounds__(256) k_topk_part(const float* __restrict__ logits, int V, int chunk,
                                                   float* __restrict__ tv, int* __restrict__ ti) {
    extern __shared__ float vals[];
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int r = blockIdx.y, ch = blockIdx.x, lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int i0 = ch * chunk, n = max(0, min(chunk, V - i0));
    const float* lr = logits + (size_t) r * V + i0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) vals[i] = lr[i];
    __syncthreads();
    for (int k = 0; k < kTopK; ++k) {
        float v = -INFINITY;
        int idx = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (vals[i] > v || (vals[i] == v && i < idx)) { v = vals[i]; idx = i; }
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
            if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
        }
        if (lane == 0) { bv[wp] = v; bi[wp] = idx; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bvv = bv[0];
            int bii = bi[0];
            for (int w2 = 1; w2 < 8; ++w2)
                if (bv[w2] > bvv || (bv[w2] == bvv && bi[w2] < bii)) { bvv = bv[w2]; bii = bi[w2]; }
            const size_t o = ((size_t) r * gridDim.x + ch) * kTopK + k;
            tv[o] = bvv;
            ti[o] = bii < n ? i0 + bii : -1;
            if (bii < n) vals[bii] = -INFINITY;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float q8_0_at(const uint8_t* row, int r) {
    const uint8_t* b = row + (size_t) (r >> 5) * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(b));
    return d * (float) (int8_t) b[2 + (r & 31)];
}
// value r (< 256) of a Q4_K row of one super-block (the 27B drafter's selector): d, dmin (FP16), 12 bytes of 6-bit
// scales / mins for the 8 sub-blocks of 32, then 128 bytes of nibbles - sub-blocks 2c / 2c + 1 the low / high nibbles
// of bytes 32c .. 32c + 31; the value d sc q - dmin m
__device__ __forceinline__ float q4_k_at(const uint8_t* row, int r) {
    const float d = __half2float(*reinterpret_cast<const __half*>(row));
    const float dm = __half2float(*reinterpret_cast<const __half*>(row + 2));
    const uint8_t* sc = row + 4;
    const uint8_t* qs = row + 16;
    const int j = r >> 5, l = r & 31;
    int a, m;
    if (j < 4) {
        a = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        a = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    const uint8_t b = qs[(j >> 1) * 32 + l];
    const int q = (j & 1) ? (b >> 4) : (b & 0xF);
    return d * (float) a * (float) q - dm * (float) m;
}
__device__ __forceinline__ float sel_at(const uint8_t* row, int r, int type) {
    return type == 12 ? q4_k_at(row, r) : q8_0_at(row, r);
}

// a block a row: the row's kTopK best of its chunks' candidates (k_select's order: the larger value, then the lower
// index), left in the row's first kTopK entries - the walk below did it a row after another
__global__ void __launch_bounds__(256) k_topk_row(float* __restrict__ tv, int* __restrict__ ti, int n_cand) {
    __shared__ float cv[kTkCh * kTopK];
    __shared__ int ci[kTkCh * kTopK];
    __shared__ float bv[8];
    __shared__ int bi[8];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    float* v0 = tv + (size_t) blockIdx.x * n_cand;
    int* i0 = ti + (size_t) blockIdx.x * n_cand;
    for (int i = threadIdx.x; i < n_cand; i += blockDim.x) {
        ci[i] = i0[i];
        cv[i] = ci[i] < 0 ? -INFINITY : v0[i];
    }
    __syncthreads();
    for (int k = 0; k < kTopK; ++k) {
        float v = -INFINITY;
        int idx = 0x7fffffff;
        for (int i = threadIdx.x; i < n_cand; i += blockDim.x)
            if (cv[i] > v || (cv[i] == v && i < idx)) { v = cv[i]; idx = i; }
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
            const int i2 = __shfl_xor_sync(0xffffffffu, idx, o);
            if (v2 > v || (v2 == v && i2 < idx)) { v = v2; idx = i2; }
        }
        if (lane == 0) { bv[wp] = v; bi[wp] = idx; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bvv = bv[0];
            int bii = bi[0];
            for (int w2 = 1; w2 < 8; ++w2)
                if (bv[w2] > bvv || (bv[w2] == bvv && bi[w2] < bii)) { bvv = bv[w2]; bii = bi[w2]; }
            v0[k] = bvv;
            i0[k] = bii < n_cand ? ci[bii] : 0;
            if (bii < n_cand) cv[bii] = -INFINITY;
        }
        __syncthreads();
    }
}

// the greedy walk (one block of 256): rows 1 .. nb - 1 (tv / ti / gate index r = row - 1), each row's top kTopK out
// of its chunks' candidates, the selector's scores, the pick and its confidence; stops below p_min.  out: n, then the
// tokens; conf: the picks' confidences
__global__ void __launch_bounds__(256) k_select(const float* __restrict__ tv, const int* __restrict__ ti, int n_cand,
                                                const float* __restrict__ gate, const uint8_t* __restrict__ pred,
                                                const uint8_t* __restrict__ succ, int sel_type, const int* __restrict__ y,
                                                int rows, float p_min, int* __restrict__ out, float* __restrict__ conf) {
    __shared__ float pg[kRank];
    __shared__ float top_v[kTopK], score[kTopK];
    __shared__ int top_i[kTopK];
    __shared__ int prev, stop;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const size_t rb = sel_type == 12 ? (size_t) (kRank / 256) * 144 : (size_t) (kRank / 32) * 34;
    if (threadIdx.x == 0) {
        prev = y[0];
        stop = 0;
        out[0] = 0;
    }
    __syncthreads();
    for (int r = 0; r < rows; ++r) {
        if (threadIdx.x < kTopK) {   // (k_topk_row's)
            top_v[threadIdx.x] = tv[(size_t) r * n_cand + threadIdx.x];
            top_i[threadIdx.x] = ti[(size_t) r * n_cand + threadIdx.x];
        }
        // pred[prev] . gate_r
        for (int i = threadIdx.x; i < kRank; i += blockDim.x)
            pg[i] = sel_at(pred + (size_t) prev * rb, i, sel_type) * gate[(size_t) r * kRank + i];
        __syncthreads();
        // the scores: warp wp takes candidates 2 wp, 2 wp + 1
        for (int c = 2 * wp; c < 2 * wp + 2; ++c) {
            const uint8_t* srow = succ + (size_t) top_i[c] * rb;
            float s = 0.0f;
            for (int i = lane; i < kRank; i += 32) s += sel_at(srow, i, sel_type) * pg[i];
            s = warp_sum(s);
            if (lane == 0) score[c] = top_v[c] + s;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int b = 0;
            for (int c = 1; c < kTopK; ++c)
                if (score[c] > score[b]) b = c;
            float z = 0.0f;
            for (int c = 0; c < kTopK; ++c) z += expf(score[c] - score[b]);
            const float p = 1.0f / z;
            if (p < p_min) {
                stop = 1;
            } else {
                out[1 + r] = top_i[b];
                conf[r] = p;
                out[0] = r + 1;
                prev = top_i[b];
            }
        }
        __syncthreads();
        if (stop) break;
    }
}

int cap_slot(const DflState* D, int il) {
    for (int k = 0; k < kL; ++k)
        if (D->cap[k] == il) return k;
    return -1;
}

void rms_rows(const float* x, int ldx, const float* w, float eps, int E, int rows, float* y, int ldy, void* yq,
              cudaStream_t s) {
    k_rms<<<rows, 256, 0, s>>>(x, ldx, w, eps, E, y, ldy, (Q81*) yq);
}

// y[rows][n_out] = x[rows][n_in] . W^T: MMQ when the state has it (the weight's type covered), else mvn on xq
bool dmm(DflState* D, const WSlot& w, int n_in, int n_out, const float* x, const void* xq, float* y, int rows,
         cudaStream_t s) {
    namespace mmq = strata::prefill::mmq;
    // (rows past a multiple of 128 - Muse-Glimmer's head, 202,048 = 1,578 x 128 + 64: MMQ up to it, mvn the rest.
    // The whole head on mvn was 1.0 ms of the drafter's 3.75)
    const int na = n_out & ~127, tail = n_out - na;
    if (D->mq && mmq::supported(w.type) && n_in % 512 == 0 && na > 0 && (tail == 0 || gf::mvn_supported(w.type))) {
        mmq::quantize(x, nullptr, D->mq_x, w.type, n_in, n_in, rows, s);
        mmq::Product p;
        p.w = w.q;
        p.type = w.type;
        p.w_rows = na;
        p.w_cols = n_in;
        p.expert_bytes = mmq::matrix_bytes(w.type, na, n_in);
        p.n = 1;
        p.xq = D->mq_x;
        p.bounds = D->mq_bounds + 2 * rows;
        p.ids = D->mq_ids;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = y;
        p.ld_dst = n_out;
        D->mq->run(p, s);
        if (tail == 0) return true;
        gf::MvJob t = {(const uint8_t*) w.q + (size_t) na * gf::row_bytes(w.type, n_in), xq, x, y + na, nullptr, 1.0f, w.type, n_in, tail};
        t.ys = n_out;
        return gf::mvn(&t, 1, rows, s);
    }
    gf::MvJob j = {w.q, xq, x, y, nullptr, 1.0f, w.type, n_in, n_out};
    return gf::mvn(&j, 1, rows, s);
}

}  // namespace

// the GGUF's tokenizer.ggml.tokens in full (the reader keeps 64 items of an array)
static bool dfl_vocab(const std::string& path, std::vector<std::string>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    bool ok = false;
    const auto rd = [&](void* p, size_t n) { return std::fread(p, 1, n, f) == n; };
    const auto rstr = [&](std::string* to) {
        uint64_t n = 0;
        if (!rd(&n, 8) || n > (1u << 24)) return false;
        if (to == nullptr) return std::fseek(f, (long) n, SEEK_CUR) == 0;
        to->resize((size_t) n);
        return n == 0 || rd(&(*to)[0], (size_t) n);
    };
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    std::function<bool(uint32_t, bool)> skip = [&](uint32_t t, bool keep) -> bool {
        if (t == 8) return rstr(nullptr);
        if (t == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd(&et, 4) || !rd(&n, 8) || n > (1u << 24) || et > 12) return false;
            if (keep && et == 8) {
                out.resize((size_t) n);
                for (uint64_t i = 0; i < n; ++i)
                    if (!rstr(&out[(size_t) i])) return false;
                return true;
            }
            for (uint64_t i = 0; i < n; ++i)
                if (!skip(et, false)) return false;
            return true;
        }
        if (t > 12) return false;
        return std::fseek(f, sz[t], SEEK_CUR) == 0;
    };
    uint32_t magic = 0, ver = 0;
    uint64_t nt = 0, nk = 0;
    if (rd(&magic, 4) && rd(&ver, 4) && rd(&nt, 8) && rd(&nk, 8) && magic == 0x46554747u && ver >= 2) {
        for (uint64_t k = 0; k < nk; ++k) {
            std::string key;
            uint32_t t = 0;
            if (!rstr(&key) || !rd(&t, 4)) break;
            const bool want = key == "tokenizer.ggml.tokens";
            if (!skip(t, want)) break;
            if (want) {
                ok = !out.empty();
                break;
            }
        }
    }
    std::fclose(f);
    return ok;
}

// the pack's tokenizer/vocab.json ({"piece": id, ...}, the byte-level pieces as UTF-8): the vocab of a drafter GGUF that
// carries none (RadixArk's Qwen4-35B-A3B drafter) - out[id] the piece, ids at or past n left empty
static bool dfl_vocab_json(const std::string& path, int n, std::vector<std::string>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::string t;
    char buf[1 << 16];
    for (size_t r; (r = std::fread(buf, 1, sizeof buf, f)) > 0;) t.append(buf, r);
    std::fclose(f);
    out.assign((size_t) n, std::string());
    size_t i = t.find('{');
    if (i == std::string::npos) return false;
    const auto put = [](std::string& o, unsigned cp) {   // (a code point as UTF-8)
        if (cp < 0x80) o += (char) cp;
        else if (cp < 0x800) { o += (char) (0xC0 | (cp >> 6)); o += (char) (0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { o += (char) (0xE0 | (cp >> 12)); o += (char) (0x80 | ((cp >> 6) & 0x3F)); o += (char) (0x80 | (cp & 0x3F)); }
        else { o += (char) (0xF0 | (cp >> 18)); o += (char) (0x80 | ((cp >> 12) & 0x3F)); o += (char) (0x80 | ((cp >> 6) & 0x3F)); o += (char) (0x80 | (cp & 0x3F)); }
    };
    int got = 0;
    for (;;) {
        i = t.find('"', i);
        if (i == std::string::npos) break;
        std::string key;
        for (++i; i < t.size() && t[i] != '"'; ++i) {
            if (t[i] != '\\') { key += t[i]; continue; }
            if (++i >= t.size()) return false;
            const char e = t[i];
            if (e == 'u' && i + 4 < t.size()) {
                unsigned cp = (unsigned) std::strtoul(t.substr(i + 1, 4).c_str(), nullptr, 16);
                i += 4;
                if (cp >= 0xD800 && cp < 0xDC00 && i + 6 < t.size() && t[i + 1] == '\\' && t[i + 2] == 'u') {
                    const unsigned lo = (unsigned) std::strtoul(t.substr(i + 3, 4).c_str(), nullptr, 16);
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    i += 6;
                }
                put(key, cp);
            } else {
                key += e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == 'b' ? '\b' : e == 'f' ? '\f' : e;
            }
        }
        const size_t c = t.find(':', i);
        if (c == std::string::npos) return false;
        char* end = nullptr;
        const long id = std::strtol(t.c_str() + c + 1, &end, 10);
        i = (size_t) (end - t.c_str());
        if (id >= 0 && id < n) {
            out[(size_t) id] = key;
            ++got;
        }
    }
    return got > 0;
}

bool Glm5Model::dflash_load(std::string& err) {
    (void) err;
    const Glm5Geometry& g = g_;
    // Flash-Next's (STRATA_Q4X_DFLASH) or the dense qwen35's (STRATA_Q35_DFLASH: Qwen3.8-27B's z-lab DFlash 2)
    // (Muse-Glimmer: STRATA_MUSE_DFLASH=<its DFlash 2 GGUF>, opt-in - the dense mode: one residual, raw embedding rows)
    const char* path = getenv(g.nh ? "STRATA_NH_DFLASH" : g.muse ? "STRATA_MUSE_DFLASH" : g.q35_dense() ? "STRATA_Q35_DFLASH" : "STRATA_Q4X_DFLASH");
    if (path == nullptr || !path[0]) return true;
    const auto refuse = [&](const std::string& why) {
        std::fprintf(stderr, "dflash: not loaded - %s\n", why.c_str());
        dflash_destroy();
        return true;   // the target runs on without the drafter
    };
    const bool dense = (g.q35_dense() && !g.loop && (!g.laguna || g.muse)) || g.nh;   // (nemotron_h: one residual stream too)
    if (!(g.q4x && g.hc == 4) && !dense)
        return refuse("Qwen3.8-Flash-Next (qwen4exp), a dense qwen35 (Qwen3.8-27B), Muse-Glimmer or Cascade-3 only");
    if (n_parts_ != 1 || l0_ != 0 || l1_ != g.n_layers) return refuse("one device only (no split)");
    auto* D = new DflState();
    dfl_ = D;
    D->dense = dense;
    try {
        D->gguf = std::make_unique<strata::GgufFile>(path);
    } catch (const std::exception& e) {
        return refuse(std::string("cannot open ") + path + ": " + e.what());
    }
    const strata::GgufFile& G = *D->gguf;
    const auto num = [&](const std::string& key, double def) {
        const strata::MetaValue* v = G.get(key);
        return v != nullptr && v->is_num() ? v->num() : def;
    };
    const strata::MetaValue* arch = G.get("general.architecture");
    if (arch == nullptr || arch->s != "dflash") return refuse("not a dflash GGUF");
    const strata::MetaValue* tl = G.get("dflash.target_layers");
    bool layers_ok = tl != nullptr && tl->items.size() == (size_t) kL;
    for (int i = 0; layers_ok && i < kL; ++i) {
        D->cap[i] = (int) tl->items[(size_t) i].num();
        layers_ok = D->cap[i] > 0 && D->cap[i] < g.n_layers;
    }
    D->eps = (float) num("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    D->rope_base = (float) num("dflash.rope.freq_base", 10000.0);
    const int E = g.n_embd, V = g.n_vocab;
    D->ff = (int) num("dflash.feed_forward_length", 0);
    // the heads: Flash-Next's 32 / 8 or Qwen4-35B-A3B's 16 / 2 (the attention's blocks take 4 q heads of one kv head)
    D->nh = (int) num("dflash.attention.head_count", 0);
    D->nkv = (int) num("dflash.attention.head_count_kv", 0);
    const bool heads_ok = D->nkv > 0 && D->nh % D->nkv == 0 && (D->nh / D->nkv) % kHpk == 0 && D->nh <= kNH &&
                          D->nkv <= kNKV;
    if (const strata::MetaValue* c = G.get("dflash.attention.causal")) D->causal = c->num() != 0.0 ? 1 : 0;
    if (const strata::MetaValue* f = G.get("dflash.target_feature")) {
        if (f->s != "layer_input" && f->s != "stream_mean") return refuse("dflash.target_feature " + f->s);
        D->feat_x = f->s == "layer_input";
    }
    if (D->feat_x && dense) return refuse("a layer-input drafter on the dense qwen35");
    const int kFF = D->ff;
    if (!layers_ok || (int) num("dflash.block_count", 0) != kL || (int) num("dflash.embedding_length", 0) != E ||
        kFF <= 0 || kFF % 256 != 0 || !heads_ok || (int) num("dflash.attention.key_length", 0) != kHD ||
        (int) num("dflash.attention.value_length", 0) != kHD || (int) num("dflash.conv_kernel_size", 0) != 2 ||
        (int) num("dflash.conv_group_size", 0) != kGrp || (int) num("dflash.selector_rank", 0) != kRank ||
        (int) num("dflash.selector_top_k", 0) != kTopK || (int) num("dflash.attention.sliding_window", 0) != kRing ||
        (g.nh ? E % 32 != 0 : E % (kGrp * 32) != 0 || E % 256 != 0) || E > 256 * kRmsPer)
        return refuse("the drafter's layout (5 layers over 5 target layers, the target's width, 32 / 8 or 16 / 2 heads of 128, "
                      "an ff of 256s, a 2-tap conv in groups of 16, selector rank 256 top-16, a 2048-row window)");
    if (const int bs = (int) num("dflash.block_size", 0); bs >= 2) D->n_max = std::min(D->n_max, bs - 1);
    if (D->causal) {   // (Qwen4-35B-A3B's drafter: its whole block, 7 drafts; the decode cuts the width as the 27B's)
        D->n_max = std::min(kNbMax - 1, std::max(1, (int) num("dflash.block_size", 8) - 1));
        D->p_min = 0.0f;
    }
    D->mask = (int) num("tokenizer.ggml.mask_token_id", (double) D->mask);
    if (dense) {   // (the decode cuts the width by the walk's confidences against the measured window times)
        D->n_max = std::min(kNbMax - 1, std::max(1, (int) num("dflash.block_size", 8) - 1));
        D->p_min = 0.0f;
    }
#if defined(STRATA_USE_HIP)
    // (HIP, Qwen4-35B-A3B - qwen4exp but not Qwen3.8-Flash-Next's geometry, n_embd 2560 / hc_lr 320: 3 drafts, the
    // verify window's columns cost 5-7 ms each on the R9700 - UD-Q4_K_XL code 109.2 -> 113.2 tok/s, en 91.2 -> 94.2, ja
    // the same against 7; STRATA_Q4X_DFLASH_N still sets it)
    if (!dense && !(g.n_embd == 2560 && g.hc_lr == 320)) D->n_max = std::min(D->n_max, 3);
#endif
    if (dense || D->causal) {
        // the CJK pieces (the decode tries DFlash 2 seldom on CJK prose): the byte-level pieces back to bytes (the
        // printable bytes stand for themselves, the rest for 256 + their rank), then a UTF-8 lead E3 with 80-83
        // (U+3000-30FF: CJK punctuation, kana) or E4-E9 (U+4000-9FFF: the ideographs)
        // (Qwen4-35B-A3B's drafter GGUF has no vocab: the pack's tokenizer/vocab.json - before 2026-12-04 the table
        // stayed empty there and STRATA_Q4X_DFLASH_CJK never rested the drafter)
        std::vector<std::string> vocab;
        bool have = dfl_vocab(path, vocab) && (int) vocab.size() == V;
        if (!have && D->causal) have = dfl_vocab_json(pack_dir_ + "/tokenizer/vocab.json", V, vocab);
        if (have) {
            int map[512];
            for (int& x : map) x = -1;
            for (int b = 0, n = 0; b < 256; ++b) {
                const bool self = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
                map[self ? b : 256 + n++] = b;
            }
            D->cjk.assign((size_t) V, 0);
            std::vector<int> by;
            for (int t = 0; t < V; ++t) {
                const std::string& str = vocab[(size_t) t];
                by.clear();
                for (size_t i = 0; i < str.size();) {   // (UTF-8 to code points, each one byte)
                    const unsigned c = (unsigned char) str[i];
                    int cp = c, len = 1;
                    if (c >= 0xC0 && c < 0xE0 && i + 1 < str.size()) { cp = ((c & 0x1F) << 6) | (str[i + 1] & 0x3F); len = 2; }
                    else if (c >= 0xE0 && i + 2 < str.size()) { cp = ((c & 0x0F) << 12) | ((str[i + 1] & 0x3F) << 6) | (str[i + 2] & 0x3F); len = 3; }
                    i += (size_t) len;
                    by.push_back(cp < 512 ? map[cp] : -1);
                }
                for (size_t i = 0; i + 1 < by.size(); ++i)
                    if ((by[i] == 0xE3 && by[i + 1] >= 0x80 && by[i + 1] <= 0x83) || (by[i] >= 0xE4 && by[i] <= 0xE9 && by[i + 1] >= 0x80)) {
                        D->cjk[(size_t) t] = 1;
                        break;
                    }
            }
        }
    }
    if (const char* v = getenv("STRATA_Q4X_DFLASH_MASK")) D->mask = std::atoi(v);
    if (D->mask < 0 || D->mask >= V) return refuse("the mask token id");
    if (const char* v = getenv(dense ? "STRATA_Q35_DFLASH_N" : "STRATA_Q4X_DFLASH_N"))
        D->n_max = std::max(1, std::min(kNbMax - 1, std::atoi(v)));
    if (const char* v = getenv(dense ? "STRATA_Q35_DFLASH_PMIN" : "STRATA_Q4X_DFLASH_PMIN")) D->p_min = (float) std::atof(v);
    D->nb = D->n_max + 1;
    std::string why;
    const auto find = [&](const std::string& n, int type, std::initializer_list<uint64_t> shape) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = G.find(n);
        if (t == nullptr) { if (why.empty()) why = n + " missing"; return nullptr; }
        // (trailing 1s aside: Muse-Glimmer's drafter GGUF writes every shape with 4 dims)
        size_t nd = t->shape.size();
        while (nd > shape.size() && t->shape[nd - 1] == 1) --nd;
        bool ok = (int) t->type == type && nd == shape.size();
        size_t i = 0;
        for (uint64_t d : shape) ok = ok && t->shape[i++] == d;
        if (!ok && why.empty()) {
            why = n + " has another type or shape (" + std::to_string(t->type) + ":";
            for (uint64_t d : t->shape) why += " " + std::to_string(d);
            why += ")";
        }
        return ok ? t : nullptr;
    };
    bool ok = true;
    const auto dev = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, bytes) != cudaSuccess) { ok = false; cudaGetLastError(); return nullptr; }
        D->allocs.push_back(p);
        D->bytes += bytes;
        return p;
    };
    // a BF16 / F16 matrix as Q8_0 rows (Meta's INT4 drafter for Muse-Glimmer keeps the conv projections and the
    // selector's three matrices BF16, the rest Q4_K): rounded here with the reference Q8_0 quantizer - what unsloth's
    // Q8_0 drafter stores for the same tensors.  The drafter proposes; the verify window decides the output
    const auto as_q8 = [&](const strata::TensorInfo& t, int64_t n_in, int64_t n_out, std::vector<uint8_t>& out) {
        const strata::qt::Traits* ft = strata::qt::traits((int) t.type);
        if (ft == nullptr || ft->to_float == nullptr || n_in % 32 != 0) return false;
        std::vector<float> f((size_t) n_in * (size_t) n_out);
        ft->to_float(G.tensor_data(t), f.data(), n_in * n_out);
        out.resize(gf::row_bytes(kQ8_0, n_in) * (size_t) n_out);
        return strata::qt::quantize_chunk(kQ8_0, f.data(), out.data(), 0, n_out, n_in) == out.size();
    };
    const auto is_float16 = [](int ty) { return ty == gf::kTypeBF16 || ty == (int) strata::qt::F16; };
    // a projection: Flash-Next's are Q8_0, the 27B drafter's Q4_K / Q6_K - any type mvn serves
    const auto raw = [&](const std::string& n, int64_t n_in, int64_t n_out, WSlot& w) {
        const strata::TensorInfo* t0 = G.find(n);
        const int ty = t0 != nullptr ? (int) t0->type : kQ8_0;
        if (t0 != nullptr && is_float16(ty)) {
            const strata::TensorInfo* t = find(n, ty, {(uint64_t) n_in, (uint64_t) n_out});
            std::vector<uint8_t> q;
            if (t == nullptr || !as_q8(*t, n_in, n_out, q)) {
                if (why.empty()) why = n + ": the BF16 rows did not convert";
                ok = false;
                return;
            }
            void* p = dev(q.size());
            if (p == nullptr) return;
            ok = cudaMemcpy(p, q.data(), q.size(), cudaMemcpyHostToDevice) == cudaSuccess;
            w = WSlot{nullptr, kQ8_0, p, n_in, n_out};
            return;
        }
        if (t0 != nullptr && (!gf::mvn_supported(ty) || ty == kF32 || ty == gf::kTypeBF16)) {
            if (why.empty()) why = n + ": a type the drafter's kernels do not serve";
            ok = false;
            return;
        }
        const strata::TensorInfo* t = find(n, ty, {(uint64_t) n_in, (uint64_t) n_out});
        if (t == nullptr) { ok = false; return; }
        const size_t bytes = gf::row_bytes(ty, n_in) * (size_t) n_out;
        void* p = dev(bytes);
        if (p == nullptr) return;
        ok = cudaMemcpy(p, G.tensor_data(*t), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        w = WSlot{nullptr, ty, p, n_in, n_out};
    };
    const auto f32 = [&](const std::string& n, std::initializer_list<uint64_t> shape) -> float* {
        const strata::TensorInfo* t = find(n, kF32, shape);
        if (t == nullptr) { ok = false; return nullptr; }
        float* p = (float*) dev(t->elements() * sizeof(float));
        if (p != nullptr)
            ok = cudaMemcpy(p, G.tensor_data(*t), t->elements() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
        return p;
    };
    const uint64_t uE = (uint64_t) E;
    const int G2 = 4 * (E / kGrp);   // conv_proj's rows: [side][tap][group]
    for (int l = 0; l < kL && ok; ++l) {
        DflLayer& Ly = D->L[l];
        const std::string P = "blk." + std::to_string(l) + ".";
        raw(P + "attn_q.weight", E, D->nh * kHD, Ly.q);
        raw(P + "attn_k.weight", E, D->nkv * kHD, Ly.k);
        raw(P + "attn_v.weight", E, D->nkv * kHD, Ly.v);
        raw(P + "attn_output.weight", D->nh * kHD, E, Ly.o);
        raw(P + "ffn_gate.weight", E, kFF, Ly.gate);
        raw(P + "ffn_up.weight", E, kFF, Ly.up);
        raw(P + "ffn_down.weight", kFF, E, Ly.down);
        raw(P + "attn_conv_proj.weight", E, G2, Ly.acp);
        raw(P + "ffn_conv_proj.weight", E, G2, Ly.fcp);
        Ly.attn_norm = f32(P + "attn_norm.weight", {uE});
        Ly.ffn_norm = f32(P + "ffn_norm.weight", {uE});
        Ly.q_norm = f32(P + "attn_q_norm.weight", {(uint64_t) kHD});
        Ly.k_norm = f32(P + "attn_k_norm.weight", {(uint64_t) kHD});
        Ly.acb = f32(P + "attn_conv_base", {uE, 2, 2});
        Ly.fcb = f32(P + "ffn_conv_base", {uE, 2, 2});
        Ly.rk = (__half*) dev((size_t) kRing * D->nkv * kHD * sizeof(__half));
        Ly.rv = (__half*) dev((size_t) kRing * D->nkv * kHD * sizeof(__half));
    }
    raw("fc.weight", (int64_t) kL * E, E, D->fc);
    raw("selector_hidden.weight", E, kRank, D->sel_h);
    D->enc_norm = f32("enc.output_norm.weight", {uE});
    D->out_norm = f32("output_norm.weight", {uE});
    int sel_file_type = D->sel_type;
    if (const strata::TensorInfo* t0 = G.find("selector_predecessor.weight")) sel_file_type = (int) t0->type;
    D->sel_type = is_float16(sel_file_type) ? kQ8_0 : sel_file_type;   // (BF16 rows: served as Q8_0, as_q8 above)
    if (D->sel_type != kQ8_0 && D->sel_type != 12) return refuse("the selector's rows are neither Q8_0 nor Q4_K");
    for (int which = 0; which < 2 && ok; ++which) {
        const char* n = which == 0 ? "selector_predecessor.weight" : "selector_successor.weight";
        const strata::TensorInfo* t = find(n, sel_file_type, {(uint64_t) kRank, (uint64_t) V});
        if (t == nullptr) { ok = false; break; }
        const size_t bytes = gf::row_bytes(D->sel_type, kRank) * (size_t) V;
        std::vector<uint8_t> q;
        if (sel_file_type != D->sel_type && !as_q8(*t, kRank, V, q)) {
            if (why.empty()) why = std::string(n) + ": the BF16 rows did not convert";
            ok = false;
            break;
        }
        void* p = dev(bytes);
        if (p != nullptr)
            ok = cudaMemcpy(p, q.empty() ? (const void*) G.tensor_data(*t) : (const void*) q.data(), bytes,
                            cudaMemcpyHostToDevice) == cudaSuccess;
        (which == 0 ? D->sel_pred : D->sel_succ) = (const uint8_t*) p;
    }
    if (!ok) return refuse(why.empty() ? "the weights did not upload (VRAM?)" : why);
    if (ws_map_.find("output.weight") == ws_map_.end()) return refuse("the target's output.weight");
    // the mask token's embedding, once
    const strata::qt::Traits* tt = strata::qt::traits((strata::qt::Type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) return refuse("the target's embedding");
    {
        std::vector<float> e((size_t) E);
        tt->to_float(pack_emb_src_ + (size_t) D->mask * strata::qt::row_size((strata::qt::Type) pack_emb_type_, E), e.data(), E);
        D->emb_mask = (float*) dev((size_t) E * sizeof(float));
        if (ok) ok = cudaMemcpy(D->emb_mask, e.data(), (size_t) E * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    // the buffers
    const auto fb = [&](float*& p, size_t n) { p = (float*) dev(n * sizeof(float)); };
    const auto bb = [&](void*& p, size_t n) { p = dev(n); };
    const size_t FE = (size_t) kL * E, NB = (size_t) kNbMax;
    fb(D->feat, (size_t) kVerifyMax * FE);
    fb(D->feat_p, (size_t) kRing * FE);
    {   // (STRATA_Q35_DFLASH_LAZY=0: a commit a step, the old way; STRATA_Q4X_DFLASH_LAZY=0 the same for Qwen4-35B-A3B's
        // drafter - its rows wait too while the decode rests it, one pass when it drafts again)
        const char* lv = D->feat_x ? std::getenv("STRATA_Q4X_DFLASH_LAZY") : std::getenv("STRATA_Q35_DFLASH_LAZY");
        if ((D->dense || D->feat_x) && (lv == nullptr || std::atoi(lv) != 0)) fb(D->pend, (size_t) kCh * FE);
    }
    bb(D->featq, (size_t) kCh * FE / 32 * kQ8);
    fb(D->gpre, (size_t) kCh * E);
    fb(D->gv, (size_t) kCh * E);
    bb(D->gq, (size_t) kCh * E / 32 * kQ8);
    fb(D->kk, (size_t) kL * kCh * D->nkv * kHD);
    fb(D->vv, (size_t) kL * kCh * D->nkv * kHD);
    fb(D->x, NB * E);
    fb(D->xn, NB * E);
    bb(D->xnq, NB * E / 32 * kQ8);
    fb(D->dyn, NB * G2);
    fb(D->xc, NB * E);
    bb(D->xcq, NB * E / 32 * kQ8);
    fb(D->q, NB * D->nh * kHD);
    fb(D->kb, NB * D->nkv * kHD);
    fb(D->vb, NB * D->nkv * kHD);
    fb(D->o, NB * D->nh * kHD);
    bb(D->oq, NB * D->nh * kHD / 32 * kQ8);
    fb(D->a, NB * E);
    fb(D->gt, NB * kFF);
    fb(D->up, NB * kFF);
    bb(D->gq2, NB * kFF / 32 * kQ8);
    fb(D->f, NB * E);
    fb(D->hn, NB * E);
    bb(D->hnq, NB * E / 32 * kQ8);
    fb(D->logits, NB * (size_t) V);
    fb(D->gate, NB * kRank);
    fb(D->tk_v, NB * kTkCh * kTopK);
    D->tk_i = (int*) dev(NB * kTkCh * kTopK * sizeof(int));
    D->rope_d = (float2*) dev(NB * (kHD / 2) * sizeof(float2));
    D->rope_c = (float2*) dev((size_t) kCh * (kHD / 2) * sizeof(float2));
    D->par_d = (DflPar*) dev(sizeof(DflPar));
    if (const char* v = getenv("STRATA_Q4X_DFLASH_GRAPH")) D->graph_on = std::atoi(v) != 0;
    D->res_d = (int*) dev(16 * sizeof(int));
    fb(D->res_conf_d, 16);
    if (ok && dense && strata::prefill::mmq::built()) {
        const char* v = getenv("STRATA_Q35_DFLASH_MMQ");
        // (Cascade-3: mvn - its drafter's products are small, 1.14 ms a draft against 1.3 on an RTX 5090)
        if (v == nullptr ? !g.nh : std::atoi(v) != 0) {
            namespace mmq = strata::prefill::mmq;
            D->mq_x = dev(mmq::q8_bytes(kCh, (int64_t) FE) + 4096);
            D->mq_ids = (int32_t*) dev((size_t) mmq::ids_pad(kCh) * sizeof(int32_t));
            D->mq_bounds = (int32_t*) dev((size_t) 2 * (kCh + 1) * sizeof(int32_t));
            if (ok) {
                std::vector<int32_t> b((size_t) 2 * (kCh + 1));
                for (int r = 0; r <= kCh; ++r) {
                    b[(size_t) 2 * r] = 0;
                    b[(size_t) 2 * r + 1] = r;
                }
                ok = cudaMemcpy(D->mq_bounds, b.data(), b.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess;
                mmq::iota(D->mq_ids, mmq::ids_pad(kCh), nullptr);
                ok = ok && cudaDeviceSynchronize() == cudaSuccess;
                D->mq = std::make_unique<mmq::Context>();
            }
        }
    }
    if (!ok) return refuse("the buffers did not allocate (VRAM?)");
    ok = cudaHostAlloc((void**) &D->y_h, 64, cudaHostAllocMapped) == cudaSuccess &&
         cudaHostGetDevicePointer((void**) &D->y_d, D->y_h, 0) == cudaSuccess &&
         cudaHostAlloc((void**) &D->res_h, 64, cudaHostAllocDefault) == cudaSuccess &&
         cudaHostAlloc((void**) &D->res_conf_h, 64, cudaHostAllocDefault) == cudaSuccess &&
         cudaHostAlloc((void**) &D->emb_h, (size_t) E * sizeof(float), cudaHostAllocDefault) == cudaSuccess &&
         cudaHostAlloc((void**) &D->par_h, sizeof(DflPar), cudaHostAllocDefault) == cudaSuccess;
    if (!ok) {   // (each cause its own message: issue #71 read one "pinned buffers" line for a shared-memory limit)
        const cudaError_t e = cudaGetLastError();
        return refuse(std::string("the pinned host buffers did not allocate (") + cudaGetErrorString(e) + ")");
    }
    // the attention's shared memory: its rows' scores over the whole window (fixed: one graph for every context)
    D->att_smem = (size_t) kHpk * (kRing + D->nb) * sizeof(float);
    if (D->att_smem > 16 * 1024) {   // (+ the kernel's 32 KB static)
        const cudaError_t e =
            cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) D->att_smem);
        if (e != cudaSuccess) {
            cudaGetLastError();
            int lim = 0;
            cudaDeviceGetAttribute(&lim, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_);
            return refuse("the attention's shared memory (" + std::to_string(D->att_smem / 1024) +
                          " KB + 32 KB static) is over this GPU's limit (" + std::to_string(lim / 1024) +
                          " KB a block; " + cudaGetErrorString(e) + ")");
        }
    }
    if (D->graph_on) {
        const cudaError_t e = cudaStreamCreateWithFlags(&D->gs, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            cudaGetLastError();
            return refuse(std::string("the graph stream did not create (") + cudaGetErrorString(e) + ")");
        }
    }
    if (const char* v = getenv("STRATA_Q4X_DFLASH_HEAD2"); (v == nullptr || std::atoi(v) != 0) && !D->mq && D->nb <= 9) {
        const WSlot& hw = ws_map_.at("output.weight");
        if (gf::head2_supported(hw.type, E, V)) {
            const size_t hb = gf::head2_bytes(E, V);
            if (cudaMalloc(&D->head2, hb) == cudaSuccess) {
                D->allocs.push_back(D->head2);
                D->bytes += hb;
            } else {
                cudaGetLastError();
                D->head2 = nullptr;
            }
        }
    }
    D->launch_err0 = gf::launch_errors();
    if (const char* v = getenv("STRATA_Q4X_DFLASH_DUMP"); v != nullptr && v[0]) D->dump = std::fopen(v, "w");
    std::fprintf(stderr, "dflash: %s - %d layers over target layers %d/%d/%d/%d/%d, up to %d drafts a step (p_min %.2f), "
                         "%.2f GB on CUDA%d\n",
                 path, kL, D->cap[0], D->cap[1], D->cap[2], D->cap[3], D->cap[4], D->n_max, D->p_min,
                 (double) D->bytes / 1073741824.0, dev_);
    if (dense || D->causal) {
        size_t nc = 0;
        for (uint8_t x : D->cjk) nc += x;
        std::fprintf(stderr, "dflash: %zu CJK pieces in its vocab (the decode tries it seldom on CJK prose)\n", nc);
    }
    return true;
}

bool Glm5Model::dflash_cjk(int32_t t) const {
    const auto* D = (const DflState*) dfl_;
    return D != nullptr && t >= 0 && (size_t) t < D->cjk.size() && D->cjk[(size_t) t] != 0;
}

const void* Glm5Model::dfl_head2() const {
    const auto* D = (const DflState*) dfl_;
    return D != nullptr && D->head2_made ? D->head2 : nullptr;
}

bool Glm5Model::dfl_fast_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_Q4X_DFLASH_FAST"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}

bool Glm5Model::dflash_cut_width() const {
    const auto* D = (const DflState*) dfl_;
    return dfly_ != nullptr || (D != nullptr && D->causal != 0);   // (Hy4.1's DFly2.1 too)
}

int Glm5Model::dflash_max() const {
    const auto* D = (const DflState*) dfl_;
    return dfly_ != nullptr ? dfly_max() : D != nullptr ? D->n_max : 0;
}

// DFlash 2 asked for (STRATA_Q4X_DFLASH) and refused at load - an old card's shared memory, VRAM, a file that does not
// match: the MTP block drafts instead (STRATA_Q4X_MTP's value, else the model file's own block, as STRATA_Q4X_MTP=1),
// so the decode keeps a drafter (issue #71: a refused DFlash 2 ran with none).  A file without the block runs on without
// a drafter as before.  STRATA_Q4X_DFLASH_FALLBACK=0: off; STRATA_GLM_NO_MTP turns it off too
bool Glm5Model::dflash_mtp_fallback(std::string& err) {
    const Glm5Geometry& g = g_;
    const char* f = getenv("STRATA_Q4X_DFLASH");
    if (!g.q4x || g.q35_dense() || f == nullptr || !f[0] || dfl_ != nullptr || q4d_ != nullptr || l1_ != g.n_layers ||
        strata::core::env_on("STRATA_GLM_NO_MTP"))
        return true;
    if (const char* v = getenv("STRATA_Q4X_DFLASH_FALLBACK"); v != nullptr && v[0] == '0') return true;
    const char* m = getenv("STRATA_Q4X_MTP");
    const std::string src = m != nullptr && m[0] ? m : "1";
    std::string why;
    if (!q4x_mtp_load(src, why)) {
        if (q4d_ != nullptr) {   // (it failed after it allocated: as the MTP load itself, the model does not load)
            err = why;
            return false;
        }
        std::fprintf(stderr, "dflash: the MTP block as the drafter instead is not loaded either - %s\n", why.c_str());
        return true;
    }
    std::fprintf(stderr, "dflash: the MTP block (STRATA_Q4X_MTP=%s) drafts instead (STRATA_Q4X_DFLASH_FALLBACK=0: "
                         "none)\n", src.c_str());
    return true;
}

void Glm5Model::dflash_destroy() {
    auto* D = (DflState*) dfl_;
    if (D == nullptr) return;
    dfl_ = nullptr;
    for (void* p : D->allocs) cudaFree(p);
    if (D->dump) std::fclose(D->dump);
    for (void* p : {(void*) D->y_h, (void*) D->res_h, (void*) D->res_conf_h, (void*) D->emb_h, (void*) D->par_h})
        if (p) cudaFreeHost(p);
    if (D->gexec) cudaGraphExecDestroy(D->gexec);
    if (D->gs) cudaStreamDestroy(D->gs);
    delete D;
}

void Glm5Model::dflash_report() const {
    const auto* D = (const DflState*) dfl_;
    if (D == nullptr || D->drafts == 0) return;
    std::fprintf(stderr, "dflash: %llu drafts, %.2f ms each (host to results), %.2f drafted a step (lengths",
                 (unsigned long long) D->drafts, D->ms_draft / (double) D->drafts,
                 (double) D->drafted / (double) D->drafts);
    for (int i = 0; i <= D->n_max; ++i) std::fprintf(stderr, " %llu", (unsigned long long) D->hist[i]);
    std::fprintf(stderr, "); %llu context commits\n", (unsigned long long) D->commits);
}

void Glm5Model::dflash_reset() {
    auto* D = (DflState*) dfl_;
    if (D == nullptr) return;
    D->win_p0 = -1;
    // the dense target: the draft's first runs (MMQ's scratch, the graph's capture: tens of ms) before the prompt, not
    // inside the answer - two throwaway drafts with no context, their counts taken back
    if (D->dense && !D->primed && fast_ != nullptr) {
        D->primed = true;
        const int64_t lo = D->ctx_lo, end = D->ctx_end;
        D->ctx_lo = D->ctx_end = -1;   // (no context rows: n_ctx 0)
        int32_t dr[kNbMax];
        float cf[kNbMax];
        std::string e;
        const uint64_t n0 = D->drafts, d0 = D->drafted;
        uint64_t h0[kNbMax + 1];
        std::memcpy(h0, D->hist, sizeof h0);
        const double ms0 = D->ms_draft;
        for (int i = 0; i < 2; ++i)
            if (!dflash_draft(0, dr, cf, e)) {
                std::fprintf(stderr, "dflash: the warm-up draft failed (%s)\n", e.c_str());
                break;
            }
        D->drafts = n0;
        D->drafted = d0;
        std::memcpy(D->hist, h0, sizeof h0);
        D->ms_draft = ms0;
        D->ctx_lo = lo;
        D->ctx_end = end;
    }
    // a restored snapshot (pos_ inside the context): the ring rows of the positions before it that no later position
    // wrote over are still this sequence's
    if (pos_ > D->ctx_lo && pos_ <= D->ctx_end) {
        D->ctx_lo = std::max<int64_t>(D->ctx_lo, D->ctx_end - kRing);
        if (D->ctx_lo >= pos_) D->ctx_lo = pos_;
        D->ctx_end = pos_;
    } else {
        D->ctx_lo = D->ctx_end = pos_;
    }
}

// a slot of another conversation put back (Glm5Model::q35_slot_load): the ring's rows are not its - the context starts
// over at the restored position
void Glm5Model::dflash_forget() {
    auto* D = (DflState*) dfl_;
    if (D == nullptr) return;
    D->win_p0 = -1;
    D->pend_n = D->pend_h = 0;
    D->ctx_lo = D->ctx_end = pos_;
}

void Glm5Model::dflash_capture(int il, const float* R, int n, size_t rs, bool prompt, cudaStream_t s) {
    auto* D = (DflState*) dfl_;
    if (D == nullptr || n <= 0) return;
    const int k = cap_slot(D, il);
    if (k < 0) return;
    const int E = g_.n_embd;
    const size_t FE = (size_t) kL * E;
    if (D->dense) {   // (one stream: its rows as they are; rs 0 = one row)
        const int m = prompt ? std::min(n, kRing) : std::min(n, (int) kVerifyMax);
        const float* src = prompt ? R + (size_t) (n - m) * rs : R;
        cudaMemcpy2DAsync(prompt ? D->feat_p + (size_t) k * E : D->feat + (size_t) k * E, FE * sizeof(float), src,
                          (rs > 0 ? rs : (size_t) E) * sizeof(float), (size_t) E * sizeof(float), (size_t) m,
                          cudaMemcpyDeviceToDevice, s);
        return;
    }
    if (D->feat_x) return;   // (Qwen4-35B-A3B's drafter: dflash_capture_x's rows)
    if (prompt) {
        const int m = std::min(n, kRing);
        ds::stream_mean(R + (size_t) (n - m) * rs, m, rs, E, D->feat_p + (size_t) k * E, FE, s);
    } else {
        ds::stream_mean(R, std::min(n, (int) kVerifyMax), rs, E, D->feat + (size_t) k * E, FE, s);
    }
}

// the features of a drafter that reads the layer's input (dflash.target_feature "layer_input": Qwen4-35B-A3B's): the
// streams' gated mix the layer reads, x [n][E] - not the streams' mean (dflash_capture)
void Glm5Model::dflash_capture_x(int il, const float* x, int n, bool prompt, cudaStream_t s) {
    auto* D = (DflState*) dfl_;
    if (D == nullptr || n <= 0 || !D->feat_x) return;
    const int k = cap_slot(D, il);
    if (k < 0) return;
    const int E = g_.n_embd;
    const size_t FE = (size_t) kL * E;
    const int m = prompt ? std::min(n, kRing) : std::min(n, (int) kVerifyMax);
    const float* src = prompt ? x + (size_t) (n - m) * E : x;
    cudaMemcpy2DAsync(prompt ? D->feat_p + (size_t) k * E : D->feat + (size_t) k * E, FE * sizeof(float), src,
                      (size_t) E * sizeof(float), (size_t) E * sizeof(float), (size_t) m, cudaMemcpyDeviceToDevice, s);
}

bool Glm5Model::dflash_commit(int64_t p0, int n, bool prompt, cudaStream_t s) {
    auto* D = (DflState*) dfl_;
    if (D == nullptr || n <= 0) return true;
    const int E = g_.n_embd, KVD = D->nkv * kHD;
    const size_t FE = (size_t) kL * E;
    if (D->pend != nullptr && !D->from_pend) {
        if (prompt) {   // (the rows before the chunk's first)
            if (!dflash_flush(s)) return false;
        } else if (n <= kCh) {
            // the step's rows behind the waiting ones; a gap or a full buffer commits those first - or, while the
            // decode thins the feed (dfl_thin_: CJK prose, the NextN block drafting), a gap drops them and a full
            // buffer its oldest rows, so the rows kept are the newest kCh (a context that starts over from them)
            if (D->pend_n > 0 && p0 != D->pend_p0 + D->pend_n) {
                if (dfl_thin_) D->pend_n = D->pend_h = 0;
                else if (!dflash_flush(s)) return false;
            }
            if (D->pend_n + n > kCh) {
                if (!dfl_thin_) {
                    if (!dflash_flush(s)) return false;
                } else {
                    const int drop = D->pend_n + n - kCh;
                    D->pend_h = (D->pend_h + drop) % kCh;
                    D->pend_p0 += drop;
                    D->pend_n -= drop;
                }
            }
            if (D->pend_n == 0) {
                D->pend_p0 = p0;
                D->pend_h = 0;
            }
            for (int i = 0; i < n;) {   // (at most two pieces: the ring's end, its start)
                const int at = (D->pend_h + D->pend_n + i) % kCh, m = std::min(n - i, kCh - at);
                cudaMemcpyAsync(D->pend + (size_t) at * FE, D->feat + (size_t) i * FE, (size_t) m * FE * sizeof(float),
                                cudaMemcpyDeviceToDevice, s);
                i += m;
            }
            D->pend_n += n;
            return true;
        }
    }
    if (n > kRing) {
        p0 += n - kRing;
        n = kRing;
    }
    const float* feat = D->from_pend ? D->pend + (size_t) D->pend_off * FE : prompt ? D->feat_p : D->feat;
    for (int c0 = 0; c0 < n; c0 += kCh) {
        const int m = std::min(kCh, n - c0);
        const float* fr = feat + (size_t) c0 * FE;
        if (!D->mq || FE % 512 != 0) gf::quantize_q8_1(fr, D->featq, (int) (m * FE), s);   // (MMQ takes 512s: dmm)
        if (!dmm(D, D->fc, (int) FE, E, fr, D->featq, D->gpre, m, s)) return false;
        rms_rows(D->gpre, E, D->enc_norm, D->eps, E, m, D->gv, E, D->gq, s);
        if (D->mq) {
            for (int l = 0; l < kL; ++l)
                if (!dmm(D, D->L[l].k, E, KVD, D->gv, D->gq, D->kk + (size_t) l * kCh * KVD, m, s) ||
                    !dmm(D, D->L[l].v, E, KVD, D->gv, D->gq, D->vv + (size_t) l * kCh * KVD, m, s))
                    return false;
        } else {
            gf::MvJob jk[kL], jv[kL];
            for (int l = 0; l < kL; ++l) {
                jk[l] = {D->L[l].k.q, D->gq, D->gv, D->kk + (size_t) l * kCh * KVD, nullptr, 1.0f, D->L[l].k.type, E, KVD};
                jv[l] = {D->L[l].v.q, D->gq, D->gv, D->vv + (size_t) l * kCh * KVD, nullptr, 1.0f, D->L[l].v.type, E, KVD};
            }
            if (!gf::mvn(jk, kL, m, s) || !gf::mvn(jv, kL, m, s)) return false;
        }
        k_rope_tab<<<(m * (kHD / 2) + 127) / 128, 128, 0, s>>>((long long) (p0 + c0), nullptr, m, D->rope_base,
                                                                D->rope_c);
        for (int l = 0; l < kL; ++l) {
            k_norm_rope<<<dim3(D->nkv, m), kHD, 0, s>>>(D->kk + (size_t) l * kCh * KVD, KVD, D->L[l].k_norm, D->eps,
                                                       (long long) (p0 + c0), D->rope_c, D->L[l].rk, kRing, KVD, D->nkv,
                                                       nullptr, 0, nullptr);
            k_norm_rope<<<dim3(D->nkv, m), kHD, 0, s>>>(D->vv + (size_t) l * kCh * KVD, KVD, nullptr, D->eps,
                                                       (long long) (p0 + c0), nullptr, D->L[l].rv, kRing, KVD, D->nkv,
                                                       nullptr, 0, nullptr);
        }
    }
    if (p0 > D->ctx_end || p0 < D->ctx_lo) D->ctx_lo = p0;   // (a gap: the context starts over)
    D->ctx_end = p0 + n;
    ++D->commits;
    return true;
}

// the waiting decode rows' commit (before a draft reads the context, before a prompt chunk's rows)
bool Glm5Model::dflash_flush(cudaStream_t s) {
    auto* D = (DflState*) dfl_;
    if (D == nullptr || D->pend_n == 0) return true;
    const int n = D->pend_n, h = D->pend_h, m = std::min(n, kCh - h);   // (the ring's end, then its start)
    D->pend_n = D->pend_h = 0;
    D->from_pend = true;
    D->pend_off = h;
    bool ok = dflash_commit(D->pend_p0, m, false, s);
    D->pend_off = 0;
    if (ok && n > m) ok = dflash_commit(D->pend_p0 + m, n - m, false, s);
    D->from_pend = false;
    return ok;
}

void Glm5Model::dflash_settle() {
    auto* D = (DflState*) dfl_;
    if (D == nullptr || D->win_p0 < 0) return;
    const int64_t p0 = D->win_p0;
    const int n = (int) std::max<int64_t>(0, std::min<int64_t>(D->win_T, pos_ - p0));
    D->win_p0 = -1;
    dflash_commit(p0, n, false, fast_->cs);
}

void Glm5Model::dflash_window(int64_t p0, int T) {
    auto* D = (DflState*) dfl_;
    if (D == nullptr) return;
    D->win_p0 = p0;
    D->win_T = T;
}

bool Glm5Model::dflash_draft(int32_t y, int32_t* drafts, float* conf, std::string& err) {
    auto* D = (DflState*) dfl_;
    for (int k = 0; k < kNbMax - 1; ++k) {   // (the callers' arrays hold kVerifyMax - 1 = 7)
        drafts[k] = -1;
        conf[k] = -1.0f;   // (the decode's threshold for this drafter is 0: a slot without a draft must stay below)
    }
    if (D == nullptr) { err = "dflash: not loaded"; return false; }
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto t0 = std::chrono::steady_clock::now();
#if !defined(STRATA_USE_HIP)
    struct Range {   // (nsys: the draft's span, "dfl_draft")
        Range() { nvtxRangePushA("dfl_draft"); }
        ~Range() { nvtxRangePop(); }
    } range;
#endif
    dflash_settle();
    if (!dflash_flush(s)) { err = "dflash: the context commit"; return false; }
    const int64_t pos = pos_;
    const int E = g.n_embd, V = g.n_vocab, NB = D->nb, KVD = D->nkv * kHD, G2 = 4 * (E / kGrp), kFF = D->ff;
    const size_t q8e = (size_t) (E / 32) * kQ8;
    int64_t lo = std::max<int64_t>(D->ctx_lo, pos - kRing);
    int n_ctx = D->ctx_end == pos ? (int) (pos - lo) : 0;
    if (n_ctx <= 0) {
        n_ctx = 0;
        lo = pos;
    }
    // the step's values: y (mapped), its position and the context (copied in by the draft's first node)
    D->y_h[0] = y;
    *D->par_h = DflPar{(long long) pos, (long long) lo, n_ctx, 0};
    const bool host_emb = F->emb_tab_d == nullptr && F->emb_q8_d == nullptr;
    if (host_emb) {
        const strata::qt::Traits* tt = strata::qt::traits((strata::qt::Type) pack_emb_type_);
        tt->to_float(pack_emb_src_ + (size_t) y * strata::qt::row_size((strata::qt::Type) pack_emb_type_, E), D->emb_h, E);
    }
    const int R = NB - 1;
    // the draft's kernels and copies on stream s (once into the graph, or launched one by one)
    const auto enqueue = [&](cudaStream_t s) -> bool {
    cudaMemcpyAsync(D->par_d, D->par_h, sizeof(DflPar), cudaMemcpyHostToDevice, s);
    // the rows: y's embedding, then the mask token's
    if (!host_emb) {
        gf::embed_rows_q(F->emb_tab_d ? pack_emb_type_ : kQ8_0, F->emb_tab_d ? F->emb_tab_d : F->emb_q8_d, D->y_d, 1, E,
                         D->x, s);
    } else {
        cudaMemcpyAsync(D->x, D->emb_h, (size_t) E * sizeof(float), cudaMemcpyHostToDevice, s);
    }
    for (int i = 1; i < NB; ++i)
        cudaMemcpyAsync(D->x + (size_t) i * E, D->emb_mask, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, s);
    const dim3 cg((unsigned) ((E + 255) / 256), (unsigned) NB);
    const float scale = 1.0f / std::sqrt((float) kHD);
    k_rope_tab<<<(NB * (kHD / 2) + 127) / 128, 128, 0, s>>>(0, D->par_d, NB, D->rope_base, D->rope_d);
    for (int l = 0; l < kL; ++l) {
        const DflLayer& Ly = D->L[l];
        // ---- attention
        rms_rows(D->x, E, Ly.attn_norm, D->eps, E, NB, D->xn, E, D->xnq, s);
        if (!dmm(D, Ly.acp, E, G2, D->xn, D->xnq, D->dyn, NB, s)) { err = "dflash: attn_conv_proj"; return false; }
        k_conv<<<cg, 256, 0, s>>>(D->xn, D->dyn, G2, 0, E / kGrp, kGrp, Ly.acb, E, D->xc, nullptr, (Q81*) D->xcq);
        gf::MvJob j[3] = {{Ly.q.q, D->xcq, D->xc, D->q, nullptr, 1.0f, Ly.q.type, E, D->nh * kHD},
                          {Ly.k.q, D->xcq, D->xc, D->kb, nullptr, 1.0f, Ly.k.type, E, KVD},
                          {Ly.v.q, D->xcq, D->xc, D->vb, nullptr, 1.0f, Ly.v.type, E, KVD}};
        if (D->mq) {
            if (!dmm(D, Ly.q, E, D->nh * kHD, D->xc, D->xcq, D->q, NB, s) || !dmm(D, Ly.k, E, KVD, D->xc, D->xcq, D->kb, NB, s) ||
                !dmm(D, Ly.v, E, KVD, D->xc, D->xcq, D->vb, NB, s)) { err = "dflash: q / k / v"; return false; }
        } else if (!gf::mvn(j, 3, NB, s)) { err = "dflash: q / k / v"; return false; }
        k_norm_rope<<<dim3(D->nh + D->nkv, NB), kHD, 0, s>>>(D->q, D->nh * kHD, Ly.q_norm, D->eps, (long long) pos, D->rope_d,
                                                         nullptr, 0, 0, D->nh, D->kb, KVD, Ly.k_norm);
        k_attn<<<dim3(D->nh / kHpk, NB), kAttT, D->att_smem, s>>>(D->q, Ly.rk, Ly.rv, D->par_d, kRing, D->kb, D->vb, NB,
                                                              scale, D->o, (Q81*) D->oq, D->nh, D->nkv, D->causal);
        if (!dmm(D, Ly.o, D->nh * kHD, E, D->o, D->oq, D->a, NB, s)) { err = "dflash: attn_output"; return false; }
        k_conv<<<cg, 256, 0, s>>>(D->a, D->dyn, G2, 2 * (E / kGrp), E / kGrp, kGrp, Ly.acb + 2 * (size_t) E, E, nullptr,
                                  D->x, nullptr);
        // ---- the FFN
        rms_rows(D->x, E, Ly.ffn_norm, D->eps, E, NB, D->xn, E, D->xnq, s);
        if (!dmm(D, Ly.fcp, E, G2, D->xn, D->xnq, D->dyn, NB, s)) { err = "dflash: ffn_conv_proj"; return false; }
        k_conv<<<cg, 256, 0, s>>>(D->xn, D->dyn, G2, 0, E / kGrp, kGrp, Ly.fcb, E, D->xc, nullptr, (Q81*) D->xcq);
        gf::MvJob ju[2] = {{Ly.gate.q, D->xcq, D->xc, D->gt, nullptr, 1.0f, Ly.gate.type, E, kFF},
                           {Ly.up.q, D->xcq, D->xc, D->up, nullptr, 1.0f, Ly.up.type, E, kFF}};
        if (D->mq) {
            if (!dmm(D, Ly.gate, E, kFF, D->xc, D->xcq, D->gt, NB, s) || !dmm(D, Ly.up, E, kFF, D->xc, D->xcq, D->up, NB, s)) {
                err = "dflash: ffn gate / up";
                return false;
            }
        } else if (!gf::mvn(ju, 2, NB, s)) { err = "dflash: ffn gate / up"; return false; }
        k_swiglu<<<(NB * kFF + 255) / 256, 256, 0, s>>>(D->gt, D->up, NB * kFF, (Q81*) D->gq2);
        if (!dmm(D, Ly.down, kFF, E, D->gt, D->gq2, D->f, NB, s)) { err = "dflash: ffn_down"; return false; }
        k_conv<<<cg, 256, 0, s>>>(D->f, D->dyn, G2, 2 * (E / kGrp), E / kGrp, kGrp, Ly.fcb + 2 * (size_t) E, E, nullptr,
                                  D->x, nullptr);
    }
    // ---- the head over rows 1 .. NB - 1 (row 0 is y's), the selector's gate, the walk
    rms_rows(D->x + E, E, D->out_norm, D->eps, E, R, D->hn, E, D->hnq, s);
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, D->hnq, D->hn, D->logits, nullptr, 1.0f, ow.type, E, V};
    if (ow.type == 0) o.w = ow.f32;
    if (q35d_head_split()) {   // (the dense qwen35 on a small card: the head's last rows on the CPU - no graph)
        if (!q35d_head(D->hnq, R, D->logits, s, err, D->hn)) return false;
    } else if (D->head2 != nullptr) {
        if (!gf::head2(D->head2, ow.type, ow.q, D->hnq, E, V, R, D->logits, V, s)) { err = "dflash: output head (2-bit copy)"; return false; }
    } else if (D->mq && ow.type != 0 && strata::prefill::mmq::supported(ow.type)) {
        if (!dmm(D, ow, E, V, D->hn, D->hnq, D->logits, R, s)) { err = "dflash: output head"; return false; }
    } else if (gf::mvn_supported(ow.type)) {
        // (Q6_K: mvn_mv's kernels take two rows a warp - the head is a warp a row either way, the same sums)
        if (!(ow.type == 14 ? gf::mvn_mv(&o, 1, R, s) : gf::mvn(&o, 1, R, s))) { err = "dflash: output head"; return false; }
    } else {
        for (int i = 0; i < R; ++i) {
            gf::MvJob ot = o;
            ot.xq = (const uint8_t*) D->hnq + (size_t) i * q8e;
            ot.xf = D->hn + (size_t) i * E;
            ot.y = D->logits + (size_t) i * V;
            if (!gf::mv(&ot, 1, s)) { err = "dflash: output head (type " + std::to_string(ow.type) + ")"; return false; }
        }
    }
    if (!dmm(D, D->sel_h, E, kRank, D->hn, D->hnq, D->gate, R, s)) { err = "dflash: selector_hidden"; return false; }
    const int chunk = (V + kTkCh - 1) / kTkCh;
    k_topk_part<<<dim3(kTkCh, R), 256, (size_t) chunk * sizeof(float), s>>>(D->logits, V, chunk, D->tk_v, D->tk_i);
    k_topk_row<<<R, 256, 0, s>>>(D->tk_v, D->tk_i, kTkCh * kTopK);
    k_select<<<1, 256, 0, s>>>(D->tk_v, D->tk_i, kTkCh * kTopK, D->gate, D->sel_pred, D->sel_succ, D->sel_type, D->y_d, R,
                               D->p_min,
                               D->res_d, D->res_conf_d);
    cudaMemcpyAsync(D->res_h, D->res_d, (size_t) (1 + R) * sizeof(int), cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(D->res_conf_h, D->res_conf_d, (size_t) R * sizeof(float), cudaMemcpyDeviceToHost, s);
    return true;
    };
    if (D->head2 != nullptr && !D->head2_made) {   // (before the graph's capture)
        const WSlot& hw = ws_map_.at("output.weight");
        gf::head2_pack(hw.type, hw.q, E, V, D->head2, s);
        D->head2_made = true;
    }
    bool launched = false;
    if (q35d_head_split()) {   // (the CPU's head rows: launched one by one - a graph captured before the split goes)
        D->graph_on = false;
        if (D->gexec) cudaGraphExecDestroy(D->gexec);
        D->gexec = nullptr;
    }
    if (D->graph_on && D->gexec == nullptr && D->mq && !D->warm) {   // (MMQ's scratch: allocated outside a capture)
        D->warm = true;
    } else if (D->graph_on && D->gexec == nullptr) {   // (the first draft: its kernels captured once)
        cudaGraph_t gr = nullptr;
        bool okc = cudaStreamBeginCapture(D->gs, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        const bool enq = okc && enqueue(D->gs);
        okc = cudaStreamEndCapture(D->gs, &gr) == cudaSuccess && okc && enq &&
              cudaGraphInstantiate(&D->gexec, gr, 0) == cudaSuccess;
        if (gr) cudaGraphDestroy(gr);
        if (!okc) {
            cudaGetLastError();
            if (D->gexec) cudaGraphExecDestroy(D->gexec);
            D->gexec = nullptr;
            D->graph_on = false;
            std::fprintf(stderr, "dflash: the draft's graph did not capture - kernel by kernel\n");
        }
    }
    if (D->gexec != nullptr) launched = cudaGraphLaunch(D->gexec, s) == cudaSuccess;
    if (!launched && !enqueue(s)) return false;
    if (cudaStreamSynchronize(s) != cudaSuccess || gf::launch_errors() != D->launch_err0) {
        err = std::string("dflash: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    { cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) { err = std::string("dflash: ") + cudaGetErrorString(e); return false; } }
    const int n = std::max(0, std::min(D->res_h[0], R));
    for (int i = 0; i < n; ++i) {
        drafts[i] = D->res_h[1 + i];
        conf[i] = D->res_conf_h[i];
    }
    // STRATA_Q4X_DFLASH_DUMP=<file> (debug): a line a draft - the position (y's), y, the context rows | the drafts | their confidences
    if (D->dump != nullptr) {
        std::fprintf(D->dump, "%lld %d %d |", (long long) pos, y, n_ctx);
        for (int i = 0; i < n; ++i) std::fprintf(D->dump, " %d", drafts[i]);
        std::fprintf(D->dump, " |");   // (the walk's confidences)
        for (int i = 0; i < n; ++i) std::fprintf(D->dump, " %.4f", conf[i]);
        std::fprintf(D->dump, "\n");
        std::fflush(D->dump);
    }
    ++D->drafts;
    D->drafted += (uint64_t) n;
    ++D->hist[n];
    D->ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::core
