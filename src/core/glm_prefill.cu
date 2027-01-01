// src/core/glm_prefill.cu - the glm5-next batched PROMPT path (Glm5Model members).
//
// The token path (glm_fast_path.cu) reads a prompt one token at a time: every weight of the model crosses the
// memory bus once per token, ~31-55 ms each.  Here a chunk of T tokens goes through one layer at a time:
//
//   * projections are GEMMs - quantized weights dequantized to FP16 into a scratch and multiplied on the tensor
//     cores (cuBLAS), BF16 weights widened to F32 (SGEMM, the router and the hyper-connections stay F32-exact);
//   * the recurrences (KDA's delta rule, the causal convs) walk the chunk inside one kernel, the DSA caches are
//     written for every position before any token of the chunk attends;
//   * the routed experts are grouped by expert: the ones RESIDENT in the VRAM tier are multiplied where they lie
//     (llama.cpp's MMQ over the layer's whole pool partition in one launch - the slot stride is MMQ-addressable,
//     glmfast::expert_stride), the others are copied from the pinned RAM tier (or read from disk) into a small ring
//     of staging groups on the copy stream while the resident ones compute.
//
// The kernels are the token path's arithmetic (strata/kernels/glm_batch.hpp); what differs is the projections'
// rounding (FP16 activations instead of q8_1), as between llama.cpp's batched and one-token paths.  The prompt's
// routing also feeds the expert tiers' LFU counts, so the decode that follows starts from this conversation's
// experts.  STRATA_GLM_NO_PREFILL=1 keeps the token-at-a-time prompt (A/B).
#include "strata/clear_now.hpp"
#include "glm_fast_state.hpp"
#include "glm_pool_pin.hpp"
#include "strata/kernels/fp4_sparse_down.hpp"
#include "strata/kernels/dsv4_fast.hpp"
#include "strata/kernels/ernie_fast.hpp"
#include "strata/kernels/dsv41_fast.hpp"

#include "strata/core/knobs.hpp"
#include "strata/core/progress.hpp"
#include "strata/kernels/cpu/kq_avx512.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/lane_q81.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/exl3.hpp"
#include "strata/kernels/gemma4_fast.hpp"
#include "../kernels/cuda/gdn_prompt.hpp"
#include "strata/prefill/i8_tile.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/glm_batch.hpp"
#include "strata/kernels/inkling_fast.hpp"
#include "strata/kernels/nemochonk_fast.hpp"
#include "strata/kernels/qwen35_fast.hpp"
#include "strata/kernels/laguna_fast.hpp"
#include "strata/kernels/muse_fast.hpp"
#include "strata/kernels/ling_fast.hpp"
#include "strata/kernels/ling_fitq2_moe.hpp"
#include "strata/kernels/raon_fast.hpp"
#include "strata/kernels/prompt_flash_attn.hpp"
#include "strata/kernels/qsa27.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_group_attn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/qsa_row_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/iq_kernels.hpp"
#if defined(STRATA_USE_HIP)
#include "strata/prefill/gemm.hpp"
#endif
#include "strata/prefill/moe_mmq.hpp"
#if defined(STRATA_MOE_OWN)
#include "strata/prefill/q8_dense.hpp"
#include "strata/prefill/moe_own.hpp"
#endif

#include "strata/qtypes.hpp"
#include "strata/platform/memory.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <condition_variable>
#include <map>
#include <mutex>
#include <set>
#include <memory>
#include <type_traits>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace strata::core {

namespace gb = strata::kernels::glmb;
namespace mmq = strata::prefill::mmq;
namespace i8t = strata::prefill::i8t;
#if defined(STRATA_MOE_OWN)
namespace own = strata::prefill::own;
#endif
namespace q35 = strata::kernels::q35;

namespace {

// the RAM free now (MemAvailable; Windows: the smaller of free RAM and free commit, counting the page files' growth),
// 0 when unknown
// Inkling's SITU on the host (the prompt's CPU rows; glm_fast.cu's situ_act)
static inline float situ_host(float g, float u) {
    return (4.0f * std::tanh(g * 0.25f)) * (1.0f / (1.0f + std::exp(-g))) * (25.0f * std::tanh(u * 0.04f));
}
// ... or Gemma 4's GELU-tanh GLU at its limit (-2, Glm5Geometry::kGeluLimit; glm_fast.cu's gelu_glu)
static inline float neg_host(float lim, float g, float u) {
    if (lim == Glm5Geometry::kRelu2PlainLimit) {   // (Nemotron-H's ReLU^2: glm_fast.cu's relu2_plain, the gate alone)
        const float t = std::fmax(g, 0.0f);
        return t * t;
    }
    if (lim == Glm5Geometry::kRelu2Limit) {   // (NemoChonk's ReLU^2: glm_fast.cu's relu2_clamp, the gate alone)
        const float t = std::fmax(16.0f * std::tanh(g * 0.0625f), 0.0f);
        return t * t;
    }
    if (lim == Glm5Geometry::kGeluLimit)
        return 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    return situ_host(g, u);
}

int64_t avail_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms)
               ? (int64_t) std::min<uint64_t>(ms.ullAvailPhys,
                                              strata::platform::available_commit(ms.ullAvailPageFile, ms.ullTotalPhys))
               : 0;
#else
    long long kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
        std::fclose(f);
    }
    return (int64_t) kb * 1024;
#endif
}

// carves 256-byte-aligned buffers off a base; with base == nullptr it only measures
struct Carve {
    uint8_t* base = nullptr;
    size_t off = 0;
    template <class Tp>
    Tp* take(size_t n) {
        Tp* p = base ? (Tp*) (base + off) : nullptr;
        off += (n * sizeof(Tp) + 255u) & ~(size_t) 255u;
        return p;
    }
};

// STRATA_GLM_KDA_ROWS=0: a KDA layer's prompt rows through kda_rec, a row a step (CUDA default: four rows a step)
bool kda_rows() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    static const bool on = [] { const char* v = getenv("STRATA_GLM_KDA_ROWS"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
#endif
}
constexpr int kShSub = 2048;   // the shared expert's rows a pass (its matrices are widened to FP16 once a pass; ~42 MB at n_ff 2048)
constexpr int kSub = 256;   // the sub-batch the mixers and the dense FFN start from
// prestaging (PrefillState::pbuf): the buffer's slots on one GPU, the chunk from which it is carved, and the fewest
// predicted rows an expert is prestaged for (below that it may not be routed at all)
constexpr int kPreSlots = 160, kPreMinT = 1024, kPreMinRows = 4;
// the MMQ row-id table (iota) carries this many entries past T * n_exp_used: mul_mat_q loads a whole mmq_y tile of
// ids before it checks the row bounds, so a table cut exactly at the last row is read past its end by the last tile
// (a long prompt's / a split's "illegal memory access", cuda-memcheck's out-of-range read; Maya #645's IDS_PAD).
// The dense products' tables (dq_iota, one product from row 0); the experts' table takes mmq::ids_pad(T) - the
// stream-k fixup reads up to roundup(max_rows, tile) ids from the last expert's first row, and max_rows reaches T
constexpr int kIdsPad = 512;
// resident experts routed by at most kLightRows rows of a chunk take the light kernels (gf::rows_experts) instead of
// MMQ (STRATA_GLM_PREFILL_LIGHT overrides, 0 = MMQ only); their {slot, r0, nr} ride the bounds array from kLightOff
constexpr int kLightRows = 32, kLightOff = 6144, kLightMax = (8192 - kLightOff) / 3;

struct KdaBufs {
    float* proj[3];
    float* conv[3];
    float *fa, *ga, *beta, *g1, *g2;
    uint16_t* out16;
};
KdaBufs carve_kda(Carve& c, size_t T, const Glm5Geometry& g) {
    KdaBufs b{};
    const size_t DI = (size_t) g.d_inner();
    for (int i = 0; i < 3; ++i) b.proj[i] = c.take<float>(T * DI);
    for (int i = 0; i < 3; ++i) b.conv[i] = c.take<float>(T * DI);
    b.fa = c.take<float>(T * (size_t) g.kda_head_dim);
    b.ga = c.take<float>(T * (size_t) g.kda_head_dim);
    b.beta = c.take<float>(T * (size_t) g.n_head);
    b.g1 = c.take<float>(T * DI);
    b.g2 = c.take<float>(T * DI);
    b.out16 = c.take<uint16_t>(T * DI);
    return b;
}

// Ling's MLA layers over a sub-batch of T rows: q, the kv row, the head gates, the gated heads (F32 and FP16)
struct LingMlaBufs {
    float *q, *kv, *gate, *o, *qc;
    uint16_t* o16;
};
LingMlaBufs carve_ling_mla(Carve& c, size_t T, const Glm5Geometry& g) {
    namespace lk = strata::kernels::ling;
    LingMlaBufs b{};
    const size_t H = (size_t) g.n_head;
    b.q = c.take<float>(T * H * lk::kQHead);
    b.kv = c.take<float>(T * lk::kRow);
    b.gate = c.take<float>(T * H);
    b.o = c.take<float>(T * H * lk::kV);
    b.o16 = c.take<uint16_t>(T * H * lk::kV);
    b.qc = c.take<float>(T * H * lk::kLat);   // (q_abs, then the gated context: the batched attention's)
    return b;
}

// qwen35moe's mixers over a sub-batch of T rows: the delta-net layers' projections, conv rows, gates, recurrence
// output and gated norm (then the ssm_out product's FP16 input); the attention layers' projections, q, output
struct RaonMlaBufs {
    float *q, *kv, *qa, *gate, *o, *qabs, *ctx;
    uint16_t *qa16, *o16;
};
RaonMlaBufs carve_raon_mla(Carve& c, size_t T, const Glm5Geometry& g) {
    RaonMlaBufs b{};
    const size_t H = (size_t) g.n_head, QL = (size_t) g.q_lora;
    b.q = c.take<float>(T * H * 192);
    b.kv = c.take<float>(T * 576);
    b.qa = c.take<float>(T * QL);
    b.qa16 = c.take<uint16_t>(T * QL);
    b.gate = c.take<float>(T * H * 128);
    b.o = c.take<float>(T * H * 128);
    b.o16 = c.take<uint16_t>(T * H * 128);
    b.qabs = c.take<float>(T * H * 512);
    b.ctx = c.take<float>(T * H * 512);
    return b;
}

struct Q35Bufs {
    float *qkv, *conv, *z, *alpha, *beta, *o, *y;
    uint16_t* y16;
    float *qf, *k, *v, *q, *ao;
    uint16_t* ao16;
};
Q35Bufs carve_q35(Carve& c, size_t T, const Glm5Geometry& g) {
    Q35Bufs b{};
    const size_t C = (size_t) g.ssm_conv_dim(), V = (size_t) g.ssm_inner, HV = (size_t) g.ssm_v_heads;
    const size_t HD = (size_t) g.n_head * g.head_dim, KV = (size_t) g.attn_head_kv * g.head_dim;
    b.qkv = c.take<float>(T * C);
    b.conv = c.take<float>(T * C);
    b.z = c.take<float>(T * V);
    b.alpha = c.take<float>(T * HV);
    b.beta = c.take<float>(T * HV);
    b.o = c.take<float>(T * V);
    b.y = c.take<float>(T * V);
    b.y16 = c.take<uint16_t>(T * V);
    b.qf = c.take<float>(T * 2 * HD);
    b.k = c.take<float>(T * KV);
    b.v = c.take<float>(T * KV);
    b.q = c.take<float>(T * HD);
    b.ao = c.take<float>(T * HD);
    b.ao16 = c.take<uint16_t>(T * HD);
    return b;
}
// qwen4exp over a sub-batch of T rows: the hyper-connection's normed streams (and FP16), its low-rank and gates; the
// PLE's embedding rows (and FP16), keys, values and the postops' scratch; the QSA indexer's raw keys and queries, the
// rows' step records and their queries' positions
struct Q4xBufs {
    float *xn, *gate, *lo, *emb, *key, *qn, *gated, *gate4, *val, *kraw, *iq;
    uint16_t *xn16, *lo16, *emb16;
    int32_t *steps, *ipos;
};
Q4xBufs carve_q4x(Carve& c, size_t T, const Glm5Geometry& g) {
    Q4xBufs b{};
    if (g.qsa27 && !g.q4x) {   // Qwen3.8-27B QSA: the indexer's raw keys, queries, step records and query positions
        b.kraw = c.take<float>(T * (size_t) g.idx_key);
        b.iq = c.take<float>(T * (size_t) g.idx_heads * g.idx_key);
        b.steps = c.take<int32_t>(T * 4);
        b.ipos = c.take<int32_t>(T * (size_t) g.idx_heads);
        return b;
    }
    if (!g.q4x) return b;
    const size_t E = (size_t) g.n_embd, HE = (size_t) g.hc * E, LR = (size_t) g.hc_lr;
    b.xn = c.take<float>(T * HE);
    b.gate = c.take<float>(T * HE);
    b.lo = c.take<float>(T * LR);
    b.emb = c.take<float>(T * E);
    b.key = b.gate;   // (the PLE runs between mixes)
    b.qn = c.take<float>(T * HE);
    b.gated = b.xn;
    b.gate4 = c.take<float>(T * 4);
    b.val = c.take<float>(T * E);
    b.kraw = c.take<float>(T * (size_t) g.idx_key);
    b.iq = c.take<float>(T * (size_t) g.idx_heads * g.idx_key);
    b.xn16 = c.take<uint16_t>(T * HE);
    b.lo16 = c.take<uint16_t>(T * LR);
    b.emb16 = c.take<uint16_t>(T * E);
    b.steps = c.take<int32_t>(T * 4);
    b.ipos = c.take<int32_t>(T * (size_t) g.idx_heads);
    return b;
}
// MMQ reads K in whole tiles of 256 (FP4: 512) values, so with n_ff not a multiple of that (qwen4exp's 640) a down
// matrix's last row reads past the matrix: llama.cpp zeroes that padding at allocation (a garbage FP16 scale there
// times the zero activations is NaN - the prompt's FFN rows had NaN in column n_embd - 1).  The slots' tail bytes
// [off, off + n) of n_exp slots `stride` apart, zeroed before the product (the slot padding is never read otherwise).
// bounds (the product's, n_exp + 1): a slot with no rows is left alone - the product does not read it, and under the
// elastic KV such a slot may be a rank whose memory the KV took back (not mapped)
__global__ void zero_tails(uint8_t* base, size_t stride, size_t off, int n, const int* bounds = nullptr) {
    if (bounds != nullptr && bounds[blockIdx.x + 1] == bounds[blockIdx.x]) return;
    uint8_t* p = base + (size_t) blockIdx.x * stride + off;
    for (int i = threadIdx.x; i < n; i += blockDim.x) p[i] = 0;
}
// dst row t * hc + c = [a row t | b row (t, c)] (E FP16 values each; swap: [b | a]) - the draft layer's eh_proj input
__global__ void cat_streams_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ dst,
                                   int E, int hc, bool swap) {
    const size_t r = blockIdx.x;
    const uint4* pa = reinterpret_cast<const uint4*>(a + r / hc * E);
    const uint4* pb = reinterpret_cast<const uint4*>(b + r * E);
    uint4* d = reinterpret_cast<uint4*>(dst + r * 2 * E);
    const int n = E / 8;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        d[swap ? n + i : i] = pa[i];
        d[swap ? i : n + i] = pb[i];
    }
}
// dst row r = src row tok[r] (n floats each): the host experts' x rows, gathered before they go down
__global__ void gather_rows(const float* __restrict__ src, const int* __restrict__ tok, int rows, int n,
                            float* __restrict__ dst) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float4* a = reinterpret_cast<const float4*>(src + (size_t) tok[r] * n);
    float4* b = reinterpret_cast<float4*>(dst + (size_t) r * n);
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) b[i] = a[i];
}
#if defined(STRATA_USE_HIP)
// The MLA batched products in FP16 with every head's tokens contiguous (hipBLAS picks far faster kernels than for the
// F32 ones).  The prompt attention has three paths: the rocWMMA kernel on FP16 q_abs (f16q), the wave32 WMMA kernel on
// F32 q_abs (wmma2), and the F32 kernel.  Both FP16 products and the WMMA attention are on by default;
// STRATA_GLM_MLA_F16=0 and STRATA_GLM_MLA_WMMA=0 turn them off (WMMA off keeps the F32 attention, F16 off also the F32
// products).  STRATA_GLM_PREFILL_ATTN=wmma2|f16q|f32 forces an attention path; unset, gfx12 (RDNA4) defaults to wmma2
// and gfx11 to f16q.
__global__ void pack_heads_f16(const float* __restrict__ src, uint16_t* __restrict__ dst, int T, int H, int K) {
    const int64_t n = (int64_t) T * H * K;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int k = (int) (i % K);
        const int64_t r = i / K;
        const int t = (int) (r % T), h = (int) (r / T);
        dst[i] = __half_as_ushort(__float2half(src[((int64_t) t * H + h) * K + k]));
    }
}
__global__ void bf16_to_f16(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = __half_as_ushort(__float2half(__uint_as_float((uint32_t) src[i] << 16)));
}
bool env_on(const char* name) {
    const char* v = getenv(name);
    return !(v && v[0] == '0');
}
bool mla_wmma_on() {
    static const bool on = env_on("STRATA_GLM_MLA_WMMA");
    return on;
}
bool mla_f16_on() {
    static const bool on = env_on("STRATA_GLM_MLA_F16") || mla_wmma_on();
    return on;
}
enum class MlaAttnPath { F32, F16Q, WMMA2 };
MlaAttnPath mla_attn_path() {
    if (!mla_wmma_on()) return MlaAttnPath::F32;   // STRATA_GLM_MLA_WMMA=0 keeps the F32 kernel as before
    static const char* mode = getenv("STRATA_GLM_PREFILL_ATTN");
    static const bool want_wmma2 = mode != nullptr && std::strcmp(mode, "wmma2") == 0;
    static const bool want_f16q = mode != nullptr && std::strcmp(mode, "f16q") == 0;
    static const bool want_f32 = mode != nullptr && std::strcmp(mode, "f32") == 0;
    if (want_f16q) return MlaAttnPath::F16Q;
    if (want_f32) return MlaAttnPath::F32;
    if (want_wmma2) return gb::mla_wmma2_supported() ? MlaAttnPath::WMMA2 : MlaAttnPath::F16Q;
    return gb::mla_wmma2_default() ? MlaAttnPath::WMMA2 : MlaAttnPath::F16Q;
}
#endif
struct DsaBufs {
    float *qr_raw, *qr, *kv_raw, *ik_raw, *ig_raw, *iw, *q, *iq, *score, *q_abs, *ctx, *attn;
    uint16_t *qr16, *attn16;
    int *cells, *n_sel;
    int score_ld;
};
DsaBufs carve_dsa(Carve& c, size_t T, const Glm5Geometry& g, int max_pools) {
    DsaBufs b{};
    b.qr_raw = c.take<float>(T * g.q_lora);
    b.qr = c.take<float>(T * g.q_lora);
    b.qr16 = c.take<uint16_t>(T * g.q_lora);
    b.kv_raw = c.take<float>(T * g.kv_lora);
    b.ik_raw = c.take<float>(T * g.idx_key);
    b.ig_raw = c.take<float>(T * g.idx_key);
    b.iw = c.take<float>(T * g.idx_heads);
    b.q = c.take<float>(T * (size_t) g.n_head * g.qk_nope);
    b.iq = c.take<float>(T * (size_t) g.idx_heads * g.idx_key);
    b.cells = c.take<int>(T * (size_t) g.n_sel_max());
    b.n_sel = c.take<int>(T);
    b.score_ld = std::max(1, max_pools);
    b.score = c.take<float>(T * (size_t) b.score_ld);
    b.q_abs = c.take<float>(T * (size_t) g.n_head * g.kv_lora);
    b.ctx = c.take<float>(T * (size_t) g.n_head * g.kv_lora);
    b.attn = c.take<float>(T * (size_t) g.n_head * g.v_head);
    b.attn16 = c.take<uint16_t>(T * (size_t) g.n_head * g.v_head);
    return b;
}

// deepseek4's attention mixer for a sub-batch of T tokens (src/kernels/cuda/dsv4_fast.cu's batched kernels)
struct Ds4Bufs {
    float *qr_raw, *qr, *kv_raw, *ckv, *csc, *ikv, *isc, *iw, *q, *iq, *o, *oa, *score;
    uint16_t *qr16, *o16, *oa16, *keys;
    int* sel;
    int score_ld, score_rows;
};
Ds4Bufs carve_ds4(Carve& c, size_t T, const Glm5Geometry& g, int max_rows) {
    Ds4Bufs b{};
    const size_t D = (size_t) g.head_dim, HD = (size_t) g.n_head * D, OL = (size_t) g.o_groups * g.o_lora;
    b.qr_raw = c.take<float>(T * g.q_lora);
    b.qr = c.take<float>(T * g.q_lora);
    b.qr16 = c.take<uint16_t>(T * g.q_lora);
    b.kv_raw = c.take<float>(T * D);
    b.ckv = c.take<float>(T * 2 * D);
    b.csc = c.take<float>(T * 2 * D);
    b.ikv = c.take<float>(T * 2 * g.idx_key);
    b.isc = c.take<float>(T * 2 * g.idx_key);
    b.iw = c.take<float>(T * g.idx_heads);
    b.q = c.take<float>(T * HD);
    b.iq = c.take<float>(T * (size_t) g.idx_heads * g.idx_key);
    b.o = c.take<float>(T * HD);
    b.o16 = c.take<uint16_t>(T * HD);
    b.oa = c.take<float>(T * OL);
    b.oa16 = c.take<uint16_t>(T * OL);
    b.keys = c.take<uint16_t>((T + (size_t) g.n_swa) * D);
    b.score_ld = std::max(1, max_rows);
    // at least 6 rows: deepseek41's ratio-1 rows see up to the whole context (4 rows of max_rows), and the candidate
    // blocks' scratch takes ~1/8 of a row and 2048 ints more - a sub-batch's last few tokens wrote past 4 x their rows
    b.score_rows = (int) std::max<size_t>(T, 6);
    b.score = c.take<float>((size_t) b.score_rows * b.score_ld);
    b.sel = c.take<int>(T * (size_t) g.idx_top_k);
    return b;
}

struct DenseBufs {
    float *dg, *du;
    uint16_t* dh16;
};
DenseBufs carve_dense(Carve& c, size_t T, const Glm5Geometry& g) {
    DenseBufs b{};
    b.dg = c.take<float>(T * g.n_ff_dense);
    b.du = c.take<float>(T * g.n_ff_dense);
    b.dh16 = c.take<uint16_t>(T * g.n_ff_dense);
    return b;
}

// the MoE output rows a layer keeps on the device at once: a WINDOW (each expert set's rows are added into ffn as the
// window fills - moe_combine_add - instead of every routed row living until one combine at the end: 128 KB a token),
// and as many again for the CPU experts' uploaded rows.  At least T rows (one expert never has more than the chunk's
// tokens) and the light kernels' most; never more than the chunk routes.
// (STRATA_GLM_PREFILL_WINDOW=<rows> sets it, at least the floor; 0 = every routed row, the layout before the window)
int moe_window_rows(size_t T, const Glm5Geometry& g) {
    const size_t all = T * (size_t) g.n_exp_used, floor = std::max(T, (size_t) kLightMax * kLightRows);
    static const long long env = [] {
        const char* v = getenv("STRATA_GLM_PREFILL_WINDOW");
        return v ? std::atoll(v) : -1LL;
    }();
    if (env == 0) return (int) all;
    return (int) std::min(all, env > 0 ? std::max(floor, (size_t) env) : floor);
}

// the MoE runs on the WHOLE chunk (every expert's weights are read once per chunk); the shared expert in sub-batches
// the experts' quantized activations: MMQ's form or the own GEMM's (moe_own.hpp), whichever is larger
bool own_type(int type);
// the model has a product that reads the activations' block sums (Q4_K, Q5_K, Q4_1 on the own GEMM): set by the prompt
// path's setup before its buffers are sized (V4.1 Compact has none: its chunk plan and md5 stay)
static bool& own_sums_model() {
    static bool on = false;
    return on;
}
size_t act_bytes(int64_t rows, int64_t cols) {
    size_t n = mmq::q8_bytes(rows, cols);
#if defined(STRATA_MOE_OWN)
    // (the block sums' plane only where the model has a matrix of a type that reads them on the own GEMM
    // (own_sums_model): the buffers - and with them the chunk plan - stay as MMQ's otherwise)
    if (cols % 128 == 0) n = std::max(n, own::act_bytes(rows, cols, own_sums_model()));
    // (a down matrix with a tail - own::usable_tail, nemotron_h's 1,856: the planes of the cols rounded up to 128;
    // never above MMQ's bytes of the cols rounded up to 512)
    else if (cols % 32 == 0) n = std::max(n, own::act_bytes(rows, (cols + 127) / 128 * 128, false));
#endif
    return n;
}
// The prompt's products on Strata's own int8 tensor-core GEMM instead of MMQ, a weight type at a time
// (own::type_on: STRATA_PROMPT_MMQ=1, STRATA_PROMPT_OWN_TYPES, the default list).
bool own_type(int type) {
#if defined(STRATA_MOE_OWN)
    return own::type_on(type, mmq::built());
#else
    (void) type;
    return false;
#endif
}
// HIP: the kernels that multiply the prompt's routed experts (#49).  An RX 9060 XT on Windows (TheRock ROCm 7.14.1)
// ran the dense FFN's MMQ ~390x slower than the FP16 path, and Qwen3.8's prompts stayed at 9 tok/s with every
// FP16 GEMM replaced: its experts go through the same MMQ.  STRATA_HIP_EXPERTS=auto (the default) times one layer's
// experts once at the first prompt on MMQ, on the own int8 GEMM and on the FP16 path (each expert decoded once) and
// keeps MMQ unless another is more than 1.5x faster; mmq / own / fp16 fix the choice without the check.
// STRATA_PROMPT_MMQ / STRATA_PROMPT_OWN_TYPES set: their choice, no check.  (One process-wide choice: the cards of
// one HIP box take the same kernels.)  CUDA: always kXpMmq (its own type lists).
// A layer the chosen kernel does not cover takes the other non-MMQ one where that one is trusted (hip_xp_alt_f16 /
// hip_xp_alt_own: own -> the FP16 path for a type or shape the own GEMM does not take; fp16 -> the own GEMM for a
// type without an FP16 decode, only where the check measured it and its output agreed), else MMQ as before.
// RDNA4 (gfx12): the own int8 GEMM decodes each expert once (own::decode_once) and auto keeps it over MMQ when it is
// faster in the check, or within 1.25x where the wide output window comes with it (Qwen4-35B-A3B on an AI PRO R9700: a 30K prompt 8-10% shorter).
// Without those kernels auto neither times nor takes it there (own_kernel: 2-3x MMQ's time).
enum HipExperts { kXpAuto = -1, kXpMmq = 0, kXpOwn = 1, kXpFp16 = 2 };
// STRATA_PREFILL_ROUTER_F32=1: qwen4exp's prompt router in FP32
static bool q4x_router_f32() {
    static const bool on = [] { const char* v = getenv("STRATA_PREFILL_ROUTER_F32"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
// STRATA_DETERMINISTIC=1: the kernel checks below still tell a sound path from a broken one, but no close race decides
[[maybe_unused]] static bool hip_det() {
    static const bool on = strata::core::env_on("STRATA_DETERMINISTIC");
    return on;
}
static bool hip_gfx12() {   // the current device is an RDNA4 one
#if defined(STRATA_USE_HIP)
    int dev = 0;
    hipDeviceProp_t p{};
    return hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&p, dev) == hipSuccess &&
           std::strncmp(p.gcnArchName, "gfx12", 5) == 0;
#else
    return false;
#endif
}
static bool& hip_xp_alt_f16() {   // own chosen: the FP16 path for the layers the own GEMM does not cover
    static bool on = false;
    return on;
}
static bool& hip_xp_alt_own() {   // fp16 chosen: the own GEMM for the layers without an FP16 decode
    static bool on = false;
    return on;
}
static int& hip_experts() {
#if defined(STRATA_USE_HIP)
    static int mode = [] {
        const char* v = getenv("STRATA_HIP_EXPERTS");
        const std::string m = v != nullptr ? v : "";
        if (m == "mmq") return (int) kXpMmq;
        if (m == "own") {
            hip_xp_alt_f16() = true;
            return (int) kXpOwn;
        }
        if (m == "fp16") return (int) kXpFp16;
        if (m.empty() || m == "auto")
            return getenv("STRATA_PROMPT_MMQ") != nullptr || getenv("STRATA_PROMPT_OWN_TYPES") != nullptr ? (int) kXpMmq
                                                                                                         : (int) kXpAuto;
        std::fprintf(stderr, "glm prefill: STRATA_HIP_EXPERTS=%s is none of auto, mmq, own, fp16 - auto\n", v);
        return (int) kXpAuto;
    }();
#else
    static int mode = kXpMmq;
#endif
    return mode;
}
// own_type for this model's layers: inkling's NVFP4 experts take the own GEMM too (MMQ's NVFP4 product cost the
// Q4_K_XL prompt KL 0.015 against the Q8_0, the own one 0.006 - the token path's level); STRATA_INK_NV_OWN=0: MMQ.
// qwen4exp's too (RadixArk's Qwen4-35B-A3B-NVFP4): MMQ's NVFP4 product takes the activations to FP4 on Blackwell, the
// own GEMM multiplies the FP4 weights by 8-bit activations as the token path does (STRATA_INK_NV_OWN=0: MMQ as well)
// (HIP, STRATA_HIP_EXPERTS=own or its check chose it: every type the own GEMM reads)
static bool own_type_l(int type, const Glm5Geometry& g) {
#if defined(STRATA_MOE_OWN)
    static const bool ink_own = [] { const char* v = getenv("STRATA_INK_NV_OWN"); return v == nullptr || std::atoi(v) != 0; }();
    const int xp = hip_experts();
    // (nemochonk's MXFP4 experts the same: MMQ's product takes the activations to FP4 on Blackwell - llama.cpp's W4A4
    // default, KL 0.026 against 8-bit activations - the own GEMM keeps them 8 bit as the token path does)
    return own_type(type) || ((g.ink || g.q4x) && type == 40 && ink_own && own::supported(40)) ||
           (g.nc && type == 39 && own::supported(39)) ||
           ((xp == kXpOwn || (xp == kXpFp16 && hip_xp_alt_own())) && own::supported(type));
#else
    (void) g;
    return own_type(type);
#endif
}

struct MoeBufs {
    float *logits, *rw, *OUTP, *OUTPc;
    float* GUX;   // 2 n_ff > n_embd (hy4's latent experts): a part's gate/up rows, apart from OUTP; ERNIE: > its latent width
    float *sh_g, *sh_u;
    uint16_t* sh16;
    int *ids, *rank, *counts, *base, *row_tok, *pos, *bounds;
    uint8_t *Xq, *Hq;
    float *Xs, *Hs;   // (NVFP4 on Blackwell: the FP4 activation rows' scales of Xq / Hq)
};
MoeBufs carve_moe(Carve& c, size_t T, size_t sub, const Glm5Geometry& g) {
    MoeBufs b{};
    const size_t rows = T * (size_t) g.n_exp_used;
    const size_t FF = (size_t) g.n_ff_exp * g.n_shared;
    b.logits = c.take<float>(T * g.n_expert);
    b.ids = c.take<int>(rows);
    b.rw = c.take<float>(rows);
    b.rank = c.take<int>(rows);
    b.pos = c.take<int>(rows);
    b.row_tok = c.take<int>(rows);
    b.counts = c.take<int>((size_t) g.n_expert);
    b.base = c.take<int>((size_t) g.n_expert);
    b.bounds = c.take<int>(8192);
    const size_t W = (size_t) moe_window_rows(T, g);
    b.Xq = c.take<uint8_t>(act_bytes((int64_t) W, g.n_embd));
    b.Hq = c.take<uint8_t>(act_bytes((int64_t) W, g.n_ff_exp));
    b.Xs = c.take<float>(W + 512);
    b.Hs = c.take<float>(W + 512);
    // each set's gate/up rows live in its own OUTP rows until the down product, the swiglu over their gate halves
    b.OUTP = c.take<float>(W * g.n_embd);
    b.OUTPc = c.take<float>(W * g.n_embd);
    b.GUX = 2 * (size_t) g.n_ff_exp > (size_t) g.exp_dim() ? c.take<float>(W * 2 * (size_t) g.n_ff_exp) : nullptr;
    const size_t ts = std::min(T, sub);   // the shared expert's sub-batch
    b.sh_g = c.take<float>(ts * FF);
    b.sh_u = c.take<float>(ts * FF);
    b.sh16 = c.take<uint16_t>(ts * FF);
    return b;
}

// the mixers' and the dense FFN's sub-batch for chunks of T tokens: kSub, doubled (up to 4096) while their buffers
// stay within what the chunk's MoE buffers take of the union anyway - no extra memory, fewer and larger GEMMs, and
// each projection dequantized to FP16 once a sub-batch instead of once every 256 tokens (a 14.8K chunk: 58 -> 4).
// sub_env (STRATA_GLM_PREFILL_SUB, 16-8192) sets every sub-batch instead; HIP sets it by default (prefill_sub_env).
int mixer_sub(size_t T, const Glm5Geometry& g, bool kda, bool dsa, bool dense, bool moe, int max_pools, int sub_env) {
    if (sub_env > 0) return g.gl_hi > 0 ? std::min(sub_env, 4096) : sub_env;   // (glm-loop: its rings' rows)
#if defined(STRATA_USE_HIP)
    (void) T; (void) g; (void) kda; (void) dsa; (void) dense; (void) moe; (void) max_pools;
    return kSub;
#else
    size_t room = 0;
    if (moe) { Carve m; carve_moe(m, T, kSub, g); room = m.off; }
    // a dense qwen35 (no MoE union to fit under): the largest sub-batch up to 4096 - every sub-batch dequantizes all
    // 27B weights to FP16 once more, so 256-token ones spent more time there than in the GEMMs; the chunk's choice
    // prices the buffers (prefill_setup)
    if (!moe && dense && g.q35_dense()) room = SIZE_MAX;
    int ts = kSub;
    // qwen4exp: 2048 rows (RTX 5090, a 32K prompt: 512 / 1024 / 2048 rows 11.5 / 11.8 / 12.1K tok/s) for ~14 MB more
    if (g.q4x && g.n_embd <= 2048 && T >= 2048) return 2048;
    for (int t2 = 2 * kSub; t2 <= 4096 && (size_t) t2 <= T; t2 *= 2) {
        size_t need = 0;
        if (kda) { Carve k; carve_kda(k, (size_t) t2, g); need = std::max(need, k.off); }
        if (g.qwen35()) { Carve q; carve_q35(q, (size_t) t2, g); carve_q4x(q, (size_t) t2, g); need = std::max(need, q.off); }
        if (g.ling) {
            Carve k; carve_kda(k, (size_t) t2, g); need = std::max(need, k.off);
            if (g.ling_csa) need = std::max(need, ling_csa_prompt_bytes(g, (size_t) t2));
            else { Carve m; carve_ling_mla(m, (size_t) t2, g); need = std::max(need, m.off); }
        }
        if (g.giga) need = std::max(need, giga_prompt_bytes(g, (size_t) t2));
        if (g.gem4) need = std::max(need, gem4_prompt_bytes(g, (size_t) t2));
        if (g.nc) need = std::max(need, g.nh ? nh_prompt_bytes(g, (size_t) t2) : nc_prompt_bytes(g, (size_t) t2));
        if (g.ds32) need = std::max(need, ds32_prompt_bytes(g, (size_t) t2));
        if (dsa) { Carve d; g.dsv4() ? (void) carve_ds4(d, (size_t) t2, g, max_pools) : (void) carve_dsa(d, (size_t) t2, g, max_pools); need = std::max(need, d.off); }
        if (dense) { Carve d; carve_dense(d, (size_t) t2, g); need = std::max(need, d.off); }
        if (need > room) break;
        ts = t2;
    }
    return ts;
#endif
}

// STRATA_GLM_PREFILL_SUB (16-8192): every sub-batch.  HIP without it: 1024 - mixer_sub keeps 256 there, which left an
// AI PRO R9700's 64 CUs short on the dense prompt projections (DeepSeek V4 8K / 16K prompts 454 / 599 -> 491 / 659
// tok/s, GLM-5.3-Flash Maya-S-v2 448 / 569 -> 505 / 655; 2048 and 4096 no faster); setup wrote 1024 into the configs of
// 20 GB+ Radeons and APUs already
int prefill_sub_env() {
    if (const char* v = getenv("STRATA_GLM_PREFILL_SUB")) return std::clamp(std::atoi(v), 16, 8192);
#if defined(STRATA_USE_HIP)
    return 1024;
#else
    return 0;
#endif
}

void blas_ck(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "glm prefill: %s: cuBLAS status %d\n", what, (int) st);
}

}  // namespace

struct Glm5Model::PrefillState {
    int T = 0;                       // tokens per chunk
    // the dense tier (issue #53, Glm5Model::DenseTier): this prompt's buffers partly in the layers' dense rows; place:
    // which go there (kDtAct the rows kept across a layer, kDtUni the per-layer scratch, kDtFix the weight scratch and
    // the staging groups, kDtPre the prestage slots, kDtRows the image flags / token ids of a chunk longer than their
    // allocations; a group there sits in the segment dt_loc names); dt_used: the
    // bytes of each segment of the dense rows that layout takes; dt_T: the longest chunk it lays out (-1 not sized
    // yet, 0 none)
    bool dt_on = false;
    int dt_place = 0, dt_T = -1, emb_T = 0;   // (emb_T: the tokens emb_h holds)
    size_t dt_used[4] = {};
    unsigned char* dt_img_save = nullptr;
    int* dt_toks_save = nullptr;
    // --prefill: the chunk and its prestage slots for a lend cap (% of the pool's slots), the cap it was sized with,
    // whether the measured pinned share may still lower it (prefill_settle), and how it reads in the log
    std::function<std::pair<int64_t, int>(int64_t)> choose;
    int64_t lend_pct = 90;
    bool lend_pct_fixed = false;
    // the slots a layer the pool keeps while a prompt runs: a route, the spares and 2 - or, on a pool that could lend
    // no chunk at that (an 8 GB card: 9 slots a layer, issue #23), the spares and 1: the prompt stages nearly every
    // expert anyway, and the decode's misses refill the tail after it (keep_small; STRATA_GLM_PREFILL_KEEP sets it)
    int64_t keep = 0, keep_small = 0;
    bool small = false;              // ... the small keep is in use (said once)
    // the full keep's chunk below which the small keep is tried too (prefill_setup's small_below), and whether the
    // small keep was taken for a chunk of 4096 tokens or more (only that threshold's doing: prefill_settle)
    int64_t small_below = 4096;
    bool small_long = false;
    bool small_below_env = false;
    size_t need_min = 0, lend_max = 0;   // a 256-token chunk's bytes, and what the pool can lend at most (the refusal)
    std::string mode;
    int sub_env = 0;                 // STRATA_GLM_PREFILL_SUB: every sub-batch (0: mixer_sub, the shared expert kSub)
    int sh_sub() const { return sub_env > 0 ? sub_env : kShSub; }   // the shared expert's sub-batch
    int max_pools = 0;
    cublasHandle_t blas = nullptr;
    void* ws = nullptr;
#if defined(STRATA_USE_HIP)
    std::unique_ptr<strata::prefill::Gemm> lt;   // hipBLASLt with a tuning table (STRATA_HIPBLASLT_TUNING)
    bool lt_tried = false;
#endif
    std::unique_ptr<mmq::Context> mq;
#if defined(STRATA_MOE_OWN)
    std::unique_ptr<own::Context> oq;   // the own prompt GEMM (moe_own.hpp)
    std::set<int> dense_own_said;       // (the dense FFN type triples already announced)
#endif
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;
    // every device buffer lives in the pool's lendable tail (prefill_bind): valid only while lent
    size_t borrow_bytes = 0, ws_bytes = 0, gbuf_bytes = 0;
    bool lent = false;
    bool own = false;                // a dense qwen35: the region is the prompt path's own (no expert pool to borrow)
    // the dense qwen35's FFN through MMQ (int8 tensor cores, the weights as stored): dq_rows tokens a pass - their
    // gate|up rows (2 n_ff floats each, h in the first n_ff after the SwiGLU), x and h as q8_1, the row map, bounds
    void* dq = nullptr;
    int dq_rows = 0;
    // the same products with the weights unpacked to int8 first (i8_tile.hpp): a layer half's matrices, inside dq
    uint8_t* i8_w = nullptr;
    size_t i8_bytes = 0, i8_used = 0;
    std::vector<std::pair<const void*, size_t>> i8_at;
    float* dq_gu = nullptr;
    uint8_t *dq_xq = nullptr, *dq_hq = nullptr;
    int32_t *dq_iota = nullptr, *dq_bounds = nullptr;
    // (qwen35moe with STRATA_Q35_PROJ_MMQ=1: the same buffers, without dq_gu / dq_xq, for the mixers' projections only;
    // dq_kmax: their widest input, the bound mmq_gemm checks instead of the dense n_ff)
    int64_t dq_kmax = 0;
    // qwen35 / qwen4exp: the mixers' Q8_0 products of 1,024 rows and more on q8d (q8_dense.hpp): the activations' buffer,
    // q8_rows rows of up to q8_kmax values
    void* q8_xq = nullptr;
    int q8_rows = 0;
    int64_t q8_kmax = 0;
    // HIP, STRATA_Q35D_MMQ unset: the first prompt times one layer's gate product on MMQ and on the FP16 path
    // (prefill_half); dq_off: MMQ was the slower by far - the FP16 products from then on (the buffers stay)
    bool dq_checked = false, dq_off = false;
    bool xp_checked = false;   // HIP, STRATA_HIP_EXPERTS=auto: the experts' kernels were timed (hip_experts)
    bool has_kda = false, has_dsa = false, has_dense = false, has_moe = false;
    bool v41_eng_gemm = false;       // deepseek41: Engram's engram_kv as a GEMM over a block (prefill_v41_engram_block)
    uint8_t* region = nullptr;       // the pool's lendable tail
    size_t region_bytes = 0;
    int T_bound = 0;                 // the chunk the pointers are carved for (<= T)
    int sub = kSub;                  // ... and its mixer sub-batch (mixer_sub)
    size_t need = 0;                 // ... and the bytes of the region that layout uses
    uint64_t dropped = 0;            // experts the lending evicted from VRAM (cumulative)
    uint64_t moved = 0;              // ... of which a lent slot's expert took a colder one's slot instead
    // per chunk, across layers
    float *R = nullptr, *x = nullptr, *mixer = nullptr, *ffn = nullptr;
    float *pre = nullptr, *post = nullptr, *comb = nullptr, *ss = nullptr, *mix = nullptr;
    float *pre2 = nullptr, *onehot = nullptr;   // deepseek41: the FFN reads' pre (the lag's other half), layer 0's
    std::vector<int32_t> toks_h;                // ... and the chunk's token ids on the host (the Engram / PLE hashes)
    std::vector<int32_t> q4_steps_h;            // qwen4exp: a sub-batch's QSA step records and query positions
    uint16_t* x16 = nullptr;
    int* iota = nullptr;
    uint8_t* v41_rows = nullptr;     // deepseek41: each row's top-k selection and candidate mask (prefill_v41_row)
    uint8_t* hy4_keep = nullptr;     // hy4: the chunk's rows across its layers (Glm5Model::hy4_prompt_bytes)
    uint8_t* uni = nullptr;          // the per-layer region (KDA | DSA | dense | MoE)
    size_t uni_bytes = 0;            // ... its size (a chunk's use of it must stay inside: the pool's experts follow)
    // weight scratch
    uint16_t* w16 = nullptr;
    int64_t w16_elems = 0;
    // qwen4exp: a layer's mixer and hyper-connection weights as FP16, widened once a layer and read by every sub-batch
    // (a 32K chunk has 32 - the widening took as long as the products).  wc_at: a stored weight's place, for one layer
    uint16_t* wc = nullptr;
    int64_t wc_elems = 0, wc_used = 0;
    std::vector<int32_t> mtp_next;   // (q4_mtp_gemm: the rows' next tokens until their copy is done)
    std::vector<std::pair<const void*, int64_t>> wc_at;
    float* w32 = nullptr;
    int64_t w32_elems = 0;
    // non-resident experts: a ring of NG staging groups of GE slots each (the layer's slot stride apart)
    static constexpr int NG = 3, GE = 4;
    uint8_t* gbuf = nullptr;
    size_t gstride = 0;
    // pinned: the disk reads' landing ring, nland slots of gstride - deep enough that the reader runs a layer's disk
    // experts ahead of the groups that use them (12 slots kept the reader and the GPU waiting on each other: a 16k
    // prompt on Mercury read the NVMe at ~0.7 of its ~2.9 GB/s); STRATA_GLM_PREFILL_LAND=<slots>, at least NG * GE
    uint8_t* gpin = nullptr;
    bool gpin_pageable = false;          // (#61: ordinary memory - the driver's pinned limit was reached)
    int nland = NG * GE;
    cudaEvent_t ev_ready[NG] = {}, ev_free[NG] = {};
    std::vector<cudaEvent_t> ev_land;    // a landing slot's copy to the device ran: the reader may refill it
    // pinned host staging (ordinary memory when the driver's pinned limit is reached: emb_pageable, #61)
    float* emb_h = nullptr;          // T x n_embd
    bool emb_pageable = false;
    unsigned char* img_d = nullptr;  // deepseek41: the chunk's image-row flags on the device (route's per-row bias)
    bool img_on = false;             // ... and this chunk has an image row (else route takes the plain bias)
    int* toks_d = nullptr;           // deepseek4: the chunk's token ids on the device (hash routing)
    float* hop_h = nullptr;          // 2 x T x hc x n_embd: the split's hand-over (first half), double-buffered
    int* h_counts = nullptr;
    int* h_base = nullptr;
    int* h_bounds = nullptr;
    cudaEvent_t ev_hop = nullptr;
    // stats
    double ms = 0, ms_plan = 0, ms_disk = 0;
    int64_t tokens = 0, chunks = 0;
    // STRATA_GLM_PREFILL_PROF=1: events between the phases of every layer, summed per phase (debug)
    bool prof = false;
    bool prof_parts = false;
    std::vector<cudaEvent_t> pev;
    std::vector<const char*> pname;
    size_t pn = 0;
    std::map<std::string, double> pacc;
    // STRATA_GLM_PREFILL_PROF=2: the qwen4exp stages in parts (one event a launch group; slower)
    void mark2(const char* nm, cudaStream_t st) { if (prof_parts) mark(nm, st); }
    void mark(const char* nm, cudaStream_t st) {
        if (!prof) return;
        if (pn >= pev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            pev.push_back(e);
            pname.push_back(nm);
        }
        cudaEventRecord(pev[pn], st);
        pname[pn] = nm;
        ++pn;
    }
    void collect() {
        if (!prof || pn == 0) return;
        cudaEventSynchronize(pev[pn - 1]);
        for (size_t i = 1; i < pn; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, pev[i - 1], pev[i]) == cudaSuccess) pacc[pname[i]] += t;
        }
        pn = 0;
    }
    uint64_t staged_ram = 0, staged_vram = 0, staged_disk = 0, rows_resident = 0, rows_staged = 0, disk_issued = 0;
    // the prompt's CPU experts: x and the rows' tokens down, the outputs up, on their own stream.  ev_xd: xs's copies
    // done - the host waits for it, not for the stream (HIP on an AI PRO R9700 runs every stream in one hardware queue,
    // and a stream's synchronize there waited out the layer's whole PCIe staging queued after: ~120-150 ms a layer)
    cudaStream_t xs = nullptr;
    cudaEvent_t ev_x = nullptr, ev_out = nullptr, ev_xd = nullptr;
    float* x_h = nullptr;
    size_t x_h_n = 0;
    int* rt_h = nullptr;
    int* id_h = nullptr;      // 0, 1, 2, ..: the iGPU's row -> token map when x went down gathered (into out_h)
    bool x_gathered = false;  // this layer's host rows' x is in out_h (row r = the host's row r), not x_h
    // this layer's x went down as Q8_K blocks (quantized on the device, the CPU's own format, byte for byte - a
    // token's act_bytes at x_h + token * act_bytes) instead of floats: ~3.5x fewer bytes down.  xq_chk / xq_rows /
    // xq_bad: STRATA_GLM_PREFILL_XQ_CHECK=1's floats and its counts (rows compared, rows that differed)
    bool x_q8k = false;
    std::vector<float> xq_chk;
    uint64_t xq_rows = 0, xq_bad = 0;
    float* out_h = nullptr;
    size_t rows_h_n = 0;
    // the CPU lane's pinned buffers did not allocate (issue #31: a host whose RAM tier is pinned to the limit):
    // the prompts of this process give the CPU no experts - PCIe stages them all, as STRATA_GLM_PREFILL_CPU=0
    bool pin_fail = false;
    std::vector<uint8_t> c_act, c_hq, c_pack;
    std::vector<float> c_ff;
    // the exact light rows (gf::rows_experts_exact): each expert's blob address (a tail slot's is not base + slot *
    // stride), uploaded with the light list
    std::vector<unsigned long long> xl_ptrs_h;
    unsigned long long* xl_ptrs_d = nullptr;
    uint64_t x_flushed = 0;   // (the exact prompt's layers whose rows were added as the window filled)
    uint64_t cpu_experts = 0, cpu_rows = 0;
    double ms_cpu = 0, row_ms = 0.05;   // row_ms: the host's cost of a row, learned (the split's estimate)
    // the host experts on the iGPU (abyss_igpu_rows): its own cost of a row (learned) and of an expert; the host
    // buffers it reads and writes (registered with it)
    double row_ms_ig = 0.009, fix_ms_ig = 0.045;
    uint64_t ig_experts = 0, ig_rows = 0;
    std::vector<const void*> ig_reg;
    // the split's balance, learned: the host's estimates times kappa, nudged each layer by the host's time over the
    // copy stream's (ev_c0 .. ev_c1: the staged copies) - the two lanes should end together
    double kappa = 1.0;
    cudaEvent_t ev_c0 = nullptr, ev_c1 = nullptr;
    // PRESTAGING (one GPU): the copy stream idles while a layer's mixer runs (~30% of a long prompt on a 3090), so
    // the next MoE layer's likely experts - RAM-tier ones, by predicted rows - are copied then, into a buffer of NP
    // slots that every layer reuses (one slot serves each layer: worth ~a slot per layer of the pool it is borrowed
    // from, for the cost of one).  The plan computes the ones its routing hit from there and splits the rest between
    // the CPU and PCIe as before; copies still in flight at the plan count against the PCIe side.
    int NP = 0;                           // slots (of the largest MoE layer stride)
    size_t pbuf_bytes = 0;
    size_t carved = 0;                    // the region's bytes the last prefill_carve laid out (q35d_evict)
    size_t pbuf_carved = 0;               // ... of which this chunk's carve took (prefill_carve; the prestage's cap)
    uint8_t* pbuf = nullptr;              // carved for chunks of kPreMinT tokens and more
    int pre_layer = -1;                   // the layer whose experts pbuf holds (or is receiving)
    std::vector<int> pre_e;               // ... in slot order
    static constexpr int kPreEv = 8;      // an event every kPreEv copies: how far they are at the plan
    std::vector<cudaEvent_t> ev_pdone;
    cudaEvent_t ev_pready = nullptr, ev_pfree = nullptr, ev_pstart = nullptr;
    // the early prestage (STRATA_GLM_PRESTAGE_EARLY): a layer whose CPU experts outlast its staged copies feeds the next
    // layer's prestage copies in pieces of kFeed while the host computes - the link otherwise idled until the host's
    // outputs went up.  ev_feed: the last piece; pre_tail: the copies a layer's prestage issued from ev_pstart on (the
    // copy-time measurement's count: the pieces before it ran between the host's uploads)
    static constexpr int kFeed = 2;
    cudaEvent_t ev_feed = nullptr;
    int pre_tail = 0;
    uint64_t pre_fed = 0;                 // prestage copies issued early, all chunks (the verbose line)
    // STRATA_GLM_PRESTAGE_ADAPT=1 (experimental): how many a layer prestages, in experts per chunk token by mixer
    // (KDA, DSA), learned from its lanes - the copy stream idle before the plan: more; the CPU done before copies the
    // plan could not move to it: fewer (0: unset).  Off: every layer fills the buffer
    double pre_rate[2] = {0.0, 0.0};
    double copy_ms = 0.0;                 // a prestage copy's time, measured (the split's PCIe estimate)
    std::vector<std::vector<int>> last_cnt;   // per layer: the routing of its last chunk (half the prediction)
    uint64_t pre_issued = 0, pre_hit = 0, pre_rows = 0;
    // THE SEED (STRATA_GLM_SEED_TAIL=<swaps a layer>, one GPU): in the prompt's last chunk each MoE layer's staged
    // experts (the groups' and pbuf's, from the RAM tier) that the chunk's last rows routed most take the main slots
    // of the residents those rows routed least - a device copy out of the staging slot while it holds the expert, and
    // the resident goes down into the RAM slot the staged expert came from (the tiers stay exclusive) on seed_s, the
    // idle D2H direction.  The decode then starts from the text's own experts.  The tables follow in prefill_return
    bool seed_chunk = false;              // this chunk seeds (prefill_run: the last one)
    cudaStream_t seed_s = nullptr;
    cudaEvent_t ev_resdone = nullptr, ev_seedp = nullptr, ev_seed[NG] = {};
    int* seed_h = nullptr;                // the chunk's last rows' routing counts (mapped)
    std::vector<std::pair<size_t, unsigned long long>> seed_upd;   // the table edits owed (key, value)
    uint64_t seeded = 0, seed_layers = 0;
    // STRATA_GLM_PREFILL_TRACE=1 (debug): per MoE layer of a chunk, when its lanes ended - printed after the chunk
    struct Tr {
        cudaEvent_t start = nullptr, plan = nullptr, pre = nullptr, c1 = nullptr, end = nullptr;
        int pre_n = 0, pre_left = 0, grp = 0, ncpu = 0, crows = 0;
        double dl = 0, dcpu = 0;
        bool on = false;
    };
    bool trace = false;
    std::vector<Tr> tr;
};

// ---- the dense tier (issue #53; STRATA_GLM_PREFILL_DENSE_TIER).  On a small card the chunk is what the expert pool's
// tail can lend, while the layers' dense rows - a few GB in w_arena_, blk.0 to blk.<n-1> one after another - stay put
// through the whole prompt although a layer reads only its own.  A prompt longer than the chunk lends them too: the
// span of the layers' rows holds the prompt path's buffers (the weight scratch, the staging groups, the prestage
// slots, the chunk's rows where they fit - dt_fits), its last bytes two layer buffers, and before each layer runs its
// rows come back into one of them from the shard mapping (or a host copy, for a row the load converted) through a
// pinned ring, the next layer's while this one computes; the layer's pointers (FastState::Layer) point there while
// it runs.  After the prompt every byte the prompt took is written back and every pointer reset (dt_restore), so the
// decode reads the arena it always did.  The idea came from issue #53's report (a 16 GB card, a 469K-token prompt
// in chunks of 17,152 instead of 7,168: -18%); this is Abyss's own take on it.
constexpr int kDtAct = 1, kDtFix = 2, kDtPre = 4, kDtRows = 8, kDtUni = 16;   // PrefillState::dt_place's bits
// a pack's layers' rows need not lie one layer after another (tools/dense_overlay.py's: the changed rows of every layer
// first, the head's rows, then the rest of every layer): a layer's rows are one or more ranges, the arena's stretches
// of layers' rows only are what may be lent - up to kDtSegs segments of them; a group of buffers on the dense side
// sits in the segment dt_loc names (dt_place's bits 8 + 2 i .. 9 + 2 i for the group of bit 1 << i)
constexpr int kDtSegs = 4;
static int dt_loc(int place, int bit) {   // -1: the pool's tail, else the segment
    if ((place & bit) == 0) return -1;
    int i = 0;
    while ((1 << i) != bit) ++i;
    return (place >> (8 + 2 * i)) & 3;
}

struct Glm5Model::DenseTier {
    int dev = 0;
    uint8_t* span = nullptr;           // w_arena_ from the layers' first row to their last: [span, span + span_bytes)
    size_t span_bytes = 0;
    struct Seg {
        uint64_t off = 0, bytes = 0;   // in the span
    };
    std::vector<Seg> st;               // the stretches of layers' rows only (nothing else among them), ascending
    std::vector<Seg> seg;              // what the prompt path may take (dt_fits): the largest stretches, largest first
    size_t lbuf = 0;                   // a layer buffer's bytes (the largest layer's ranges)
    uint8_t* buf[2] = {nullptr, nullptr};   // the two layer buffers (the largest stretch's last 2 lbuf)
    uint64_t b0 = 0, b1 = 0;           // the span's bytes the buffers take (dt_restore writes them back)
    struct Piece {
        uint64_t off = 0, bytes = 0;   // in the span
        const uint8_t* src = nullptr;  // the bytes on the host (the shard mapping, or `backup`)
    };
    std::vector<Piece> pc;             // ascending, disjoint (in a stretch the gaps are the 256-byte alignment: zeros)
    struct Rg {
        uint64_t off = 0, bytes = 0;   // consecutive rows of a layer in the span
        uint64_t at = 0;               // where they go in a layer buffer
    };
    struct Lay {
        std::vector<Rg> rg;            // this layer's rows, ascending (one range when they lie together)
        uint64_t bytes = 0;            // in a layer buffer
        std::vector<uintptr_t> orig;   // its pointers as load set them (fields' order)
    };
    std::vector<Lay> L;                // by layer
    std::vector<uint8_t> backup;       // the rows with no mapping (converted at load: F32, BF16 rows ...)
    int held[2] = {-1, -1};            // the layer each buffer holds
    int cur = -1;                      // the buffer the running layer reads
    bool dirty = false;                // the span holds prompt buffers: dt_restore writes it back
    cudaStream_t cs = nullptr;         // the copies' stream
    cudaEvent_t ev_ready[2] = {nullptr, nullptr}, ev_free[2] = {nullptr, nullptr};
    // the pinned ring the host fills (a slice each) while the copies of the slices before it run
    static constexpr int NB = 4;
    static constexpr size_t kSlice = (size_t) 32 << 20;
    uint8_t* bounce = nullptr;
    cudaEvent_t ev_b[NB] = {};
    int bi = 0;
    // the host worker: one job at a time - each part, the span's [a, a + n) to dst, after ev_free[wait_b], then
    // ev_ready[ready_b]
    struct Part {
        uint64_t a = 0, n = 0;
        uint8_t* dst = nullptr;
    };
    struct Job {
        std::vector<Part> part;
        int wait_b = -1, ready_b = -1;
    };
    std::thread th;
    std::mutex m;
    std::condition_variable cv;
    Job job;
    bool pending = false, quit = false;
    std::string werr;                  // the worker's first failure (dt_layer / dt_restore report it)
    // stats (a prompt's: dt_restore prints them)
    uint64_t loads = 0, load_bytes = 0;
    double ms_host = 0, ms_wait = 0;

    // the visitor over every pointer of a layer (the weights and, harmlessly, the caches - which lie outside the span)
    template <class Fn>
    static void fields(FastState::Layer& L, Fn&& f) {
        const auto w = [&](WSlot& s) { f(s.f32); f(s.q); };
        w(L.eh); f(L.enorm); f(L.hnorm); f(L.shnorm); f(L.hc_attn_fn); f(L.hc_ffn_fn); f(L.hc_attn_scale);
        f(L.hc_attn_base); f(L.hc_ffn_scale); f(L.hc_ffn_base); f(L.attn_norm); f(L.ffn_norm);
        w(L.q); w(L.k); w(L.v); w(L.out);
        f(L.f_a); f(L.g_a); f(L.f_b); f(L.g_b); f(L.beta);
        for (auto& c : L.conv) f(c);
        f(L.dt_bias); f(L.ssm_a); f(L.ssm_norm);
        w(L.q_a); w(L.q_b); w(L.kv_a);
        f(L.q_a_norm); f(L.kv_a_norm); f(L.k_norm_w); f(L.k_norm_b); f(L.ape);
        f(L.idx_k); f(L.idx_gate); f(L.idx_q_b); f(L.idx_proj); f(L.k_b); f(L.v_b);
        f(L.hc_attn_fn8); f(L.hc_ffn_fn8); f(L.f_a8); f(L.g_a8); f(L.f_b8); f(L.g_b8); f(L.beta8); f(L.idx_k8);
        f(L.idx_gate8); f(L.idx_q_b8); f(L.k_b8); f(L.v_b8);
        f(L.router); f(L.router_bias); f(L.router_bias_vl);
        w(L.sh_gate); w(L.sh_up); w(L.sh_down); w(L.ffn_gate); w(L.ffn_up); w(L.ffn_down);
        f(L.nv_scale);
        w(L.kv); w(L.out_a); w(L.out_b); w(L.comp_kv); w(L.comp_gate); w(L.idx_comp_kv); w(L.idx_comp_gate);
        w(L.idx_q_b_q);
        f(L.sinks); f(L.comp_ape); f(L.comp_norm); f(L.idx_comp_ape); f(L.idx_comp_norm); f(L.idx_proj_f); f(L.tid2eid);
        f(L.raw); f(L.comp_cache); f(L.idx_cache); f(L.ring_kv); f(L.ring_sc); f(L.iring_kv); f(L.iring_sc);
        w(L.idx_k_w); w(L.eng_kv); f(L.idx_k_norm); f(L.eng_qn); f(L.eng_kn);
        w(L.qkv); w(L.zg); w(L.ssm_o); w(L.alpha_w); w(L.beta_w); f(L.conv1d);
        w(L.aq); w(L.ak); w(L.av); f(L.q_norm); f(L.k_norm); f(L.post_norm); f(L.sh_gate_w);
        f(L.gdn_state); f(L.gdn_conv); f(L.kc); f(L.vc);
        w(L.lag_g);
        for (auto& h : L.hc4) { f(h.norm); w(h.down); w(h.up); w(h.inject); }
        for (auto& p : L.mhc_w) f(p);
        for (auto& p : L.mhc_b) f(p);
        // (GLM-5.4 / Xing4.1, ds32_fast_path.cu: the MLA projections and the indexer)
        w(L.rn_qa); w(L.rn_qb); f(L.rn_qan); w(L.lg_kva); f(L.lg_kvn); f(L.lg_kb); f(L.lg_vb);
        w(L.gi_iqb); w(L.gi_ik); w(L.gi_iproj); f(L.gi_ikn); f(L.gi_iknb);
        w(L.q4_ik); w(L.q4_iq); f(L.q4_ikn); f(L.q4_iqn);
        f(L.q4_tail); f(L.q4_dead); f(L.q4_pooled); f(L.q4_bpos); f(L.q27_kbn);
        w(L.idx_q_b_x);
    }
    // layer il's pointers into buffer b (b < 0: as load set them)
    void point(FastState::Layer& Ly, int il, int b) {
        const Lay& y = L[(size_t) il];
        const uintptr_t s = (uintptr_t) span;
        size_t i = 0;
        fields(Ly, [&](auto& p) {
            uintptr_t o = y.orig[i++];
            if (b >= 0)
                for (const Rg& r : y.rg)
                    if (o >= s + r.off && o < s + r.off + r.bytes) {
                        o = o - (s + r.off) + (uintptr_t) buf[b] + r.at;
                        break;
                    }
            p = (std::remove_reference_t<decltype(p)>) o;
        });
    }
    // the span's bytes [a, a + n) as load left them, into dst (host)
    void fill(uint64_t a, uint64_t n, uint8_t* dst) const {
        auto it = std::upper_bound(pc.begin(), pc.end(), a, [](uint64_t v, const Piece& p) { return v < p.off + p.bytes; });
        const uint64_t end = a + n;
        uint64_t c = a;
        for (; it != pc.end() && it->off < end; ++it) {
            const uint64_t p0 = std::max(it->off, a), p1 = std::min(it->off + it->bytes, end);
            if (p0 > c) std::memset(dst + (c - a), 0, (size_t) (p0 - c));
            std::memcpy(dst + (p0 - a), it->src + (p0 - it->off), (size_t) (p1 - p0));
            c = p1;
        }
        if (c < end) std::memset(dst + (c - a), 0, (size_t) (end - c));
    }
    // the worker's side of a job
    bool run(const Job& j, std::string& e) {
        const auto t0 = std::chrono::steady_clock::now();
        double host = 0;
        if (j.wait_b >= 0 && cudaStreamWaitEvent(cs, ev_free[j.wait_b], 0) != cudaSuccess) {
            e = "dense tier: wait";
            return false;
        }
        for (const Part& pt : j.part)
            for (uint64_t x = 0; x < pt.n; x += kSlice) {
                const uint64_t n = std::min<uint64_t>(kSlice, pt.n - x);
                uint8_t* h = bounce + (size_t) bi * kSlice;
                if (cudaEventSynchronize(ev_b[bi]) != cudaSuccess) {   // (the slice's last copy has read it)
                    e = "dense tier: ring";
                    return false;
                }
                const auto h0 = std::chrono::steady_clock::now();
                fill(pt.a + x, n, h);
                host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h0).count();
                if (cudaMemcpyAsync(pt.dst + x, h, (size_t) n, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
                    cudaEventRecord(ev_b[bi], cs) != cudaSuccess) {
                    e = "dense tier: copy";
                    return false;
                }
                bi = (bi + 1) % NB;
            }
        if (j.ready_b >= 0 && cudaEventRecord(ev_ready[j.ready_b], cs) != cudaSuccess) {
            e = "dense tier: event";
            return false;
        }
        (void) t0;
        ms_host += host;
        return true;
    }
    void loop() {
        cudaSetDevice(dev);
        std::unique_lock<std::mutex> l(m);
        for (;;) {
            cv.wait(l, [&] { return pending || quit; });
            if (!pending) return;
            const Job j = job;
            l.unlock();
            std::string e;
            const bool ok = run(j, e);
            l.lock();
            if (!ok && werr.empty()) werr = e + " (" + cudaGetErrorString(cudaGetLastError()) + ")";
            pending = false;
            cv.notify_all();
        }
    }
    // the worker idle (its last job's copies issued); false: a job failed
    bool wait(std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> l(m);
        cv.wait(l, [&] { return !pending; });
        ms_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!werr.empty()) {
            err = "glm prefill: " + werr;
            return false;
        }
        return true;
    }
    bool submit(const Job& j, std::string& err) {
        if (!wait(err)) return false;
        std::lock_guard<std::mutex> l(m);
        job = j;
        pending = true;
        cv.notify_all();
        return true;
    }
};

static uint8_t* dt_seg_base(Glm5Model::DenseTier* D, int k) {
    return D != nullptr && (size_t) k < D->seg.size() ? D->span + D->seg[(size_t) k].off : nullptr;
}

int Glm5Model::prefill_chunk() const { return pf_ ? pf_->T : 0; }
const char* Glm5Model::prefill_off_reason() const {
    if (pf_ != nullptr) return vis_lent_ ? "its tail is lent to the vision encoder" : "none";
    return "this engine has no batched prompt path (see the 'glm prefill: ... token by token' line at start-up; "
           "--prefill off, or the pool could not lend a chunk)";
}

// --prefill as the engine reads it: STRATA_GLM_PREFILL (generate sets it from the config's args), unset = auto;
// STRATA_GLM_PREFILL_CHUNK=N (the older knob) is --prefill N
static std::string prefill_mode() {
    if (const char* c = getenv("STRATA_GLM_PREFILL_CHUNK"); c != nullptr && c[0]) return c;
    if (const char* v = getenv("STRATA_GLM_PREFILL"); v != nullptr && v[0]) return v;
    return "auto";
}

// a split's chunks are its smallest part's (prefill()): a part set up for longer ones keeps its pinned staging to that
// (a 24 GB card sized for 32K tokens beside a 16 GB card's 22K would pin ~1.5 GB of hop and embedding rows no chunk
// uses)
void Glm5Model::prefill_cap(int T, const char* why) {
    PrefillState* S = pf_;
    if (S == nullptr || S->T <= T) return;
    const size_t E = (size_t) g_.n_embd;
    cudaSetDevice(dev_);
    glmfast::host_staging_free(S->emb_h, S->emb_pageable);
    S->emb_h = (float*) glmfast::host_staging_alloc((size_t) T * E * sizeof(float), S->emb_pageable,
                                                    "the prompt's embedding rows");
    if (S->emb_h == nullptr) {
        std::fprintf(stderr, "glm prefill: CUDA%d the staging did not allocate - token by token\n", dev_);
        prefill_destroy();
        return;
    }
    std::fprintf(stderr, "glm prefill: CUDA%d chunks of %d tokens (%s)\n", dev_, T, why);
    S->T = T;
    S->emb_T = T;
    S->dt_T = -1;   // (the dense tier's chunk is sized again against this one)
}

// Strata's lend cap, settled once the RAM tier exists (prefill_setup sized the chunk with its 90): 90% of the pool's
// slots when at least 90% of this card's expert bytes are held pinned - in the VRAM pool or the RAM tier, whose copies
// are DMA - else 85% (the rest comes from the disk through host copies, the limit there: lending more only streams
// more through them)
void Glm5Model::prefill_settle(double pinned_share) {
    PrefillState* S = pf_;
    // the small keep for a long chunk (STRATA_GLM_PREFILL_SMALL_BELOW's 32768) only where every expert is held pinned
    // enough to keep the disk out of it: the residents a prompt moves out are parked in the RAM tier, and a full one
    // sends as many others to the disk.  GLM-5.3-Flash Maya-S-v2 IQ2_XXS on 16 GB with a 60 GB RAM tier (82% held),
    // 16K prompts at half the link speed: the prompt 332 -> 690 tok/s, but the 512 tokens after it 17.8 -> 15.3
    // (every run slower, the disk reads); at full speed 18.6 -> 18.5.  An explicit setting is kept
    if (S != nullptr && S->small_long && !S->small_below_env && pinned_share < 0.9) {
        S->small_below = 4096;
        S->small_long = false;
        S->keep = g_.n_exp_used + gf::kSpares + 2;
        const auto pick = S->choose(S->lend_pct_fixed ? S->lend_pct : 85);
        if (pick.first > 0) {
            std::fprintf(stderr, "glm prefill: CUDA%d %.0f%% of the experts' bytes are held pinned: the full keep while a "
                                 "prompt runs (STRATA_GLM_PREFILL_SMALL_BELOW)\n", dev_, 100.0 * pinned_share);
            if (!S->lend_pct_fixed) S->lend_pct = 85;
            if (pick.first < S->T) {
                S->NP = std::min(S->NP, pick.second);
                S->pbuf_bytes = (size_t) S->NP * S->gstride;
                prefill_cap((int) pick.first, "the full keep");
            }
            return;
        }
    }
    if (S == nullptr || S->lend_pct_fixed || pinned_share >= 0.9) return;
    S->lend_pct = 85;
    const auto pick = S->choose(S->lend_pct);
    std::fprintf(stderr, "glm prefill: CUDA%d %.0f%% of the experts' bytes are held pinned: the pool lends at most 85%% "
                         "of its slots\n", dev_, 100.0 * pinned_share);
    if (pick.first == 0) {
        std::fprintf(stderr, "glm prefill: CUDA%d the expert pool can lend no prompt chunk at 85%% (a 256-token chunk needs "
                             "%zu MB, it can lend %zu MB) - token by token\n", dev_, S->need_min >> 20, S->lend_max >> 20);
        prefill_destroy();
        return;
    }
    if (pick.first >= S->T) return;
    S->NP = std::min(S->NP, pick.second);
    S->pbuf_bytes = (size_t) S->NP * S->gstride;
    prefill_cap((int) pick.first, "--prefill auto at 85%");
}

// routed experts MMQ does not read (IQ1_M: ISTA-DASLab's GSQ-RCO V4.1 quants) whose rows dequant_f16 decodes: the
// prompt path decodes each such expert to FP16 once and multiplies it by cuBLAS (run_blas_dq) - the idea of Strata
// 0.2.4's gfx12 i-quant tiles and Maya's DS4_FAT_ROWS (a prompt expert's weights decoded once, not once per row tile)
static int proj_i8_env() {   // STRATA_PROJ_I8: 0 off, 1 without Q8_0 weights, 2 (default) all
    static const int e = [] { const char* v = getenv("STRATA_PROJ_I8"); return v == nullptr ? 2 : std::atoi(v); }();
    return e;
}
static bool mmq_layer(int gu, int d) { return mmq::supported(gu) && mmq::supported(d); }
// the own GEMM takes this layer's gate/up product with the SwiGLU fused (one type for both, no NVFP4 second-level
// scale) / its gate and up products apart (two types, or NVFP4: the experts' scales go between the products and the
// SwiGLU, as on the MMQ path) / its down product (NVFP4's down scale is in the route weights: any kernel)
template <class L> static bool own_gate_up(const L& Ly, const Glm5Geometry& g) {
#if defined(STRATA_MOE_OWN)
    return Ly.nv_scale == nullptr && !Ly.mixed() && own_type_l(Ly.gu_type, g) && own::usable(Ly.gu_type, g.n_ff_exp, g.n_embd);
#else
    (void) Ly; (void) g;
    return false;
#endif
}
template <class L> static bool own_gu_split(const L& Ly, const Glm5Geometry& g) {
#if defined(STRATA_MOE_OWN)
    return (Ly.nv_scale != nullptr || Ly.mixed()) && own_type_l(Ly.gu_type, g) && own::usable(Ly.gu_type, g.n_ff_exp, g.n_embd) &&
           own_type_l(Ly.up_type, g) && own::usable(Ly.up_type, g.n_ff_exp, g.n_embd);
#else
    (void) Ly; (void) g;
    return false;
#endif
}
// (nemotron_h: its experts are 1,856 wide - 14 chunks of 128 and a half; the own GEMM takes the tail
// (own::usable_tail) where MMQ would take an MXFP4 down's activations to FP4 on Blackwell.  STRATA_NH_OWN_TAIL=0: MMQ)
static bool own_down_tail(int d_type, const Glm5Geometry& g) {
#if defined(STRATA_MOE_OWN)
    static const bool on = [] { const char* v = getenv("STRATA_NH_OWN_TAIL"); return v == nullptr || std::atoi(v) != 0; }();
    return g.nh && on && own_type_l(d_type, g) && own::usable_tail(d_type, g.n_embd, g.n_ff_exp) &&
           glmfast::mmq_down_over(d_type, g.n_ff_exp) >= 3 * strata::qt::type_size((strata::qt::Type) d_type);
#else
    (void) d_type; (void) g;
    return false;
#endif
}
template <class L> static bool own_down(const L& Ly, const Glm5Geometry& g) {
#if defined(STRATA_MOE_OWN)
    if (own_down_tail(Ly.d_type, g)) return true;
    return own_type_l(Ly.d_type, g) && own::usable(Ly.d_type, g.n_embd, g.n_ff_exp);
#else
    (void) Ly; (void) g;
    return false;
#endif
}
// a dense product (one [rows, cols] matrix, the tokens as one "expert"'s rows) on the own GEMM / on either int8 path
static bool own_dense(int type, int64_t rows, int64_t cols) {
#if defined(STRATA_MOE_OWN)
    return own::type_on(type, mmq::built(), true) && own::usable(type, rows, cols);
#else
    (void) type; (void) rows; (void) cols;
    return false;
#endif
}
static bool int8_dense(int type, int64_t rows, int64_t cols) { return mmq::supported(type) || own_dense(type, rows, cols); }
// the layer's experts are multiplied quantized on the int8 tensor cores: each product by MMQ or by the own GEMM
// (a build without MMQ, STRATA_MMQ=OFF: the own GEMM alone; the layers it does not cover take the FP16 path)
static bool deq_expert_type(int t);
// an expert matrix MMQ reads.  Q5_1 (orcarouter's Inkling Mix-16G down experts, under NVFP4 gate/up) only in a layer the
// FP16 path cannot take whole (NVFP4 is not decoded there): a layer it can take keeps it, the bits it gave before
// (Gemma 4: always - 29 of UD-Q4_K_XL's 30 layers have a Q5_1 down, and the FP16 path runs an expert at a time)
static bool& mmq_q51_always() {
    static bool on = false;
    return on;
}
template <class L> static bool mmq_expert(int t, const L& Ly) {
    return mmq::supported(t) ||
           (t == 7 && mmq::built() && (mmq_q51_always() ||
            !(deq_expert_type(Ly.gu_type) && deq_expert_type(Ly.up_type) && deq_expert_type(Ly.d_type))));
}
template <class L> static bool int8_layer(const L& Ly, const Glm5Geometry& g) {
    return ((mmq_expert(Ly.gu_type, Ly) && mmq_expert(Ly.up_type, Ly)) || own_gate_up(Ly, g) || own_gu_split(Ly, g)) &&
           (mmq_expert(Ly.d_type, Ly) || own_down(Ly, g));
}
// inkling's NVFP4 experts where the own GEMM does not take them (own_type_l): run_blas_dq's FP16 products, not
// MMQ's (STRATA_INK_NV_DQ=0: MMQ)
template <class L> static bool ink_nv_dq_on(const L& Ly, const Glm5Geometry& g) {
    static const bool on = [] { const char* v = getenv("STRATA_INK_NV_DQ"); return v == nullptr || std::atoi(v) != 0; }();
    return on && g.ink && (Ly.gu_type == 40 || Ly.d_type == 40) && !Ly.mixed() && !own_type_l(40, g);
}
static bool deq_expert_type(int t) {
    // (19 IQ1_S: ISTA's GSQ-RCO IQ1_M files keep IQ1_S gate/up beside IQ1_M down - such a layer comes here whole)
    return t == 16 || t == 17 || t == 18 || t == 19 || t == 21 || t == 22 || t == 29 ||
           strata::kernels::dequant_bf16_supported(t);
}
// rows a decoded expert's FP16 activations take beside its 2 n_ff x n_embd gate/up (run_blas_dq's X16)
static constexpr int64_t kDqRows = 512;

// the weight scratch the prompt path keeps beside a chunk's rows: {BF16 elements, F32 elements}.  deq: a layer's
// experts go through run_blas_dq (their decoded gate/up and kDqRows activation rows)
static std::pair<int64_t, int64_t> weight_scratch(const Glm5Geometry& g, bool has_dsa, bool deq = false) {
    const int64_t E = g.n_embd;
    int64_t w32 = 2 << 20;
    if (g.memt && g.memt_qrank == 0) w32 = std::max<int64_t>(w32, (int64_t) g.memt_heads * 256 * E);   // (MemT: a memt_in block at once)
    if (has_dsa)
        w32 = std::max<int64_t>({w32, (int64_t) g.n_head * g.kv_lora * g.qk_nope, (int64_t) g.n_head * g.v_head * g.kv_lora});
    int64_t w16 = std::max<int64_t>((int64_t) g.d_inner() * E, (int64_t) 2048 * E);
    if (deq) w16 = std::max<int64_t>(w16, ((int64_t) 2 * g.n_ff_exp + kDqRows) * E);
    // nemochonk's MXFP4 downs, held as 32-column groups, back to rows as many experts at once (STRATA_NC_ROWS_AT_ONCE)
    if (g.nc && !g.nh) {
        static const int n = [] { const char* v = getenv("STRATA_NC_ROWS_AT_ONCE"); return v != nullptr && v[0] ? std::clamp(std::atoi(v), 1, 512) : 32; }();
        w16 = std::max<int64_t>(w16, (int64_t) n * g.exp_dim() * g.n_ff_exp * 17 / 64);
    }
#if defined(STRATA_USE_HIP)
    if (has_dsa)   // the MLA products' FP16 copy of wk_b / wv_b
        w16 = std::max<int64_t>({w16, (int64_t) g.n_head * g.kv_lora * g.qk_nope, (int64_t) g.n_head * g.v_head * g.kv_lora});
#endif
    return {w16, w32};
}
static constexpr size_t kPfWorkspace = (size_t) 16 << 20;   // cuBLAS

// a prompt's embedding and PLE rows decoded on the GPU
static bool raw_rows_on() {
    static const bool on = [] { const char* v = getenv("STRATA_PREFILL_RAW_ROWS"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}

// a mixer projection the int8 GEMM (q8_dense.hpp) multiplies: Q8_0 as stored, and - qwen4exp, STRATA_PREFILL_Q8D_REQ - a type
// of 4-6 bits decoded and rounded to int8 with a scale a 32 values, once a layer
static bool q8d_type(int t, const Glm5Geometry& g) {
    static const bool req = [] { const char* v = getenv("STRATA_PREFILL_Q8D_REQ"); return v == nullptr || std::atoi(v) != 0; }();
    return t == 8 || (req && g.q4x && (t == 2 || t == 6 || t == 12 || t == 13 || t == 14 || t == 20 || t == 23));
}

// ---------------------------------------------------------------- setup
bool Glm5Model::prefill_setup(std::string& err, int per_pool) {
    (void) err;
    if (strata::core::env_on("STRATA_GLM_NO_PREFILL")) return true;
    if (prefill_mode() != "auto" && std::atoll(prefill_mode().c_str()) <= 0) {
        std::fprintf(stderr, "glm prefill: --prefill %s: the prompt runs token by token\n", prefill_mode().c_str());
        return true;
    }
#if defined(STRATA_MOE_OWN)
    const bool have_own = own::built();
#else
    const bool have_own = false;
#endif
    if (!mmq::built() && !have_own) {
        std::fprintf(stderr, "glm prefill: this build has no MMQ kernels - the prompt runs token by token\n");
        return true;
    }
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    // ernie (ERNIE-5.5): the attention a token at a time through the token path (prefill_half), the FFN batched here
    // (ernie_prompt_ok: fc1 / fc2 decode to FP16); the latent MoE through the expert machinery at the latent's width
    if (g.ernie) {
        std::string ew;
        if (!ernie_prompt_ok(ew)) {
            std::fprintf(stderr, "glm prefill: CUDA%d ernie has no prompt path (%s) - token by token\n", dev_, ew.c_str());
            return true;
        }
    }
    // NVFP4 experts: the MMQ sets apply their second-level scales (the down one folded into the route weights, the
    // gate/up one on the product's rows before the SwiGLU); the light kernels, the CPU and the iGPU rows do not take
    // them (their staged experts all go over PCIe), and the fused SwiGLU product is off for them
    bool has_kda = false, has_dsa = false, has_moe = false, has_dense = false, has_deq = false, v41_tok = false,
         hip_deq = false;
    std::map<std::string, int> own_n, mmq_n;   // the layers' products by kernel
#if defined(STRATA_MOE_OWN)
    {   // own_sums_model: an expert matrix of a sums type, or dense products (a dense layer's FFN and the projections
        // that share its buffers - any of their types may be one; STRATA_GLM_Q35_PROJ_MMQ the same)
        // (HIP, STRATA_HIP_EXPERTS=auto: the check may move the experts to the own GEMM - its sums sized for)
        const auto st = [&](int t) {
            return own::needs_sums(t) && (own_type_l(t, g) || (hip_experts() == kXpAuto && (!hip_gfx12() || own::decode_once()) && own::supported(t)));
        };
        bool on = false, dense = getenv("STRATA_GLM_Q35_PROJ_MMQ") != nullptr;
        for (int il = l0_; il < exec_l1(); ++il) {
            const auto& Ly = F->L[(size_t) il];
            if (!Ly.moe) dense = true;
            else on = on || st(Ly.gu_type) || st(Ly.up_type) || st(Ly.d_type);
        }
        own_sums_model() = on || (dense && (own_type(12) || own_type(13) || own_type(3)));
    }
#endif
    bool v41_eng_tok = false;
    size_t gstride = 0;
    std::string why;
    const auto deq_ok = [&](const WSlot& w, const char* nm, int il) {
        // (qwen4exp: the i-quant projections too - hgemm_q's dequant_f16 takes them)
        // (the dense qwen35 - Qwen3.8-27B's UD-IQ1 / IQ2 / IQ3 files - every i-quant, IQ1_S too: the FFN and the
        // projections through dequant_f16 where MMQ lacks the type)
        const bool dense35 = g.qwen35() && g.n_expert == 0;
        const bool iq = (g.q4x && (w.type == 16 || w.type == 17 || w.type == 18 || w.type == 21 || w.type == 22 ||
                                   w.type == 29)) ||
                        (dense35 && (w.type == 16 || w.type == 17 || w.type == 18 || w.type == 19 || w.type == 21 ||
                                     w.type == 22 || w.type == 29));
        // (qwen35 / qwen4exp: F32 rows too - unsloth's Qwen3.8 UD files keep ssm_alpha / ssm_beta F32 where ISTA's are
        // BF16, and hgemm_q widens F32 to FP16 as it does the injects; issue #25: they dropped the whole prompt path)
        const bool f32 = g.qwen35() && w.type == gf::kTypeF32;
        if (w.q == nullptr || (w.type != gf::kTypeBF16 && w.type != strata::kernels::exl3::kTypeEXL3 &&
                               w.type != strata::kernels::fitq::kTypeFITQ && !iq && !f32 &&
                               !strata::kernels::dequant_bf16_supported(w.type)))
            why += "blk." + std::to_string(il) + "." + nm + " (type " + std::to_string(w.type) + ") ";
    };
    // hy4: its attention, Engram and FFN projections are hy4_fast_path.cu's (hy4_prompt_ok); the routed experts here
    if (g.is_hy4()) {
        std::string hw;
        if (!hy4_prompt_ok(hw)) {
            std::fprintf(stderr, "glm prefill: CUDA%d hy4 has no prompt path (%s) - token by token\n", dev_, hw.c_str());
            return true;
        }
    }
    // ds32: its MLA mixer is ds32_prefill.cu's (ds32_prompt_ok); the norms, the dense FFNs and the experts here.
    // STRATA_DS32_PREFILL=0: the token path reads the prompt
    if (g.ds32) {
        std::string hw;
        const char* pe = getenv("STRATA_DS32_PREFILL");
        if (pe != nullptr && std::atoi(pe) == 0) hw = "STRATA_DS32_PREFILL=0";
        if (!hw.empty() || !ds32_prompt_ok(hw)) {
            std::fprintf(stderr, "glm prefill: CUDA%d deepseek32 has no prompt path (%s) - token by token\n", dev_, hw.c_str());
            return true;
        }
    }
    // Ling-3.3: its CSA layers are ling_csa.cu's.  STRATA_LING_PREFILL=0: the token path reads the prompt
    if (g.ling_csa) {
        std::string hw;
        const char* pe = getenv("STRATA_LING_PREFILL");
        if (pe != nullptr && std::atoi(pe) == 0) hw = "STRATA_LING_PREFILL=0";
        if (!hw.empty() || !ling_csa_prompt_ok(hw)) {
            std::fprintf(stderr, "glm prefill: CUDA%d ling has no prompt path (%s) - token by token\n", dev_, hw.c_str());
            return true;
        }
    }
    // gemma4: its norms, attention, dense FFN and router are gemma4_prefill.cu's (gem4_prompt_ok); the experts here.
    // STRATA_GEM4_PREFILL=0: the token path reads the prompt
    if (g.gem4) {
        std::string hw;
        const char* pe = getenv("STRATA_GEM4_PREFILL");
        if (pe != nullptr && std::atoi(pe) == 0) hw = "STRATA_GEM4_PREFILL=0";
        if (!hw.empty() || !gem4_prompt_ok(hw)) {
            std::fprintf(stderr, "glm prefill: CUDA%d gemma4 has no prompt path (%s) - token by token\n", dev_, hw.c_str());
            return true;
        }
        static const bool q51 = [] { const char* v = getenv("STRATA_GEM4_Q51_MMQ"); return v == nullptr || std::atoi(v) != 0; }();
        mmq_q51_always() = q51;
    }
    // giga: its norms and mixers are giga_prefill.cu's (giga_prompt_ok); the dense FFN and the experts here
    if (g.giga) {
        std::string hw;
        if (!giga_prompt_ok(hw)) {
            std::fprintf(stderr, "glm prefill: CUDA%d gigachat4 has no prompt path (%s) - token by token\n", dev_, hw.c_str());
            return true;
        }
    }
    // nemochonk: its reads / writes, mixers, dense FFNs and the latent MoE's ends are nemochonk_prefill.cu's
    // (nc_prompt_ok); the routed experts here.  STRATA_NC_PREFILL=0: the token path reads the prompt
    // nemotron_h: its Mamba-2 / attention layers and the shared expert are nemotron_prefill.cu's (nh_prompt_ok); the
    // residual's read qwen35's, the router and the routed experts here.  STRATA_NH_PREFILL=0: the token path
    if (g.nh) {
        std::string hw;
        const char* pe = getenv("STRATA_NH_PREFILL");
        if (pe != nullptr && std::atoi(pe) == 0) hw = "STRATA_NH_PREFILL=0";
        if (!hw.empty() || !nh_prompt_ok(hw)) {
            std::fprintf(stderr, "glm prefill: CUDA%d nemotron_h has no prompt path (%s) - token by token\n", dev_, hw.c_str());
            return true;
        }
    } else
    if (g.nc) {
        std::string hw;
        const char* pe = getenv("STRATA_NC_PREFILL");
        if (pe != nullptr && std::atoi(pe) == 0) hw = "STRATA_NC_PREFILL=0";
        if (!hw.empty() || !nc_prompt_ok(hw)) {
            std::fprintf(stderr, "glm prefill: CUDA%d nemochonk has no prompt path (%s) - token by token\n", dev_, hw.c_str());
            return true;
        }
    }
    // inkling: its attention, mixes and controllers are inkling_fast_path.cu's (ink_prompt_ok); the experts here
    if (g.ink) {
        std::string hw;
        if (!ink_prompt_ok(hw)) {
            std::fprintf(stderr, "glm prefill: CUDA%d inkling has no prompt path (%s) - token by token\n", dev_, hw.c_str());
            return true;
        }
    }
    for (int il = l0_; il < exec_l1(); ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (g.is_hy4() || g.ink || g.giga || g.ds32 || g.nc || g.gem4) {
            // (hy4_prompt_ok / ink_prompt_ok / giga_prompt_ok / ds32_prompt_ok / nc_prompt_ok above)
        } else if (g.ernie) {
            // (the attention: the token path's, a token at a time - no batched projections)
        } else if (g.raon) {   // (raon: the projections batched - prefill_half's raon mixer)
            if (Ly.recr) {
                deq_ok(Ly.q, "attn_q", il);
                deq_ok(Ly.k, "attn_k", il);
                deq_ok(Ly.v, "attn_v", il);
                deq_ok(Ly.lg_g, "ssm_g", il);
                deq_ok(Ly.lg_beta, "ssm_beta", il);
                deq_ok(Ly.rn_rda, "ssm_rda", il);
                deq_ok(Ly.rn_fa, "ssm_f_a", il);
                deq_ok(Ly.rn_fb, "ssm_f_b", il);
            } else {
                deq_ok(Ly.rn_qa, "attn_q_a", il);
                deq_ok(Ly.rn_qb, "attn_q_b", il);
                deq_ok(Ly.lg_kva, "attn_kv_a_mqa", il);
                deq_ok(Ly.lg_gate, "attn_gate", il);
            }
            deq_ok(Ly.out, "attn_output", il);
        } else if (g.ling) {   // (Ling: the projections batched, the MLA attention a row at a time - prefill_half)
            if (Ly.recr) {
                deq_ok(Ly.q, "attn_q", il);
                deq_ok(Ly.k, "attn_k", il);
                deq_ok(Ly.v, "attn_v", il);
                deq_ok(Ly.lg_f, "ssm_f_a", il);
                deq_ok(Ly.lg_g, "ssm_g_a", il);
                deq_ok(Ly.lg_beta, "ssm_beta", il);
            } else if (g.ling_csa) {   // (ling_csa_prompt_ok below)
            } else {
                deq_ok(Ly.lg_wq, "attn_q", il);
                deq_ok(Ly.lg_kva, "attn_kv_a_mqa", il);
                deq_ok(Ly.lg_gate, "attn_gate", il);
            }
            deq_ok(Ly.out, "attn_output", il);
        } else if (g.qwen35()) {
            if (Ly.recr) {
                deq_ok(Ly.qkv, "attn_qkv", il);
                deq_ok(Ly.zg, "attn_gate", il);
                deq_ok(Ly.ssm_o, "ssm_out", il);
                deq_ok(Ly.alpha_w, "ssm_alpha", il);
                deq_ok(Ly.beta_w, "ssm_beta", il);
            } else {
                deq_ok(Ly.aq, "attn_q", il);
                deq_ok(Ly.ak, "attn_k", il);
                deq_ok(Ly.av, "attn_v", il);
                if (g.laguna && !g.hyv3) deq_ok(Ly.lag_g, "attn_gate", il);
            }
        } else if (g.v41) {
            // deepseek41: the attention's projections batched (prefill_v41_mixer) when every one dequantizes, else
            // the token path's attention a token at a time (fast_dsv41_attn); STRATA_GLM_V41_BATCH=0: always the latter
            const size_t before = why.size();
            deq_ok(Ly.q_a, "attn_q_a", il);
            deq_ok(Ly.q_b, "attn_q_b", il);
            deq_ok(Ly.kv, "attn_kv", il);
            deq_ok(Ly.out_a, "attn_output_a", il);
            deq_ok(Ly.out_b, "attn_output_b", il);
            if (Ly.kv_src) {
                deq_ok(Ly.comp_kv, "attn_compressor_kv", il);
                if (Ly.ratio == 2) deq_ok(Ly.comp_gate, "attn_compressor_gate", il);
            }
            if (Ly.idx_src) deq_ok(Ly.idx_q_b_q, "indexer.attn_q_b", il);
            if (why.size() != before) {
                v41_tok = true;
                why.resize(before);
            }
            if (Ly.eng >= 0) {
                deq_ok(Ly.eng_kv, "engram_kv", il);
                if (why.size() != before) {
                    v41_eng_tok = true;
                    why.resize(before);
                }
            }
        } else if (g.dsv4()) {
            has_dsa = true;
            deq_ok(Ly.q_a, "attn_q_a", il);
            deq_ok(Ly.q_b, "attn_q_b", il);
            deq_ok(Ly.kv, "attn_kv", il);
            deq_ok(Ly.out_a, "attn_output_a", il);
            deq_ok(Ly.out_b, "attn_output_b", il);
            if (Ly.ratio != 0) {
                deq_ok(Ly.comp_kv, "attn_compressor_kv", il);
                deq_ok(Ly.comp_gate, "attn_compressor_gate", il);
            }
            if (Ly.ratio == 4) {
                deq_ok(Ly.idx_q_b_q, "indexer.attn_q_b", il);
                deq_ok(Ly.idx_comp_kv, "indexer_compressor_kv", il);
                deq_ok(Ly.idx_comp_gate, "indexer_compressor_gate", il);
            }
        } else if (Ly.recr) {
            has_kda = true;
            deq_ok(Ly.q, "attn_q", il);
            deq_ok(Ly.k, "attn_k", il);
            deq_ok(Ly.v, "attn_v", il);
        } else {
            has_dsa = true;
            deq_ok(Ly.q_a, "attn_q_a", il);
            if (Ly.idx_q_b == nullptr && Ly.idx_q_b8 == nullptr) deq_ok(Ly.idx_q_b_x, "indexer.attn_q_b", il);
            deq_ok(Ly.q_b, "attn_q_b", il);
            deq_ok(Ly.kv_a, "attn_kv_a", il);
        }
        if (!g.dsv4() && !(g.qwen35() && Ly.recr) && !g.is_hy4() && !g.ink && !g.giga && !g.nc && !g.gem4) deq_ok(Ly.out, "attn_output", il);
        if (Ly.moe) {
            has_moe = true;
            if (g.n_shared > 0) {   // (inkling: no shared expert)
                deq_ok(Ly.sh_gate, "ffn_gate_shexp", il);
                deq_ok(Ly.sh_up, "ffn_up_shexp", il);
                deq_ok(Ly.sh_down, "ffn_down_shexp", il);
            }
            if (ink_nv_dq_on(Ly, g)) has_deq = true;   // (inkling NVFP4: run_blas_dq)
            // (HIP: STRATA_HIP_EXPERTS=fp16, or its check may choose run_blas_dq - its scratch, no message)
            if (!Ly.exl3 && hip_experts() != kXpMmq && deq_expert_type(Ly.gu_type) &&
                deq_expert_type(Ly.up_type) && deq_expert_type(Ly.d_type))
                hip_deq = true;
            if (!Ly.exl3 && !Ly.fitq && !int8_layer(Ly, g)) {   // (EXL3: run_set_x3; FITQ: run_set_fitq)
                if (deq_expert_type(Ly.gu_type) && deq_expert_type(Ly.up_type) && deq_expert_type(Ly.d_type))
                    has_deq = true;   // (run_blas_dq)
                else
                    why += "blk." + std::to_string(il) + " experts (types " + std::to_string(Ly.gu_type) + "/" +
                           std::to_string(Ly.d_type) + ") ";
            }
            if (Ly.fitq) {
                const auto& fl = Ly.fq_lay;
                if (!(fl.code[0] == 7 && fl.code[1] == 7 && fl.code[2] == 7 && fl.rot_in[0] == 128 &&
                      fl.rot_out[0] == 128 && fl.rot_in[1] == 128 && fl.rot_out[1] == 128 && fl.rot_in[2] == 128 &&
                      fl.rot_out[2] == 128 && Ly.fq_gu_sign != nullptr && Ly.fq_dn_sign != nullptr &&
                      fl.w_off[0] == 0 && fl.s_off[0] > 0 && fl.os_off[0] > 0))
                    why += "blk." + std::to_string(il) + " FITQ experts (unsupported code/rotation) ";
            }
            gstride = std::max(gstride, glmfast::expert_stride(Ly.blob, Ly.gu_type, Ly.d_type, g.n_ff_exp, Ly.up_type));
            if (!Ly.exl3 && int8_layer(Ly, g)) {
                const std::string gu = std::string(strata::qt::type_name(Ly.gu_type)) +
                                       (Ly.mixed() ? std::string("+") + strata::qt::type_name(Ly.up_type) : std::string());
                ++(own_gate_up(Ly, g) || own_gu_split(Ly, g) ? own_n : mmq_n)["gate/up " + gu];
                ++(own_down(Ly, g) ? own_n : mmq_n)[std::string("down ") + strata::qt::type_name(Ly.d_type)];
            }
        } else if (g.nc) {   // (nemochonk: nc_prompt_dense's own buffers; a layer may have no FFN)
        } else if (!g.is_hy4()) {   // (hy4's dense layer 0: hy4_prompt_layer's own buffers)
            has_dense = true;
            deq_ok(Ly.ffn_gate, "ffn_gate", il);
            deq_ok(Ly.ffn_up, "ffn_up", il);
            deq_ok(Ly.ffn_down, "ffn_down", il);
        }
    }
    if (!why.empty()) {
        std::fprintf(stderr, "glm prefill: CUDA%d has no prompt path (not covered: %s) - token by token\n", dev_,
                     why.substr(0, 400).c_str());
        return true;
    }
    if (has_dsa && !g.dsv4() && (g.kv_lora != 512 || g.n_head % 16 != 0 || g.kda_head_dim != 128)) {
        std::fprintf(stderr, "glm prefill: geometry not covered by the batched kernels - token by token\n");
        return true;
    }
    if (g.v41) {
        static const bool batch_env = [] { const char* v = getenv("STRATA_GLM_V41_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
        has_dsa = batch_env && !v41_tok;   // (the mixer's buffers: carve_ds4's)
        std::fprintf(stderr, "glm prefill: CUDA%d deepseek41 attention %s\n", dev_,
                     has_dsa ? "projections batched" : v41_tok ? "a token at a time (a weight type without an FP16 decode)"
                                                               : "a token at a time (STRATA_GLM_V41_BATCH=0)");
    }
    auto* S = new PrefillState();
    pf_ = S;
    S->has_kda = has_kda;
    S->has_dsa = has_dsa;
    S->has_dense = has_dense;
    S->has_moe = has_moe;
    if (g.v41) {   // STRATA_GLM_V41_ENG_GEMM=0: Engram's adds a token at a time (the token path's GEMV)
        static const bool eng_env = [] { const char* v = getenv("STRATA_GLM_V41_ENG_GEMM"); return v == nullptr || std::atoi(v) != 0; }();
        S->v41_eng_gemm = has_dsa && eng_env && !v41_eng_tok;
    }
    S->max_pools = (int) std::max<int64_t>(1, max_ctx_ / g.idx_kpool);
    if (!own_n.empty()) {   // (which kernels multiply the prompt's experts; MMQ alone prints nothing)
        std::string line;
        for (const auto& kv : own_n) line += " " + kv.first + " x" + std::to_string(kv.second);
        line += " | MMQ:";
        for (const auto& kv : mmq_n) line += " " + kv.first + " x" + std::to_string(kv.second);
        std::fprintf(stderr, "glm prefill: CUDA%d experts on the own int8 GEMM (layers):%s%s\n", dev_, line.c_str(),
                     mmq_n.empty() ? " none" : "");
    }
    S->sub_env = prefill_sub_env();
    S->prof = getenv("STRATA_GLM_PREFILL_PROF") != nullptr;
    S->prof_parts = S->prof && std::atoi(getenv("STRATA_GLM_PREFILL_PROF")) == 2;
    S->gstride = gstride;

    // ---- sizes: the chunk T from the budget (per device)
    const int64_t E = g.n_embd;
    const auto wsc = weight_scratch(g, has_dsa, has_deq || hip_deq);
    if (has_deq)
        std::fprintf(stderr, "glm prefill: CUDA%d experts without MMQ (IQ1_M ...) decoded to FP16 once each, then cuBLAS\n", dev_);
    const int64_t w16_elems = wsc.first, w32_elems = wsc.second;
    int64_t wc_elems = 0;
    // STRATA_Q4X_WCACHE=0: every sub-batch widens the weights again (the same bits, ~85 MB less borrowed)
    if (const char* v = getenv("STRATA_Q4X_WCACHE"); g.q4x && (v == nullptr || std::atoi(v) != 0)) {
        const int64_t gdn = (int64_t) g.ssm_conv_dim() + 2 * (int64_t) g.ssm_inner + 2 * (int64_t) g.ssm_v_heads,
                      att = (int64_t) g.head_dim * (3 * (int64_t) g.n_head + 2 * (int64_t) g.attn_head_kv);
        wc_elems = E * std::max(gdn, att) + 2 * (int64_t) g.hc * E * (2 * (int64_t) g.hc_lr + g.hc) +
                   3 * E * (int64_t) g.n_ff_exp * std::max(1, g.n_shared) + 4096;
    }
    // the other delta-net models with experts: room for a layer's projections as int8 (proj_i8; their FP16 copies are not kept)
    if (wc_elems == 0 && has_moe && g.nc && !g.nh && proj_i8_env() != 0 && i8t::ok()) {
        const int64_t gdp = (int64_t) g.nc_conv_ch() + 2 * (int64_t) g.nc_gdp_heads * g.nc_gdp_v,
                      att = (int64_t) g.head_dim * (2 * (int64_t) g.n_head + 2 * (int64_t) g.attn_head_kv);
        const int64_t ffn = 2 * (int64_t) std::max(g.n_ff_shexp, g.n_ff_dense);   // (the layer's shared expert or dense FFN beside)
        wc_elems = E * (std::max(gdp, att) + ffn) / 2 / 64 * 67 + 131072;
    }
    if (wc_elems == 0 && has_moe && g.qwen35() && proj_i8_env() != 0 && i8t::ok()) {
        const int64_t gdn = (int64_t) g.ssm_conv_dim() + 2 * (int64_t) g.ssm_inner,
                      att = (int64_t) g.head_dim * (3 * (int64_t) g.n_head + 2 * (int64_t) g.attn_head_kv);
        wc_elems = E * std::max(gdn, att) / 2 / 64 * 67 + 65536;
    }
    S->wc_elems = wc_elems;
    const size_t ws_bytes = kPfWorkspace;
    // ---- the chunk T, as Strata's --prefill (the config's args; STRATA_GLM_PREFILL, unset = auto).  `auto`: the
    // largest chunk on the 256-token grid, up to kPromptChunkMax on one GPU and 8192 on a split (each the faster there: one V100,
    // 26K-token prompts 559 tok/s at 32768 against 367 at 8192; two V100s 709 at 8192 against 551 at 32768), whose
    // buffers the expert pool fast_setup carves next can lend.
    // The pool lends at most STRATA_PREFILL_LEND_PCT of its slots - Strata's 90 when at least 90% of the expert bytes
    // are held pinned (the copies are DMA), 85 when host copies are the limit; that share is known once the RAM tier
    // exists, so the chunk is sized with 90 here and prefill_settle() takes it down to 85's when the share falls short
    // - and keeps every layer a route's experts and the spares (fast_setup's floor).  The prestage buffer is Strata's
    // ring and comes out of the same loan: the chunk is the largest that leaves it whole, else the largest that leaves
    // it 16 slots, else none.  A number N: chunks of N tokens, halved until the pool can lend them (only the floor
    // applies - the operator's number).  A split reads in its smallest part's chunk (load_pack_split).
    // STRATA_GLM_PREFILL_MB=<MB> fixes what may be lent.
    const std::string mode = prefill_mode();
    const bool is_auto = mode == "auto";
    const int64_t kMaxT = kPromptChunkMax;
    const int64_t auto_max = n_parts_ == 1 ? kMaxT : 8192;
    int64_t ceiling = is_auto ? auto_max : (int64_t) std::atoll(mode.c_str());
    // (a hand-given N is held to kPromptChunkMax, the auto limit: many prompt kernels carry the chunk's token count in
    // gridDim.y/z, whose 65535 a chunk of 65536 or more passes - the launch fails)
    if (ceiling > kMaxT) {
        static bool noted = false;
        if (!noted) std::fprintf(stderr, "NOTE: --prefill %lld is over %lld, the largest prompt chunk - using %lld\n",
                                 (long long) ceiling, (long long) kMaxT, (long long) kMaxT);
        noted = true;
        ceiling = kMaxT;
    }
    // the pool to come: `per` slots a layer over the tier layers, as fast_setup sizes it from the same free VRAM
    size_t dev_free = 0, dev_total = 0;
    cudaMemGetInfo(&dev_free, &dev_total);
    // (unified memory: fast_setup prices the pool from MemAvailable - CUDA's free leaves out the page cache, which a
    // GB10's cudaMalloc reclaims; the same figure here)
    if (F->unified_memory) dev_free = std::max(dev_free, glmfast::uma_room_now());
    size_t avail = pool_avail(dev_free, dev_total, g_.q4x, g_.dsv4() && !g_.v41 && !g_.ernie);
    // (unified memory with STRATA_GLM_VRAM_GB: the cap counts what this process holds, as fast_setup does - the
    // device's total - free counts the page cache and every other process, and left a GB10 at 16 GB no pool here:
    // its prompts then ran token by token, 3.8K tokens in 129 s)
    if (F->unified_memory && vram_cap() > 0) avail = pool_avail_uma(dev_free, dev_total);
    // (elastic KV: the KV not mapped yet counts as taken, as the pool's layout counts it - the chunk is then the fixed
    // layout's, and a prompt's chunks, its sum order and its bits do not depend on --kv-elastic)
    avail -= std::min(avail, ekv_lendable());
    // (the budget fast_setup keeps per card + pack + config, glm_pool_pin.hpp: when it will carve the kept one, the
    // chunk is chosen against it too - a start's free VRAM then moves neither the pool nor the chunk)
    if (!F->unified_memory && getenv("STRATA_GLM_POOL_GB") == nullptr && !pack_dir_.empty() &&
        poolpin::mode() == poolpin::Mode::On) {
        const std::string k = poolpin::key(dev_, dev_total, l0_, lt_, (size_t) (w_arena_bytes_ + state_bytes_ + sc_bytes_),
                                  pin_extra());
        const poolpin::Choice c = poolpin::decide(avail, poolpin::load_mib(poolpin::file_for(pack_dir_), k) << 20, false);
        if (c.why == poolpin::kSaved) avail = c.budget;
    }
    size_t blob_sum = 0, stride_sum = 0;
    for (int il = l0_; il < lt_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!F->has_tier(il)) continue;
        blob_sum += Ly.blob;
        stride_sum += glmfast::expert_stride(Ly.blob, Ly.gu_type, Ly.d_type, g.n_ff_exp, Ly.up_type);
    }
    int64_t per = std::min<int64_t>(g.n_expert, (int64_t) (avail / std::max<size_t>(1, blob_sum)));
    while (per > 0 && (size_t) per * stride_sum > avail) --per;
    // (fast_setup's second call: the pool it carved - smaller than this estimate when VRAM went to a drafter, a cap or
    // the context after the first - so the chunk and the keep are chosen against the slots that are really there)
    if (per_pool > 0) per = per_pool;
    // what every layer keeps from the prompt: a route's experts, the spares and 2 (fast_setup's floor).  A pool that
    // can lend no chunk at that keeps only the spares and 1 instead (issue #23: an 8 GB RTX A2000 ran Ornith-1.5-122B
    // IQ3_XXS with 9 slots a layer - no chunk against a keep of 13, 16 tok/s token by token.  A prompt runs alone and
    // stages nearly every expert of a layer whatever the pool holds, so its residents are worth little to it, and the
    // decode's misses refill the tail after it - 9 slots x 48 layers x 3.4 MB = 1.5 GB, a fraction of a second).
    // STRATA_GLM_PREFILL_KEEP=<slots> sets that small keep (1..); the full keep stays first whenever it lends a chunk
    const int64_t keep_full = g.n_exp_used + gf::kSpares + 2;
    S->keep = keep_full;
    S->keep_small = std::min<int64_t>(keep_full, gf::kSpares + 1);
    if (const char* v = getenv("STRATA_GLM_PREFILL_KEEP")) S->keep_small = std::max<int64_t>(1, std::atoll(v));
    // the full keep's chunk below which the small keep is tried too (when it lends one at least twice as long);
    // STRATA_GLM_PREFILL_SMALL_BELOW=<tokens>, 0: the small keep only when the full one lends no chunk (v1.3.136).
    // 32768 (was 4096): a 16 GB card's long prompt in one chunk instead of three - every chunk stages nearly every
    // expert of a layer again (RTX 5090 capped to 16 GB, Gen4 x4, 16K prompts: GLM-5.3-Flash Maya-S-v2 IQ2_XXS
    // 587 -> 1244 tok/s, DeepSeek V4 0731 UD-Q2_K_XL 1008 -> 1607; 4K prompts, 24 / 32 GB and V4.1 JA256 unchanged).
    // The chunk changes the prompt's sum order only: V4 0731 16K, the next 512 tokens scored against the token path,
    // KL 0.0081 against 0.0079 for the three chunks, two runs of the same path 0.0070 apart (bench/p1chunk).
    // Below 90% of the experts held pinned, prefill_settle goes back to 4096.  =4096: the old chunks
    // (prefill_settle takes it back to 4096 where the tiers leave experts on the disk)
    S->small_below = 32768;
    if (const char* v = getenv("STRATA_GLM_PREFILL_SMALL_BELOW")) {
        S->small_below = std::max<int64_t>(0, std::atoll(v));
        S->small_below_env = true;
    }
    const char* pct_env = getenv("STRATA_PREFILL_LEND_PCT");
    const char* mb_env = getenv("STRATA_GLM_PREFILL_MB");
    const size_t gbuf = has_moe ? (size_t) PrefillState::NG * PrefillState::GE * gstride : 0;
    // the prestage buffer (the ring), on a split's parts too (v1.3.27: RTX 5090 + RTX 3090 split 33 / 10, 32K-token
    // prompts 2,177-2,186 -> 2,305-2,309 tok/s, 8K about even); STRATA_GLM_PRESTAGE=<slots>, 0 none
    // (nemochonk: 256 - a chunk takes T / 128 of them (prestage_carve), so only chunks past 20K tokens see the
    // difference: its mixer runs ~130 ms a layer on a 32K chunk and the 160 slots' copies ~80 ms of it, the link idle
    // for the rest while half the layer's staged experts waited for the plan.  RTX 5090 on Gen4 x4, 32K tokens:
    // 5,848 ms against ~6,600 with 160; 320 slots 5,758 with 33 ms more lending)
    int ring_max = has_moe ? (g.nc ? 256 : kPreSlots) : 0;
    if (const char* v = getenv("STRATA_GLM_PRESTAGE")) ring_max = has_moe ? std::max(0, std::atoi(v)) : 0;
    // the chunk and its prestage slots for a lend cap of `pct`% of the pool's slots ({0, 0}: no chunk fits)
    S->choose = [=, this](int64_t pct) -> std::pair<int64_t, int> {
        PrefillState* S = pf_;
        // the bytes the pool can lend the prompt path when every layer keeps `keep` slots
        const auto lendable_at = [&](int64_t keep) -> size_t {
            if (mb_env != nullptr) return (size_t) (std::atof(mb_env) * 1048576.0);
            // (a dense qwen35: no pool - the buffers are allocated for the session, so a quarter of the free VRAM,
            // 512 MB to 4 GB)
            // (the trunk's FFN q35d_place has yet to put in VRAM counted as taken: the same share as v1.3.138's, whose
            // load had uploaded it; a card it does not fit gets the 512 MB)
            // A card that leaves more than 3 GB of the FFN in RAM (each chunk of a prompt stages it all over PCIe) lends
            // the region to whole layers' FFN between prompts (q35d_place's loan) and makes it larger: a quarter of the
            // free VRAM there, to 1.5 GB - ~3K-token chunks on a 12 GB card instead of 1024 (RTX 5090 capped to 12 GB, 4K
            // prompt: 881 -> 1441 tok/s, decode -3%; at 16 GB, 1.5 GB in RAM, the larger region cost decode 5% for nothing)
            if (stride_sum == 0 && g.q35_dense()) {
                const size_t pend = q35d_pending(), av = avail > pend ? avail - pend : 0;
                if (pend > avail + ((size_t) 3 << 30) && q35d_defer_on() &&
                    (getenv("STRATA_Q35D_LOAN") == nullptr || std::atoi(getenv("STRATA_Q35D_LOAN")) != 0))
                    return std::clamp<size_t>(avail / 4, (size_t) 512 << 20, (size_t) 1536 << 20);
                // (muse: half - its Q8_0 on a 32 GB card left ~2.4 GB, whose quarter read a 2K prompt in two chunks of
                // 1792 + 256 tokens and 32K in 19; half: ~4K-token chunks, 1.5 GB still free after the placement)
                return std::clamp<size_t>(g.lag_dense() ? av / 2 : av / 4, (size_t) 512 << 20, (size_t) 4 << 30);
            }
            if (stride_sum == 0) return avail;
            int64_t k = std::max<int64_t>(0, per - keep);
            if (is_auto) k = std::min<int64_t>(k, pct * per / 100);
            return (size_t) k * stride_sum;
        };
        size_t lendable = lendable_at(keep_full);
        const auto nonring = [&](int64_t T) -> size_t {
            const auto pu = prefill_bytes_for((size_t) T);
            Carve c;
            c.take<uint8_t>(pu.first + pu.second);
            c.take<uint16_t>((size_t) w16_elems);
            c.take<uint16_t>((size_t) wc_elems);
            c.take<float>((size_t) w32_elems);
            c.take<uint8_t>(ws_bytes);
            c.take<uint8_t>(gbuf);
            return c.off;
        };
        constexpr int kRingMin = 16;   // a prestage buffer below this is none (prefill_trim_prestage)
        // the prestage slots chunk T leaves beside its buffers (at most ring_max), -1 when T does not fit at all
        const auto room = [&](int64_t T) -> int64_t {
            const size_t nr = nonring(T);
            if (nr + 256 > lendable) return -1;
            if (T < kPreMinT || gstride == 0) return ring_max;   // (a chunk this short carves no prestage buffer)
            return std::min<int64_t>(ring_max, (int64_t) ((lendable - nr - 256) / gstride));
        };
        // Strata's biggest_chunk: every test rises with T, so the largest chunk that passes is a bisection on the grid
        const auto biggest = [&](int64_t floor) -> int64_t {
            int64_t lo = 1, hi = ceiling / 256, best = 0;
            while (lo <= hi) {
                const int64_t mid = lo + (hi - lo) / 2;
                if (room(mid * 256) >= floor) {
                    best = mid * 256;
                    lo = mid + 1;
                } else {
                    hi = mid - 1;
                }
            }
            return best;
        };
        const auto pick_T = [&]() -> int64_t {
            int64_t T = 0;
            if (is_auto && n_parts_ > 1) {
                // a split: the chunk first (8192 at most - the parts' pipeline wants it whole), the prestage buffer
                // from what it leaves (none below 16 slots) - a small card keeps its chunk
                T = biggest(0);
            } else if (is_auto) {
                T = biggest(ring_max);
                if (T == 0 && ring_max > kRingMin) T = biggest(kRingMin);
                if (T == 0) T = biggest(0);
            } else {
                for (int64_t c = ceiling; c >= 256; c /= 2)
                    if (room(c) >= 0) {
                        T = c;
                        break;
                    }
                if (T == 0 && ceiling > 0 && ceiling < 256 && room(ceiling) >= 0) T = ceiling;
            }
            return T;
        };
        int64_t T = pick_T();
        int64_t keep = keep_full;
        if (T == 0 && S->keep_small < keep_full && mb_env == nullptr && stride_sum > 0) {   // the small keep (above)
            lendable = lendable_at(S->keep_small);
            T = pick_T();
            if (T > 0) {
                keep = S->keep_small;
                if (!S->small)
                    std::fprintf(stderr, "glm prefill: CUDA%d the expert pool (%lld slots a layer) can lend no prompt "
                                         "chunk while every layer keeps %lld slots - it keeps %lld while a prompt runs "
                                         "(small VRAM; STRATA_GLM_PREFILL_KEEP)\n", dev_, (long long) per,
                                 (long long) keep_full, (long long) keep);
                S->small = true;
            }
        } else if (is_auto && T > 0 && T < S->small_below && S->keep_small < keep_full && mb_env == nullptr &&
                   stride_sum > 0) {
            // a pool whose full keep lends only a short chunk (Ornith-1.5-397B 16G64G on a 16 GB card: 19 slots a
            // layer, 4 of them lent - chunks of 1024, 4K prompts 85 tok/s) lends a chunk at least twice as long with
            // the small keep, for the same reason as above (5632 tokens at 15 GB: 256 tok/s, the decode after it as
            // fast); a chunk of small_below tokens or more keeps the full keep
            const size_t lend_full = lendable;
            lendable = lendable_at(S->keep_small);
            const int64_t T_small = pick_T();
            if (T_small >= 2 * T) {
                if (!S->small)
                    std::fprintf(stderr, "glm prefill: CUDA%d the expert pool (%lld slots a layer) lends chunks of %lld "
                                         "tokens while every layer keeps %lld slots - it keeps %lld while a prompt runs, "
                                         "for chunks of %lld (STRATA_GLM_PREFILL_SMALL_BELOW, STRATA_GLM_PREFILL_KEEP)\n",
                                 dev_, (long long) per, (long long) T, (long long) keep_full,
                                 (long long) S->keep_small, (long long) T_small);
                S->small = true;
                S->small_long = T >= 4096;
                T = T_small;
                keep = S->keep_small;
            } else {
                lendable = lend_full;
            }
        }
        S->keep = keep;
        // (what a 256-token chunk would take against what the pool can lend at most: the refusal's "how much short")
        S->need_min = nonring(256) + 256;
        S->lend_max = lendable;
        const int64_t r = T > 0 ? room(T) : 0;
        return {T, T >= kPreMinT && r >= kRingMin ? (int) r : 0};
    };
    S->lend_pct = pct_env != nullptr ? (int64_t) std::atoi(pct_env) : 90;
    S->lend_pct_fixed = pct_env != nullptr || mb_env != nullptr || !is_auto;
    S->mode = is_auto ? "auto, up to " + std::to_string(auto_max) : mode;
    const auto pick = S->choose(S->lend_pct);
    const int64_t T = pick.first;
    if (T == 0) {
        // (how much VRAM is short for the smallest chunk, and what frees it: Maya's refusal lines say as much)
        const size_t short_b = S->need_min > S->lend_max ? S->need_min - S->lend_max : 0;
        std::fprintf(stderr, "glm prefill: CUDA%d the expert pool (%lld slots a layer, %lld kept) can lend no prompt "
                             "chunk (--prefill %s): a 256-token chunk needs %zu MB, the pool can lend %zu MB - %zu MB of "
                             "VRAM short; a smaller --max-context, --kv q4_0 or a lighter dense pack (docs/SMALL-VRAM.md) "
                             "frees it - token by token\n", dev_, (long long) per, (long long) S->keep, mode.c_str(),
                     S->need_min >> 20, S->lend_max >> 20, (short_b + 1048575) >> 20);
        prefill_destroy();
        return true;
    }
    if (!is_auto && T != ceiling)
        std::fprintf(stderr, "glm prefill: CUDA%d prompt chunk %lld -> %lld tokens so its buffers fit in the expert "
                             "pool\n", dev_, (long long) ceiling, (long long) T);
    S->T = (int) T;
    const auto pu = prefill_bytes_for((size_t) T);
    S->arena_bytes = pu.first + pu.second;
    S->w16_elems = w16_elems;
    S->w32_elems = w32_elems;
    S->ws_bytes = ws_bytes;
    S->gbuf_bytes = gbuf > 0 ? gbuf + F->nv_guard : 0;   // (NVFP4: a zeroed guard after the staging groups)
    S->NP = pick.second;
    S->pbuf_bytes = (size_t) pick.second * gstride;
    {
        Carve c;
        c.take<uint8_t>(F->nv_guard);   // (NVFP4: the zeroed guard the last kept slot's over-read lands in)
        c.take<uint8_t>(S->arena_bytes);
        c.take<uint16_t>((size_t) w16_elems);
        c.take<uint16_t>((size_t) wc_elems);
        c.take<float>((size_t) w32_elems);
        c.take<uint8_t>(ws_bytes);
        c.take<uint8_t>(S->gbuf_bytes);
        c.take<uint8_t>(F->nv_guard);   // (NVFP4: the prestage slots' guard - before them, so a trimmed buffer keeps it)
        c.take<uint8_t>(S->pbuf_bytes);
        S->borrow_bytes = c.off;
    }
    // the embedding rows: pinned, else ordinary memory (only cudaMemcpyAsync reads them); the three count arrays are
    // mapped (kernels write them, the host reads them with no copy): they must be pinned - 64 KB
    S->emb_h = (float*) glmfast::host_staging_alloc((size_t) T * E * sizeof(float), S->emb_pageable,
                                                    "the prompt's embedding rows");
    if (S->emb_h == nullptr ||
        cudaHostAlloc((void**) &S->h_counts, 4096 * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &S->h_base, 4096 * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &S->h_bounds, 8192 * sizeof(int), cudaHostAllocMapped) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "glm prefill: CUDA%d pinned staging did not allocate - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    S->emb_T = (int) T;
    if (has_moe) {
        // the landing ring: ~3% of the free RAM per device (it is pinned before the RAM tier measures what is left,
        // so it comes out of that tier), 12 to 96 slots; halved while the pinning fails.  96 slots let the second
        // GPU of a split read ahead through a whole layer (2x V100, 30 GB RAM: its disk waits 31 s -> 3-6 s, +1%)
        constexpr int kMinLand = PrefillState::NG * PrefillState::GE;
        int want = (int) std::min<int64_t>(96, std::max<int64_t>(kMinLand, (int64_t) (0.03 * (double) avail_ram_bytes() /
                                                                                      (double) gstride)));
        // On an APU these pinned pages compete with the expert pool. A small
        // landing ring suffices for disk reads while the prompt borrows its tail.
        if (F->unified_memory) want = kMinLand;
        if (const char* v = getenv("STRATA_GLM_PREFILL_LAND")) want = std::max(kMinLand, std::atoi(v));
        int n = want;
        while (glmfast::test_no_pin() ||
               cudaHostAlloc((void**) &S->gpin, (size_t) n * gstride, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            S->gpin = nullptr;
            if (n == kMinLand) break;
            n = std::max(kMinLand, n / 2);
        }
        if (S->gpin == nullptr) {   // (#61: no pinned memory left - the smallest ring in ordinary memory: its slots are
            //                         only cudaMemcpyAsync's source, staged before the call returns, and the reader
            //                         refills a slot after its copy's event as before)
            n = kMinLand;
            S->gpin = (uint8_t*) glmfast::host_staging_alloc((size_t) n * gstride, S->gpin_pageable,
                                                             "the prompt's disk landing ring");
        }
        if (S->gpin == nullptr) {
            std::fprintf(stderr, "glm prefill: CUDA%d the disk landing ring did not allocate - token by token\n", dev_);
            prefill_destroy();
            return true;
        }
        S->nland = n;
        S->ev_land.assign((size_t) n, nullptr);
    }
    if (g.v41 && cudaMalloc(&S->img_d, (size_t) T) != cudaSuccess) {   // the image rows' flags (exp_probs_b_vl)
        cudaGetLastError();
        S->img_d = nullptr;
        std::fprintf(stderr, "glm prefill: CUDA%d the image flag buffer did not allocate - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    if ((g.dsv4() || g.muse) && cudaMalloc(&S->toks_d, (size_t) T * sizeof(int)) != cudaSuccess) {   // the hash routing's tokens (muse: the embedding's)
        cudaGetLastError();
        S->toks_d = nullptr;
        std::fprintf(stderr, "glm prefill: CUDA%d the token buffer did not allocate - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    if (cublasCreate(&S->blas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "glm prefill: CUDA%d cublasCreate failed - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    cublasSetStream(S->blas, F->cs);
    cublasSetMathMode(S->blas, CUBLAS_DEFAULT_MATH);
#if defined(STRATA_USE_HIP)
    if (g.nh) prompt_blas_warm((void*) S->blas);
#else
    prompt_blas_warm((void*) S->blas);
#endif
    S->mq = std::make_unique<mmq::Context>();
#if defined(STRATA_MOE_OWN)
    S->oq = std::make_unique<own::Context>();
#endif
    // an event that did not create (a GPU the expert pool filled) stays null and the prompt runs token by token:
    // the staging below records and waits on every one of them, and a null event there is no event at all
    bool events_ok = true;
    const auto create_event = [&](cudaEvent_t& e, unsigned flags) {
        if (events_ok && cudaEventCreateWithFlags(&e, flags) != cudaSuccess) {
            e = nullptr;
            events_ok = false;
        }
    };
    for (int b = 0; b < PrefillState::NG; ++b) {
        create_event(S->ev_ready[b], cudaEventDisableTiming);
        create_event(S->ev_free[b], cudaEventDisableTiming);
    }
    for (auto& e : S->ev_land) create_event(e, cudaEventDisableTiming);
    create_event(S->ev_hop, cudaEventDisableTiming);
    if (S->NP > 0) {
        S->ev_pdone.assign((size_t) (S->NP + PrefillState::kPreEv - 1) / PrefillState::kPreEv, nullptr);
        for (auto& e : S->ev_pdone) create_event(e, cudaEventDisableTiming);
        create_event(S->ev_pready, 0);   // (timed, flags 0: the controller reads when the copies landed)
        create_event(S->ev_pstart, 0);
        create_event(S->ev_pfree, cudaEventDisableTiming);
        create_event(S->ev_feed, cudaEventDisableTiming);
    }
    if (!events_ok) {
        cudaGetLastError();
        std::fprintf(stderr, "glm prefill: CUDA%d staging events did not create - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    S->last_cnt.assign((size_t) g.n_layers, {});
    S->trace = getenv("STRATA_GLM_PREFILL_TRACE") != nullptr;
    if (S->trace) {
        S->tr.resize((size_t) g.n_layers);
        for (auto& t : S->tr)
            for (cudaEvent_t* e : {&t.start, &t.plan, &t.pre, &t.c1, &t.end}) cudaEventCreate(e);
    }
    // STRATA_GLM_Q35_PROJ_MMQ=1 (opt-in, qwen35moe): the mixers' projections through MMQ (int8, the weights as stored)
    // instead of dequantize + the BLAS library's FP16 GEMM, as the dense qwen35's prompt path does (STRATA_Q35D_MMQ).
    // Other arithmetic than the default (a q8_1 activation), so other prompt numbers: an A/B for a GPU whose BLAS GEMM is
    // slow (issue #43: an RX 9060 XT, gfx1200 on Windows, read an 8K Ornith-1.5-122B prompt at 14 tok/s), not a default
    if (has_moe && g.qwen35() && mmq::built() && S->dq == nullptr) {
        static const bool proj_mmq = [] { const char* v = getenv("STRATA_GLM_Q35_PROJ_MMQ"); return v != nullptr && std::atoi(v) != 0; }();
        const int64_t kmax = std::max<int64_t>({(int64_t) g.n_embd, (int64_t) g.ssm_inner,
                                                (int64_t) g.n_head * g.head_dim});
        if (proj_mmq && g.n_embd % 512 == 0) {
            const int rows = 2048;
            const auto al = [](size_t b) { return (b + 255) / 256 * 256; };
            const size_t b_hq = al(act_bytes(rows, kmax)), b_io = al(((size_t) rows + kIdsPad) * sizeof(int32_t));
            void* d = nullptr;
            if (cudaMalloc(&d, b_hq + b_io + 256) != cudaSuccess) {
                cudaGetLastError();
                std::fprintf(stderr, "glm prefill: CUDA%d STRATA_GLM_Q35_PROJ_MMQ: no room for its buffers - FP16 GEMMs\n", dev_);
            } else {
                uint8_t* b = (uint8_t*) d;
                S->dq = d;
                S->dq_rows = rows;
                S->dq_kmax = kmax;
                S->dq_hq = b; b += b_hq;
                S->dq_iota = (int32_t*) b; b += b_io;
                S->dq_bounds = (int32_t*) b;
                mmq::iota(S->dq_iota, (int64_t) rows + kIdsPad, fast_->cs);
                std::fprintf(stderr, "glm prefill: CUDA%d the mixers' projections through MMQ (STRATA_GLM_Q35_PROJ_MMQ), %d "
                                     "tokens a pass (%.0f MB)\n", dev_, rows, (double) (b_hq + b_io + 256) / 1048576.0);
            }
        }
    }
#if defined(STRATA_MOE_OWN)
    // STRATA_PREFILL_Q8D (default on; 0: cuBLAS's FP16 products): off too where it would be asked for nothing
    if (static const bool q8_env = [] { const char* v = getenv("STRATA_PREFILL_Q8D"); return v == nullptr || std::atoi(v) != 0; }();
        q8_env && (g.qwen35() || (g.nc && !g.nh)) && S->q8_xq == nullptr && strata::prefill::q8d::available()) {
        bool any = has_moe && S->wc_elems > 0 && proj_i8_env() != 0 && i8t::ok();   // (proj_i8's activations)
        for (int il = l0_; il < l1_ && !g.nc; ++il) {
            const auto& Ly = fast_->L[(size_t) il];
            any = any || (Ly.recr ? q8d_type(Ly.qkv.type, g) || q8d_type(Ly.zg.type, g) || q8d_type(Ly.ssm_o.type, g)
                                  : q8d_type(Ly.aq.type, g) || q8d_type(Ly.out.type, g)) ||
                  (g.q4x && (Ly.hc4[0].up.type == 8 || Ly.hc4[1].up.type == 8));
        }
        const int64_t kmax = std::max<int64_t>({(int64_t) g.n_embd, (int64_t) g.ssm_inner, (int64_t) g.n_head * g.head_dim});
        const int rows = (std::max(S->sub, 2048) + 127) / 128 * 128;   // (a later layout may take a wider sub-batch: mixer_sub)
        if (any && cudaMalloc(&S->q8_xq, strata::prefill::q8d::bytes(rows, kmax)) == cudaSuccess) {
            S->q8_rows = rows;
            S->q8_kmax = kmax;
        } else if (any) {
            cudaGetLastError();
            S->q8_xq = nullptr;
        }
        if (any)
            std::fprintf(stderr, "glm prefill: CUDA%d the mixers' products on the int8 tensor cores: %s\n", dev_,
                         S->q8_xq != nullptr ? "on" : "no room for their buffer - FP16 GEMMs");
    }
#endif
    std::fprintf(stderr, "glm prefill: CUDA%d chunks of %d tokens (--prefill %s; mixer sub-batches of %d), borrowing "
                         "%.0f MB of the expert pool while a prompt runs (activations %.0f, weight scratch %.0f, expert "
                         "staging %.0f, prestage %.0f: %d experts); disk landing ring %d experts (%.0f MB pinned)\n",
                 dev_, S->T, S->mode.c_str(),
                 mixer_sub((size_t) S->T, g, has_kda, has_dsa, has_dense, has_moe, S->max_pools, S->sub_env),
                 (double) S->borrow_bytes / 1048576.0, (double) S->arena_bytes / 1048576.0,
                 (double) ((w16_elems + wc_elems) * 2 + w32_elems * 4) / 1048576.0, (double) S->gbuf_bytes / 1048576.0,
                 (double) S->pbuf_bytes / 1048576.0, S->NP, S->nland, (double) S->nland * (double) gstride / 1048576.0);
    // whether the MMQ kernels were built optimized (abyss.py's --bench reads it): an empty CMAKE_HIP_FLAGS_RELEASE
    // left them at -O0 on Windows, ~600x slower, while every other kernel ran at full speed (#3, #49)
    if (mmq::built())
        std::fprintf(stderr, "glm prefill: CUDA%d MMQ kernels %s\n", dev_,
                     mmq::optimized() ? "built optimized"
                                      : "built WITHOUT optimization (-O0): prompts through MMQ run ~100x+ slower - "
                                        "rebuild with CMAKE_HIP_FLAGS_RELEASE=\"-O3 -DNDEBUG\" (docs/amd/README.md, "
                                        "\"Windows\")");
    return true;
}

// (a region of its own - prefill_setup_own, Inkling's --parallel lanes - borrows nothing: the pool keeps no tail for it)
size_t Glm5Model::prefill_borrow_bytes() const { return pf_ != nullptr && !pf_->own ? pf_->borrow_bytes : 0; }

// the dense qwen35's prompt scratch q35d_place may lend between prompts: the own region and the MMQ buffers up to
// their iota (which stays)
std::vector<std::pair<uint8_t*, size_t>> Glm5Model::prefill_loan_blocks() const {
    std::vector<std::pair<uint8_t*, size_t>> r;
    const PrefillState* S = pf_;
    if (S == nullptr || !S->own) return r;
    if (S->region != nullptr) r.push_back({(uint8_t*) S->region, S->borrow_bytes});
    if (S->dq != nullptr && S->dq_iota != nullptr)
        r.push_back({(uint8_t*) S->dq, (size_t) ((uint8_t*) S->dq_iota - (uint8_t*) S->dq)});
    return r;
}

// a dense qwen35 (fast_setup: no expert pool): prefill_setup, then the prompt path's buffers in a region of their own
// for the session - prefill_lend binds nothing and evicts nothing
bool Glm5Model::prefill_setup_own(std::string& err) {
    if (!prefill_setup(err)) return false;
    PrefillState* S = pf_;
    if (S == nullptr) return true;
    void* r = nullptr;
    if (cudaMalloc(&r, S->borrow_bytes) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "glm prefill: CUDA%d the prompt path's %zu MB did not allocate - token by token\n", dev_,
                     S->borrow_bytes >> 20);
        prefill_destroy();
        return true;
    }
    S->own = true;
    if (!prefill_bind((uint8_t*) r, S->borrow_bytes, err)) return false;
    // the FFN's MMQ buffers (STRATA_Q35D_MMQ=0: the dequantize + cuBLAS FP16 products; STRATA_Q35D_MMQ_ROWS: tokens a
    // pass, default 2048 - ~330 MB with Qwen3.8-27B's n_ff 17408).  MMQ reads K in tiles of 512 values: n_embd and
    // n_ff multiples of 512 (no over-read past a matrix), every FFN type MMQ's
    static const bool mmq_env = [] { const char* v = getenv("STRATA_Q35D_MMQ"); return v == nullptr || std::atoi(v) != 0; }();
    const int64_t E = g_.n_embd, FF = g_.n_ff_dense;
    // (a layer with a matrix MMQ lacks - IQ1_M, BF16 in unsloth's IQ1 / IQ2_S / IQ3_XXS / BF16 files - runs the FP16
    // products instead (the FFN branch checks its three types); the buffers exist when any layer takes MMQ)
#if defined(STRATA_MOE_OWN)
    const bool any_int8 = mmq::built() || own::built();
#else
    const bool any_int8 = mmq::built();
#endif
    const bool dims_ok = any_int8 && E % 512 == 0 && FF % 512 == 0;
    bool types_ok = false;
    for (int il = l0_; il < exec_l1() && dims_ok && !types_ok; ++il) {
        const auto& Ly = fast_->L[(size_t) il];
        types_ok = !Ly.moe && int8_dense(Ly.ffn_gate.type, FF, E) && int8_dense(Ly.ffn_up.type, FF, E) &&
                   int8_dense(Ly.ffn_down.type, E, FF);
    }
    if (mmq_env && types_ok) {
        // (no more than the chunk: a small card's 1024-token chunks left half of 2048 rows' 322 MB unused)
        const int rows = [&] {
            const char* v = getenv("STRATA_Q35D_MMQ_ROWS");
            // (muse: 4096 - its 6656 x 19968 FFN at 8K tokens 4,059 -> 4,222 tok/s, 32K 3,682 -> 3,887; 8192: 3,853)
            const int r = std::max(256, std::min(8192, v != nullptr ? std::atoi(v) : g_.lag_dense() ? 4096 : 2048)) / 256 * 256;
            return std::max(256, std::min(r, (int) (S->T + 255) / 256 * 256));
        }();
        const auto al = [](size_t b) { return (b + 255) / 256 * 256; };
        // (the unpacked FFN's rows are h alone, FP16: the rest of the gate / up rows holds the layer's int8 weights)
        static const int i8_env = [] { const char* v = getenv("STRATA_DENSE_I8"); return v == nullptr ? 1 : std::atoi(v); }();
        const size_t b_h = al((size_t) rows * FF * sizeof(uint16_t));
        const size_t b_i8 = i8_env != 0 && i8t::ok() && i8t::usable(FF, E) && i8t::usable(E, FF)
                                ? 2 * al(i8t::w_bytes(FF, E)) + al(i8t::w_bytes(E, FF)) : 0;
        const size_t b_gu = std::max(al((size_t) rows * 2 * FF * sizeof(float)), b_i8 > 0 ? b_h + b_i8 : 0), b_xq = al(act_bytes(rows, E)),
                     b_hq = al(act_bytes(rows, FF)), b_io = al(((size_t) rows + kIdsPad) * sizeof(int32_t)),
                     b_bd = 256;
        void* d = nullptr;
        if (cudaMalloc(&d, b_gu + b_xq + b_hq + b_io + b_bd) != cudaSuccess) {
            cudaGetLastError();
            std::fprintf(stderr, "glm prefill: CUDA%d no room for the dense FFN's MMQ buffers - FP16 products\n", dev_);
        } else {
            uint8_t* b = (uint8_t*) d;
            S->dq = d;
            S->dq_rows = rows;
            S->dq_gu = (float*) b; b += b_gu;
            if (b_i8 > 0) { S->i8_w = (uint8_t*) S->dq_gu + b_h; S->i8_bytes = b_gu - b_h; }
            S->dq_xq = b; b += b_xq;
            S->dq_hq = b; b += b_hq;
            S->dq_iota = (int32_t*) b; b += b_io;
            S->dq_bounds = (int32_t*) b;
            mmq::iota(S->dq_iota, (int64_t) rows + kIdsPad, fast_->cs);
            std::fprintf(stderr, "glm prefill: CUDA%d the dense FFN on the int8 tensor cores (MMQ / own GEMM), %d tokens a pass (%.0f MB)\n", dev_, rows,
                         (double) (b_gu + b_xq + b_hq + b_io + b_bd) / 1048576.0);
        }
    }
    return true;
}

// the slots a layer the pool keeps while a prompt runs (prefill_setup: the full keep, or the small one on a pool that
// could lend no chunk at that); without a prompt path, the full keep
int Glm5Model::prefill_keep() const {
    return pf_ != nullptr && pf_->keep > 0 ? (int) pf_->keep : g_.n_exp_used + gf::kSpares + 2;
}

// a pool that cannot lend the whole borrow: the prestage buffer shrinks to what it can (none below 16 slots)
size_t Glm5Model::prefill_trim_prestage(size_t max_borrow) {
    PrefillState* S = pf_;
    if (S == nullptr) return 0;
    if (S->borrow_bytes <= max_borrow || S->pbuf_bytes == 0) return S->borrow_bytes;
    const size_t base = S->borrow_bytes - ((S->pbuf_bytes + 255u) & ~(size_t) 255u);
    int np = base < max_borrow ? (int) ((max_borrow - base) / std::max<size_t>(1, S->gstride)) : 0;
    if (np < 16) np = 0;
    std::fprintf(stderr, "glm prefill: CUDA%d prestage buffer %d -> %d experts (what the pool can lend)\n", dev_, S->NP, np);
    S->NP = np;
    S->pbuf_bytes = (size_t) np * S->gstride;
    S->borrow_bytes = base + ((S->pbuf_bytes + 255u) & ~(size_t) 255u);
    return S->borrow_bytes;
}

bool Glm5Model::prefill_bind(uint8_t* region, size_t bytes, std::string& err) {
    PrefillState* S = pf_;
    if (S == nullptr) return true;
    // a region of its own stays the prompt's: the pool's setup (and vision_reclaim) bind the tail they lay out, and
    // with Inkling's --parallel lanes that bound the prompt's buffers over the tail's experts with no lend_tail - on a
    // pool that cuts the tail from the experts' slots (an RTX 3090, 24 GB) each prompt wrote over experts the decode
    // still read, and the answers changed from start to start (the 5090's tail sat on top, empty)
    if (S->own && S->region != nullptr) return true;
    if (bytes < S->borrow_bytes) {
        err = "glm prefill: the lendable tail (" + std::to_string(bytes >> 20) + " MB) is smaller than the prompt path (" +
              std::to_string(S->borrow_bytes >> 20) + " MB)";
        return false;
    }
    S->region = region;
    S->region_bytes = bytes;
    prefill_carve(S->T);
    return true;
}

// a chunk of T tokens' device buffers: {the rows kept across a layer, the largest of the mixers' / FFN's / NextN cache
// fill's scratch} - the layout prefill_carve lays out
static std::pair<size_t, size_t> chunk_bytes(const Glm5Geometry& g, size_t T, bool has_kda, bool has_dsa,
                                             bool has_dense, bool has_moe, int max_pools, int sub_env, bool mtp,
                                             size_t v41_row = 0, std::pair<size_t, size_t> hy4 = {0, 0}) {
    const size_t E = (size_t) g.n_embd;
    Carve a;
    a.take<float>(T * 4 * E);                    // R
    a.take<float>(T * E);                        // x
    a.take<uint16_t>(T * E);                     // x16
    a.take<float>(T * E);                        // mixer
    a.take<float>(T * E);                        // ffn
    a.take<float>(T * 4);
    a.take<float>(T * 4);
    a.take<float>(T * 4);                        // pre2
    a.take<float>(T * 4);                        // onehot
    a.take<float>(T * 16);
    a.take<float>(T);
    a.take<float>(T * 24);
    a.take<int>(T * (size_t) g.n_exp_used + (size_t) mmq::ids_pad(T));   // iota (+ the tile over-read's pad)
    if (v41_row) a.take<uint8_t>(T * v41_row);   // v41_rows
    if (hy4.first) a.take<uint8_t>(hy4.first);  // hy4_keep
    size_t uni = hy4.second;                     // (hy4: its layers' scratch, the MoE's between)
    const size_t ts = std::min<size_t>(T, mixer_sub(T, g, has_kda, has_dsa, has_dense, has_moe, max_pools, sub_env));
    if (has_kda) { Carve k; carve_kda(k, ts, g); uni = std::max(uni, k.off); }
    if (g.qwen35()) { Carve q; carve_q35(q, ts, g); carve_q4x(q, ts, g); uni = std::max(uni, q.off); }
    if (g.ling) { Carve k; carve_kda(k, ts, g); uni = std::max(uni, k.off); if (g.ling_csa) uni = std::max(uni, ling_csa_prompt_bytes(g, ts)); else { Carve m; carve_ling_mla(m, ts, g); uni = std::max(uni, m.off); } }
    if (g.raon) { Carve k; carve_kda(k, ts, g); uni = std::max(uni, k.off); Carve m; carve_raon_mla(m, ts, g); uni = std::max(uni, m.off); }
    if (g.giga) uni = std::max(uni, giga_prompt_bytes(g, ts));
    if (g.gem4) uni = std::max(uni, gem4_prompt_bytes(g, ts));
    if (g.nc) uni = std::max(uni, g.nh ? nh_prompt_bytes(g, ts) : nc_prompt_bytes(g, ts));
    if (g.ds32) uni = std::max(uni, ds32_prompt_bytes(g, ts));
    if (has_dsa) { Carve d; g.dsv4() ? (void) carve_ds4(d, ts, g, max_pools) : (void) carve_dsa(d, ts, g, max_pools); uni = std::max(uni, d.off); }
    if (has_dense) { Carve d; carve_dense(d, ts, g); uni = std::max(uni, d.off); }
    if (has_moe) { Carve m; carve_moe(m, T, (size_t) (sub_env > 0 ? sub_env : kShSub), g); uni = std::max(uni, m.off); }
    // the NextN block's cache fill (the last half) carves 4 n_embd + 1.5 n_embd rows of its own
    if (mtp) uni = std::max(uni, T * (size_t) (6 * g.n_embd + g.kv_lora + 2 * g.idx_key) * 4 + 8 * 256);
    return {a.off, uni};
}

Glm5Model::PinnedPrompt Glm5Model::prefill_pinned() const {
    const PrefillState* S = pf_;
    if (S == nullptr) return {};
    const size_t T = (size_t) S->T, E = (size_t) g_.n_embd;
    PinnedPrompt p;
    p.staging = T * E * sizeof(float) + (S->gpin != nullptr ? (size_t) S->nland * S->gstride : 0);
    p.hop = (size_t) 2 * T * 4 * E * sizeof(float);
    return p;
}

std::pair<size_t, size_t> Glm5Model::prefill_bytes_for(size_t T) const {
    const PrefillState* S = pf_;
    return chunk_bytes(g_, T, S->has_kda, S->has_dsa, S->has_dense, S->has_moe, S->max_pools, S->sub_env, mtp_il_ >= 0,
                       prefill_v41_row(), g_.is_hy4() ? hy4_prompt_bytes(T)
                                          : g_.ink   ? ink_prompt_bytes(T)
                                                     : std::pair<size_t, size_t>{0, 0});
}

size_t Glm5Model::prefill_v41_row() const {
    if (!g_.v41) return 0;
    const size_t keep = ((size_t) (max_ctx_ + g_.cand_bs) / (size_t) g_.cand_bs + 15) / 16 * 16;
    return (size_t) g_.idx_top_k * sizeof(int) + keep;
}


// what a part with these layers lends the prompt path for a chunk of T tokens, its prestage buffer aside (the split
// search's startability gate: prefill_setup's layout without a PrefillState)
size_t glm_prefill_lend_bytes(const Glm5Geometry& g, size_t T, bool has_kda, bool has_dsa, bool has_dense,
                              bool has_moe, bool mtp, int64_t max_ctx, size_t gstride) {
    const int max_pools = (int) std::max<int64_t>(1, max_ctx / g.idx_kpool);
    const int sub_env = prefill_sub_env();
    const auto pu = chunk_bytes(g, T, has_kda, has_dsa, has_dense, has_moe, max_pools, sub_env, mtp);
    // (v41: an IQ1_M part's run_blas_dq scratch, at most; HIP's STRATA_HIP_EXPERTS auto / fp16 the same)
    const auto ws = weight_scratch(g, has_dsa, g.v41 || hip_experts() != kXpMmq);
    Carve c;
    c.take<uint8_t>(pu.first + pu.second);
    c.take<uint16_t>((size_t) ws.first);
    c.take<float>((size_t) ws.second);
    c.take<uint8_t>(kPfWorkspace);
    c.take<uint8_t>(has_moe ? (size_t) Glm5Model::PrefillState::NG * Glm5Model::PrefillState::GE * gstride : 0);
    return c.off;
}

// the prestage slots a chunk of Tn tokens gets: T / 128 (16 .. the buffer's), unless STRATA_GLM_PRESTAGE_CARVE says
// otherwise (0: the whole buffer, as before) - the rest of the buffer stays with the pool's experts; in bytes
static size_t prestage_carve(const Glm5Model::PrefillState* S, int Tn) {
    static const long long carve_env = [] { const char* v = getenv("STRATA_GLM_PRESTAGE_CARVE"); return v ? std::atoll(v) : -1LL; }();
    if (!S->pbuf_bytes || Tn < kPreMinT || S->gstride == 0) return 0;
    const size_t all = S->pbuf_bytes / S->gstride;
    size_t slots = carve_env == 0 ? all : carve_env > 0 ? (size_t) carve_env : std::max<size_t>(16, (size_t) Tn / 128);
    slots = std::min(slots, all);
    return slots * S->gstride;
}

// the prompt path's device buffers for chunks of T tokens, carved from the start of the lendable region; returns the
// bytes that layout uses (a short prompt borrows - and evicts - only that much of the pool's tail)
size_t Glm5Model::prefill_carve(int Tn) {
    PrefillState* S = pf_;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const size_t T = (size_t) Tn, E = (size_t) g.n_embd;
    S->sub = mixer_sub(T, g, S->has_kda, S->has_dsa, S->has_dense, S->has_moe, S->max_pools, S->sub_env);
    const auto [pers, uni] = prefill_bytes_for(T);
    Carve c{S->region};
    // (the dense tier: the buffers its layout gives the layers' dense rows - dt_place - are carved there)
    Carve cd[kDtSegs];
    for (int k = 0; k < kDtSegs; ++k) cd[k].base = S->dt_on ? dt_seg_base(dt_, k) : nullptr;
    const auto at = [&](int bit) -> Carve& { return S->dt_on && (S->dt_place & bit) ? cd[dt_loc(S->dt_place, bit)] : c; };
    if (F->nv_guard > 0) c.take<uint8_t>(F->nv_guard);   // (NVFP4: the region starts with a guard - nv_zero_staging)
    // (the dense tier may put the per-layer scratch apart from the rows kept across a layer)
    const bool uni_apart = S->dt_on && dt_loc(S->dt_place, kDtAct) != dt_loc(S->dt_place, kDtUni);
    S->arena = at(kDtAct).take<uint8_t>(uni_apart ? pers : pers + uni);
    uint8_t* uni_at = uni_apart ? at(kDtUni).take<uint8_t>(uni) : nullptr;
    S->w16 = at(kDtFix).take<uint16_t>((size_t) S->w16_elems);
    S->wc = S->wc_elems > 0 ? at(kDtFix).take<uint16_t>((size_t) S->wc_elems) : nullptr;
    S->w32 = at(kDtFix).take<float>((size_t) S->w32_elems);
    S->ws = at(kDtFix).take<uint8_t>(S->ws_bytes);
    S->gbuf = S->gbuf_bytes ? at(kDtFix).take<uint8_t>(S->gbuf_bytes) : nullptr;
    S->pbuf_carved = prestage_carve(S, Tn);
    S->pbuf = S->pbuf_carved ? at(kDtPre).take<uint8_t>(S->pbuf_carved + F->nv_guard) : nullptr;   // (a short prompt: none)
    // (the dense tier's chunk longer than the image flags' and token ids' allocations: theirs carved too)
    if (S->dt_on && Tn > S->T) {
        if (S->dt_img_save == nullptr) S->dt_img_save = S->img_d;
        if (S->dt_toks_save == nullptr) S->dt_toks_save = S->toks_d;
        if (S->dt_img_save != nullptr) S->img_d = at(kDtRows).take<unsigned char>(T);
        if (S->dt_toks_save != nullptr) S->toks_d = at(kDtRows).take<int>(T);
    }
    // (NVFP4: the guards and the staging slots are zeroed in prefill_lend, once the tail's experts left - here the
    // region still holds them)
    Carve a{S->arena};
    S->R = a.take<float>(T * 4 * E);
    S->x = a.take<float>(T * E);
    S->x16 = a.take<uint16_t>(T * E);
    S->mixer = a.take<float>(T * E);
    S->ffn = a.take<float>(T * E);
    S->pre = a.take<float>(T * 4);
    S->post = a.take<float>(T * 4);
    S->pre2 = a.take<float>(T * 4);
    S->onehot = a.take<float>(T * 4);
    S->comb = a.take<float>(T * 16);
    S->ss = a.take<float>(T);
    S->mix = a.take<float>(T * 24);
    S->iota = a.take<int>(T * (size_t) g.n_exp_used + (size_t) mmq::ids_pad(T));
    S->v41_rows = prefill_v41_row() ? a.take<uint8_t>(T * prefill_v41_row()) : nullptr;
    S->hy4_keep = g.is_hy4() ? a.take<uint8_t>(hy4_prompt_bytes(T).first)
                  : g.ink    ? a.take<uint8_t>(ink_prompt_bytes(T).first)   // (inkling: its residual rows)
                             : nullptr;
    S->uni = uni_at != nullptr ? uni_at : S->arena + a.off;
    S->uni_bytes = uni;
    cublasSetWorkspace(S->blas, S->ws, S->ws_bytes);
    S->T_bound = Tn;
    S->need = c.off;
    S->carved = c.off;
    for (int k = 0; k < kDtSegs; ++k) S->dt_used[k] = cd[k].off;
    return c.off;
}

// NVFP4 models: the carved region's guard and staging slots start zeroed (kNvGuard: the slot before the region
// over-reads into its first bytes, each staging region ends in its guard).  Only once the region is the prompt's: the
// carve used to zero them on the compute stream BEFORE the lending's copies (lend_slots, the same stream) moved the
// tail's experts out, so every expert that sat under the guard, the group buffers or the prestage slots went to the
// RAM tier (or to a main slot) as zeros - a VRAM-capped NVFP4 model's prompts and the decode after them then read
// zeroed experts (Inkling 2 Mini UD-Q4_K_XL at 12 GB: KL 0.026 against 0.0056 with every expert in VRAM)
static void nv_zero_staging(const Glm5Model::PrefillState* S, size_t guard, cudaStream_t s) {
    if (guard == 0 || S->region == nullptr) return;
    cudaMemsetAsync(S->region, 0, guard, s);
    if (S->gbuf) cudaMemsetAsync(S->gbuf, 0, S->gbuf_bytes, s);
    if (S->pbuf) cudaMemsetAsync(S->pbuf, 0, S->pbuf_carved + guard, s);
}

// The pool's tail -> the prompt path: every lendable slot's expert leaves VRAM (it is only on disk until the decode
// fetches it again), a spare there leaves the spare table, and the device tables learn it before any prompt work.
bool Glm5Model::prefill_lend(std::string& err) {
    FastState* F = fast_;
    PrefillState* S = pf_;
    if (F == nullptr || S == nullptr) return true;
    cudaSetDevice(dev_);
    if (S->lent) {   // (already the prompt's: no expert under the carve)
        nv_zero_staging(S, F->nv_guard, F->cs);
        return true;
    }
    q35d_evict(S->carved);   // (the dense qwen35's loaned layers in the scratch this prompt takes leave first)
    const uint64_t moved0 = S->moved, dropped0 = S->dropped, shadow0 = F->shadow_used;
    if (!S->own && !lend_tail(S->need, S->moved, S->dropped, err)) return false;
    static const bool verbose = getenv("STRATA_GLM_PREFILL_VERBOSE") != nullptr;
    if (verbose) {
        std::fprintf(stderr, "glm prefill: CUDA%d lends %.0f MB of the expert pool for %d tokens: %llu experts leave "
                             "VRAM (%llu of them moved over colder ones)\n", dev_, S->need / 1048576.0, S->T_bound,
                     (unsigned long long) (S->dropped - dropped0), (unsigned long long) (S->moved - moved0));
        if (F->shadow_on)
            std::fprintf(stderr, "glm prefill: CUDA%d %llu of the experts that left had their bytes in a free RAM slot "
                                 "(a table edit, no copy; STRATA_GLM_LEND_SHADOW)\n", dev_,
                         (unsigned long long) (F->shadow_used - shadow0));
    }
    // the borrowed memory holds expert bytes: what the prompt path reads before writing is set up again
    nv_zero_staging(S, F->nv_guard, F->cs);
    // STRATA_GLM_PREFILL_POISON=1 (debug, issue #54): the carved region filled with 0xFF bytes (NaN floats, int -1)
    // once lent, so a buffer the prompt reads before writing shows as a non-finite route or output, not a small shift
    static const bool poison = [] { const char* v = getenv("STRATA_GLM_PREFILL_POISON"); return v != nullptr && std::atoi(v) != 0; }();
    if (poison && S->region != nullptr && F->nv_guard == 0) cudaMemsetAsync(S->region, 0xFF, S->carved, F->cs);
    mmq::iota(S->iota, (int64_t) S->T_bound * g_.n_exp_used + mmq::ids_pad(S->T_bound), F->cs);
    for (int b = 0; b < PrefillState::NG; ++b) cudaEventRecord(S->ev_free[b], F->cs);
    if (S->ev_pfree) cudaEventRecord(S->ev_pfree, F->cs);
    S->pre_layer = -1;
    if (!glmfast::cuda_ok(cudaStreamSynchronize(F->cs), "glm prefill lend", err)) return false;
    S->lent = true;
    return true;
}

// The on-demand vision encoder (serve VLEND): the whole tail is emptied the same way and its memory freed, so the
// encoder's process can allocate it; the prompt path waits (token by token) until vision_reclaim gives it back.
bool Glm5Model::vision_lend(size_t& bytes, std::string& err) {
    FastState* F = fast_;
    bytes = 0;
    if (F == nullptr || !vis_lend_ok_) {
        err = "this engine has no pool tail to lend to the vision encoder";
        return false;
    }
    if (vis_lent_) {
        bytes = F->xpool_bytes;
        return true;
    }
    cudaSetDevice(dev_);
    uint64_t moved = 0, dropped = 0;
    if (!lend_tail(F->xpool_bytes, moved, dropped, err)) return false;
    cudaFree(F->xpool);
    F->xpool = nullptr;
    for (auto& P : F->lp) P.xbase = nullptr;
    vis_lent_ = true;
    bytes = F->xpool_bytes;
    std::fprintf(stderr, "glm fast: CUDA%d %.2f GB lent to the vision encoder (%llu experts moved to colder slots, "
                         "%llu dropped)\n", dev_, (double) bytes / 1073741824.0, (unsigned long long) moved,
                 (unsigned long long) (dropped - moved));
    return true;
}

size_t Glm5Model::vision_lend_bytes() const { return fast_ != nullptr && vis_lend_ok_ ? fast_->xpool_bytes : 0; }

// ... and back once the encoder has ended: the tail is allocated again (false while the memory is still taken) and
// its slots are free - the decode's misses refill them
bool Glm5Model::vision_reclaim(std::string& err) {
    FastState* F = fast_;
    if (F == nullptr || !vis_lent_) return true;
    cudaSetDevice(dev_);
    if (cudaMalloc(&F->xpool, F->xpool_bytes + F->nv_guard) != cudaSuccess) {
        cudaGetLastError();
        F->xpool = nullptr;
        err = "the pool's tail is not free yet";
        return false;
    }
    if (F->nv_guard > 0) strata::clear_now(F->xpool, 0, F->xpool_bytes + F->nv_guard);   // (NVFP4: see kNvGuard)
    uint8_t* b = F->xpool;
    for (int il = l0_; il < lt_; ++il) {
        if (!F->has_tier(il)) continue;
        auto& P = F->lp[(size_t) il];
        P.xbase = b;
        b += (size_t) (P.n - P.n_main) * P.stride;
    }
    if (pf_ != nullptr && !prefill_bind(F->xpool, F->xpool_bytes, err)) return false;
    {
        std::lock_guard<std::mutex> lk(F->mu);
        for (int il = l0_; il < lt_; ++il) {
            auto& P = F->lp[(size_t) il];
            for (int s = P.n_main; s < P.n; ++s)
                if (P.st[(size_t) s] == FastState::kLent) P.st[(size_t) s] = FastState::kFree;
        }
    }
    vis_lent_ = false;
    std::fprintf(stderr, "glm fast: CUDA%d the vision encoder's %.2f GB are back in the expert pool\n", dev_,
                 (double) F->xpool_bytes / 1073741824.0);
    return true;
}

// The tail's slots below xpool + limit leave the decode: a resident expert takes the slot of a colder main-slot
// resident (a device copy) or goes; a spare there leaves the spare table; the slots are kLent after this.
bool Glm5Model::lend_tail(size_t limit, uint64_t& moved, uint64_t& dropped, std::string& err) {
    FastState* F = fast_;
    const auto take = [&](int il, int s) {
        const auto& P = F->lp[(size_t) il];
        return s >= P.n_main && s < P.n && P.slot_ptr(s) < F->xpool + limit;
    };
    return lend_slots(take, FastState::kLent, moved, dropped, err);
}

// ... any slots: those take(il, s) picks (the tail's, or elastic KV's main-slot ranks), left in `state`; the colder
// residents and the free slots they move to are the main slots it does not pick
bool Glm5Model::lend_slots(const std::function<bool(int, int)>& take, char state, uint64_t& moved, uint64_t& dropped,
                           std::string& err) {
    FastState* F = fast_;
    // background moves in flight land first and no new ones start (fast_boundary step 5): a slot with a copy on its
    // way would otherwise be lent under it
    F->bg_hold = true;
    F->bg_drain(nullptr, SIZE_MAX);   // the paced promotions' remaining pieces go now
    if (F->copy2 != nullptr) F->bg_drain(nullptr, SIZE_MAX, 3, F->copy2);   // (those begun there: STRATA_GLM_BG_LANE)
    // Retire metadata as well as DMA. With the hold set, the boundary cannot start replacement moves.
    if (!glmfast::cuda_ok(cudaStreamSynchronize(F->copy), "glm lending copies", err) ||
        (F->copy2 != nullptr && !glmfast::cuda_ok(cudaStreamSynchronize(F->copy2), "glm lending copies", err)) ||
        !fast_boundary(err))
        return false;
    if (!F->bg.empty() || !F->draining.empty()) {
        err = "glm lending: tier moves were not retired";
        return false;
    }
    const int NE = g_.n_expert;
    {
        std::lock_guard<std::mutex> lk(F->mu);
        int nu = 0;
        bool ok = true;
        // the boundary's current pinned set (its last flush's DMA may still be in flight: wait for its event)
        const int ub = F->upd_buf;
        int* kh = F->upd_key_h[ub];
        unsigned long long* vh = F->upd_val_h[ub];
        ok = glmfast::cuda_ok(cudaEventSynchronize(F->upd_ev[ub]), "glm lending set reuse", err);
        const auto flush = [&]() {
            if (nu == 0 || !ok) return;
            ok = glmfast::cuda_ok(cudaMemcpyAsync(F->upd_key_d[ub], kh, (size_t) nu * sizeof(int),
                                                  cudaMemcpyHostToDevice, F->cs), "glm lending keys", err) &&
                 glmfast::cuda_ok(cudaMemcpyAsync(F->upd_val_d[ub], vh,
                                                  (size_t) nu * sizeof(unsigned long long), cudaMemcpyHostToDevice,
                                                  F->cs), "glm lending values", err);
            if (ok) {
                gf::tab_update(F->tab, F->upd_key_d[ub], F->upd_val_d[ub], nu, F->cs);
                ok = glmfast::cuda_ok(cudaGetLastError(), "glm lending table update", err);
            }
            const cudaError_t e = cudaStreamSynchronize(F->cs);   // pinned sources may now be reused
            if (ok) ok = glmfast::cuda_ok(e, "glm lending table sync", err);
            nu = 0;
        };
        // (every key is edited at most once here, so a batch never carries two values for one key)
        const auto upd = [&](size_t k, unsigned long long v) {
            if (!ok) return;
            if (nu == FastState::kMaxUpd) flush();
            if (!ok) return;
            kh[nu] = (int) k;
            vh[nu] = v;
            ++nu;
        };
        // STRATA_GLM_LEND_DROP=1: drop the lent slots' experts as before (instead of moving them, below)
        static const bool lend_drop = getenv("STRATA_GLM_LEND_DROP") != nullptr;
        // an expert that leaves VRAM here goes to the RAM tier when it has room (a free slot, else a colder entry):
        // the decode after the prompt then finds it in RAM, not on disk (with the experts all in VRAM - a split
        // across many GPUs - the RAM tier holds little else, and every lent expert was a ~20 ms disk read back)
        std::vector<char> parked;   // (keys parked by this lending: never its victims - one table edit per key)
        static const bool shadow_check = [] { const char* v = getenv("STRATA_GLM_LEND_SHADOW_CHECK"); return v != nullptr && std::atoi(v) != 0; }();
        std::vector<uint8_t> chk;
        const auto park = [&](int il, int s, int key) -> bool {
            if (lend_drop || F->layer_rc[(size_t) il] < 0) return false;
            if (parked.empty()) parked.assign(F->cnt.size(), 0);
            auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
            // THE SHADOW (STRATA_GLM_LEND_SHADOW): a free RAM slot still holds this expert's bytes (FastState::
            // shadow_ok) - it is the expert's RAM copy from here, with no copy over the link
            if (F->ram_of[(size_t) key] < 0 && F->shadow_ok(R, key)) {
                const int rs = F->shadow_of[(size_t) key];
                bool same = true;
                if (shadow_check) {   // (debug: the VRAM slot's bytes against the shadow's)
                    if (chk.size() < F->L[(size_t) il].blob) chk.resize(F->L[(size_t) il].blob);
                    same = cudaMemcpyAsync(chk.data(), F->lp[(size_t) il].slot_ptr(s), F->L[(size_t) il].blob,
                                           cudaMemcpyDeviceToHost, F->cs) == cudaSuccess &&
                           cudaStreamSynchronize(F->cs) == cudaSuccess &&
                           std::memcmp(chk.data(), R.base + (size_t) rs * R.stride, F->L[(size_t) il].blob) == 0;
                    if (!same) {
                        ++F->shadow_bad;
                        std::fprintf(stderr, "glm lending: SHADOW MISMATCH layer %d expert %d (RAM slot %d)\n", il,
                                     key % NE, rs);
                    }
                }
                F->shadow_of[(size_t) key] = -1;
                if (same) {
                    R.key[(size_t) rs] = key;
                    R.tick[(size_t) rs] = F->clock;
                    R.st[(size_t) rs] = FastState::kRHold;
                    F->ram_of[(size_t) key] = rs;
                    parked[(size_t) key] = 1;
                    upd(F->rtab_key((size_t) key), (unsigned long long) (R.base + (size_t) rs * R.stride));
                    ++F->diag_lend_park;
                    ++F->shadow_used;
                    return true;
                }
                R.key[(size_t) rs] = -1;
            }
            // (a free slot without a shadow first: the shadows are the experts this lending takes next)
            int rs = -1;
            if (F->shadow_on)
                for (int s2 = 0; s2 < R.n && rs < 0; ++s2)
                    if (R.st[(size_t) s2] == FastState::kRFree && !F->shadow_live(R, s2)) rs = s2;
            for (int s2 = 0; s2 < R.n && rs < 0; ++s2)
                if (R.st[(size_t) s2] == FastState::kRFree) rs = s2;
            if (F->shadow_on) ++F->shadow_copied;
            if (rs < 0) {
                uint32_t bc = F->cnt[(size_t) key];
                for (int s2 = 0; s2 < R.n; ++s2)
                    if (R.st[(size_t) s2] == FastState::kRHold && !parked[(size_t) R.key[(size_t) s2]] &&
                        F->cnt[(size_t) R.key[(size_t) s2]] < bc) {
                        bc = F->cnt[(size_t) R.key[(size_t) s2]];
                        rs = s2;
                    }
                if (rs < 0) return false;
                const int old = R.key[(size_t) rs];
                upd(F->rtab_key((size_t) old), 0ull);
                F->ram_of[(size_t) old] = -1;
                F->left[(size_t) old] = 2;
            }
            // on the compute stream: the prompt's work behind it cannot overwrite the slot before the copy read it
            if (!glmfast::cuda_ok(cudaMemcpyAsync(R.base + (size_t) rs * R.stride,
                                                   F->lp[(size_t) il].slot_ptr(s), F->L[(size_t) il].blob,
                                                   cudaMemcpyDeviceToHost, F->cs), "glm lending park", err)) {
                ok = false;
                return false;
            }
            R.key[(size_t) rs] = key;
            R.tick[(size_t) rs] = F->clock;
            R.st[(size_t) rs] = FastState::kRHold;
            F->ram_of[(size_t) key] = rs;
            parked[(size_t) key] = 1;
            upd(F->rtab_key((size_t) key), (unsigned long long) (R.base + (size_t) rs * R.stride));
            ++F->diag_lend_park;
            return true;
        };
        const auto shadowed = [&](int il, int key) {
            return F->shadow_on && !lend_drop && F->layer_rc[(size_t) il] >= 0 && F->ram_of[(size_t) key] < 0 &&
                   F->shadow_ok(F->rc[(size_t) F->layer_rc[(size_t) il]], key);
        };
        for (int il = l0_; il < lt_; ++il) {
            if (!F->has_tier(il)) continue;
            auto& P = F->lp[(size_t) il];
            // the layer's main-slot residents, coldest first: a lent slot's expert moves over the coldest one that is
            // colder than it (a device copy) - the prompt costs the decode its coldest experts, not whichever sat in
            // the borrowed tail (a chat turn used to drop up to ~145 warm experts to disk)
            std::vector<std::pair<uint64_t, int>> cold;   // (count << 32 | recency rank, slot)
            if (!lend_drop)
                for (int s = 0; s < P.n_main; ++s)
                    if (P.st[(size_t) s] == FastState::kResident && P.key[(size_t) s] >= 0 && !take(il, s))
                        cold.push_back({(uint64_t) F->cnt[(size_t) il * NE + P.key[(size_t) s]], s});
            std::sort(cold.begin(), cold.end(), [&](const auto& a, const auto& b) {
                return a.first != b.first ? a.first < b.first : P.tick[(size_t) a.second] < P.tick[(size_t) b.second];
            });
            // free main slots first (a card that holds every expert has them): the lent expert moves there and
            // nothing leaves VRAM
            std::vector<int> freem;
            if (!lend_drop)
                for (int s = P.n_main - 1; s >= 0; --s)
                    if (P.st[(size_t) s] == FastState::kFree && !take(il, s)) freem.push_back(s);
            size_t ci = 0;
            for (int s = 0; s < P.n; ++s) {
                // a slot past the bytes this lending uses (a prompt's layout) stays with the decode
                if (!take(il, s)) continue;
                char& st = P.st[(size_t) s];
                if (st == FastState::kResident && P.key[(size_t) s] >= 0) {
                    const int key = il * NE + P.key[(size_t) s];
                    bool kept = false;   // (moved to a free main slot: nothing left VRAM)
                    if (!freem.empty()) {
                        kept = true;
                        const int v = freem.back();
                        freem.pop_back();
                        if (!ok || !glmfast::cuda_ok(cudaMemcpyAsync(P.slot_ptr(v), P.slot_ptr(s),
                                                                     F->L[(size_t) il].blob, cudaMemcpyDeviceToDevice,
                                                                     F->cs), "glm lending move", err))
                            return false;
                        upd(F->tab_key((size_t) key), (unsigned long long) P.slot_ptr(v));
                        F->slot_of[(size_t) key] = v;
                        P.key[(size_t) v] = P.key[(size_t) s];
                        P.tick[(size_t) v] = P.tick[(size_t) s];
                        P.st[(size_t) v] = FastState::kResident;
                        ++moved;
                    } else if (ci < cold.size() && cold[ci].first < (uint64_t) F->cnt[(size_t) key] &&
                               !(shadowed(il, key) && !shadowed(il, il * NE + P.key[(size_t) cold[ci].second]))) {
                        // (STRATA_GLM_LEND_SHADOW: not when this expert's bytes lie in a free RAM slot and the colder
                        // one's do not - the move would cost the colder one's copy over the link; this expert goes to
                        // the RAM tier by a table edit instead, and the refill after the prompt, which promotes the
                        // RAM tier's hottest into the tail's free slots, brings it back)
                        const int v = cold[ci++].second;   // the coldest: it goes, this expert takes its slot
                        const int vkey = il * NE + P.key[(size_t) v];
                        const bool parked = park(il, v, vkey);   // (read before the copy below overwrites the slot)
                        if (!ok || !glmfast::cuda_ok(cudaMemcpyAsync(P.slot_ptr(v), P.slot_ptr(s),
                                                                     F->L[(size_t) il].blob, cudaMemcpyDeviceToDevice,
                                                                     F->cs), "glm lending relocation", err))
                            return false;
                        upd(F->tab_key((size_t) vkey), 0ull);
                        F->slot_of[(size_t) vkey] = -1;
                        if (!parked) F->left[(size_t) vkey] = 3;
                        upd(F->tab_key((size_t) key), (unsigned long long) P.slot_ptr(v));
                        F->slot_of[(size_t) key] = v;
                        P.key[(size_t) v] = P.key[(size_t) s];
                        P.tick[(size_t) v] = P.tick[(size_t) s];
                        ++moved;
                    } else {
                        upd(F->tab_key((size_t) key), 0ull);
                        F->slot_of[(size_t) key] = -1;
                        if (!park(il, s, key)) F->left[(size_t) key] = 3;
                        if (!ok) return false;
                    }
                    if (!kept) {
                        ++dropped;
                        ++F->diag_lend;
                    }
                } else if (st == FastState::kSpare) {
                    for (int j = 0; j < gf::kSpares; ++j)
                        if (P.spare[j] == s) {
                            P.spare[j] = -1;
                            upd(F->spare_key(il, j), 0ull);
                        }
                }
                P.key[(size_t) s] = -1;
                st = state;
            }
        }
        flush();
        if (!ok) return false;
    }
    F->bg_hold = false;
    return true;
}

// ... and back: the slots are free again; the decode's boundaries hand them out as spares (misses refill them)
bool Glm5Model::prefill_return(std::string& err) {
    FastState* F = fast_;
    PrefillState* S = pf_;
    if (F == nullptr || S == nullptr || !S->lent) return true;
    cudaSetDevice(dev_);
    if (!glmfast::cuda_ok(cudaStreamSynchronize(F->cs), "glm return compute", err) ||
        !glmfast::cuda_ok(cudaStreamSynchronize(F->copy), "glm return copies", err)) return false;
    std::lock_guard<std::mutex> lk(F->mu);
    // the seed's table edits (STRATA_GLM_SEED_TAIL): once its copies landed, before any decode route reads the tables
    if (!S->seed_upd.empty()) {
        if (!glmfast::cuda_ok(cudaStreamSynchronize(S->seed_s), "glm seed copies", err)) return false;
        const int ub = F->upd_buf;
        int* kh = F->upd_key_h[ub];
        unsigned long long* vh = F->upd_val_h[ub];
        if (!glmfast::cuda_ok(cudaEventSynchronize(F->upd_ev[ub]), "glm seed set reuse", err)) return false;
        for (size_t i0 = 0; i0 < S->seed_upd.size(); i0 += FastState::kMaxUpd) {
            const int nu = (int) std::min<size_t>(FastState::kMaxUpd, S->seed_upd.size() - i0);
            for (int i = 0; i < nu; ++i) {
                kh[i] = (int) S->seed_upd[i0 + (size_t) i].first;
                vh[i] = S->seed_upd[i0 + (size_t) i].second;
            }
            if (!glmfast::cuda_ok(cudaMemcpyAsync(F->upd_key_d[ub], kh, (size_t) nu * sizeof(int),
                                                  cudaMemcpyHostToDevice, F->cs), "glm seed keys", err) ||
                !glmfast::cuda_ok(cudaMemcpyAsync(F->upd_val_d[ub], vh, (size_t) nu * sizeof(unsigned long long),
                                                  cudaMemcpyHostToDevice, F->cs), "glm seed values", err))
                return false;
            gf::tab_update(F->tab, F->upd_key_d[ub], F->upd_val_d[ub], nu, F->cs);
            if (!glmfast::cuda_ok(cudaGetLastError(), "glm seed table update", err) ||
                !glmfast::cuda_ok(cudaStreamSynchronize(F->cs), "glm seed table sync", err))
                return false;
        }
        S->seed_upd.clear();
    }
    if (S->seeded > 0 && getenv("STRATA_GLM_PREFILL_VERBOSE") != nullptr)
        std::fprintf(stderr, "glm prefill: CUDA%d seeded %llu experts in %llu layers from the last chunk's rows\n", dev_,
                     (unsigned long long) S->seeded, (unsigned long long) S->seed_layers);
    S->seeded = S->seed_layers = 0;
    for (int il = l0_; il < lt_; ++il) {
        auto& P = F->lp[(size_t) il];
        for (int s = P.n_main; s < P.n; ++s)
            if (P.st[(size_t) s] == FastState::kLent) P.st[(size_t) s] = FastState::kFree;
    }
    S->lent = false;
    return q35d_restore(err);
}

// ---- the dense tier (DenseTier above)
// STRATA_GLM_PREFILL_DENSE_TIER_CHECK=1: every row byte checked against its mapping at the start, and the layers' rows
// checked against their host bytes after each prompt's write-back
static bool dt_full_check() {
    static const bool c = [] { const char* v = getenv("STRATA_GLM_PREFILL_DENSE_TIER_CHECK"); return v != nullptr && std::atoi(v) != 0; }();
    return c;
}

int Glm5Model::dt_mode() const {
    static const int m = [] {
        const char* v = getenv("STRATA_GLM_PREFILL_DENSE_TIER");
        return v != nullptr && v[0] != '\0' ? std::max(0, std::min(2, std::atoi(v))) : 0;
    }();
    return m;
}

// once, at the first prompt that may take it: the layers' span in the arena, each row's host bytes, the layers'
// pointers, the buffers and the worker.  false (err the reason): no tier for this session
bool Glm5Model::dt_prepare(std::string& err) {
    FastState* F = fast_;
    PrefillState* S = pf_;
    if (F == nullptr || S == nullptr) { err = "no prompt path"; return false; }
    // (the models whose prompt layers read every weight through FastState::Layer: deepseek41, deepseek4, glm5-next and
    // the qwen35moe family; hy4 and inkling keep theirs elsewhere, the dense qwen35 places its FFN itself; a split's
    // parts pipeline their chunks - not yet)
    const bool arch_ok = g_.dsv4() || ((g_.arch == 0 || g_.qwen35()) && g_.n_expert > 0 && !g_.loop && !g_.ink && !g_.q4x &&
                                                  !g_.laguna);
    if (!arch_ok) { err = "not this model (DeepSeek V4 / V4.1, GLM-5.3 / 5.4, Xing4.1 and the qwen35moe models only)"; return false; }
    if (split_next_ != nullptr || n_parts_ != 1 || l0_ != 0 || l1_ != g_.n_layers) { err = "one GPU only"; return false; }
    if (dt_exl3_) { err = "an EXL3 pack"; return false; }
    if (F->nv_guard > 0) { err = "NVFP4 rows (the staging guards)"; return false; }
    if (S->own) { err = "no expert pool"; return false; }
    if (dt_rows_.empty()) { err = "no record of the dense rows (not a pack load)"; return false; }
    cudaSetDevice(dev_);
    // the layers' rows in arena order: each layer's ranges (its rows with nothing else between them - one range when
    // they lie together, two in a tools/dense_overlay.py pack), and the stretches with nothing but layers' rows
    const int nl = g_.n_layers;
    const auto mine = [&](const DtRow* r) { return r->layer >= l0_ && r->layer < l1_; };
    const auto al = [](uint64_t v) { return (v + 255u) & ~(uint64_t) 255u; };
    std::vector<const DtRow*> ord;
    for (const DtRow& r : dt_rows_)
        if (r.bytes > 0) ord.push_back(&r);
    std::stable_sort(ord.begin(), ord.end(), [](const DtRow* x, const DtRow* y) { return x->off < y->off; });
    uint64_t s0 = UINT64_MAX, s1 = 0;
    for (const DtRow* r : ord)
        if (mine(r)) {
            s0 = std::min(s0, r->off);
            s1 = std::max(s1, r->off + r->bytes);
        }
    if (s1 == 0) { err = "no layer has dense rows in the arena"; return false; }
    auto D = std::make_unique<DenseTier>();
    D->dev = dev_;
    D->span = (uint8_t*) w_arena_ + s0;
    D->span_bytes = (size_t) (s1 - s0);
    D->L.resize((size_t) nl);
    {
        const DtRow* prev = nullptr;
        for (const DtRow* r : ord) {
            // (rows next to each other: only the arena's 256-byte alignment between them)
            const bool next = prev != nullptr && mine(prev) && r->off >= prev->off + prev->bytes &&
                              r->off <= al(prev->off + prev->bytes);
            if (mine(r)) {
                const uint64_t o = r->off - s0;
                auto& rg = D->L[(size_t) r->layer].rg;
                if (next && prev->layer == r->layer && !rg.empty()) rg.back().bytes = o + r->bytes - rg.back().off;
                else rg.push_back(DenseTier::Rg{o, r->bytes, 0});
                if (next) D->st.back().bytes = o + r->bytes - D->st.back().off;
                else D->st.push_back(DenseTier::Seg{o, r->bytes});
            }
            prev = r;
        }
    }
    uint64_t big = 0;
    size_t nrg = 0;
    for (int il = l0_; il < l1_; ++il) {
        auto& y = D->L[(size_t) il];
        if (y.rg.empty()) { err = "layer " + std::to_string(il) + " has no dense rows in the arena"; return false; }
        for (auto& r : y.rg) {
            r.at = y.bytes;
            y.bytes += al(r.bytes);
        }
        nrg += y.rg.size();
        big = std::max(big, y.bytes);
    }
    D->lbuf = (size_t) big;
    // the layer buffers at the end of the largest stretch (the last of equal ones); what the stretches keep besides,
    // the largest kDtSegs, is what the prompt path may take
    size_t bs = 0;
    for (size_t i = 1; i < D->st.size(); ++i)
        if (D->st[i].bytes >= D->st[bs].bytes) bs = i;
    if (D->st[bs].bytes < 2 * D->lbuf) { err = "the layers' rows are too few to lend"; return false; }
    uint64_t lend = 0;
    for (size_t i = 0; i < D->st.size(); ++i) {
        const DenseTier::Seg& t = D->st[i];
        const uint64_t n = (i == bs ? t.bytes - 2 * D->lbuf : t.bytes) & ~(uint64_t) 255;
        if (n > 0) D->seg.push_back(DenseTier::Seg{t.off, n});
        if (i == bs) {
            D->b0 = t.off + n;
            D->b1 = t.off + t.bytes;
        }
    }
    std::stable_sort(D->seg.begin(), D->seg.end(), [](const DenseTier::Seg& x, const DenseTier::Seg& y) { return x.bytes > y.bytes; });
    if (D->seg.size() > (size_t) kDtSegs) D->seg.resize((size_t) kDtSegs);
    for (const auto& t : D->seg) lend += t.bytes;
    if (lend < 2 * D->lbuf) { err = "the layers' rows are too few to lend"; return false; }
    D->buf[0] = D->span + D->b0;
    D->buf[1] = D->buf[0] + D->lbuf;
    // each row's bytes on the host: the shard mapping where the arena holds the GGUF's bytes, else a host copy
    size_t nb = 0;
    for (const DtRow& r : dt_rows_)
        if (r.layer >= l0_ && r.layer < l1_ &&
            !(r.shard >= 0 && (size_t) r.shard < pack_shards_.size() && pack_shards_[(size_t) r.shard].base != nullptr &&
              r.src + r.bytes <= pack_shards_[(size_t) r.shard].size))
            nb += (size_t) r.bytes;
    try {
        D->backup.resize(nb);
    } catch (...) {
        err = "no RAM for the converted rows' copy";
        return false;
    }
    const bool full_check = dt_full_check();
    std::vector<uint8_t> probe;
    size_t bat = 0;
    uint64_t mapped = 0;
    for (const DtRow& r : dt_rows_) {
        if (r.layer < l0_ || r.layer >= l1_ || r.bytes == 0) continue;
        DenseTier::Piece p;
        p.off = r.off - s0;
        p.bytes = r.bytes;
        const uint8_t* dev_row = (const uint8_t*) w_arena_ + r.off;
        if (r.shard >= 0 && (size_t) r.shard < pack_shards_.size() && pack_shards_[(size_t) r.shard].base != nullptr &&
            r.src + r.bytes <= pack_shards_[(size_t) r.shard].size) {
            p.src = pack_shards_[(size_t) r.shard].base + r.src;
            mapped += r.bytes;
            // the arena holds the mapping's bytes (a row some setup step changed in place would come back wrong): its
            // first and last 4 KB, or all of it with STRATA_GLM_PREFILL_DENSE_TIER_CHECK=1
            const size_t k = full_check ? (size_t) r.bytes : (size_t) std::min<uint64_t>(4096, r.bytes);
            for (int part = 0; part < (full_check ? 1 : 2); ++part) {
                const size_t o = part == 0 ? 0 : (size_t) r.bytes - k;
                probe.resize(k);
                if (cudaMemcpy(probe.data(), dev_row + o, k, cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cudaGetLastError();
                    err = "the arena's read back failed";
                    return false;
                }
                if (std::memcmp(probe.data(), p.src + o, k) != 0) {
                    err = "a layer " + std::to_string(r.layer) + " row in the arena differs from its mapping";
                    return false;
                }
            }
        } else {
            uint8_t* h = D->backup.data() + bat;
            if (cudaMemcpy(h, dev_row, (size_t) r.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaGetLastError();
                err = "the converted rows' copy failed";
                return false;
            }
            p.src = h;
            bat += (size_t) r.bytes;
        }
        D->pc.push_back(p);
    }
    std::sort(D->pc.begin(), D->pc.end(), [](const DenseTier::Piece& a, const DenseTier::Piece& b) { return a.off < b.off; });
    for (size_t i = 1; i < D->pc.size(); ++i)
        if (D->pc[i].off < D->pc[i - 1].off + D->pc[i - 1].bytes) { err = "rows overlap in the arena"; return false; }
    // the layers' pointers: none left in the layers' rows once moved (a field the visitor misses, or one into another
    // layer's rows, would read a prompt buffer) - and the fast state holds none into them itself
    const auto in_span = [&](uintptr_t v, uintptr_t a, uintptr_t b) { return v >= a && v < b; };
    const auto in_rows = [&](uintptr_t v) {
        for (const auto& t : D->st)
            if (in_span(v, (uintptr_t) (D->span + t.off), (uintptr_t) (D->span + t.off + t.bytes))) return true;
        return false;
    };
    for (int il = l0_; il < l1_; ++il) {
        auto& Ly = F->L[(size_t) il];
        auto& y = D->L[(size_t) il];
        DenseTier::fields(Ly, [&](auto& p) { y.orig.push_back((uintptr_t) p); });
        bool stray = false;
        // (moved to the other buffer than a pointer of the layer could already point into: buf[1] lies past them all
        // only when the layer is not the span's last - test both)
        for (int bb = 0; bb < 2 && !stray; ++bb) {
            D->point(Ly, il, bb);
            const unsigned char* raw = (const unsigned char*) &Ly;
            for (size_t o = 0; o + sizeof(uintptr_t) <= sizeof(Ly) && !stray; o += sizeof(uintptr_t)) {
                uintptr_t v;
                std::memcpy(&v, raw + o, sizeof v);
                if (in_rows(v) && !in_span(v, (uintptr_t) D->buf[bb], (uintptr_t) D->buf[bb] + y.bytes)) stray = true;
            }
            D->point(Ly, il, -1);
        }
        if (stray) {
            err = "a layer " + std::to_string(il) + " pointer the tier does not move";
            return false;
        }
    }
    {
        const unsigned char* raw = (const unsigned char*) F;
        for (size_t o = 0; o + sizeof(uintptr_t) <= sizeof(FastState); o += sizeof(uintptr_t)) {
            uintptr_t v;
            std::memcpy(&v, raw + o, sizeof v);
            if (in_rows(v)) {
                err = "the fast state points into the layers' rows";
                return false;
            }
        }
    }
    bool ok = cudaStreamCreateWithFlags(&D->cs, cudaStreamNonBlocking) == cudaSuccess;
    for (int b = 0; b < 2 && ok; ++b)
        ok = cudaEventCreateWithFlags(&D->ev_ready[b], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&D->ev_free[b], cudaEventDisableTiming) == cudaSuccess;
    for (int b = 0; b < DenseTier::NB && ok; ++b)
        ok = cudaEventCreateWithFlags(&D->ev_b[b], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventRecord(D->ev_b[b], D->cs) == cudaSuccess;
    if (ok) ok = cudaHostAlloc((void**) &D->bounce, DenseTier::NB * DenseTier::kSlice, cudaHostAllocDefault) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        err = "its stream, events or pinned ring did not allocate";
        DenseTier* d = D.release();
        dt_ = d;
        dt_destroy();
        return false;
    }
    DenseTier* d = D.release();
    d->th = std::thread([d] { d->loop(); });
    dt_ = d;
    const double G = 1073741824.0;
    uint64_t rows = 0;
    for (const auto& t : d->st) rows += t.bytes;
    // (a layer whose rows lie in two or more places: how many ranges and stretches)
    std::string where;
    if (nrg > (size_t) (l1_ - l0_) || d->st.size() > 1) {
        char t[64];
        std::snprintf(t, sizeof t, ", %zu ranges in %zu stretches (lent", nrg, d->st.size());
        where = t;
        for (size_t k = 0; k < d->seg.size(); ++k) {
            std::snprintf(t, sizeof t, "%s%.2f", k ? " + " : " ", (double) d->seg[k].bytes / G);
            where += t;
        }
        where += " GB)";
    }
    std::fprintf(stderr, "glm prefill: CUDA%d dense tier (STRATA_GLM_PREFILL_DENSE_TIER=%d): layers %d-%d's rows %.2f GB "
                         "(%.2f GB from the mapping, %.2f GB host copy), %.2f GB lendable, layer buffers 2 x %.0f MB%s\n",
                 dev_, dt_mode(), l0_, l1_ - 1, (double) rows / G, (double) mapped / G,
                 (double) d->backup.size() / G, (double) lend / G, (double) d->lbuf / 1048576.0, where.c_str());
    return true;
}

// the layout of a chunk of T tokens with the dense tier: the buffers into the pool's tail or the dense rows' region,
// the placement that lends the fewest experts (place: PrefillState::dt_place's bits).  The tail lends what the plain
// layout may (its bytes, at most the lend cap's), the dense rows their region
bool Glm5Model::dt_fits(int T, int& place) const {
    const PrefillState* S = pf_;
    const DenseTier* D = dt_;
    if (S == nullptr || D == nullptr || T <= 0) return false;
    const auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const auto pu = prefill_bytes_for((size_t) T);
    // (in the order of the bits: the kept rows, the weight scratch and staging, the prestage slots, the longer chunk's
    // image flags / token ids, the per-layer scratch; the kept rows and the scratch together where they share a side)
    size_t sz[5];
    sz[0] = al(pu.first);
    sz[1] = al((size_t) S->w16_elems * 2) + al((size_t) S->wc_elems * 2) + al((size_t) S->w32_elems * 4) + al(S->ws_bytes) +
            (S->gbuf_bytes ? al(S->gbuf_bytes) : 0);
    sz[2] = al(prestage_carve(S, T));
    sz[3] = T > S->T ? (S->img_d != nullptr || S->dt_img_save != nullptr ? al((size_t) T) : 0) +
                           (S->toks_d != nullptr || S->dt_toks_save != nullptr ? al((size_t) T * sizeof(int)) : 0)
                     : 0;
    sz[4] = al(pu.second);
    const size_t cap_e = std::min(S->region_bytes, std::max(S->lend_max, S->borrow_bytes));
    const int ns = (int) std::min<size_t>(D->seg.size(), kDtSegs);
    int best = -1;
    size_t best_e = SIZE_MAX, best_d0 = SIZE_MAX;
    for (int pl = 0; pl < 32; ++pl) {
        // (the dense side's groups over the segments: every combination - one when the rows lie together)
        int gi[5], ng = 0, combos = 1;
        for (int i = 0; i < 5; ++i)
            if (pl & (1 << i)) {
                gi[ng++] = i;
                combos *= ns;
            }
        for (int c = 0; c < combos; ++c) {
            int code = pl;
            for (int j = 0, x = c; j < ng; ++j, x /= ns) code |= (x % ns) << (8 + 2 * gi[j]);
            size_t e = 0, d[kDtSegs] = {};
            for (int i = 0; i < 5; ++i) {
                const int k = dt_loc(code, 1 << i);
                (k < 0 ? e : d[k]) += sz[i];
            }
            if (const int k = dt_loc(code, kDtAct); k == dt_loc(code, kDtUni))   // (one carve: no alignment between them)
                (k < 0 ? e : d[k]) -= sz[0] + sz[4] - al(pu.first + pu.second);
            bool fit = e + 256 <= cap_e;
            for (int k = 0; k < ns && fit; ++k) fit = d[k] <= D->seg[(size_t) k].bytes;
            // (as few of the tail's bytes as may be; of equal ones, the least of the largest segment - the smaller
            // segments take what they can hold)
            if (fit && (e < best_e || (e == best_e && ns > 1 && d[0] < best_d0))) {
                best_e = e;
                best_d0 = d[0];
                best = code;
            }
        }
    }
    if (best < 0) return false;
    place = best;
    return true;
}

// the longest chunk (256-token grid, up to --prefill auto's limit) the tier lays out; 0: none longer than the plain one
int Glm5Model::dt_chunk() {
    PrefillState* S = pf_;
    if (S == nullptr || dt_ == nullptr) return 0;
    if (S->dt_T >= 0) return S->dt_T;
    S->dt_T = 0;
    if (S->mode.rfind("auto", 0) != 0) return 0;   // (--prefill N: the operator's chunk)
    int lo = S->T / 256 + 1, hi = (int) (kPromptChunkMax / 256), best = 0, pl = 0;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (dt_fits(mid * 256, pl)) {
            best = mid * 256;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    S->dt_T = best > S->T ? best : 0;
    if (S->dt_T > 0)
        std::fprintf(stderr, "glm prefill: CUDA%d dense tier: prompts longer than %d tokens run in chunks of %d\n", dev_,
                     S->T, S->dt_T);
    else
        std::fprintf(stderr, "glm prefill: CUDA%d dense tier: no chunk longer than %d fits - prompts as before\n", dev_,
                     S->T);
    return S->dt_T;
}

// prefill_half, before layer il runs (nothing of it enqueued yet): its rows in a layer buffer and its pointers there;
// il_next (>= 0): the next layer to run, whose rows the worker brings into the other buffer meanwhile
bool Glm5Model::dt_layer(int il, int il_next, std::string& err) {
    PrefillState* S = pf_;
    DenseTier* D = dt_;
    FastState* F = fast_;
    if (S == nullptr || D == nullptr || !S->dt_on) return true;
    static const bool sync_env = [] { const char* v = getenv("STRATA_GLM_PREFILL_DENSE_TIER_SYNC"); return v != nullptr && std::atoi(v) != 0; }();
    // the layer before has all its work enqueued: its buffer is free once that ran
    if (D->cur >= 0 && !glmfast::cuda_ok(cudaEventRecord(D->ev_free[D->cur], F->cs), "glm dense tier: free", err)) return false;
    const auto stage = [&](int l, int b) -> bool {
        if (D->held[b] >= 0 && D->held[b] != l) D->point(F->L[(size_t) D->held[b]], D->held[b], -1);
        D->held[b] = l;
        DenseTier::Job j;
        for (const auto& r : D->L[(size_t) l].rg) {
            j.part.push_back(DenseTier::Part{r.off, r.bytes, D->buf[b] + r.at});
            D->load_bytes += r.bytes;
        }
        j.wait_b = b;
        j.ready_b = b;
        ++D->loads;
        return D->submit(j, err);
    };
    int b = D->held[0] == il ? 0 : D->held[1] == il ? 1 : -1;
    if (b < 0) {
        b = D->cur == 0 ? 1 : 0;
        if (!stage(il, b)) return false;
    }
    if (!D->wait(err)) return false;   // (its copies issued, ev_ready[b] recorded)
    if (!glmfast::cuda_ok(cudaStreamWaitEvent(F->cs, D->ev_ready[b], 0), "glm dense tier: ready", err)) return false;
    if (sync_env && (!glmfast::cuda_ok(cudaStreamSynchronize(D->cs), "glm dense tier: copies", err) ||
                     !glmfast::cuda_ok(cudaStreamSynchronize(F->cs), "glm dense tier: compute", err)))
        return false;
    D->point(F->L[(size_t) il], il, b);
    D->cur = b;
    if (il_next >= 0 && il_next != il && D->held[1 - b] != il_next && !stage(il_next, 1 - b)) return false;
    return true;
}

// after the prompt (whatever its end): the worker idle, every layer's pointers as load set them, the image flags' and
// token ids' allocations back, and the span's bytes the prompt took - its region's carved part and the two layer
// buffers - written back from the host on the copy stream, waited for (the decode reads them next)
bool Glm5Model::dt_restore(std::string& err) {
    PrefillState* S = pf_;
    DenseTier* D = dt_;
    FastState* F = fast_;
    if (S == nullptr || D == nullptr || !D->dirty) {
        if (S != nullptr) S->dt_on = false;
        return true;
    }
    cudaSetDevice(dev_);
    const auto t0 = std::chrono::steady_clock::now();
    std::string werr;
    bool ok = D->wait(werr);
    ok = glmfast::cuda_ok(cudaStreamSynchronize(F->cs), "glm dense tier: the prompt's work", err) && ok;
    ok = glmfast::cuda_ok(cudaStreamSynchronize(D->cs), "glm dense tier: the copies", err) && ok;
    for (int il = l0_; il < l1_; ++il) D->point(F->L[(size_t) il], il, -1);
    D->held[0] = D->held[1] = D->cur = -1;
    if (S->dt_img_save != nullptr) S->img_d = S->dt_img_save;
    if (S->dt_toks_save != nullptr) S->toks_d = S->dt_toks_save;
    S->dt_img_save = nullptr;
    S->dt_toks_save = nullptr;
    // (a failed job: the worker's error stays; the bytes go back anyway, on a fresh error state)
    if (!werr.empty()) {
        std::lock_guard<std::mutex> l(D->m);
        D->werr.clear();
    }
    // (each segment's carved part, then the layer buffers)
    std::vector<std::pair<uint64_t, uint64_t>> back_rg;
    for (size_t k = 0; k < D->seg.size() && k < (size_t) kDtSegs; ++k)
        back_rg.push_back({D->seg[k].off, D->seg[k].off + std::min<uint64_t>(S->dt_used[k], D->seg[k].bytes)});
    back_rg.push_back({D->b0, D->b1});
    uint64_t back = 0;
    for (const auto& rg : back_rg) {
        if (rg.second <= rg.first) continue;
        DenseTier::Job j;
        j.part.push_back(DenseTier::Part{rg.first, rg.second - rg.first, D->span + rg.first});
        back += rg.second - rg.first;
        std::string e2;
        if (!D->submit(j, e2)) {
            ok = false;
            if (err.empty()) err = e2;
        }
    }
    {
        std::string e2;
        if (!D->wait(e2)) {
            ok = false;
            if (err.empty()) err = e2;
        }
    }
    ok = glmfast::cuda_ok(cudaStreamSynchronize(D->cs), "glm dense tier: the rows back", err) && ok;
    if (!werr.empty() && err.empty()) err = werr;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double G = 1073741824.0;
    std::string segs;   // (the rows lent in two or more places: each one's share)
    if (D->seg.size() > 1) {
        char t[48];
        for (size_t k = 0; k < D->seg.size() && k < (size_t) kDtSegs; ++k) {
            std::snprintf(t, sizeof t, "%s%.2f", k ? " + " : " (segments ", (double) S->dt_used[k] / G);
            segs += t;
        }
        segs += " GB)";
    }
    if (ok && dt_full_check()) {
        // (the check: every row as the mapping or the host copy holds it)
        std::vector<uint8_t> h;
        size_t bad = 0;
        for (const auto& p : D->pc)
            for (uint64_t x = 0; x < p.bytes && ok; x += DenseTier::kSlice) {
                const size_t n = (size_t) std::min<uint64_t>(DenseTier::kSlice, p.bytes - x);
                h.resize(n);
                ok = glmfast::cuda_ok(cudaMemcpy(h.data(), D->span + p.off + x, n, cudaMemcpyDeviceToHost), "glm dense tier: check", err);
                if (ok && std::memcmp(h.data(), p.src + x, n) != 0) ++bad;
            }
        if (bad) {
            ok = false;
            err = "glm prefill: the dense tier's check: " + std::to_string(bad) + " slices of the rows differ after the write-back";
        }
        segs += bad ? ", checked: DIFFERS" : ", checked: same bytes";
    }
    std::fprintf(stderr, "glm prefill: CUDA%d dense tier: chunks of %d, %llu layer loads (%.2f GB; host copies %.0f ms, "
                         "waits %.0f ms), %.2f GB back in %.0f ms%s%s\n", dev_, S->T_bound, (unsigned long long) D->loads,
                 (double) D->load_bytes / G, D->ms_host, D->ms_wait, (double) back / G, ms, segs.c_str(), ok ? "" : " - FAILED");
    D->loads = D->load_bytes = 0;
    D->ms_host = D->ms_wait = 0;
    D->dirty = !ok;
    S->dt_on = false;
    if (!ok) {
        // (the arena may hold prompt bytes: the decode must not read it)
        dt_failed_ = true;
        if (err.empty()) err = "glm prefill: the dense tier could not put the dense rows back";
    }
    return ok;
}

void Glm5Model::dt_destroy() {
    DenseTier* D = dt_;
    if (D == nullptr) return;
    if (D->th.joinable()) {
        {
            std::lock_guard<std::mutex> l(D->m);
            D->quit = true;
        }
        D->cv.notify_all();
        D->th.join();
    }
    if (D->cs) cudaStreamSynchronize(D->cs);
    for (auto& e : D->ev_ready) if (e) cudaEventDestroy(e);
    for (auto& e : D->ev_free) if (e) cudaEventDestroy(e);
    for (auto& e : D->ev_b) if (e) cudaEventDestroy(e);
    if (D->bounce) cudaFreeHost(D->bounce);
    if (D->cs) cudaStreamDestroy(D->cs);
    delete D;
    dt_ = nullptr;
}

void Glm5Model::prefill_destroy() {
    PrefillState* S = pf_;
    dt_destroy();
    if (S == nullptr) return;
    cudaSetDevice(dev_);
    if (fast_ && fast_->cs) cudaStreamSynchronize(fast_->cs);
    if (fast_ && fast_->copy) cudaStreamSynchronize(fast_->copy);
    if (S->prof && !S->pacc.empty()) {
        double tot = 0;
        for (auto& kv : S->pacc) tot += kv.second;
        std::fprintf(stderr, "glm prefill prof CUDA%d (%lld tokens, %.0f ms of stream time; waits on disk %.0f ms, plan %.0f "
                             "ms host; disk experts used %llu, read %llu):\n", dev_, (long long) S->tokens, tot, S->ms_disk,
                     S->ms_plan, (unsigned long long) S->staged_disk, (unsigned long long) S->disk_issued);
        std::vector<std::pair<double, std::string>> v;
        for (auto& kv : S->pacc) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        for (auto& e : v)
            std::fprintf(stderr, "  %-14s %9.1f ms  %5.1f%%  (%.3f ms/token)\n", e.second.c_str(), e.first,
                         100.0 * e.first / std::max(1e-9, tot), e.first / (double) std::max<int64_t>(1, S->tokens));
    }
    for (auto e : S->pev) cudaEventDestroy(e);
    for (auto& t : S->tr)
        for (cudaEvent_t e : {t.start, t.plan, t.pre, t.c1, t.end})
            if (e) cudaEventDestroy(e);
    if (S->xs) cudaStreamSynchronize(S->xs);
    if (fast_ && fast_->igpu_unreg)
        for (const void* p : S->ig_reg) fast_->igpu_unreg(p);
    S->ig_reg.clear();
    if (S->x_h) cudaFreeHost(S->x_h);
    if (S->rt_h) cudaFreeHost(S->rt_h);
    if (S->id_h) cudaFreeHost(S->id_h);
    if (S->out_h) cudaFreeHost(S->out_h);
    if (S->ev_x) cudaEventDestroy(S->ev_x);
    if (S->ev_out) cudaEventDestroy(S->ev_out);
    if (S->ev_xd) cudaEventDestroy(S->ev_xd);
    if (S->ev_c0) cudaEventDestroy(S->ev_c0);
    if (S->ev_c1) cudaEventDestroy(S->ev_c1);
    for (auto e : S->ev_pdone)
        if (e) cudaEventDestroy(e);
    if (S->ev_pready) cudaEventDestroy(S->ev_pready);
    if (S->ev_pstart) cudaEventDestroy(S->ev_pstart);
    if (S->ev_pfree) cudaEventDestroy(S->ev_pfree);
    if (S->ev_feed) cudaEventDestroy(S->ev_feed);
    if (S->seed_s) cudaStreamSynchronize(S->seed_s);
    for (cudaEvent_t e : {S->ev_resdone, S->ev_seedp})
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : S->ev_seed)
        if (e) cudaEventDestroy(e);
    if (S->seed_s) cudaStreamDestroy(S->seed_s);
    if (S->seed_h) cudaFreeHost(S->seed_h);
    if (S->xs) cudaStreamDestroy(S->xs);
    S->mq.reset();
#if defined(STRATA_MOE_OWN)
    S->oq.reset();
#endif
    if (S->blas) cublasDestroy(S->blas);
    for (int b = 0; b < PrefillState::NG; ++b) {
        if (S->ev_ready[b]) cudaEventDestroy(S->ev_ready[b]);
        if (S->ev_free[b]) cudaEventDestroy(S->ev_free[b]);
    }
    for (auto e : S->ev_land)
        if (e) cudaEventDestroy(e);
    if (S->ev_hop) cudaEventDestroy(S->ev_hop);
    glmfast::host_staging_free(S->gpin, S->gpin_pageable);
    glmfast::host_staging_free(S->emb_h, S->emb_pageable);
    if (S->toks_d) cudaFree(S->toks_d);
    if (S->xl_ptrs_d) cudaFree(S->xl_ptrs_d);
    if (S->img_d) cudaFree(S->img_d);
    if (S->hop_h) cudaFreeHost(S->hop_h);
    if (S->h_counts) cudaFreeHost(S->h_counts);
    if (S->h_base) cudaFreeHost(S->h_base);
    if (S->h_bounds) cudaFreeHost(S->h_bounds);
    if (S->own && S->region) cudaFree(S->region);
    if (S->dq) cudaFree(S->dq);
    if (S->q8_xq) cudaFree(S->q8_xq);
    delete S;
    pf_ = nullptr;
}


// ---------------------------------------------------------------- deepseek4: the attention mixer of a sub-batch
// The token path's fast_dsv4_attn for tn tokens at once (docs/deepseek4/SPEC.md): the projections as FP16 GEMMs on
// dequantized weights, then the batched kernels of dsv4_fast.cu - the window keys in a linear buffer (the ring's
// last positions first), every block that ends in the sub-batch compressed before any query reads it, the indexer
// per token, attention with sinks over each token's window and compressed rows, the grouped output LoRA.
bool Glm5Model::prefill_ds4_mixer(int il, int64_t p0_64, int tn, const uint16_t* x16, const float* xs, float* mixer,
                                  bool skip_output, void* uni, std::string& err) {
    namespace ds = strata::kernels::dsv4;
    FastState* F = fast_;
    PrefillState* S = pf_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, D = g.head_dim, r = Ly.ratio, p0 = (int) p0_64;
    const int HD = g.n_head * D, OL = g.o_groups * g.o_lora, IQ = g.idx_heads * g.idx_key;
    const float one = 1.0f, zero = 0.0f;
    const auto hgemm = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy) {
        const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w16_elems / Kd));
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            if (w.type == gf::kTypeBF16)
                gb::bf16_to_f16((const uint16_t*) w.q + (size_t) r0 * Kd, S->w16, (int64_t) n * Kd, s);
            else
                strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, S->w16, s);
            blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, tn, Kd, &one, S->w16, CUDA_R_16F, Kd, X16,
                                 CUDA_R_16F, ldx, &zero, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "ds4 gemm f16");
        }
    };
    const auto make_rope = [&](bool comp) {
        return comp ? ds::make_rope(g.n_rot, g.comp_rope_base, 1.0f / g.yarn_factor, 1.0f, g.yarn_orig_ctx,
                                    g.yarn_beta_fast, g.yarn_beta_slow)
                    : ds::make_rope(g.n_rot, g.rope_base, 1.0f, 0.0f, 0, 0.0f, 0.0f);
    };
    const ds::Rope rope = make_rope(r != 0), crope = make_rope(true);
    Carve c{(uint8_t*) uni};
    Ds4Bufs B = carve_ds4(c, (size_t) tn, g, S->max_pools);
    // 1. the projections
    hgemm(Ly.q_a, g.q_lora, E, x16, E, B.qr_raw, g.q_lora);
    hgemm(Ly.kv, D, E, x16, E, B.kv_raw, D);
    const int cw = r == 4 ? 2 * D : D;
    if (r != 0) {
        hgemm(Ly.comp_kv, cw, E, x16, E, B.ckv, cw);
        hgemm(Ly.comp_gate, cw, E, x16, E, B.csc, cw);
    }
    if (r == 4) {
        hgemm(Ly.idx_comp_kv, 2 * g.idx_key, E, x16, E, B.ikv, 2 * g.idx_key);
        hgemm(Ly.idx_comp_gate, 2 * g.idx_key, E, x16, E, B.isc, 2 * g.idx_key);
        const float alpha = 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads));
        blas_ck(cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.idx_heads, tn, E, &alpha, Ly.idx_proj_f, E, xs, E,
                            &zero, B.iw, g.idx_heads),
                "ds4 indexer weights");
    }
    S->mark("ds4_proj", s);
    // 2. the window keys (the ring's last positions, then this sub-batch's), q_a's norm, the compressors
    const int n_hist = std::min(p0, g.n_swa - 1);
    ds::win_load(Ly.raw, ds_ring_, B.keys, n_hist, p0, D, s);
    ds::BatchPrepArgs a;
    a.qr_raw = B.qr_raw;
    a.q_a_norm = Ly.q_a_norm;
    a.qr = B.qr;
    a.qr16 = B.qr16;
    a.q_lora = g.q_lora;
    a.kv_raw = B.kv_raw;
    a.kv_norm = Ly.kv_a_norm;
    a.keys = B.keys;
    a.n_hist = n_hist;
    a.head_dim = D;
    a.n_rot = g.n_rot;
    a.rope = rope;
    a.p0 = p0;
    a.T = tn;
    a.eps = g.norm_eps;
    ds::prep_batch(a, s);
    ds::win_store(Ly.raw, ds_ring_, B.keys, n_hist, p0, tn, D, s);
    ds::BatchComp comps[2];
    int nc = 0;
    if (r != 0) {
        ds::BatchComp& b = comps[nc++];
        b.c.ring_kv = Ly.ring_kv;
        b.c.ring_sc = Ly.ring_sc;
        b.c.cache = Ly.comp_cache;
        b.c.ape = Ly.comp_ape;
        b.c.norm = Ly.comp_norm;
        b.c.D = D;
        b.c.ratio = r;
        b.c.overlap = r == 4;
        b.kv = B.ckv;
        b.sc = B.csc;
    }
    if (r == 4) {
        ds::BatchComp& b = comps[nc++];
        b.c.ring_kv = Ly.iring_kv;
        b.c.ring_sc = Ly.iring_sc;
        b.c.cache = Ly.idx_cache;
        b.c.ape = Ly.idx_comp_ape;
        b.c.norm = Ly.idx_comp_norm;
        b.c.D = g.idx_key;
        b.c.ratio = 4;
        b.c.overlap = 1;
        b.kv = B.ikv;
        b.sc = B.isc;
    }
    ds::compress_batch(comps, nc, p0, tn, g.n_rot, crope, g.norm_eps, s);
    S->mark("ds4_prep", s);
    // 3. q (and the indexer's q), per-head norm and RoPE
    hgemm(Ly.q_b, HD, g.q_lora, B.qr16, g.q_lora, B.q, HD);
    if (r == 4) hgemm(Ly.idx_q_b_q, IQ, g.q_lora, B.qr16, g.q_lora, B.iq, IQ);
    ds::q_prep_batch(B.q, g.n_head, D, g.n_rot, rope, r == 4 ? B.iq : nullptr, g.idx_heads, g.idx_key, crope, p0, tn,
                     g.norm_eps, s);
    S->mark("ds4_q", s);
    // 4. the indexer, the attention
    if (r == 4) ds::indexer_batch(B.iq, Ly.idx_cache, B.iw, g.idx_heads, 4, p0, tn, g.idx_top_k, B.score, B.score_ld,
                                  B.sel, s);
    S->mark("ds4_index", s);
    ds::attend_batch(B.q, B.keys, n_hist, g.n_swa, Ly.comp_cache, B.sel, g.idx_top_k, r, Ly.sinks, g.n_head, D, g.n_rot,
                     rope, p0, tn, B.o, s);
    S->mark("ds4_attn", s);
    if (Ly.mt >= 0) {   // MemT-1.0-Flash: the memory read added before wo_a (a replay: the write too, every row)
        const auto mg = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn) {
            const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w16_elems / Kd));
            for (int r0 = 0; r0 < N; r0 += rows) {
                const int n = std::min(rows, N - r0);
                strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, S->w16, s);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &one, S->w16, CUDA_R_16F, Kd, X16,
                                     CUDA_R_16F, ldx, &zero, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "memt gemm f16");
            }
        };
        if (!memt4_rows(il, x16, xs, tn, B.o, s, mg, err)) return false;
        S->mark("memt", s);
    }
    if (skip_output) return true;
    // 5. the grouped output LoRA, then wo_b
    ds::to_f16(B.o, B.o16, (int64_t) tn * HD, s);
    const int gin = HD / g.o_groups;
    const size_t wrow = gf::row_bytes(Ly.out_a.type, gin);
    if (wrow == 0) {
        err = "deepseek4 prefill: wo_a type " + std::to_string(Ly.out_a.type);
        return false;
    }
    for (int gi = 0; gi < g.o_groups; ++gi) {
        WSlot sl = Ly.out_a;
        sl.q = (const uint8_t*) Ly.out_a.q + (size_t) gi * g.o_lora * wrow;
        hgemm(sl, g.o_lora, gin, B.o16 + (size_t) gi * gin, HD, B.oa + (size_t) gi * g.o_lora, OL);
    }
    ds::to_f16(B.oa, B.oa16, (int64_t) tn * OL, s);
    hgemm(Ly.out_b, E, OL, B.oa16, OL, mixer, E);
    abl_apply(il, 0, mixer, tn, E, s);
    S->mark("ds4_out", s);
    return true;
}

// ---------------------------------------------------------------- deepseek41: the attention mixer of a sub-batch
// fast_dsv41_attn for tn tokens: its projections as FP16 GEMMs on dequantized weights (a token at a time each read
// the layer's ~136 MB of attention weights again: ~0.24 of its 0.31 ms on an AI PRO R9700), q_a's norm and q_b over
// the sub-batch; what has an order stays a token at a time with the token path's kernels - the window ring, the
// KV source's compressed row, q's RoPE, the indexer (the row's own selection and candidate mask: rows row0..), the
// attention - then the grouped output LoRA and wo_b batched again.  skip_output (the layer a prompt skip cuts at, the
// tail): its ring and compressed rows only, which is all a later row reads of it
bool Glm5Model::prefill_v41_mixer(int il, int64_t p0_64, int tn, int row0, const uint16_t* x16, const float* xs,
                                  float* mixer, bool skip_output, void* uni, std::string& err) {
    namespace ds = strata::kernels::dsv4;
    namespace d41 = strata::kernels::dsv41;
    FastState* F = fast_;
    PrefillState* S = pf_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, D = g.head_dim, r = Ly.ratio, p0 = (int) p0_64;
    const int HD = g.n_head * D, OL = g.o_groups * g.o_lora, IQ = g.idx_heads * g.idx_key;
    const float one = 1.0f, zero = 0.0f;
    const auto hgemm = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy) {
        const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w16_elems / Kd));
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            if (w.type == gf::kTypeBF16)
                gb::bf16_to_f16((const uint16_t*) w.q + (size_t) r0 * Kd, S->w16, (int64_t) n * Kd, s);
            else
                strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, S->w16, s);
            blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, tn, Kd, &one, S->w16, CUDA_R_16F, Kd, X16,
                                 CUDA_R_16F, ldx, &zero, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "v41 gemm f16");
        }
    };
    const ds::Rope rope = r != 0 ? ds::make_rope(g.n_rot, g.comp_rope_base, 1.0f / g.yarn_factor, 1.0f, g.yarn_orig_ctx,
                                                 g.yarn_beta_fast, g.yarn_beta_slow)
                                 : ds::make_rope(g.n_rot, g.rope_base, 1.0f, 0.0f, 0, 0.0f, 0.0f);
    const ds::Rope crope = ds::make_rope(g.n_rot, g.comp_rope_base, 1.0f / g.yarn_factor, 1.0f, g.yarn_orig_ctx,
                                         g.yarn_beta_fast, g.yarn_beta_slow);
    Carve c{(uint8_t*) uni};
    Ds4Bufs B = carve_ds4(c, (size_t) tn, g, S->max_pools);
    const bool attn = !skip_output;   // (a skipped output: no reader of this layer's queries either)
    // 1. the projections of x
    hgemm(Ly.q_a, g.q_lora, E, x16, E, B.qr_raw, g.q_lora);   // (prep reads it whether or not a query follows)
    hgemm(Ly.kv, D, E, x16, E, B.kv_raw, D);
    if (Ly.kv_src) {
        hgemm(Ly.comp_kv, D, E, x16, E, B.ckv, D);
        if (r == 2) hgemm(Ly.comp_gate, D, E, x16, E, B.csc, D);
    }
    if (attn && Ly.idx_src) {
        const float alpha = 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads));
        blas_ck(cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.idx_heads, tn, E, &alpha, Ly.idx_proj_f, E, xs, E,
                            &zero, B.iw, g.idx_heads),
                "v41 indexer weights");
    }
    // STRATA_GLM_V41_ATTN_TOK=1: steps 2-3 a token at a time on the token path's kernels (A/B, v1.3.59's path)
    static const bool attn_tok = [] { const char* v = getenv("STRATA_GLM_V41_ATTN_TOK"); return v && std::atoi(v) != 0; }();
    const size_t vr = prefill_v41_row();
    if (!attn_tok) {
        S->mark("v41_proj", s);
        // 2. the window keys (the ring's last positions, then this sub-batch's: prep over the batch), q_a's norm, the
        // KV source's compressed rows
        const int n_hist = std::min(p0, g.n_swa - 1);
        ds::win_load(Ly.raw, ds_ring_, B.keys, n_hist, p0, D, s);
        ds::BatchPrepArgs a;
        a.qr_raw = B.qr_raw;
        a.q_a_norm = Ly.q_a_norm;
        a.qr = B.qr;
        a.qr16 = B.qr16;
        a.q_lora = g.q_lora;
        a.kv_raw = B.kv_raw;
        a.kv_norm = Ly.kv_a_norm;
        a.keys = B.keys;
        a.n_hist = n_hist;
        a.head_dim = D;
        a.n_rot = g.n_rot;
        a.rope = rope;
        a.p0 = p0;
        a.T = tn;
        a.eps = g.norm_eps;
        ds::prep_batch(a, s);
        ds::win_store(Ly.raw, ds_ring_, B.keys, n_hist, p0, tn, D, s);
        if (Ly.kv_src) {
            d41::PublishArgs pa;
            pa.v = B.ckv;
            pa.g = r == 2 ? B.csc : nullptr;
            pa.pend = F->v41_pend[Ly.slot];
            pa.norm = Ly.comp_norm;
            pa.idx_k = (const uint16_t*) Ly.idx_k_w.q;
            pa.idx_k_norm = Ly.idx_k_norm;
            pa.comp_cache = Ly.comp_cache;
            pa.idx_cache = Ly.idx_cache;
            pa.ratio = r;
            pa.D = D;
            pa.idx_dim = g.idx_key;
            pa.n_rot = g.n_rot;
            pa.rope = crope;
            pa.eps = g.norm_eps;
            d41::publish_batch(pa, p0, tn, FastState::kV41PendRing, s);
        }
        if (!attn) {
            S->mark("v41_attn", s);
            return true;
        }
        // 3. q, the indexer's q, their RoPE
        hgemm(Ly.q_b, HD, g.q_lora, B.qr16, g.q_lora, B.q, HD);
        if (Ly.idx_src) hgemm(Ly.idx_q_b_q, IQ, g.q_lora, B.qr16, g.q_lora, B.iq, IQ);
        d41::q_rope_batch(B.q, g.n_head, D, g.n_rot, rope, Ly.idx_src ? B.iq : nullptr, g.idx_heads, g.idx_key, crope,
                          p0, tn, s);
        S->mark("v41_q", s);
        // 4. the indexer (rows whose visible compressed rows outgrow top_k), in row groups the score buffer holds;
        // the candidate blocks / mask a row at a time on the rows past them; the selection into each row's own
        // slot, which the layers reading this source's selection take
        int* const sel0 = (int*) (S->v41_rows + (size_t) row0 * vr);
        const int sel_ld = (int) (vr / sizeof(int));
        if (r != 0 && Ly.idx_src && (p0 + tn) / r > g.idx_top_k) {
            const size_t cap = (size_t) B.score_rows * (size_t) B.score_ld;
            const int cand_min = g.cand_blocks * g.cand_bs;
            // the candidate blocks over a group (v1.3.63: a launch a group, not three or four a row - a 60K prompt
            // took ~44K rows a layer past cand_min) take their scratch from the score buffer's end: a row costs its
            // scores, its block maxima and its block selection.  STRATA_GLM_V41_CAND_ROW=1: a row at a time
            static const bool cand_row = [] { const char* v = getenv("STRATA_GLM_V41_CAND_ROW"); return v && std::atoi(v) == 1; }();
            const int maxv = std::max(1, (p0 + tn) / r);
            const bool cand = il >= g.cand_layer && maxv > cand_min, cand_grp = cand && !cand_row;
            const size_t per = (size_t) maxv + (cand_grp ? (size_t) (maxv + g.cand_bs - 1) / g.cand_bs + g.cand_blocks : 0);
            for (int g0 = 0; g0 < tn;) {
                int gn = (int) std::max<size_t>(1, std::min<size_t>((size_t) (tn - g0), cap / per));
                const int ld = std::max(1, (p0 + g0 + gn) / r);
                ds::indexer_batch_scores(B.iq + (size_t) g0 * IQ, Ly.idx_cache, B.iw + (size_t) g0 * g.idx_heads,
                                         g.idx_heads, r, p0 + g0, gn, B.score, ld, s);
                if (cand_grp) {
                    const int bld = (ld + g.cand_bs - 1) / g.cand_bs;
                    float* const bscore = B.score + (size_t) gn * ld;
                    int* const bsel = (int*) (bscore + (size_t) gn * bld);
                    int* const sel_g = sel0 + (size_t) g0 * sel_ld;
                    if (il == g.cand_layer)
                        d41::candidates_batch(B.score, ld, r, p0 + g0, gn, cand_min, g.cand_bs, g.cand_blocks, bscore,
                                              bld, bsel, sel_g, sel_ld, g.idx_top_k, s);
                    else
                        d41::candidate_mask_batch(B.score, ld, r, p0 + g0, gn, cand_min, g.cand_bs, sel_g, sel_ld,
                                                  g.idx_top_k, s);
                } else if (cand)
                    for (int t = g0; t < g0 + gn; ++t) {
                        const int n_vis = (p0 + t + 1) / r;
                        if (n_vis <= cand_min) continue;
                        float* const sc = B.score + (size_t) (t - g0) * ld;
                        unsigned char* const keep = (unsigned char*) (sel0 + (size_t) t * sel_ld + g.idx_top_k);
                        if (il == g.cand_layer)
                            d41::candidates(sc, n_vis, g.cand_bs, g.cand_blocks, F->v41_bscore, F->v41_bsel, keep, s);
                        else
                            d41::candidate_mask(sc, n_vis, g.cand_bs, keep, s);
                    }
                ds::indexer_batch_select(B.score, ld, r, p0 + g0, gn, g.idx_top_k, sel0 + (size_t) g0 * sel_ld, sel_ld, s);
                g0 += gn;
            }
        }
        S->mark("v41_index", s);
        // 5. attention over each row's window and compressed rows (all visible ones while they fit top_k)
        ds::attend_batch(B.q, B.keys, n_hist, g.n_swa, Ly.comp_cache, sel0, g.idx_top_k, r == 0 ? 0 : -r, Ly.sinks,
                         g.n_head, D, g.n_rot, rope, p0, tn, B.o, s, sel_ld);
    } else {
        // 2. q_a's norm (its q8_1 rows into o16, free until step 5), q_b and the indexer's q
        if (attn) {
            d41::rms_rows(B.qr_raw, tn, Ly.q_a_norm, g.norm_eps, g.q_lora, B.qr, (void*) B.o16, s);
            ds::to_f16(B.qr, B.qr16, (int64_t) tn * g.q_lora, s);
            hgemm(Ly.q_b, HD, g.q_lora, B.qr16, g.q_lora, B.q, HD);
            if (Ly.idx_src) hgemm(Ly.idx_q_b_q, IQ, g.q_lora, B.qr16, g.q_lora, B.iq, IQ);
        }
        S->mark("v41_proj", s);
        // 3. a token at a time: the window ring, the KV source's row, q's RoPE, the indexer, the attention
        for (int t = 0; t < tn; ++t) {
            if ((t & 255) == 255) progress_beat();   // (the watchdog: a slow layer is not a stuck one)
            const int p = p0 + t;
            ds::PrepArgs a;   // (its qr half on row t too: F->qr / qr_q, which nothing reads after)
            a.qr_raw = B.qr_raw + (size_t) t * g.q_lora;
            a.q_a_norm = Ly.q_a_norm;
            a.qr = F->qr;
            a.qr_q = F->qr_q;
            a.q_lora = g.q_lora;
            a.kv_raw = B.kv_raw + (size_t) t * D;
            a.kv_norm = Ly.kv_a_norm;
            a.raw = Ly.raw;
            a.ring = ds_ring_;
            a.head_dim = D;
            a.n_rot = g.n_rot;
            a.rope = rope;
            a.comp_rope = crope;
            a.p = p;
            a.eps = g.norm_eps;
            ds::prep(a, s);
            if (Ly.kv_src) {
                d41::PublishArgs pa;
                pa.v = B.ckv + (size_t) t * D;
                pa.g = r == 2 ? B.csc + (size_t) t * D : nullptr;
                pa.pend = F->v41_pend[Ly.slot] + (size_t) ((p / 2) % FastState::kV41PendRing) * 2 * D;
                pa.norm = Ly.comp_norm;
                pa.idx_k = (const uint16_t*) Ly.idx_k_w.q;
                pa.idx_k_norm = Ly.idx_k_norm;
                pa.comp_cache = Ly.comp_cache;
                pa.idx_cache = Ly.idx_cache;
                pa.ratio = r;
                pa.p = p;
                pa.D = D;
                pa.idx_dim = g.idx_key;
                pa.n_rot = g.n_rot;
                pa.rope = crope;
                pa.eps = g.norm_eps;
                d41::publish(pa, s);
            }
            if (!attn) continue;
            float* const q = B.q + (size_t) t * HD;
            float* const iq = Ly.idx_src ? B.iq + (size_t) t * IQ : nullptr;
            d41::q_rope(q, g.n_head, D, g.n_rot, rope, iq, g.idx_heads, g.idx_key, crope, p, s);
            int* const sel_buf = (int*) (S->v41_rows + (size_t) (row0 + t) * vr);
            unsigned char* const keep_buf = (unsigned char*) (sel_buf + g.idx_top_k);
            int n_comp = 0;
            const int* sel = nullptr;
            if (r != 0) {
                const int n_vis = (p + 1) / r;
                if (n_vis > g.idx_top_k) {
                    if (Ly.idx_src) {
                        ds::indexer_scores(iq, Ly.idx_cache, B.iw + (size_t) t * g.idx_heads, g.idx_heads, n_vis,
                                           F->v41_score, s);
                        if (il == g.cand_layer && n_vis > g.cand_blocks * g.cand_bs)
                            d41::candidates(F->v41_score, n_vis, g.cand_bs, g.cand_blocks, F->v41_bscore, F->v41_bsel,
                                            keep_buf, s);
                        if (il > g.cand_layer && n_vis > g.cand_blocks * g.cand_bs)
                            d41::candidate_mask(F->v41_score, n_vis, g.cand_bs, keep_buf, s);
                        ds::indexer_select(F->v41_score, n_vis, g.idx_top_k, sel_buf, s);
                    }
                    n_comp = g.idx_top_k;
                    sel = sel_buf;
                } else {
                    n_comp = n_vis;
                }
            }
            ds::attend(q, Ly.raw, ds_ring_, std::min(p + 1, g.n_swa), Ly.comp_cache, sel, n_comp, Ly.sinks, g.n_head, D,
                       g.n_rot, rope, p, B.o + (size_t) t * HD, s);
        }
    }
    S->mark("v41_attn", s);
    if (skip_output) return true;
    // 4. the grouped output LoRA, then wo_b
    ds::to_f16(B.o, B.o16, (int64_t) tn * HD, s);
    const int gin = HD / g.o_groups;
    const size_t wrow = gf::row_bytes(Ly.out_a.type, gin);
    if (wrow == 0) {
        err = "deepseek41 prefill: wo_a type " + std::to_string(Ly.out_a.type);
        return false;
    }
    for (int gi = 0; gi < g.o_groups; ++gi) {
        WSlot sl = Ly.out_a;
        sl.q = (const uint8_t*) Ly.out_a.q + (size_t) gi * g.o_lora * wrow;
        hgemm(sl, g.o_lora, gin, B.o16 + (size_t) gi * gin, HD, B.oa + (size_t) gi * g.o_lora, OL);
    }
    ds::to_f16(B.oa, B.oa16, (int64_t) tn * OL, s);
    hgemm(Ly.out_b, E, OL, B.oa16, OL, mixer, E);
    abl_apply(il, 0, mixer, tn, E, s);
    S->mark("v41_out", s);
    return true;
}

// deepseek41: one Engram block's adds (bn tokens, their rows kd floats apart, R's rows 4 x n_embd apart): engram_kv
// as an FP16 GEMM on its dequantized weight - the token path's GEMV read its ~160 MB again for every token, ~0.3 ms a
// token and layer on an AI PRO R9700 - then the gate and add a token a block.  The mixer's sub-batch buffers are free
// here (the Engram add comes before the layer's attention)
bool Glm5Model::prefill_v41_engram_gemm() const { return pf_ != nullptr && pf_->v41_eng_gemm; }

bool Glm5Model::prefill_v41_engram_block(int il, int bn, int kd, const float* rows, float* R, std::string& err) {
    FastState* F = fast_;
    PrefillState* S = pf_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int N = 5 * g.n_embd;
    const float one = 1.0f, zero = 0.0f;
    Carve c{(uint8_t*) S->uni};
    uint16_t* const x16 = c.take<uint16_t>((size_t) bn * kd);
    float* const kv = c.take<float>((size_t) bn * N);
    strata::kernels::dsv4::to_f16(rows, x16, (int64_t) bn * kd, s);
    const WSlot& w = Ly.eng_kv;
    const int step = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w16_elems / kd));
    for (int r0 = 0; r0 < N; r0 += step) {
        const int n = std::min(step, N - r0);
        if (w.type == gf::kTypeBF16)
            gb::bf16_to_f16((const uint16_t*) w.q + (size_t) r0 * kd, S->w16, (int64_t) n * kd, s);
        else
            strata::kernels::dequant_f16(w.type, w.q, r0, n, kd, S->w16, s);
        blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, bn, kd, &one, S->w16, CUDA_R_16F, kd, x16,
                             CUDA_R_16F, kd, &zero, kv + r0, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "v41 engram gemm");
    }
    (void) err;
    strata::kernels::dsv41::engram_add_rows(R, kv, Ly.eng_qn, Ly.eng_kn, g.n_embd, g.norm_eps, bn, s);
    return true;
}

// ---------------------------------------------------------------- one half's layers over a chunk
// hy4: what its half of the prompt path reads and writes (the chunk's buffers, the scratch, the cuBLAS handle)
static Glm5Model::Hy4PromptIo hy4_io(const Glm5Model::PrefillState* S, size_t emb_floats) {
    Glm5Model::Hy4PromptIo io;
    io.blas = (void*) S->blas;
    io.w16 = S->w16;
    io.w16_elems = S->w16_elems;
    io.x = S->x;
    io.x16 = S->x16;
    io.ffn = S->ffn;
    io.keep = S->hy4_keep;
    io.uni = S->uni;
    io.uni_bytes = S->uni_bytes;
    io.emb_h = S->emb_h;
    io.emb_floats = emb_floats;
    io.rows = S->T;
    if (S->prof) {
        io.mark_ctx = (void*) S;
        io.mark = [](void* c, const char* nm, void* st) {
            static_cast<Glm5Model::PrefillState*>(c)->mark(nm, (cudaStream_t) st);
        };
    }
    return io;
}

bool Glm5Model::prefill_half(int64_t p0, int T, std::string& err, const int32_t* next_ids) {
    FastState* F = fast_;
    // the prompt's CPU share on every core the pool has (the decode leaves two to the threads that feed the GPU);
    // a width set_cpu_lane_threads chose stays as it is
    struct LaneWide {
        FastState* F;
        bool on;
        explicit LaneWide(FastState* f)
            : F(f), on(f && f->cpu_pool && f->lane_wide > 0 && f->cpu_pool->active() == f->lane_narrow) {
            if (on) F->cpu_pool->set_active(F->lane_wide);
        }
        ~LaneWide() { if (on) F->cpu_pool->set_active(F->lane_narrow); }
    } lane_wide_guard(F);
    PrefillState* S = pf_;
    const Glm5Geometry& g = g_;
    // (STRATA_GLM_PREFILL_VERBOSE: the chunk's wall time - before its first launch, its launches, the wait for them)
    static const bool half_verbose = getenv("STRATA_GLM_PREFILL_VERBOSE") != nullptr;
    const auto half_t0 = std::chrono::steady_clock::now();
    auto half_t1 = half_t0;
    const cudaStream_t s = F->cs;
    const int E = g.n_embd, DI = g.d_inner(), HD = g.kda_head_dim, K = g.n_exp_used;
    const float one = 1.0f, zero = 0.0f;
    // THE SEED (PrefillState::seed_chunk): at most seed_cap swaps a MoE layer, ranked by the chunk's last seed_rows
    // rows; a staged expert takes a resident's slot when those rows routed it at least seed_margin more times.
    // 16 by default for DeepSeek V4 / V4.1: the first 64 tokens after a 4K prompt +14-20%, 512 +4-5%, though the
    // copies down share the link with the prompt's staging (RTX 5090, Gen4 x4, 32 GB, 4K: the prompt ~1-1.6% slower;
    // the first 64 tokens still end sooner).  Off for the rest: GLM-5.3 gains little (its 16K prompts' 512 tokens
    // -8%: the text after them leaves the tail's experts)
    static const char* seed_env = getenv("STRATA_GLM_SEED_TAIL");
    const int seed_dflt = g.dsv4() ? 16 : 0;
    const int seed_cap = seed_env != nullptr ? std::max(0, std::atoi(seed_env)) : seed_dflt;
    static const int seed_rows = [] { const char* v = getenv("STRATA_GLM_SEED_ROWS"); return v ? std::max(16, std::atoi(v)) : 128; }();
    static const int seed_margin = [] { const char* v = getenv("STRATA_GLM_SEED_MARGIN"); return v ? std::max(1, std::atoi(v)) : 2; }();
    // STRATA_GLM_SEED_DUMP=<file> (debug): the last rows' counts, "layer expert count" lines (tailsim.py), seed or not
    static const char* seed_dump = getenv("STRATA_GLM_SEED_DUMP");
    bool seed_on = S->seed_chunk && (seed_cap > 0 || seed_dump != nullptr) && T >= 128 && S->gbuf != nullptr;
    if (seed_on && S->seed_s == nullptr) {
        bool ok = cudaStreamCreateWithFlags(&S->seed_s, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaEventCreateWithFlags(&S->ev_resdone, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&S->ev_seedp, cudaEventDisableTiming) == cudaSuccess &&
                  cudaHostAlloc((void**) &S->seed_h, 4096 * sizeof(int), cudaHostAllocMapped) == cudaSuccess;
        for (int b = 0; ok && b < PrefillState::NG; ++b)
            ok = cudaEventCreateWithFlags(&S->ev_seed[b], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {   // (a full GPU: no seed, the prompt as before; the next prompt tries again)
            cudaGetLastError();
            if (S->seed_s) cudaStreamDestroy(S->seed_s);
            for (cudaEvent_t* e : {&S->ev_resdone, &S->ev_seedp, &S->ev_seed[0], &S->ev_seed[1], &S->ev_seed[2]}) {
                if (*e) cudaEventDestroy(*e);
                *e = nullptr;
            }
            if (S->seed_h) cudaFreeHost(S->seed_h);
            S->seed_s = nullptr;
            S->seed_h = nullptr;
            seed_on = false;
        }
    }
    if (seed_on && g.n_expert > 4096) seed_on = false;

    // Y[t][N] (row stride ldy) = alpha * X[t][K] (F32, row stride ldx) . W[N][K]^T, W BF16 (widened in slices)
    // (W8 != nullptr: W is the GGUF's Q8_0 blocks instead - STRATA_GLM_DENSE_Q8 - widened the same way)
    const auto sgemm_bf16 = [&](const uint16_t* W, int N, int Kd, const float* X, int ldx, float* Y, int ldy, int Tn,
                                float alpha, const void* W8 = nullptr) {
        const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w32_elems / Kd));
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            if (W8 != nullptr)
                strata::kernels::glmf::q8_0_to_f32((const uint8_t*) W8 + (size_t) r0 * (Kd / 32) * 34, S->w32,
                                                   (int64_t) n * Kd, s);
            else
                gb::bf16_to_f32(W + (size_t) r0 * Kd, S->w32, (int64_t) n * Kd, s);
            blas_ck(cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &alpha, S->w32, Kd, X, ldx, &zero, Y + r0,
                                ldy),
                    "sgemm");
        }
    };
    // w [N][Kd] as FP16, widened once a layer and kept for its other sub-batches (nullptr: no room left)
    const auto kept16 = [&](const WSlot& w, int N, int Kd) -> const uint16_t* {
        for (const auto& p : S->wc_at)
            if (p.first == w.q) return S->wc + p.second;
        const int64_t need = ((int64_t) N * Kd + 127) / 128 * 128;
        if (S->wc_used + need > S->wc_elems) return nullptr;
        uint16_t* d = S->wc + S->wc_used;
        if (w.type == gf::kTypeBF16) gb::bf16_to_f16((const uint16_t*) w.q, d, (int64_t) N * Kd, s);
        else if (w.type == gf::kTypeF32) gb::f32_to_f16((const float*) w.q, d, (int64_t) N * Kd, s);
        else strata::kernels::dequant_f16(w.type, w.q, 0, N, Kd, d, s);
        S->wc_at.emplace_back(w.q, S->wc_used);
        S->wc_used += need;
        return d;
    };
    // Y[t][N] = X16[t][K] . deq(W)[N][K]^T (tensor cores, F32 accumulate); beta = 1 adds to Y.  A BF16 weight (a
    // projection the GGUF keeps unquantized) is narrowed to FP16 the same way
    // STRATA_PROJ_I8 (RTX 50): the mixers' large products of a model with delta-net layers over int8 weights unpacked once
    // a layer and chunk (i8_tile.hpp), in the room of their FP16 copies.  1: not Q8_0 weights, 2: those too
    const int pi8 = proj_i8_env();
    const auto proj_i8 = [&](const WSlot& w, int64_t N, int64_t Kd) -> const void* {
        if (pi8 == 0 || !(g.qwen35() || (g.nc && !g.nh)) || S->wc == nullptr || T <= S->sub || T < 1024 || N < 1024 || N * Kd < (1 << 20) || w.q == nullptr ||
            (w.type == 8 && pi8 < 2) || w.type == gf::kTypeBF16 || w.type == gf::kTypeF32 || w.type == strata::kernels::exl3::kTypeEXL3 ||
            S->q8_xq == nullptr || Kd > S->q8_kmax || !i8t::usable(N, Kd) || !i8t::ok())
            return nullptr;
        for (const auto& p : S->wc_at)
            if (p.first == w.q) return S->wc + p.second;
        const int64_t need = ((int64_t) (i8t::w_bytes(N, Kd) / 2) + 127) / 128 * 128, step = std::min<int64_t>(N, S->w16_elems / Kd);
        if (S->wc_used + need > S->wc_elems || step < 1) return nullptr;
        uint16_t* d = S->wc + S->wc_used;
        for (int64_t r0 = 0; r0 < N; r0 += step) {
            const int64_t n = std::min(step, N - r0);
            strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, S->w16, s);
            i8t::pack_w(S->w16, r0, n, N, Kd, d, s, true);
        }
        S->wc_at.emplace_back(w.q, S->wc_used);
        S->wc_used += need;
        return d;
    };
    const auto gemm_i8 = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn) {
        const void* W = proj_i8(w, N, Kd);
        if (W == nullptr) return false;
        for (int t0 = 0; t0 < Tn; t0 += S->q8_rows) {   // (q8_rows: a multiple of 128)
            const int n = std::min(S->q8_rows, Tn - t0);
            i8t::pack_x(X16 + (size_t) t0 * ldx, n, Kd, ldx, S->q8_xq, s);
            i8t::gemm(W, N, Kd, S->q8_xq, n, Y + (size_t) t0 * ldy, ldy, s, true);
        }
        return true;
    };
    const auto hgemm_q = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn,
                             float beta) {
        if (w.type == strata::kernels::fitq::kTypeFITQ) {
            const auto* fw = (const strata::kernels::fitq::DenseWeight*) w.q;
            if (fw == nullptr || beta != 0.0f ||
                !strata::kernels::fitq::dense_run(*fw, X16, ldx, Tn, Y, ldy, 1.0f, nullptr,
                                                  strata::kernels::fitq::Input::F16, s))
                std::fprintf(stderr, "glm prefill: FITQ projection failed (n %d k %d rows %d beta %.3f)\n", N, Kd, Tn,
                             beta);
            return;
        }
        if (beta == 0.0f && gemm_i8(w, N, Kd, X16, ldx, Y, ldy, Tn)) return;
#if defined(STRATA_USE_HIP)
        if (!S->lt_tried) {
            S->lt_tried = true;
            // (a hipBLASLt tuning table is read only on the library path: STRATA_HIP_OWN_GEMM=0)
            if (getenv("STRATA_HIPBLASLT_TUNING") && !strata::hipgemm::own_on()) {
                auto lt = std::make_unique<strata::prefill::Gemm>();
                std::string lt_err;
                if (lt->init_external(F->cs, S->w16, S->w16_elems, S->ws, S->ws_bytes, lt_err))
                    S->lt = std::move(lt);
                else
                    std::fprintf(stderr, "glm prefill: hipBLASLt GEMM unavailable (%s)\n", lt_err.c_str());
            }
        }
        if (S->lt) S->lt->rebind(S->w16, S->w16_elems, S->ws, S->ws_bytes);
#endif
        // an EXL3 weight: reconstructed in slices of whole 128-row output rotation blocks (at a sub-batch's 1-2K rows
        // the decode once + cuBLAS beat exl3::gemm_rows, which decodes again for every 32 rows: KDA projections 2.3 vs
        // 3.3 s over 9 GPUs for a 6.4K-token prompt)
        const bool x3w = w.type == strata::kernels::exl3::kTypeEXL3;
#if defined(STRATA_MOE_OWN)
        namespace q8d = strata::prefill::q8d;
        if (S->q8_xq != nullptr && w.type != 8 && q8d_type(w.type, g) && w.q != nullptr && N >= 1024 && beta == 0.0f &&
            Tn <= S->q8_rows && Kd <= S->q8_kmax && q8d::usable(N, Kd) && ldx % 8 == 0 && S->wc != nullptr && T > S->sub) {
            const void* W = nullptr;
            for (const auto& p : S->wc_at)
                if (p.first == w.q) W = S->wc + p.second;
            const int64_t need = ((int64_t) (q8d::bytes(N, Kd) / 2) + 127) / 128 * 128;
            const int step = (int) std::min<int64_t>(N, S->w16_elems / Kd / 128 * 128);   // (whole tiles of rows)
            if (W == nullptr && step >= 128 && S->wc_used + need <= S->wc_elems) {
                uint8_t* d = reinterpret_cast<uint8_t*>(S->wc + S->wc_used);
                for (int r0 = 0; r0 < N; r0 += step) {
                    const int n = std::min(step, N - r0);
                    strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, S->w16, s);
                    q8d::quantize(S->w16, Kd, Kd, n, d + q8d::bytes(r0, Kd), s);
                }
                S->wc_at.emplace_back(w.q, S->wc_used);
                S->wc_used += need;
                W = d;
            }
            if (W != nullptr) {
                q8d::quantize(X16, Kd, ldx, Tn, S->q8_xq, s);
                q8d::gemm(W, N, Kd, S->q8_xq, Tn, Y, ldy, s);
                return;
            }
        }
        if (S->q8_xq != nullptr && w.type == 8 && w.q != nullptr && N >= 1024 && beta == 0.0f && Tn <= S->q8_rows &&
            Kd <= S->q8_kmax && q8d::usable(N, Kd) && ldx % 8 == 0) {
            q8d::quantize(X16, Kd, ldx, Tn, S->q8_xq, s);
            const void* W = nullptr;
            const int64_t need = ((int64_t) (q8d::bytes(N, Kd) / 2) + 127) / 128 * 128;
            if (S->wc != nullptr && T > S->sub) {   // (unpacked once a layer, as the FP16 copies below)
                for (const auto& p : S->wc_at)
                    if (p.first == w.q) W = S->wc + p.second;
                if (W == nullptr && S->wc_used + need <= S->wc_elems) {
                    W = S->wc + S->wc_used;
                    q8d::unpack(w.q, N, Kd, (void*) W, s);
                    S->wc_at.emplace_back(w.q, S->wc_used);
                    S->wc_used += need;
                }
            }
            if (W != nullptr) {
                q8d::gemm(W, N, Kd, S->q8_xq, Tn, Y, ldy, s);
                return;
            }
            const int step = (int) std::min<int64_t>(N, S->w16_elems * 2 / (int64_t) q8d::bytes(128, Kd) * 128);
            if (step >= 128) {
                for (int r0 = 0; r0 < N; r0 += step) {
                    const int n = std::min(step, N - r0);
                    q8d::unpack((const uint8_t*) w.q + (size_t) r0 * (Kd / 32) * 34, n, Kd, S->w16, s);
                    q8d::gemm(S->w16, n, Kd, S->q8_xq, Tn, Y + r0, ldy, s);
                }
                return;
            }
        }
#endif
        if (S->wc != nullptr && T > S->sub && !x3w && w.q != nullptr) {   // (several sub-batches: widened once a layer)
            const uint16_t* W = kept16(w, N, Kd);
            if (W != nullptr) {
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, Tn, Kd, &one, W, CUDA_R_16F, Kd, X16, CUDA_R_16F,
                                     ldx, &beta, Y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm f16");
                return;
            }
        }
        int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w16_elems / Kd));
        if (x3w) rows = std::max(128, rows / 128 * 128);
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            if (w.type == gf::kTypeBF16)
                gb::bf16_to_f16((const uint16_t*) w.q + (size_t) r0 * Kd, S->w16, (int64_t) n * Kd, s);
            else if (w.type == gf::kTypeF32)   // (ISTA's Qwen3.8: the injects, BF16 in the GGUF, widened at load)
                gb::f32_to_f16((const float*) w.q + (size_t) r0 * Kd, S->w16, (int64_t) n * Kd, s);
            else if (x3w)
                strata::kernels::exl3::reconstruct_rows(
                    strata::kernels::exl3::view(*(const strata::kernels::exl3::Mat*) w.q, r0, n), S->w16, false, s);
            else
                strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, S->w16, s);
#if defined(STRATA_USE_HIP)
            if (S->lt && ldx == Kd) {
                S->lt->f16(X16, S->w16, Y + r0, Tn, n, Kd, ldy, beta);
                continue;
            }
#endif
            blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &one, S->w16, CUDA_R_16F, Kd, X16,
                                 CUDA_R_16F, ldx, &beta, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "gemm f16");
        }
    };
    // Y[t][N] = X[t][Kd] (F32 rows, contiguous) . W[N][Kd]^T through MMQ (the weights as stored, X as q8_1) - the dense
    // qwen35's projections, where its FFN buffers exist (prefill_setup_own); false: not taken (the caller's FP16 GEMM)
    // STRATA_DENSE_I8 (RTX 50): a dense model's products over int8 weights unpacked once a layer half and chunk
    // (i8_tile.hpp) - from i8_min tokens a chunk on, under which the unpacking costs more than it saves.  i8_pack: the
    // packed matrix, null: not taken
    static const int i8_min = [] { const char* v = getenv("STRATA_DENSE_I8_MIN"); return v == nullptr ? 1024 : std::max(1, std::atoi(v)); }();
    static const int i8_part = [] { const char* v = getenv("STRATA_DENSE_I8"); return v == nullptr ? 1 : std::atoi(v); }();   // 2: the FFN alone, 3: the projections alone
    const auto i8_reset = [&] { S->i8_at.clear(); S->i8_used = 0; };
    const auto i8_pack = [&](const WSlot& w, int64_t N, int64_t Kd) -> const void* {
        if (S->i8_w == nullptr || T < i8_min || w.q == nullptr || w.type == 8 || !int8_dense(w.type, N, Kd) || !i8t::usable(N, Kd)) return nullptr;
        for (const auto& p : S->i8_at)
            if (p.first == w.q) return S->i8_w + p.second;
        const size_t need = (i8t::w_bytes(N, Kd) + 255) / 256 * 256;
        const int64_t step = std::min<int64_t>(N, S->w16_elems / Kd);
        if (S->i8_used + need > S->i8_bytes || step < 1) return nullptr;
        uint8_t* d = S->i8_w + S->i8_used;
        for (int64_t r0 = 0; r0 < N; r0 += step) {
            const int64_t n = std::min(step, N - r0);
            strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, S->w16, s);
            i8t::pack_w(S->w16, r0, n, N, Kd, d, s);
        }
        S->i8_at.emplace_back(w.q, S->i8_used);
        S->i8_used += need;
        return d;
    };
    const auto mmq_gemm = [&](const WSlot& w, int N, int Kd, const float* X, float* Y, int Tn) -> bool {
        if (S->dq == nullptr || S->dq_off || !int8_dense(w.type, N, Kd) || Kd % 512 != 0 || N % 128 != 0 ||
            Kd > (S->dq_kmax > 0 ? S->dq_kmax : (int64_t) g.n_ff_dense) ||
            w.q == nullptr)
            return false;
        if (const void* W = i8_part != 2 ? i8_pack(w, N, Kd) : nullptr) {
            for (int t0 = 0; t0 < Tn; t0 += S->dq_rows) {
                const int tn = std::min(S->dq_rows, Tn - t0);
                i8t::pack_x(X + (size_t) t0 * Kd, tn, Kd, Kd, S->dq_hq, s);
                i8t::gemm(W, N, Kd, S->dq_hq, tn, Y + (size_t) t0 * N, N, s);
            }
            return true;
        }
        for (int t0 = 0; t0 < Tn; t0 += S->dq_rows) {
            const int tn = std::min(S->dq_rows, Tn - t0);
            const int32_t hb[2] = {0, tn};
            cudaMemcpyAsync(S->dq_bounds, hb, sizeof hb, cudaMemcpyHostToDevice, s);
#if defined(STRATA_MOE_OWN)
            if (own_dense(w.type, N, Kd)) {
                own::quantize(X + (size_t) t0 * Kd, nullptr, S->dq_hq, Kd, Kd, tn, s, own::needs_sums(w.type));
                own::Set os;
                os.w = w.q;
                os.stride = 0;
                os.n = 1;
                os.bounds = S->dq_bounds;
                os.host_bounds = hb;
                os.row0 = 0;
                os.rows = tn;
                os.xq = S->dq_hq;
                os.dst = Y + (size_t) t0 * N;
                os.ld = N;
                S->oq->down(os, w.type, N, Kd, 0, s);
                continue;
            }
#endif
            mmq::quantize(X + (size_t) t0 * Kd, nullptr, S->dq_hq, w.type, Kd, Kd, tn, s);
            mmq::Product p;
            p.w = w.q;
            p.type = w.type;
            p.w_rows = N;
            p.w_cols = Kd;
            p.expert_bytes = mmq::matrix_bytes(w.type, N, Kd);
            p.n = 1;
            p.xq = S->dq_hq;
            p.bounds = S->dq_bounds;
            p.ids = S->dq_iota;
            p.total_rows = tn;
            p.max_rows = tn;
            p.dst = Y + (size_t) t0 * N;
            p.ld_dst = N;
            S->mq->run(p, s);
        }
        return true;
    };
    // qwen4exp's hyper-connection over the chunk, in sub-batches (fast_q4x_layers' q4x_mix): R += out . 2 sigmoid(the
    // writer's inject / hc) (out: null = none), the streams normed, inject = inject_w . xn (inj_out: null = none), the
    // low rank silu(down . xn / hc), gate = up . lo and x = mean_c xn[c] sigmoid(gate[c]) (and x16); w: 0 attention,
    // 1 FFN; combine_only: the combine alone (layer 1's PLE comes between it and the mix)
    const auto q4_mix = [&](int il, int w, const float* out, const float* inj_prev, float* inj_out, bool combine_only) {
        const auto& H = F->L[(size_t) il].hc4[w];
        const int HE = g.hc * E, LR = g.hc_lr;
        // STRATA_Q4X_HC_FP16 (default on): the normed streams written once, as FP16.  STRATA_Q4X_HC_SUB: rows a pass
        // (0: the mixers' sub-batch; RTX 5090, 32K: 256 / 512 / 1024 rows 10.7 / 11.2 / 11.4K tok/s)
        static const bool x16_only = [] { const char* v = getenv("STRATA_Q4X_HC_FP16"); return v == nullptr || std::atoi(v) != 0; }();
        static const int hs_env = [] { const char* v = getenv("STRATA_Q4X_HC_SUB"); return v != nullptr ? std::atoi(v) : 0; }();
        const int hsub = hs_env > 0 ? std::min(hs_env, S->sub) : S->sub;
        for (int t0 = 0; t0 < T; t0 += hsub) {
            const int tn = std::min(hsub, T - t0);
            Carve c{S->uni};
            Q4xBufs Q = carve_q4x(c, (size_t) tn, g);
            const float* o = out != nullptr ? out + (size_t) t0 * E : nullptr;
            const float* ip = inj_prev != nullptr ? inj_prev + (size_t) t0 * g.hc : nullptr;
            if (x16_only)
                q35::hc4_combine_norm16(S->R + (size_t) t0 * HE, o, ip, g.hc, H.norm, g.norm_eps, E, g.hc, tn, Q.xn16, s);
            else
                q35::hc4_combine_norm(S->R + (size_t) t0 * HE, o, ip, g.hc, H.norm, g.norm_eps, E, g.hc, tn, Q.xn, s);
            S->mark2("q4_hc.norm", s);
            if (combine_only) continue;
            if (!x16_only) gb::f32_to_f16(Q.xn, Q.xn16, (int64_t) tn * HE, s);
            S->mark2("q4_hc.f16", s);
            hgemm_q(H.down, LR, HE, Q.xn16, HE, Q.lo, LR, tn, 0.0f);
            if (inj_out != nullptr) hgemm_q(H.inject, g.hc, HE, Q.xn16, HE, inj_out + (size_t) t0 * g.hc, g.hc, tn, 0.0f);
            S->mark2("q4_hc.down", s);
            q35::silu_scale(Q.lo, tn * LR, 1.0f / (float) g.hc, s);
#if defined(STRATA_MOE_OWN)
            if (x16_only) {   // (the up product and the mix in one launch: the gates never reach memory)
                namespace q8d = strata::prefill::q8d;
                const void* W = nullptr;
                if (S->q8_xq != nullptr && H.up.type == 8 && g.hc == 4 && E % 128 == 0 && LR <= S->q8_kmax && tn <= S->q8_rows &&
                    q8d::usable(HE, LR)) {
                    const int64_t need = ((int64_t) (q8d::bytes(HE, LR) / 2) + 127) / 128 * 128;
                    if (S->wc != nullptr && T > hsub) {
                        for (const auto& p : S->wc_at)
                            if (p.first == H.up.q) W = S->wc + p.second;
                        if (W == nullptr && S->wc_used + need <= S->wc_elems) {
                            W = S->wc + S->wc_used;
                            q8d::unpack(H.up.q, HE, LR, (void*) W, s, 4);
                            S->wc_at.emplace_back(H.up.q, S->wc_used);
                            S->wc_used += need;
                        }
                    } else if (need <= S->w16_elems) {
                        q8d::unpack(H.up.q, HE, LR, S->w16, s, 4);
                        W = S->w16;
                    }
                }
                if (W != nullptr) {
                    q8d::quantize(Q.lo, LR, LR, tn, S->q8_xq, s);
                    q8d::gate_mix(W, HE, LR, S->q8_xq, tn, Q.xn16, S->x + (size_t) t0 * E, S->x16 + (size_t) t0 * E, s);
                    S->mark2("q4_hc.up", s);
                    continue;
                }
            }
#endif
            gb::f32_to_f16(Q.lo, Q.lo16, (int64_t) tn * LR, s);
            // (the other types - Qwen3.8-Flash-Next's BF16 - the same way over FP16 weights; STRATA_Q4X_HC_MIX=0: apart)
            static const bool mix_on = [] { const char* v = getenv("STRATA_Q4X_HC_MIX"); return v == nullptr || std::atoi(v) != 0; }();
            if (x16_only && mix_on && H.up.q != nullptr && H.up.type != strata::kernels::exl3::kTypeEXL3 &&
                q35::hc4_gate_mix16_ok(E, g.hc, LR)) {
                const uint16_t* W = S->wc != nullptr && T > hsub ? kept16(H.up, HE, LR) : nullptr;
                if (W == nullptr && (int64_t) HE * LR <= S->w16_elems) {
                    if (H.up.type == gf::kTypeBF16) gb::bf16_to_f16((const uint16_t*) H.up.q, S->w16, (int64_t) HE * LR, s);
                    else if (H.up.type == gf::kTypeF32) gb::f32_to_f16((const float*) H.up.q, S->w16, (int64_t) HE * LR, s);
                    else strata::kernels::dequant_f16(H.up.type, H.up.q, 0, HE, LR, S->w16, s);
                    W = S->w16;
                }
                if (W != nullptr) {
                    q35::hc4_gate_mix16(W, Q.lo16, LR, Q.xn16, E, tn, S->x + (size_t) t0 * E, S->x16 + (size_t) t0 * E, s);
                    S->mark2("q4_hc.up", s);
                    continue;
                }
            }
            hgemm_q(H.up, HE, LR, Q.lo16, LR, Q.gate, HE, tn, 0.0f);
            S->mark2("q4_hc.up", s);
            if (x16_only)
                q35::hc4_mix16(Q.xn16, Q.gate, E, g.hc, tn, S->x + (size_t) t0 * E, S->x16 + (size_t) t0 * E, s);
            else
                q35::hc4_mix(Q.xn, Q.gate, E, g.hc, tn, S->x + (size_t) t0 * E, s);
            S->mark2("q4_hc.mix", s);
        }
        if (!combine_only && !x16_only) gb::f32_to_f16(S->x, S->x16, (int64_t) T * E, s);
        S->mark("q4_hc", s);
    };
    // qwen4exp's PLE (layer 1) over the chunk: the rows' n-gram hashes on the host (the token path's ple_toks carry
    // the history), the table rows in one batched read, then key / value as GEMMs and the postops in sub-batches (the
    // conv history advances across them) - R += gated + silu(conv)
    const auto q4_ple = [&](int64_t p0, std::string& e) -> bool {
        namespace k = strata::kernels;
        const int HE = g.hc * E;
        if (S->toks_h.size() != (size_t) T) { e = "glm prefill: qwen4exp has no host token ids"; return false; }
        if (F->ple_issued) {   // (a token whose layers never ran)
            if (!F->ple->collect(F->ple_emb_h, e)) return false;
            F->ple_issued = false;
        }
        const size_t nt = F->ple_toks.size();
        if (p0 < 0 || (size_t) (p0 + T) > nt) { e = "glm prefill: qwen4exp's PLE history is shorter than the context"; return false; }
        for (int t = 0; t < T; ++t) F->ple_toks[(size_t) (p0 + t)] = S->toks_h[(size_t) t];
        std::vector<int32_t> prev((size_t) T * 2);
        for (int t = 0; t < T; ++t) {
            const int64_t p = p0 + t;
            prev[(size_t) t * 2] = p >= 2 ? F->ple_toks[(size_t) (p - 2)] : -1;
            prev[(size_t) t * 2 + 1] = p >= 1 ? F->ple_toks[(size_t) (p - 1)] : -1;
        }
        const k::PleConsts& consts = F->ple_c;
        std::vector<uint32_t> rows((size_t) T * k::PLE_N_HEADS);
        k::ngram_rows(S->toks_h.data(), prev.data(), T, consts, rows.data());
        // (a table in RAM: the rows go to the GPU as they are stored and are decoded there - 47 MB instead of 335 for a
        // 32K chunk, no FP32 rows on the host; STRATA_PREFILL_RAW_ROWS=0: decoded on the host)
        const int rt = raw_rows_on() ? F->ple->row_type() : -1;
        const bool raw = rt >= 0 && k::dequant_bf16_supported(rt) && g.ple_hd % 32 == 0;
        const size_t rtok = (size_t) k::PLE_N_HEADS * F->ple->row_bytes();   // a token's rows
        const size_t pf_want = raw ? ((size_t) T * rtok + 3) / 4 : (size_t) T * E;
        if (F->ple_pf_n < pf_want) {
            if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "glm prompt PLE buffer", e)) return false;
            if (!glmfast::host_rows_grow(F->ple_pf_h, F->ple_pf_n, F->ple_pf_pageable, pf_want,
                                         "glm prefill: qwen4exp's PLE rows", e))
                return false;
        }
        // (the previous chunk's copies out of it are long done: every MoE layer syncs the stream)
        if (raw) {
            uint8_t* out = reinterpret_cast<uint8_t*>(F->ple_pf_h);
            const int nj = F->workers != nullptr && T >= 256 ? 16 : 1;
            const auto job = [&](int j) { F->ple->gather_raw(rows.data(), (size_t) T * j / nj, (size_t) T * (j + 1) / nj, out); };
            if (nj > 1) F->workers->run(nj, job);
            else job(0);
        } else if (!F->ple->gather_batch(rows.data(), (size_t) T, F->ple_pf_h, e)) { e = "qwen4exp: PLE: " + e; return false; }
        for (int t0 = 0; t0 < T; t0 += S->sub) {
            const int tn = std::min(S->sub, T - t0);
            Carve c{S->uni};
            Q4xBufs Q = carve_q4x(c, (size_t) tn, g);
            if (raw) {
                cudaMemcpyAsync(Q.emb, reinterpret_cast<const uint8_t*>(F->ple_pf_h) + (size_t) t0 * rtok, (size_t) tn * rtok,
                                cudaMemcpyHostToDevice, s);
                k::dequant_f16(rt, Q.emb, 0, tn, E, Q.emb16, s);
            } else {
                cudaMemcpyAsync(Q.emb, F->ple_pf_h + (size_t) t0 * E, (size_t) tn * E * sizeof(float), cudaMemcpyHostToDevice, s);
                gb::f32_to_f16(Q.emb, Q.emb16, (int64_t) tn * E, s);
            }
            hgemm_q(F->ple_key_w, HE, E, Q.emb16, E, Q.key, HE, tn, 0.0f);
            hgemm_q(F->ple_val_w, E, E, Q.emb16, E, Q.val, E, tn, 0.0f);
            k::native_ple_postops_batch(Q.key, S->R + (size_t) t0 * HE, Q.val, F->ple_hist, F->ple_w, Q.qn, Q.gated,
                                        Q.gate4, tn, (void*) s, E);
        }
        abl_res(S->R, T * g.hc, E, s);   // (the PLE's rows are a residual write too, as V4.1's Engram)
        S->mark("q4_ple", s);
        return true;
    };
    // qwen4exp's attention over a sub-batch (after attn_prep_rows wrote its K / V rows and normed, rotated q): every
    // row's indexer key into the block keys; the rows up to 2,051 cells attend densely (exact: the selection is every
    // cell), the later ones to their own selection (fast_qwen35_attn's), kQ4Grp rows' scores and selections at a time
    const auto q4_attn = [&](int il, int64_t pt0, int tn, const float* xs, const float* q, float* ao, const Q4xBufs& Q,
                             std::string& e) -> bool {
        namespace k = strata::kernels;
        const auto& Ly = F->L[(size_t) il];
        const k::QsaShapes sh = k::qsa_real_shapes();
        const int D = g.head_dim, HDq = g.n_head * D, KV = g.attn_head_kv * D, ID = g.idx_key, IH = g.idx_heads;
        const float scale = 1.0f / std::sqrt((float) D);
        if (Ly.q4_pooled == nullptr) { e = "glm prefill: qwen4exp's attention layer has no block keys"; return false; }
        auto& hs = S->q4_steps_h;
        hs.assign((size_t) tn * (4 + IH), 0);
        for (int t = 0; t < tn; ++t) {
            k::qsa_step_fill(hs.data() + (size_t) t * 4, pt0 + t, sh);
            for (int h = 0; h < IH; ++h) hs[(size_t) tn * 4 + (size_t) t * IH + h] = (int32_t) (pt0 + t);
        }
        cudaMemcpyAsync(Q.steps, hs.data(), (size_t) tn * 4 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(Q.ipos, hs.data() + (size_t) tn * 4, (size_t) tn * IH * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        sgemm_bf16((const uint16_t*) Ly.q4_ik.q, ID, E, xs, E, Q.kraw, ID, tn, 1.0f);
        const k::QsaIndexerBuffers ib{Ly.q4_tail, Ly.q4_dead, Ly.q4_pooled, Ly.q4_bpos};
        // STRATA_Q4X_QSA_BATCH (default on; on HIP from v1.3.263, #72): the sub-batch's indexer keys in two launches,
        // not one a row, and below a group's attention in one launch, not two a row; the same bytes either way
        static const bool qsa_batch = [] { const char* v = getenv("STRATA_Q4X_QSA_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
        if (qsa_batch)
            k::indexer_key_append_rows(Q.kraw, ID, pt0, tn, 0, Ly.q4_ikn, g.norm_eps, ib, sh, F->q4_cos, F->q4_sin,
                                       (void*) s);
        else
            for (int t = 0; t < tn; ++t)
                k::indexer_key_append(Q.kraw + (size_t) t * ID, Q.steps + (size_t) t * 4 + k::kStepPos, 0, Ly.q4_ikn,
                                      g.norm_eps, ib, sh, F->q4_cos, F->q4_sin, (void*) s);
        // Qwen4-35B has 16 query heads a KV head, a shape attn_decode gives to attn_split: attn_decode_rows then declined
        // and every row took its own gather + attention (half of a 32K prompt). The prompt takes the batched kernel for
        // any group (the same softmax, summed in another order). STRATA_Q4X_QSA_ANY=0: a row at a time again
        static const bool pf_any = [] { const char* v = getenv("STRATA_Q4X_QSA_ANY"); return v == nullptr || std::atoi(v) != 0; }();
        const int64_t wmax = sh.idx_top_k + sh.idx_block - 1;   // the rows below see every cell
        const int nd = (int) std::max<int64_t>(0, std::min<int64_t>(tn, wmax - pt0));
        // (the one-pass tensor-core kernel where it takes the cache's type, as qwen35's attention below)
        static const bool old_attn = getenv("STRATA_Q35_PATTN") != nullptr;
        if (nd > 0 && ((q35_kv_ != 0 && q35_kv_ != 2) || old_attn ||
                       !strata::kernels::fpa::attn(q, Ly.kc, Ly.vc, 0, g.n_head, g.attn_head_kv, D, pt0, nd, 0, scale, ao, s, q35_kv_)))
            q35::attn_prompt(q, Ly.kc, Ly.vc, g.n_head, g.attn_head_kv, D, pt0, nd, scale, ao, s, q35_kv_);
        const int ns = tn - nd;
        if (ns <= 0) return true;
        float* iq = Q.iq;
        sgemm_bf16((const uint16_t*) Ly.q4_iq.q, IH * ID, E, xs + (size_t) nd * E, E, iq, IH * ID, ns, 1.0f);
        k::rms_norm_weighted(iq, Ly.q4_iqn, (int64_t) ns * IH, ID, g.norm_eps, (void*) s);
        k::rope_neox_apply(iq, iq, (int64_t) ns * IH, ID, g.n_rot, F->q4_cos, F->q4_sin, Q.ipos + (size_t) nd * IH,
                           (void*) s);
        const int G = F->q4_grp;
        S->mark2("q4_qsa.idx", s);
        for (int r0 = 0; r0 < ns; r0 += G) {
            const int ng = std::min(G, ns - r0);
            const int32_t* st = Q.steps + (size_t) (nd + r0) * 4;
            // (#72, sh-Tx2Lym) only the blocks the group's rows reach: the launch went over every block of the
            // context, ~85% of them returning at once at 256K (the same scores: past the reach nothing was written)
            const int64_t reach = (pt0 + nd + r0 + ng) / sh.idx_block + 1;
            // (the shared-read path takes the tensor-core scores with it: 3xTF32, FP32-level, another summation order)
            if (F->q4_pf_union == nullptr ||
                !k::qsa_block_scores_tc(Ly.q4_pooled, Ly.q4_dead, iq + (size_t) r0 * IH * ID, st, ng, F->q4_max_blocks,
                                        sh, F->q4_pf_scores, (void*) s, reach))
                k::qsa_block_scores(Ly.q4_pooled, Ly.q4_dead, iq + (size_t) r0 * IH * ID, st, ng, F->q4_max_blocks, sh,
                                    F->q4_pf_scores, (void*) s, reach);
            S->mark2("q4_qsa.score", s);
            k::qsa_block_topk(F->q4_pf_scores, st, ng, F->q4_max_blocks, F->q4_cap, sh, F->q4_pf_ids, (void*) s);
            S->mark2("q4_qsa.topk", s);
            // the group's rows at once, each over its own selection read in place (else a row at a time through a
            // gathered copy)
            // STRATA_Q4X_QSA_ROW: each row over its own selection on tensor cores (qsa_row_attn.hpp; 1 / 0: on / off)
            static const int row_env = [] { const char* v = getenv("STRATA_Q4X_QSA_ROW"); return v == nullptr ? -1 : std::atoi(v); }();
#if defined(STRATA_USE_HIP)
            const bool by_row = row_env != 0;   // (gfx12, where q4x_qsa_setup found the kernel; the union kernel is CUDA's)
#else
            // (8 query heads a KV head: from an RTX 50 on, where it was measured - 32K 20,100 -> 21,700 tok/s against the
            // groups below; older cards keep the groups)
            const bool by_row = row_env >= 0 ? row_env != 0 : g.n_head == 12 * g.attn_head_kv || k::qsa_row_attn_first();
#endif
            if (by_row && F->q4_pf_union != nullptr &&
                k::qsa_row_attn(q + (size_t) (nd + r0) * HDq, Ly.kc, Ly.vc, F->q4_pf_ids, st, F->q4_cap, ng, g.n_head,
                                g.attn_head_kv, D, scale, ao + (size_t) (nd + r0) * HDq, s)) {
                S->mark2("q4_qsa.attn", s);
                continue;
            }
            // groups of 8 rows that read a cell's K / V once, on tensor cores (allocated only where it applies)
            const int nsp = F->q4_pf_union != nullptr ? k::qsa_group_splits(ng, g.attn_head_kv) : 0;
            if (F->q4_pf_union != nullptr &&
                k::qsa_group_attn(q + (size_t) (nd + r0) * HDq, Ly.kc, Ly.vc, F->q4_pf_ids, st, F->q4_cap, ng,
                                  (int) (pt0 + nd + r0 + ng), g.n_head, g.attn_head_kv, D, scale, F->q4_pf_union,
                                  F->q4_pf_part, nsp, s)) {
                S->mark2("q4_qsa.attn", s);
                q35::attn_merge_rows(F->q4_pf_part, ng, g.n_head, nsp, ao + (size_t) (nd + r0) * HDq, s);
                S->mark2("q4_qsa.merge", s);
                continue;
            }
            if (qsa_batch && F->q4_pf_part != nullptr &&
                q35::attn_decode_rows(q + (size_t) (nd + r0) * HDq, Ly.kc, Ly.vc, F->q4_pf_ids, F->q4_cap, st, ng,
                                      F->q4_cap, g.n_head, g.attn_head_kv, D, scale, F->q4_pf_part,
                                      ao + (size_t) (nd + r0) * HDq, s, 0, q35_kv_, pf_any)) {
                S->mark2("q4_qsa.attn", s);
                continue;
            }
            for (int j = 0; j < ng; ++j) {
                const int t = nd + r0 + j;
                const int w = (int) k::qsa_selection_width(pt0 + t + 1, sh);
                q35::gather_rows(Ly.kc, Ly.vc, F->q4_pf_ids + (size_t) j * F->q4_cap, w, KV, F->q4_ks, F->q4_vs, s, q35_kv_);
                q35::attn_decode(q + (size_t) t * HDq, F->q4_ks, F->q4_vs, g.n_head, g.attn_head_kv, D, w, scale,
                                 F->q35_part, ao + (size_t) t * HDq, s);
            }
        }
        S->mark("q4_qsa", s);
        return true;
    };
#if defined(STRATA_MOE_OWN)
    // the MoE layers' wide output window (at the experts' products), as far as the layer's types decide it
    static const bool wide_env = [] {
        const char *v = getenv("STRATA_PREFILL_WIDE"), *o = getenv("STRATA_PREFILL_XQ_ONCE");
        return (v == nullptr || std::atoi(v) != 0) && (o == nullptr || std::atoi(o) != 0);
    }();
    const auto wide_type = [&](const auto& Ly) {
        return wide_env && g.qwen35() && E % 4 == 0 && 4 * g.n_ff_exp <= E && own_gate_up(Ly, g) && own_down(Ly, g) &&
               !own_down_tail(Ly.d_type, g) && S->x16 != nullptr && own::sets_wide(Ly.gu_type, g.n_ff_exp, E, true) &&
               own::sets_wide(Ly.d_type, E, g.n_ff_exp, false);
    };
    // (a long chunk of such a layer gives the CPU no experts: a few hundred of its 320K rows there cost it that window
    // and every x a copy to the host - Qwen3.8-Flash-Next, 32K.  A 5K prompt keeps them: 5.75 -> 5.93K tok/s)
#if defined(STRATA_USE_HIP)
    // (an AI PRO R9700 beside a Ryzen AI Max+: the CPU's share is worth more than the window there - the same model,
    // 19K / 25K / 43K / 60K prompts: 2,104 / 2,434 / 2,282 / 2,327 tok/s with it, 1,959 / 2,317 / 2,143 / 2,276 without)
    constexpr bool wide_long = false;
#else
    const bool wide_long = T >= 8192 && getenv("STRATA_GLM_PREFILL_CPU") == nullptr &&
                           (int64_t) T * K > 2 * (int64_t) moe_window_rows((size_t) T, g);
#endif
#else
    const auto wide_type = [&](const auto&) { return false; };
    constexpr bool wide_long = false;
#endif
    // the mHC read half for the whole chunk: (write half of the previous block,) mix dots, gates, x / x16
    const auto hc_read = [&](const float* block_out, const uint16_t* fn, const void* fn8, const float* scale,
                             const float* base, const float* norm, const float* pre_use = nullptr,
                             float* pre_out = nullptr) {
        gb::hc_update(block_out, S->R, S->post, S->comb, S->ss, T, E, s);
        sgemm_bf16(fn, 24, 4 * E, S->R, 4 * E, S->mix, 24, T, 1.0f, fn8);
        gb::HcFinishArgs h;
        h.mix = S->mix;
        h.ss = S->ss;
        h.R = S->R;
        h.w_scale = scale;
        h.w_base = base;
        h.norm_w = norm;
        h.norm_eps = g.norm_eps;
        h.hc_eps = g.hc_eps;
        h.iters = g.sinkhorn_iters;
        h.n_embd = E;
        h.T = T;
        h.pre = pre_out != nullptr ? pre_out : S->pre;
        h.pre_use = pre_use;
        h.post = S->post;
        h.comb = S->comb;
        h.x = S->x;
        h.x16 = S->x16;
        h.eps_out = g.ernie && g.er_hc_eps_out ? 1 : 0;
        gb::hc_finish(h, s);
    };

    // GLM_CB_DIR seam dumps of the chunk's LAST row, under the token path's names (debug only, synchronous)
    static const char* cb_dir = getenv("GLM_PF_CB_DIR") != nullptr ? getenv("GLM_PF_CB_DIR") : getenv("GLM_CB_DIR");   // (GLM_PF_CB_DIR: apart from the token path's)
    // A single-device prompt chunk only conditions later tokens; decode computes the last prompt token and its
    // logits separately. The terminal layer's outputs have no reader unless NextN is loaded. Keep its mixer/cache
    // updates, but omit the output projection and FFN (including both mHC write halves). Split boundaries and seam
    // dumps consume these rows, so keep their full path. STRATA_GLM_PREFILL_TAIL_SKIP=0 is the A/B baseline.
    const char* tail_env = getenv("STRATA_GLM_PREFILL_TAIL_SKIP");
    const bool tail_skip = !prefill_logits && l0_ == 0 && l1_ == g.n_layers && split_next_ == nullptr && mtp_il_ < 0 && dsp_ == nullptr && q4d_ == nullptr && gigad_ == nullptr && ds32d_ == nullptr &&
                           inkd_ == nullptr &&   // (Inkling's DSpark reads the last application's head rows)
                           (cb_dir == nullptr || !cb_dir[0]) && (tail_env == nullptr || std::atoi(tail_env) != 0);
    const auto dump_row = [&](const std::string& name, const float* rows, int width, int row = -1) {
        if (cb_dir == nullptr || !cb_dir[0]) return;
        cudaStreamSynchronize(s);
        std::vector<float> buf((size_t) width);
        cudaMemcpy(buf.data(), rows + (size_t) (row < 0 ? T - 1 : row) * width, (size_t) width * sizeof(float),
                   cudaMemcpyDeviceToHost);
        if (FILE* f = std::fopen((std::string(cb_dir) + "/" + name + ".f32").c_str(), "wb")) {
            std::fwrite(buf.data(), 4, buf.size(), f);
            std::fclose(f);
        }
    };

    // ---- the disk reader: one thread for the chunk, reading the experts the MoE layers append - (layer, expert) in
    //      order - into the pinned landing ring, while the resident product and the RAM-tier groups run (Mercury,
    //      2.6k-token prompt: 5.1 -> 4.5 ms/token).  A layer appends its disk-only experts once its plan is known.
    //      From kPredT tokens on (STRATA_GLM_PREFILL_PRED_T=<tokens>, 0 = never), a layer also appends the NEXT MoE
    //      layer's whole disk-only set (a superset of what it will route), so those reads overlap its attention too.
    //      With the 12-slot ring it was slower (the reader could not get ahead); with the deep ring it pays from 2k
    //      chunks (Mercury 16k prompt at 2048-token chunks: 394 -> 417 tok/s).  A slot is refilled once the copy that
    //      read it ran (ev_land) and the layers moved past it.
    const int KL = S->nland;
    constexpr int kPredT = 1024;
    struct DiskQ {
        std::mutex mu;
        std::vector<std::pair<int, int>> q;
        std::atomic<int> n{0}, landed{0}, copied{0};
        std::atomic<bool> stop{false};
        int push(int il, int e) {
            std::lock_guard<std::mutex> lk(mu);
            q.emplace_back(il, e);
            n.store((int) q.size(), std::memory_order_release);
            return (int) q.size() - 1;
        }
    } dq;
    // STRATA_GLM_DISK_QD=<n>: experts read at once (one batch across the workers) when they are queued and their
    // slots free - an NVMe gives more with a few in flight (Uranus 1.87 -> 2.2 GB/s at 2, Mercury 2.65 -> 2.96).
    // Up to 32: on Windows each read has a fixed cost, so more in flight matter more (RX 7900 XTX, PCIe 4 NVMe,
    // with STRATA_GLM_READ_CHUNKS=1: 1.66 GB/s at 2 -> 4.27 GB/s at 16)
    static constexpr int kMaxDiskQd = 32;
    static const int disk_qd = [] {
        const char* v = getenv("STRATA_GLM_DISK_QD");
        return std::max(1, std::min(kMaxDiskQd, v ? std::atoi(v) : 2));
    }();
    // STRATA_GLM_DISK_READERS=<n>: n reader threads, each with one expert in flight (its three parts read whole), every
    // expert handed on the moment it and those before it landed - instead of one reader reading disk_qd experts at a
    // time across the workers and handing the batch on when all of it landed.  A DRAM-less NVMe (Kingston NV3) reads
    // 1.6 GB/s in the 256 KB pieces the workers read and 3.0 GB/s in 2 MB ones; a deeper batch bought short prompts the
    // throughput (514 tokens: 6.8 -> 5.9 s) but cost long ones the first expert's wait (8k tokens: 9.7 -> 10.7 s)
    static const int n_readers = [] {
        const char* v = getenv("STRATA_GLM_DISK_READERS");
        return v ? std::max(0, std::min(16, std::atoi(v))) : 0;
    }();
    std::atomic<int> rnext{0};
    std::mutex land_mu;
    std::vector<int> land_seq((size_t) std::max(1, KL), -1);
    const auto reader_one = [&] {
        cudaSetDevice(dev_);
        for (;;) {
            const int k = rnext.fetch_add(1);
            // (k >= KL: the slot's last reader, k - KL, has landed too - copied alone is not enough: a layer's skip
            // or groups_end moves copied past predicted experts never routed while their reads are still in flight,
            // and a reader for k then read into the same slot at once; landing first, the older read's land_seq
            // overwrote k's and landed never passed k - a prompt that waited for ever, the GPU idle (gfx1151, 1214
            // GSQ-RCO IQ1_M, STRATA_GLM_DISK_READERS=8, 2K prompt), and the slot's bytes two experts' mixed)
            for (int spin = 0; dq.n.load(std::memory_order_acquire) <= k ||
                               (k >= KL && (dq.copied.load(std::memory_order_acquire) < k - KL + 1 ||
                                            dq.landed.load(std::memory_order_acquire) < k - KL + 1));
                 ++spin) {
                if (dq.stop.load()) return;
                if (spin < 1024) std::this_thread::yield();
                else std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            cudaEventSynchronize(S->ev_land[(size_t) (k % KL)]);   // the slot's last copy (this chunk's or earlier)
            std::pair<int, int> it;
            {
                std::lock_guard<std::mutex> lk(dq.mu);
                it = dq.q[(size_t) k];
            }
            uint8_t* land = S->gpin + (size_t) (k % KL) * S->gstride;
            for (int part = 0; part < 3; ++part) fast_read_part(it.first, it.second, part, land, 0, 1);
            std::lock_guard<std::mutex> lk(land_mu);
            land_seq[(size_t) (k % KL)] = k;
            int l = dq.landed.load(std::memory_order_relaxed);
            while (land_seq[(size_t) (l % KL)] == l) ++l;
            dq.landed.store(l, std::memory_order_release);
        }
    };
    std::thread reader([&] {
        cudaSetDevice(dev_);
        if (n_readers > 0) {
            std::vector<std::thread> more;
            for (int i = 1; i < n_readers; ++i) more.emplace_back(reader_one);
            reader_one();
            for (auto& t : more) t.join();
            return;
        }
        // each part in pieces across the workers, as the decode's disk path (STRATA_GLM_READ_CHUNKS)
        static const int kChunks = [] {
            const char* v = getenv("STRATA_GLM_READ_CHUNKS");
            return std::max(1, std::min(16, v ? std::atoi(v) : 8));
        }();
        for (int k = 0;;) {
            while (dq.n.load(std::memory_order_acquire) <= k ||
                   (k >= KL && dq.copied.load(std::memory_order_acquire) < k - KL + 1)) {
                if (dq.stop.load()) return;
                std::this_thread::yield();
            }
            // this one, and the ones after it that are queued and whose slots are free already
            int nb = 1;
            while (nb < disk_qd && dq.n.load(std::memory_order_acquire) > k + nb &&
                   (k + nb < KL || dq.copied.load(std::memory_order_acquire) >= k + nb - KL + 1))
                ++nb;
            std::pair<int, int> it[kMaxDiskQd];
            uint8_t* land[kMaxDiskQd];
            for (int b = 0; b < nb; ++b) {
                cudaEventSynchronize(S->ev_land[(k + b) % KL]);   // the slot's last copy (this chunk's or earlier)
                std::lock_guard<std::mutex> lk(dq.mu);
                it[b] = dq.q[(size_t) (k + b)];
                land[b] = S->gpin + (size_t) ((k + b) % KL) * S->gstride;
            }
            F->workers->run(nb * 3 * kChunks, [&](int job) {
                const int b = job / (3 * kChunks), part = job % (3 * kChunks);
                fast_read_part(it[b].first, it[b].second, part / kChunks, land[b], part % kChunks, kChunks);
            });
            k += nb;
            dq.landed.store(k, std::memory_order_release);
        }
    });
    struct Joiner {
        std::thread& t;
        DiskQ& q;
        uint64_t& issued;
        ~Joiner() {
            q.stop.store(true);
            if (t.joinable()) t.join();
            issued += (uint64_t) q.n.load();
        }
    } joiner{reader, dq, S->disk_issued};
    // STRATA_GLM_PREFILL_PRED_T=<tokens>: the chunk size from which the next layer's disk set is read ahead (0 = never)
    static const int pred_t = [] {
        const char* v = getenv("STRATA_GLM_PREFILL_PRED_T");
        return v ? std::atoi(v) : kPredT;
    }();
    int pred_layer = -1, pred0 = 0;   // the predicted segment: its layer, first index and experts (ascending)
    std::vector<int> pred_e;
    // the experts of layer il that are neither resident in its main slots nor held by the RAM tier (ascending)
    const auto disk_only = [&](int il) {
        std::vector<int> v;
        const auto& P = F->lp[(size_t) F->tier_of(il)];
        const auto& RC = F->rc[(size_t) F->layer_rc[(size_t) F->tier_of(il)]];
        std::vector<char> res((size_t) g.n_expert, 0);
        std::lock_guard<std::mutex> lk(F->mu);
        for (int sl = 0; sl < P.n_main; ++sl)
            if (P.st[(size_t) sl] == FastState::kResident && P.key[(size_t) sl] >= 0) res[(size_t) P.key[(size_t) sl]] = 1;
        for (int e = 0; e < g.n_expert; ++e) {
            if (res[(size_t) e]) continue;
            const int rs = F->ram_of[(size_t) F->tier_of(il) * g.n_expert + e];
            if (rs >= 0 && RC.st[(size_t) rs] == FastState::kRHold) continue;
            const int vs = F->slot_of[(size_t) F->tier_of(il) * g.n_expert + e];   // a tail slot this prompt did not borrow
            if (vs >= 0 && P.st[(size_t) vs] == FastState::kResident) continue;
            v.push_back(e);
        }
        return v;
    };

    // ---- PRESTAGING: layer il's predicted experts -> pbuf on the copy stream, behind what it carries (the layer
    //      before's staged groups) and once the layer before has read pbuf (ev_pfree)
    // a long deepseek41 prompt's chunk before its cut (prefill_run): layers up to kv_cut only, kv_cut's FFN skipped
    const int kv_cut = pf_kv_cut_;
    const int moe_end = kv_cut >= 0 ? kv_cut : l1_;   // (MoE layers that read experts: before it)
    const auto next_moe = [&](int il) {
        while (il < moe_end && !F->L[(size_t) il].moe) ++il;
        return il < moe_end ? il : l1_;
    };
    // whether layer il's host experts go to the iGPU (abyss_igpu_rows: glm_fast's light row kernels on the APU's
    // integrated GPU, reading the RAM tier in place - an expert of ~20 rows 0.22 ms against ~1.2 on the 16 CPU
    // threads, Radeon 8060S).  STRATA_GLM_PREFILL_IGPU=0: the CPU threads.  A call it cannot take: the CPU threads.
    static const bool pf_igpu = [] {
        const char* v = getenv("STRATA_GLM_PREFILL_IGPU");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const auto igpu_lane = [&](int il) {
        const auto& Ly = F->L[(size_t) il];
        const auto ok = [](int t) { return t == 16 || t == 17 || t == 18 || t == 19; };
        return pf_igpu && F->igpu_rows != nullptr && ok(Ly.gu_type) && ok(Ly.d_type) && !Ly.mixed() && 2 * g.n_ff_exp <= E &&
               E % 256 == 0;
    };
    // a prestage in three steps: pre_plan (the candidates, the count, the first n sorted), pre_issue (copies [issued,
    // upto) into pbuf, an ev_pdone every kPreEv), pre_done (ev_pready, the layer pbuf now holds).  prestage(il) runs
    // them back to back; the early prestage (below, the CPU lane's layers) issues the first pieces from a feeder thread
    struct PreCand {
        double pred;
        int e, rs;
    };
    struct PrePlan {
        int il = -1, n = 0, issued = 0, early = 0;
        std::vector<PreCand> cand;
    };
    // layer il's count: the buffer's, or (STRATA_GLM_PRESTAGE_ADAPT=1) what its mixer's window took before
    const auto pre_want = [&](int il) {
        const auto& Ly = F->L[(size_t) il];
        const auto& P = F->lp[(size_t) F->tier_of(il)];
        // deepseek4 adapts by default (=0: the whole buffer): with the CPU lane's AVX-512 i-quant rows the host takes
        // the lightly routed experts the full buffer would have copied - Ryzen AI Max+ 395 + RTX 5090 on PCIe Gen4 x4,
        // UD-Q2_K_XL: a 5.6K prompt 693 -> 1065 tok/s, an 18K one 1752 -> 1720
        static const bool adapt = [&] {
            const char* v = getenv("STRATA_GLM_PRESTAGE_ADAPT");
            return v != nullptr && v[0] != '\0' ? std::atoi(v) != 0 : g.arch == 1;
        }();
        const int cap = std::min(S->NP, (int) std::min<size_t>(S->pbuf_carved / P.stride,
                                                                S->ev_pdone.size() * PrefillState::kPreEv));
        // (deepseek4 before its first lesson: 64 experts for a 5.6K-token chunk, the cap from ~14K tokens on - the best
        // fixed counts measured there, so a server's first prompt does not pay the whole buffer)
        // (with the iGPU taking the host's experts, ~5x the CPU threads' rate: 32 for 8K tokens - 24 to 40 measured best)
        const double first = igpu_lane(il) ? 32.0 / 8000.0 : 64.0 / 5600.0;
        const double rate = S->pre_rate[Ly.recr ? 0 : 1] > 0.0 ? S->pre_rate[Ly.recr ? 0 : 1]
                                                                 : (adapt && g.arch == 1 ? first : 0.0);
        return !adapt || rate <= 0.0 ? cap : std::max(std::min(cap, 16), std::min(cap, (int) std::lround(rate * T)));
    };
    const auto pre_sort = [](PrePlan& pp, int n0, int n1) {   // candidates [n0, n1) in place, the best first
        std::partial_sort(pp.cand.begin() + n0, pp.cand.begin() + n1, pp.cand.end(),
                          [](const PreCand& a, const PreCand& b) { return a.pred > b.pred; });
    };
    const auto pre_plan = [&](int il, PrePlan& pp) {
        pp = PrePlan{};
        if (S->pbuf == nullptr || T < kPreMinT || il >= exec_l1() || !F->L[(size_t) il].moe || F->layer_rc[(size_t) F->tier_of(il)] < 0 ||
            (tail_skip && il == g.n_layers - 1))   // the skipped terminal FFN reads no experts
            return;
        const auto& P = F->lp[(size_t) F->tier_of(il)];
        const auto& RC = F->rc[(size_t) F->layer_rc[(size_t) F->tier_of(il)]];
        const int NE = g.n_expert;
        // an expert's predicted rows: its share of this machine's routing (the usage profile, which the prompts
        // feed) and of the layer's last chunk, half each
        double us = 0.0, ls = 0.0;
        for (int e = 0; e < NE; ++e) us += F->usage[(size_t) F->tier_of(il) * NE + e];
        const auto& lc = S->last_cnt[(size_t) il];
        for (int c : lc) ls += c;
        {
            std::lock_guard<std::mutex> lk(F->mu);
            for (int e = 0; e < NE; ++e) {
                const size_t key = (size_t) F->tier_of(il) * NE + e;
                const int vs = F->slot_of[key];
                if (vs >= 0 && vs < P.n && P.st[(size_t) vs] == FastState::kResident && P.key[(size_t) vs] == e)
                    continue;   // in VRAM (a main slot, or a tail slot this prompt did not borrow)
                const int rs = F->ram_of[key];
                if (rs < 0 || RC.st[(size_t) rs] != FastState::kRHold) continue;   // (disk: the reader's)
                double sh = 0.0, w = 0.0;
                if (us > 0.0) sh += F->usage[key] / us, w += 1.0;
                if (ls > 0.0 && !lc.empty()) sh += lc[(size_t) e] / ls, w += 1.0;
                const double pred = (w > 0.0 ? sh / w : 1.0 / NE) * (double) T * K;
                if (pred >= kPreMinRows) pp.cand.push_back(PreCand{pred, e, rs});
            }
        }
        pp.n = (int) std::min<size_t>((size_t) pre_want(il), pp.cand.size());
        if (pp.n == 0) return;
        pre_sort(pp, 0, pp.n);
        pp.il = il;
    };
    const auto pre_issue = [&](PrePlan& pp, int upto) {
        const auto& Ly = F->L[(size_t) pp.il];
        const auto& P = F->lp[(size_t) F->tier_of(pp.il)];
        const auto& RC = F->rc[(size_t) F->layer_rc[(size_t) F->tier_of(pp.il)]];
        if (pp.issued == 0) {
            cudaStreamWaitEvent(F->copy, S->ev_pfree, 0);
            if (S->seed_s != nullptr) cudaStreamWaitEvent(F->copy, S->ev_seedp, 0);   // (the seed's copies out)
        }
        for (int j = pp.issued; j < upto; ++j) {
            cudaMemcpyAsync(S->pbuf + (size_t) j * P.stride, RC.base + (size_t) pp.cand[(size_t) j].rs * RC.stride, Ly.blob,
                            cudaMemcpyHostToDevice, F->copy);
            if ((j + 1) % PrefillState::kPreEv == 0 || j + 1 == pp.n)
                cudaEventRecord(S->ev_pdone[(size_t) j / PrefillState::kPreEv], F->copy);
        }
        pp.issued = std::max(pp.issued, upto);
    };
    const auto pre_done = [&](PrePlan& pp) {
        cudaEventRecord(S->ev_pready, F->copy);
        S->pre_e.clear();
        for (int j = 0; j < pp.n; ++j) S->pre_e.push_back(pp.cand[(size_t) j].e);
        if (S->trace) {
            cudaEventRecord(S->tr[(size_t) pp.il].pre, F->copy);
            S->tr[(size_t) pp.il].pre_n = pp.n;
        }
        S->pre_layer = pp.il;
        S->pre_issued += (uint64_t) pp.n;
        S->pre_fed += (uint64_t) pp.early;
    };
    const auto prestage = [&](int il) {
        S->pre_layer = -1;
        S->pre_e.clear();
        PrePlan pp;
        pre_plan(il, pp);
        if (pp.n == 0) return;
        cudaStreamWaitEvent(F->copy, S->ev_pfree, 0);
        if (S->seed_s != nullptr) cudaStreamWaitEvent(F->copy, S->ev_seedp, 0);
        cudaEventRecord(S->ev_pstart, F->copy);
        S->pre_tail = pp.n;
        pre_issue(pp, pp.n);
        pre_done(pp);
    };
    // the rest of an early prestage after the host's outputs went up: the count again (the adapting one learned from
    // this layer meanwhile; never fewer than issued), the copies from ev_pstart (the copy-time measurement's), pre_done.
    // A plan the feeder did not make (the host done before the staged copies): prestage(il) as before
    const auto prestage_rest = [&](PrePlan& pp, int il) {
        if (pp.il != il || pp.issued == 0) {
            prestage(il);
            return;
        }
        S->pre_layer = -1;
        const int want = std::max(pp.issued, std::min<int>(pre_want(il), (int) pp.cand.size()));
        if (want > pp.n) pre_sort(pp, pp.n, want);
        pp.n = want;
        pp.early = pp.issued;
        cudaEventRecord(S->ev_pstart, F->copy);
        S->pre_tail = pp.n - pp.issued;
        // (the last ev_pdone of the pieces was recorded at their own end: again at the new end)
        if (pp.issued == pp.n) cudaEventRecord(S->ev_pdone[(size_t) (pp.n - 1) / PrefillState::kPreEv], F->copy);
        pre_issue(pp, pp.n);
        pre_done(pp);
    };

    // whether layer il's plan may give experts to the CPU (STRATA_GLM_PREFILL_CPU=0: never)
    static const bool pf_cpu = [] {
        const char* v = getenv("STRATA_GLM_PREFILL_CPU");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const bool nc_pf_cpu_off = [] {
        const char* v = getenv("STRATA_NC_PREFILL_CPU");
        return v != nullptr && std::atoi(v) == 0;
    }();
    static const bool nc_pf_cpu_ggml = [] {
        const char* v = getenv("STRATA_NC_PREFILL_CPU");
        return v != nullptr && std::atoi(v) == 1;
    }();
    // the CPU lane can compute layer il's experts in a prompt at all (cpu_lane: and its plan may take them)
    const auto cpu_lane_ok = [&](int il) {
        return !S->pin_fail && F->cpu_pool && F->cpu_c_ms > 0.0 &&
               (size_t) il < F->cpu_fmt.size() && F->cpu_fmt[(size_t) il].n_ff > 0 &&
               !F->L[(size_t) il].exl3 &&   // (EXL3: no multi-row CPU kernel yet - its staged experts all go over PCIe)
               !F->L[(size_t) il].fitq &&   // (FITQ: staged experts go over PCIe; the prompt path computes them on the GPU)
               // (nemochonk: its latent experts' rows too - exp_dim() wide, h of FastState::cpu_hb bytes.  On by default
               // in the token path's arithmetic (lane_q81; =1: ggml-cpu's dots); STRATA_NC_PREFILL_CPU=0: the decode's
               // lane only, every staged expert over PCIe.  RTX 5090 on Gen4 x4, RAM tier 60: 1.9K tokens 614 -> 1,235
               // tok/s, 8K 2,001 -> 3,080, 16K 3,238 -> 4,112; KL 0.000570 -> 0.000575, top-1 98.85 -> 98.87%)
               !(g_.nc && (nc_pf_cpu_off ||
                           // (no vector lane_q81 rows for the layer's types on this CPU: ggml's dots only when asked, =1)
                           (!nc_pf_cpu_ggml && !(strata::kernels::cpu::lane_q81_fast(F->cpu_fmt[(size_t) il].gu_type) &&
                                                 strata::kernels::cpu::lane_q81_fast(F->cpu_fmt[(size_t) il].d_type))))) &&
               F->L[(size_t) il].nv_host.empty();   // (NVFP4: neither the expert scales yet)
    };
    const auto cpu_lane = [&](int il) {
        // (no gate on the CPU's speed against the link: the plan below takes an expert only while the host's time
        // stays under the copy stream's, and kappa corrects it as it goes.  The old gate - one copy slower than two
        // CPU experts - was a cliff: issue #24's Gen5 x8 host timed 0.155 ms an expert in some processes and 0.159-0.169
        // in others, and those gave the CPU no prompt work at all, 2,050 vs 2,700 tok/s on 16K prompts)
        return pf_cpu && cpu_lane_ok(il);
    };
    // the CPU lane's stream (x down, the rows' tokens down) and its pinned buffers
    // A failed allocation frees what it had and leaves every pointer null and size 0 (it used to keep the new size
    // with a freed pointer: the next layer or prompt wrote through it - issue #31's 0xC0000005 at 40K tokens), and
    // turns the CPU lane off for the process (pin_fail).  Free RAM is checked first: pinned memory the OS cannot back
    // pages the RAM tier out (#31: 17.8K tokens at 369 tok/s before the failures)
    const auto cpu_bufs = [&](int cpu_nrows) {
        bool ok = !S->pin_fail;
        // STRATA_GLM_PREFILL_PIN_MB=<n>: at most n MB in one of these buffers (a host that pins its RAM tier close to
        // the OS's limit; 0 = the CPU lane takes no prompt work, as STRATA_GLM_PREFILL_CPU=0)
        static const long long pin_mb = [] {
            const char* v = getenv("STRATA_GLM_PREFILL_PIN_MB");
            return v ? std::atoll(v) : -1LL;
        }();
        const auto room = [&](size_t bytes) {
            if (pin_mb >= 0 && (long long) (bytes >> 20) >= pin_mb) return false;
            const int64_t a = avail_ram_bytes();
            return a <= 0 || (int64_t) bytes + ((int64_t) 2 << 30) < a;   // (2 GB left over; unknown: try)
        };
        if (S->xs == nullptr)
            ok = cudaStreamCreateWithFlags(&S->xs, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaEventCreateWithFlags(&S->ev_x, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&S->ev_out, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&S->ev_xd, cudaEventDisableTiming) == cudaSuccess;
        // (the iGPU reads x and the rows' tokens and writes the outputs in place: registered with it)
        const auto unreg = [&](const void* p) {
            if (p == nullptr) return;
            const auto it = std::find(S->ig_reg.begin(), S->ig_reg.end(), p);
            if (it == S->ig_reg.end()) return;
            if (F->igpu_unreg) F->igpu_unreg(p);
            S->ig_reg.erase(it);
        };
        const auto reg = [&](const void* p, size_t bytes) {
            if (F->igpu_rows == nullptr || F->igpu_reg == nullptr || p == nullptr) return;
            char e[256] = {0};
            if (F->igpu_reg(p, bytes, e, (int) sizeof e) == 0) S->ig_reg.push_back(p);
            else std::fprintf(stderr, "glm prefill: the iGPU cannot read a host buffer (%s) - the CPU threads compute\n", e);
        };
        if (ok && S->x_h_n < (size_t) T * E) {
            unreg(S->x_h);
            if (S->x_h) cudaFreeHost(S->x_h);
            S->x_h = nullptr;
            S->x_h_n = 0;
            const size_t n = (size_t) T * E;
            ok = room(n * sizeof(float)) &&
                 cudaHostAlloc((void**) &S->x_h, n * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
            if (ok) {
                S->x_h_n = n;
                reg(S->x_h, n * sizeof(float));
            } else {
                S->x_h = nullptr;
            }
        }
        if (ok && S->rows_h_n < (size_t) cpu_nrows) {
            unreg(S->rt_h);
            unreg(S->id_h);
            unreg(S->out_h);
            if (S->rt_h) cudaFreeHost(S->rt_h);
            if (S->id_h) cudaFreeHost(S->id_h);
            if (S->out_h) cudaFreeHost(S->out_h);
            S->rt_h = nullptr;
            S->id_h = nullptr;
            S->out_h = nullptr;
            S->rows_h_n = 0;
            // (what this layer needs and a quarter more, at most a chunk's routes: T x K rows of n_embd floats
            // would be 2 GB of pinned memory at 16K tokens)
            const size_t n = std::min((size_t) T * K, (size_t) cpu_nrows + (size_t) cpu_nrows / 4 + 64);
            ok = room(n * (E * sizeof(float) + 2 * sizeof(int))) &&
                 cudaHostAlloc((void**) &S->rt_h, n * sizeof(int), cudaHostAllocDefault) == cudaSuccess &&
                 cudaHostAlloc((void**) &S->out_h, n * E * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
            if (ok) {
                S->rows_h_n = n;
                if (F->igpu_rows != nullptr &&
                    cudaHostAlloc((void**) &S->id_h, n * sizeof(int), cudaHostAllocDefault) == cudaSuccess) {
                    for (size_t r = 0; r < n; ++r) S->id_h[r] = (int) r;
                    reg(S->id_h, n * sizeof(int));
                } else {
                    S->id_h = nullptr;
                }
                reg(S->rt_h, n * sizeof(int));
                reg(S->out_h, n * E * sizeof(float));
            } else {
                if (S->rt_h) cudaFreeHost(S->rt_h);
                if (S->out_h) cudaFreeHost(S->out_h);
                S->rt_h = nullptr;
                S->out_h = nullptr;
            }
        }
        if (!ok && !S->pin_fail) {
            cudaGetLastError();   // (a failed cudaHostAlloc leaves its error behind)
            S->pin_fail = true;
            unreg(S->x_h);
            if (S->x_h) cudaFreeHost(S->x_h);
            S->x_h = nullptr;
            S->x_h_n = 0;
            std::fprintf(stderr, "glm prefill: the CPU lane's pinned host buffers did not allocate (%.0f MB of RAM free) "
                                 "- prompts stage every expert over PCIe from here on (as STRATA_GLM_PREFILL_CPU=0)\n",
                         (double) avail_ram_bytes() / 1048576.0);
        }
        return ok;
    };

    half_t1 = std::chrono::steady_clock::now();
    S->mark("start", s);
    if (g.v41) {   // the chunk's Engram row numbers (the n-gram history advances) and layer 0's one-hot pre
        if (S->toks_h.size() != (size_t) T) { err = "glm prefill: deepseek41 has no host token ids"; return false; }
        // (and the next chunk's rows behind them, STRATA_DS41_ENGRAM_AHEAD=0: each chunk's own only)
        static const bool eng_ahead = [] {
            const char* v = getenv("STRATA_DS41_ENGRAM_AHEAD");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool ah = eng_ahead && !pf_ahead_toks_.empty() && pf_ahead_p0_ == p0 + T;
        if (!dsv41_engram_hash(S->toks_h.data(), p0, T, err, ah ? pf_ahead_toks_.data() : nullptr,
                               ah ? (int) pf_ahead_toks_.size() : 0))
            return false;
        std::vector<float> oh((size_t) T * 4, 0.0f);
        for (int t = 0; t < T; ++t) oh[(size_t) t * 4] = 1.0f;
        cudaMemcpyAsync(S->onehot, oh.data(), oh.size() * sizeof(float), cudaMemcpyHostToDevice, s);
    }
#if defined(STRATA_USE_HIP)
    // the dense qwen35's MMQ, checked once (#49): an RX 9060 XT on Windows (TheRock ROCm 7.14.1) ran MMQ ~100-180x
    // slower than an 8060S does (3 tok/s prompts where decode was fine), while a Radeon 8060S reads prompts 4x faster
    // on it than on the FP16 path (575 vs 141 tok/s).  So no fixed default: one layer's gate product (up to 1024
    // tokens, its real type) on each path, each warmed once, and MMQ is dropped when it takes more than 1.5x the FP16
    // path's time - or, the FP16 products being the closer ones (Muse-Glimmer UD-Q4_K_XL on an R9700, KL against
    // llama.cpp: 0.0003, MMQ 0.0029), when it is no faster.  STRATA_Q35D_MMQ=1 keeps MMQ without the check, =0 never sets it up; STRATA_Q35D_MMQ_CHECK_SCALE
    // (a test hook) multiplies the MMQ time.  Reads x as it is and writes only scratch the layers write again.
    if (!S->dq_checked && S->dq != nullptr && S->dq_gu != nullptr) {
        S->dq_checked = true;
        static const bool forced = [] { const char* v = getenv("STRATA_Q35D_MMQ"); return v != nullptr && std::atoi(v) != 0; }();
        int il_c = -1;
        for (int il = l0_; il < exec_l1() && il_c < 0 && !forced; ++il) {
            const auto& Ly = F->L[(size_t) il];
            if (!Ly.moe && !q35d_prompt_ram(il) && Ly.ffn_gate.q != nullptr &&
                int8_dense(Ly.ffn_gate.type, g.n_ff_dense, E) && S->w16_elems >= E)
                il_c = il;
        }
        if (il_c >= 0) {
            const WSlot& w = F->L[(size_t) il_c].ffn_gate;
            const int64_t FF = g.n_ff_dense;
            const int tn = std::max(1, std::min({S->dq_rows, (int) S->T, 1024}));   // (x / x16 hold S->T rows: a short first prompt times the long-prompt shape)
            const auto run_mmq = [&] {
                const int32_t hb[2] = {0, tn};
                cudaMemcpyAsync(S->dq_bounds, hb, sizeof hb, cudaMemcpyHostToDevice, s);
                mmq::quantize(S->x, nullptr, S->dq_xq, w.type, E, E, tn, s);
                mmq::Product p;
                p.w = w.q;
                p.type = w.type;
                p.w_rows = FF;
                p.w_cols = E;
                p.expert_bytes = mmq::matrix_bytes(w.type, FF, E);
                p.n = 1;
                p.xq = S->dq_xq;
                p.bounds = S->dq_bounds;
                p.ids = S->dq_iota;
                p.total_rows = tn;
                p.max_rows = tn;
                p.dst = S->dq_gu;
                p.ld_dst = 2 * FF;
                S->mq->run(p, s);
            };
            const auto run_f16 = [&] { hgemm_q(w, (int) FF, (int) E, S->x16, (int) E, S->dq_gu, (int) FF, tn, 0.0f); };
            cudaEvent_t ev[3] = {nullptr, nullptr, nullptr};
            bool ok = true;
            for (auto& e : ev) ok = ok && cudaEventCreate(&e) == cudaSuccess;
            float t_mmq = 0, t_f16 = 0;
            if (ok) {
                run_mmq();
                run_f16();
                cudaEventRecord(ev[0], s);
                run_mmq();
                cudaEventRecord(ev[1], s);
                run_f16();
                cudaEventRecord(ev[2], s);
                ok = cudaEventSynchronize(ev[2]) == cudaSuccess &&
                     cudaEventElapsedTime(&t_mmq, ev[0], ev[1]) == cudaSuccess &&
                     cudaEventElapsedTime(&t_f16, ev[1], ev[2]) == cudaSuccess;
            }
            for (auto& e : ev)
                if (e) cudaEventDestroy(e);
            if (!ok) cudaGetLastError();
            static const double scale = [] { const char* v = getenv("STRATA_Q35D_MMQ_CHECK_SCALE"); return v != nullptr ? std::max(0.0, std::atof(v)) : 1.0; }();
            const double tm = (double) t_mmq * scale;
            if (ok && hip_det()) {   // (the closer products, whatever the times: a close race would flip from start to start)
                S->dq_off = true;
                std::fprintf(stderr, "glm prefill: HIP%d the dense FFN (layer %d gate, %d tokens: MMQ %.2f ms, FP16 %.2f ms): "
                                     "the FP16 products, fixed by STRATA_DETERMINISTIC (STRATA_Q35D_MMQ=1 keeps MMQ)\n",
                             dev_, il_c, tn, tm, (double) t_f16);
            } else if (ok && t_f16 > 0 && tm >= (double) t_f16 && tm <= 1.5 * (double) t_f16) {
                S->dq_off = true;
                std::fprintf(stderr, "glm prefill: HIP%d the dense FFN's MMQ is no faster than FP16 here (layer %d gate, "
                                     "%d tokens: MMQ %.2f ms, FP16 %.2f ms) - prompts use the FP16 products, the closer "
                                     "ones (STRATA_Q35D_MMQ=1 keeps MMQ)\n", dev_, il_c, tn, tm, (double) t_f16);
            } else if (ok && t_f16 > 0 && tm > 1.5 * (double) t_f16) {
                S->dq_off = true;
                std::fprintf(stderr, "glm prefill: HIP%d the dense FFN's MMQ is slow on this GPU / driver (layer %d gate, "
                                     "%d tokens: MMQ %.2f ms, FP16 %.2f ms) - prompts use the FP16 products "
                                     "(STRATA_Q35D_MMQ=1 keeps MMQ, =0 skips this check)\n", dev_, il_c, tn, tm,
                             (double) t_f16);
            } else if (ok) {
                std::fprintf(stderr, "glm prefill: HIP%d the dense FFN's MMQ check (layer %d gate, %d tokens): MMQ %.2f ms, "
                                     "FP16 %.2f ms - MMQ kept\n", dev_, il_c, tn, tm, (double) t_f16);
            }
        }
    }
#endif
#if defined(STRATA_USE_HIP)
    // STRATA_HIP_EXPERTS=auto (hip_experts): the first MoE layer of the first batched prompt whose experts MMQ reads,
    // before its route, times its routed experts on MMQ, on the own int8 GEMM (RDNA4: with own::decode_once) and on the FP16
    // path (run_blas_dq's steps) - resident experts of the pool, the chunk's mean rows an expert (32-128), rows of this
    // layer's x - each warmed once, then timed (the fastest of three).  Every path's output is measured against the
    // host's own product of four of those rows (not against MMQ's: #54), every 8-bit path's row also against a sound
    // FP16 path's, and only a sound path - finite, within 0.1 of the reference, no row off - is taken: another path
    // when MMQ takes more than 1.5x its time (RDNA4's own GEMM: hip_experts), the FP16 path also when it is no slower and closer to the reference,
    // and any sound one when MMQ is not.  The cost is bounded where MMQ is the slow one (~390x in #49: 1.4 s for one
    // dense layer): 4 experts first, and the full 32 only when MMQ took under 5 ms for those.  It writes only the MoE
    // buffers the layer's route and products write again (OUTP, OUTPc / GUX, Xq, Hq, row_tok, bounds) and w16.
    // false: this layer cannot be timed (EXL3, two gate/up types, NVFP4's scales, no MMQ for its types, no resident
    // expert) - the next MoE layer is.
    const auto hip_experts_check = [&](int il, int T, const MoeBufs& M) -> bool {
        const auto& Ly = F->L[(size_t) il];
        const auto& P = F->lp[(size_t) F->tier_of(il)];
        const int nff = g.n_ff_exp;
        // (NemoChonk, Cascade 3, ERNIE: the experts at the latent's width, no gate half or ReLU^2 - not the SwiGLU of n_embd
        // rows timed here, whose reference read past the blob: a crash at the first batched prompt)
        if (Ly.exl3 || Ly.mixed() || Ly.nv_scale != nullptr || g.ink || g.nc || g.exp_dim() != E || !mmq_layer(Ly.gu_type, Ly.d_type) ||
            (M.GUX == nullptr && 2 * nff > E))
            return false;
        const auto keep_mmq = [&](const char* why) {
            S->xp_checked = true;
            hip_experts() = kXpMmq;
            std::fprintf(stderr, "glm prefill: HIP%d the experts stay on MMQ (no kernel check: %s; STRATA_HIP_EXPERTS="
                                 "own / fp16 picks another)\n", dev_, why);
            return true;
        };
        // the rows: the chunk's mean routes an expert (a short prompt: 32, the long prompts' order - its rows repeat);
        // the experts: the longest run of resident slots, 32 at most
        const int W = moe_window_rows((size_t) T, g);
        // (RDNA4 and a layer of wide_type's shape: 1,024 rows an expert, 4 experts, whatever the prompt - the choice stays
        // for the long ones, and the engine's own GEMM is level with MMQ from 500 tokens on: Qwen4-35B-A3B, AI PRO R9700,
        // own / MMQ 277 / 272 ms at 500 tokens, 447 / 449 at 1,500, 875 / 902 at 4K, 5,484 / 5,993 at 30K)
        int r_min = 32;
#if defined(STRATA_MOE_OWN)
        if (hip_gfx12() && own::decode_once() && g.qwen35() && E % 4 == 0 && 4 * nff <= E) r_min = 1024;
#endif
        const int R = std::min(W, std::max(r_min, std::min(128, (int) ((int64_t) T * K / std::max(1, g.n_expert)))));
        const int n_max = std::min(std::min(32, 4096 / std::max(1, R)), W / std::max(1, R));
        int i0 = -1, n_full = 0;
        for (int sl = 0, run = 0; sl < P.n_main && n_full < n_max; ++sl) {
            run = P.key[(size_t) sl] >= 0 ? run + 1 : 0;
            if (run > n_full) {
                n_full = run;
                i0 = sl - run + 1;
            }
        }
        if (n_full < 1 || R < 1) return false;
        const uint8_t* wb = P.base + (size_t) i0 * P.stride;
        const size_t stride = P.stride;
        const size_t up_off = mmq::matrix_bytes(Ly.gu_type, nff, E);
        int n = std::min(n_full, 4), nrows = n * R;   // (this stage's experts: run_* read them)
        std::vector<int> hb((size_t) n_full + 1), rt((size_t) n_full * R);
        for (int i = 0; i <= n_full; ++i) hb[(size_t) i] = i * R;
        for (size_t r = 0; r < rt.size(); ++r) rt[r] = (int) (((int64_t) r * 7919) % T);   // (rows spread over the chunk)
        cudaMemcpyAsync(M.bounds, hb.data(), hb.size() * sizeof(int), cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(M.row_tok, rt.data(), rt.size() * sizeof(int), cudaMemcpyHostToDevice, s);
        cudaStreamSynchronize(s);   // (hb / rt are this lambda's: pageable copies staged before they go)
        float* GU = M.GUX != nullptr ? M.GUX : M.OUTPc;   // [nrows][2 nff]
        float* OUTB = M.OUTP;                               // [nrows][E]
        const int64_t dn_qk = strata::qt::blck_size((strata::qt::Type) Ly.d_type);
        const size_t dn_end = Ly.down_off + (size_t) E * (size_t) (nff / dn_qk) * strata::qt::type_size((strata::qt::Type) Ly.d_type);
        const int dn_over = (int) glmfast::mmq_down_over(Ly.d_type, nff);
        const bool glu = mmq::glu_supported(Ly.gu_type, nff);
        const auto run_mmq = [&] {
            mmq::quantize(S->x, M.row_tok, M.Xq, Ly.gu_type, E, E, nrows, s, M.Xs);
            mmq::Product gu;
            gu.w = wb;
            gu.type = Ly.gu_type;
            gu.w_rows = 2 * nff;
            gu.w_cols = E;
            gu.expert_bytes = stride;
            gu.n = n;
            gu.xq = M.Xq;
            gu.bounds = M.bounds;
            gu.ids = S->iota;
            gu.total_rows = nrows;
            gu.max_rows = R;
            gu.dst = GU;
            gu.ld_dst = 2 * nff;
            gu.y_scale = M.Xs;
            if (glu) {
                S->mq->run_glu(gu, g.swiglu_exp, s);
            } else {
                S->mq->run(gu, s);
                gb::swiglu_rows(GU, GU, nrows, nff, g.swiglu_exp, s, 2 * nff);
            }
            mmq::quantize(GU, nullptr, M.Hq, Ly.d_type, nff, 2 * nff, nrows, s, M.Hs);
            if (dn_over > 0 && dn_end + (size_t) dn_over <= stride)   // (as run_set: the down's over-read reads zeros)
                zero_tails<<<n, 128, 0, s>>>(const_cast<uint8_t*>(wb), stride, dn_end, dn_over);
            mmq::Product dn;
            dn.w = wb + Ly.down_off;
            dn.type = Ly.d_type;
            dn.w_rows = E;
            dn.w_cols = nff;
            dn.expert_bytes = stride;
            dn.n = n;
            dn.xq = M.Hq;
            dn.bounds = M.bounds;
            dn.ids = S->iota;
            dn.total_rows = nrows;
            dn.max_rows = R;
            dn.dst = OUTB;
            dn.ld_dst = E;
            dn.y_scale = M.Hs;
            S->mq->run(dn, s);
        };
#if defined(STRATA_MOE_OWN)
        // (RDNA4: only the kernels that decode an expert once)
        const bool own_ok = (!hip_gfx12() || (own::decode_once() && own::sets_wide(Ly.gu_type, nff, E, true) && own::sets_wide(Ly.d_type, E, nff, false))) && own::usable(Ly.gu_type, nff, E) && own::usable(Ly.d_type, E, nff) &&
                            (!(own::needs_sums(Ly.gu_type) || own::needs_sums(Ly.d_type)) || own_sums_model());
        const auto run_own = [&] {
            own::Set os;
            os.w = wb;
            os.stride = stride;
            os.n = n;
            os.bounds = M.bounds;
            os.host_bounds = hb.data();
            os.row0 = 0;
            os.rows = nrows;
            own::quantize(S->x, M.row_tok, M.Xq, E, E, nrows, s, own::needs_sums(Ly.gu_type));
            os.xq = M.Xq;
            os.dst = GU;
            os.ld = 2 * nff;
            S->oq->gate_up(os, Ly.gu_type, nff, E, up_off, g.swiglu_exp, s);
            own::quantize(GU, nullptr, M.Hq, nff, 2 * nff, nrows, s, own::needs_sums(Ly.d_type));
            os.xq = M.Hq;
            os.dst = OUTB;
            os.ld = E;
            S->oq->down(os, Ly.d_type, E, nff, Ly.down_off, s);
        };
#else
        const bool own_ok = false;
        const auto run_own = [] {};
#endif
        const int64_t wgu = (int64_t) 2 * nff * E, wdn = (int64_t) E * nff;
        const bool f16_ok = deq_expert_type(Ly.gu_type) && deq_expert_type(Ly.d_type) && S->w16 != nullptr &&
                            S->w16_elems >= wgu + E && S->w16_elems >= wdn + nff;
        const auto run_f16 = [&] {   // (run_blas_dq's steps, an expert at a time)
            const float one = 1.0f, zero = 0.0f;
            const int gu_rows = (int) std::min<int64_t>(kDqRows, (S->w16_elems - wgu) / E);
            const int dn_rows = (int) ((S->w16_elems - wdn) / nff);
            for (int i = 0; i < n; ++i) {
                const uint8_t* blob = wb + (size_t) i * stride;
                const int a = hb[(size_t) i];
                strata::kernels::dequant_f16(Ly.gu_type, blob, 0, nff, E, S->w16, s);
                strata::kernels::dequant_f16(Ly.up_type, blob + up_off, 0, nff, E, S->w16 + (size_t) nff * E, s);
                uint16_t* X16 = S->w16 + wgu;
                for (int c0 = 0; c0 < R; c0 += gu_rows) {
                    const int m = std::min(gu_rows, R - c0);
                    strata::kernels::exl3::rows_f16(S->x, E, M.row_tok + a + c0, m, E, X16, s);
                    blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * nff, m, E, &one, S->w16, CUDA_R_16F, E,
                                         X16, CUDA_R_16F, E, &zero, GU + (size_t) (a + c0) * 2 * nff, CUDA_R_32F,
                                         2 * nff, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "gemm check gate/up");
                }
                gb::swiglu_rows(GU + (size_t) a * 2 * nff, GU + (size_t) a * 2 * nff, R, nff, g.swiglu_exp, s, 2 * nff);
                strata::kernels::dequant_f16(Ly.d_type, blob + Ly.down_off, 0, E, nff, S->w16, s);
                uint16_t* H16 = S->w16 + wdn;
                for (int c0 = 0; c0 < R; c0 += dn_rows) {
                    const int m = std::min(dn_rows, R - c0);
                    strata::kernels::exl3::rows_f16(GU + (size_t) (a + c0) * 2 * nff, 2 * nff, nullptr, m, nff, H16, s);
                    blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, E, m, nff, &one, S->w16, CUDA_R_16F, nff,
                                         H16, CUDA_R_16F, nff, &zero, OUTB + (size_t) (a + c0) * E, CUDA_R_32F, E,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "gemm check down");
                }
            }
        };
        // each path: warmed once, then timed up to three times (the fastest kept: one timing of a ~0.5 ms product moved
        // the pick across the margin from run to run, #54), its output kept for the comparison with the reference
        std::vector<float> o_mmq, o_own, o_f16;
        const auto timed = [&](const std::function<void()>& fn, std::vector<float>& keep, float& ms) {
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            bool ok = cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
            if (ok) {
                fn();
                ms = 0;
                for (int rep = 0; ok && rep < 3; ++rep) {
                    float t = 0;
                    cudaEventRecord(e0, s);
                    fn();
                    cudaEventRecord(e1, s);
                    ok = cudaEventSynchronize(e1) == cudaSuccess && cudaEventElapsedTime(&t, e0, e1) == cudaSuccess;
                    if (ok) ms = rep == 0 ? t : std::min(ms, t);
                    if (ok && t >= 5.0f) break;   // (a slow path is not run again)
                }
            }
            if (e0) cudaEventDestroy(e0);
            if (e1) cudaEventDestroy(e1);
            if (ok) {
                keep.resize((size_t) nrows * E);
                ok = cudaMemcpy(keep.data(), OUTB, keep.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
            }
            if (!ok) cudaGetLastError();
            return ok;
        };
        static const double scale = [] {   // (a test hook: MMQ's time multiplied)
            const char* v = getenv("STRATA_HIP_EXPERTS_CHECK_SCALE");
            return v != nullptr ? std::max(0.0, std::atof(v)) : 1.0;
        }();
        float t_mmq = 0, t_own = 0, t_f16 = 0;
        double tm = 0;
        bool ran_mmq = false, ran_own = false, ran_f16 = false;
        for (;;) {
            t_mmq = t_own = t_f16 = 0;
            ran_mmq = timed(run_mmq, o_mmq, t_mmq);
            tm = (double) t_mmq * scale;
            ran_own = own_ok && timed(run_own, o_own, t_own);
            ran_f16 = f16_ok && timed(run_f16, o_f16, t_f16);
            if (n == n_full || !ran_mmq || tm >= 5.0) break;   // (a slow MMQ is not run again on 8x the experts)
            n = n_full;
            nrows = n * R;
        }
        if (!ran_mmq && !ran_f16 && !ran_own) return keep_mmq("no kernel ran");
        // THE REFERENCE (#54): each path is measured against the host's own product of a few of those rows - the
        // blocks decoded to floats (qt::to_float), gate/up, the SwiGLU and the down summed in double - never against
        // another candidate: a broken MMQ made the FP16 path look wrong (rel 1.0) and was kept.  The rows: the last
        // two of the first expert and the first two of the second (where one expert's tiles meet the next's), or the
        // first four of a single expert.  A path is sound when every output it wrote is finite and those rows are
        // within 0.1 (relative L2; the 8-bit paths sit at ~1e-2, FP16 at ~1e-3)
        std::vector<int> ref_rows;
        if (n >= 2 && R >= 2) ref_rows = {R - 2, R - 1, R, R + 1};
        else
            for (int r = 0; r < std::min(R, 4); ++r) ref_rows.push_back(r);
        std::vector<double> ref((size_t) ref_rows.size() * E, 0.0);
        bool ref_ok = true;
        {
            const auto* tgu = strata::qt::traits(Ly.gu_type);
            const auto* tup = strata::qt::traits(Ly.up_type);
            const auto* tdn = strata::qt::traits(Ly.d_type);
            ref_ok = tgu != nullptr && tup != nullptr && tdn != nullptr && tgu->to_float != nullptr &&
                     tup->to_float != nullptr && tdn->to_float != nullptr;
            const size_t rs_gu = strata::qt::row_size(Ly.gu_type, E), rs_up = strata::qt::row_size(Ly.up_type, E),
                         rs_dn = strata::qt::row_size(Ly.d_type, nff);
            std::vector<uint8_t> blob(stride);
            std::vector<float> wrow((size_t) std::max<int64_t>(E, nff)), hcol;
            for (int e = 0; ref_ok && e <= ref_rows.back() / R; ++e) {
                std::vector<size_t> mine;   // (indices into ref_rows of this expert's rows)
                for (size_t k = 0; k < ref_rows.size(); ++k)
                    if (ref_rows[k] / R == e) mine.push_back(k);
                if (mine.empty()) continue;
                ref_ok = cudaMemcpy(blob.data(), wb + (size_t) e * stride, stride, cudaMemcpyDeviceToHost) == cudaSuccess;
                std::vector<float> xs(mine.size() * (size_t) E);
                for (size_t q = 0; ref_ok && q < mine.size(); ++q)
                    ref_ok = cudaMemcpy(xs.data() + q * E, S->x + (size_t) rt[(size_t) ref_rows[mine[q]]] * E,
                                        (size_t) E * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
                if (!ref_ok) break;
                // h[q][c] = swiglu(gate_c . x_q, up_c . x_q) as gb::swiglu_rows (float, the clamp)
                hcol.assign(mine.size() * (size_t) nff, 0.0f);
                std::vector<double> gsum(mine.size());
                for (int c = 0; c < nff; ++c) {
                    tgu->to_float(blob.data() + (size_t) c * rs_gu, wrow.data(), E);
                    for (size_t q = 0; q < mine.size(); ++q) {
                        double a = 0;
                        for (int k = 0; k < E; ++k) a += (double) wrow[(size_t) k] * xs[q * E + k];
                        gsum[q] = a;
                    }
                    tup->to_float(blob.data() + up_off + (size_t) c * rs_up, wrow.data(), E);
                    for (size_t q = 0; q < mine.size(); ++q) {
                        double a = 0;
                        for (int k = 0; k < E; ++k) a += (double) wrow[(size_t) k] * xs[q * E + k];
                        const float lim = g.swiglu_exp;
                        const float gv = std::fmin((float) gsum[q], lim), uv = std::fmin(std::fmax((float) a, -lim), lim);
                        hcol[q * nff + c] = gv / (1.0f + std::exp(-gv)) * uv;
                    }
                }
                for (int r = 0; r < E; ++r) {
                    tdn->to_float(blob.data() + Ly.down_off + (size_t) r * rs_dn, wrow.data(), nff);
                    for (size_t q = 0; q < mine.size(); ++q) {
                        double a = 0;
                        for (int k = 0; k < nff; ++k) a += (double) wrow[(size_t) k] * hcol[q * nff + k];
                        ref[mine[q] * E + r] = a;
                    }
                }
            }
            for (double v : ref) ref_ok = ref_ok && std::isfinite(v);
        }
        // a path's error on the reference rows (-1: it did not run; 1e30: a non-finite output anywhere)
        const auto ref_err = [&](bool ran, const std::vector<float>& o) -> double {
            if (!ran) return -1;
            for (float v : o)
                if (!std::isfinite(v)) return 1e30;
            if (!ref_ok) return 0;   // (no reference: finite is all that is known)
            double num = 0, den = 0;
            for (size_t k = 0; k < ref_rows.size(); ++k)
                for (int j = 0; j < E; ++j) {
                    const double d = (double) o[(size_t) ref_rows[k] * E + j] - ref[k * E + j];
                    num += d * d;
                    den += ref[k * E + j] * ref[k * E + j];
                }
            return den > 0 && std::isfinite(num) ? std::sqrt(num / den) : 1e30;
        };
        double r_mmq = ref_err(ran_mmq, o_mmq), r_own = ref_err(ran_own, o_own);
        const double r_f16 = ref_err(ran_f16, o_f16);
        const auto sound = [](double r) { return r >= 0 && r < 0.1; };
        const bool f16_good = sound(r_f16);
        // the other rows: with the FP16 path sound (its own products, not the 8-bit kernels'), every row an 8-bit path
        // wrote is held to it, so a tile the reference rows miss (the issue's few tokens of a chunk) is seen too.  The
        // worst row counts: within 0.25 (the 8-bit paths' worst rows sat at ~3e-2 on V4.1's IQ1_S experts)
        int bad_mmq = 0, bad_own = 0;
        const auto row_check = [&](bool ran, const std::vector<float>& o, double& r, int& bad) {
            if (!ran || !f16_good || r < 0 || r >= 1e29) return;
            for (int q = 0; q < nrows; ++q) {
                double num = 0, den = 0;
                for (int j = 0; j < E; ++j) {
                    const double a = o[(size_t) q * E + j], b = o_f16[(size_t) q * E + j];
                    num += (a - b) * (a - b);
                    den += b * b;
                }
                const double rr = den > 0 ? std::sqrt(num / den) : (num > 0 ? 1.0 : 0.0);
                if (!(rr < 0.25)) ++bad;
            }
            if (bad > 0) r = std::max(r, 0.1);
        };
        row_check(ran_mmq, o_mmq, r_mmq, bad_mmq);
        row_check(ran_own, o_own, r_own, bad_own);
        const bool mmq_good = sound(r_mmq), own_good = sound(r_own);
        // the pick: a sound MMQ stays unless another sound path takes under 2/3 of its time; the FP16 path also when it
        // is no slower and closer to the reference (it does not round the activations to 8 bits: on V4.1's short
        // prompts it ran 0.34 against MMQ's 0.45 ms, a ratio that sat at the old 1.5x mark and flipped run to run).
        // MMQ unsound: the fastest sound other path, else MMQ (nothing better is known; the log says so)
        int pick = kXpMmq;
        if (mmq_good) {
            double own_edge = 1.5;   // (own is taken when its time x own_edge is under MMQ's)
#if defined(STRATA_MOE_OWN)
            // (wide_type's shape: up to 1.25x MMQ's time here - its FP16 window and x quantized once are not in the check)
            // (a short first prompt has one expert's few rows to time: ~1.22x there, a coin's toss at 1.25 - and a long
            // prompt later is 11% slower on MMQ, Qwen4 on an R9700)
            if (hip_gfx12()) own_edge = r_min > 32 ? (n < 4 || R < 1024 ? 0.625 : 0.8) : 1.0;
#endif
            if (own_good && (double) t_own * own_edge < tm) pick = kXpOwn;
            const bool f16_wins = (double) t_f16 * 1.5 < tm || ((double) t_f16 <= tm && r_f16 < r_mmq);
            if (f16_good && f16_wins && (pick != kXpOwn || t_f16 < t_own)) pick = kXpFp16;
        } else if (own_good || f16_good) {
            pick = own_good && (!f16_good || t_own < t_f16) ? kXpOwn : kXpFp16;
        }
        if (hip_det()) {
            // one order, not the times: RDNA4's own GEMM, MMQ, the own GEMM, FP16 - the first sound one.  Only a path
            // more than 4x slower than the fastest sound one is passed over (#49's MMQ: ~390x), far from any close race
            double t_best = 1e30;
            if (mmq_good) t_best = std::min(t_best, tm);
            if (own_good) t_best = std::min(t_best, (double) t_own);
            if (f16_good) t_best = std::min(t_best, (double) t_f16);
            const bool mmq_ok = mmq_good && tm <= 4.0 * t_best, own_fit = own_good && (double) t_own <= 4.0 * t_best;
            if (own_fit && hip_gfx12()) pick = kXpOwn;
            else if (mmq_ok) pick = kXpMmq;
            else if (own_fit) pick = kXpOwn;
            else if (f16_good) pick = kXpFp16;
        }
        hip_xp_alt_f16() = f16_good;
        hip_xp_alt_own() = own_good;
        hip_experts() = pick;
        S->xp_checked = true;
        const auto fmt_err = [&](double r, int bad, char* b, size_t nb) {
            if (r >= 1e29) std::snprintf(b, nb, "non-finite");
            else if (bad > 0) std::snprintf(b, nb, "%d of %d rows off the FP16 path's", bad, nrows);
            else std::snprintf(b, nb, "err %.1e", r);
        };
        char sm[96], so[128], sf[64], em[48], eo[48], ef[48];
        fmt_err(r_mmq, bad_mmq, em, sizeof em);
        fmt_err(r_own, bad_own, eo, sizeof eo);
        fmt_err(r_f16, 0, ef, sizeof ef);
        if (ran_mmq) std::snprintf(sm, sizeof sm, "MMQ %.2f ms (%s)", tm, em);
        else std::snprintf(sm, sizeof sm, "MMQ -");
        if (ran_own) std::snprintf(so, sizeof so, "own GEMM %.2f ms (%s)", t_own, eo);
        else std::snprintf(so, sizeof so, "%s", hip_gfx12() ? "own GEMM - (RDNA4: no decode-once kernels, not timed)" : "own GEMM -");
        if (ran_f16) std::snprintf(sf, sizeof sf, "FP16 %.2f ms (%s)", t_f16, ef);
        else std::snprintf(sf, sizeof sf, "FP16 -");
        const std::string ty = std::string(strata::qt::type_name(Ly.gu_type)) + "/" + strata::qt::type_name(Ly.d_type);
        std::fprintf(stderr, "glm prefill: HIP%d expert kernels (layer %d, %d experts x %d rows, %s; error against the "
                             "host's reference rows): %s, %s, %s -> %s%s (STRATA_HIP_EXPERTS=mmq / own / fp16 fixes it)\n",
                     dev_, il, n, R, ty.c_str(), sm, so, sf,
                     pick == kXpOwn ? "the own int8 GEMM" : pick == kXpFp16 ? "the FP16 path" : "MMQ kept",
                     !mmq_good && pick == kXpMmq ? " - no path agreed with the reference" : "");
        return true;
    };
#endif
    if (!fitq_dense_only()) prestage(next_moe(l0_));   // (the dense layers before the first MoE one run meanwhile)
    for (auto& t : S->tr) t.on = false;
    // the layer applications in a token's order: the layers themselves, or (inkling) its 48 applications of 24
    // physical layers (ink_app_phys: the looped core runs ink_passes times); il is the physical layer, il_next the
    // next application's (its experts are the ones to stage next)
    const int n_app = fitq_dense_only() ? exec_l1() : g.ink ? g.ink_slots() : g.gl_hi > 0 ? g.n_apps() : l1_;   // (glm-loop: its looped block twice)
    if (g.ink && !ink_prompt_embed(p0, T, hy4_io(S, (size_t) S->T * E), err)) return false;
    for (int ia = l0_; ia < n_app; ++ia) {
        const int il = g.ink ? g.ink_app_phys(ia) : g.app_phys(ia);
        const int il_next = g.ink ? (ia + 1 < n_app ? g.ink_app_phys(ia + 1) : exec_l1()) : (ia + 1 < n_app ? g.app_phys(ia + 1) : exec_l1());
        progress_at("the prompt: layer", ia);   // a layer is the serve watchdog's heartbeat (issue #40)
        progress_beat();
        S->wc_at.clear();
        S->wc_used = 0;
        if (g.ink && ia > l0_ && prefill_layer_hook && !prefill_layer_hook(ia)) {   // (--parallel: others' decode)
            if (err.empty()) err = "the decode between the prompt's layers failed";
            return false;
        }
        if (kv_cut >= 0 && il > kv_cut) break;
        // (the dense tier: this layer's rows back in a layer buffer, the next one's on their way - DenseTier)
        if (S->dt_on && !dt_layer(il, ia + 1 < n_app && !(kv_cut >= 0 && il + 1 > kv_cut) ? il_next : -1, err))
            return false;
        const auto& Ly = F->L[(size_t) il];
        i8_reset();
        const bool skip_output = (tail_skip && il == g.n_layers - 1) || il == kv_cut;
        if (S->trace) cudaEventRecord(S->tr[(size_t) il].start, s);
        // (the layer before sent its x down quantized from S->mixer: the copy ends before this layer's mixer writes it)
        if (S->x_q8k) {
            cudaStreamWaitEvent(s, S->ev_xd, 0);
            S->x_q8k = false;
        }
        if (g.ink) {
            // inkling (inkling_fast_path.cu): the mixes, controllers and attention in its own buffers; the FFN's
            // normed input in x / x16 for the experts below
            if (!ink_prompt_layer(ia, p0, T, hy4_io(S, (size_t) S->T * E), err)) return false;
            S->mark("ink", s);
        } else if (g.is_hy4()) {
            // hy4 (hy4_fast_path.cu): Engram, the attention and the FFN's read in its own buffers; a MoE layer leaves the
            // latent in x / x16 for the experts below, layer 0 runs its dense FFN whole
            if (!hy4_prompt_layer(il, p0, T, skip_output, hy4_io(S, (size_t) S->T * E), err)) return false;
            S->mark("hy4", s);
            if (skip_output || !Ly.moe) continue;
        } else {
        if (g.v41) {
            // deepseek41: an Engram layer writes the previous FFN alone, adds its rows, then reads without a write;
            // the read collapses with the previous sublayer's pre (layer 0: the one-hot)
            const float* blk = il == l0_ ? nullptr : S->ffn;
            if (Ly.eng >= 0) {
                if (blk != nullptr) gb::hc_update(blk, S->R, S->post, S->comb, nullptr, T, E, s);
                if (!dsv41_engram_prompt(il, T, S->R, err)) return false;
                abl_res(S->R, T * 4, E, s);   // (Engram's rows are a residual write too)
                blk = nullptr;
                S->mark("engram", s);
            }
            hc_read(blk, Ly.hc_attn_fn, Ly.hc_attn_fn8, Ly.hc_attn_scale, Ly.hc_attn_base, Ly.attn_norm,
                    il == l0_ ? S->onehot : S->pre2, S->pre);
            if (dsp_ != nullptr && il > l0_) dspark_capture_rows(il - 1, S->R, T, s);   // DSpark's features
        } else if (g.q4x) {
            // qwen4exp: the last FFN combined (with its inject) and the attention's mix; layer 1 first adds the PLE
            if (il == F->ple_il && F->ple != nullptr) {
                if (il > l0_) q4_mix(il, 0, S->ffn, S->post, nullptr, true);
                if (!q4_ple(p0, err)) return false;
                q4_mix(il, 0, nullptr, nullptr, S->pre, false);
            } else {
                q4_mix(il, 0, il == l0_ ? nullptr : S->ffn, S->post, S->pre, false);
            }
            if (dfl_ != nullptr) dflash_capture(il, S->R, T, (size_t) g.hc * E, true, s);   // DFlash 2's features
            if (dfl_ != nullptr) dflash_capture_x(il, S->x, T, true, s);   // (or the mixed inputs: Qwen4's)
        } else if (g.loop && (g.kind(il) != 0 || (il > l0_ && g.kind(il - 1) != 0))) {
            // sensenova_loop's mHC block: R's first two streams (fast_loop_layers' state_ and mhc_s1), the routers'
            // gates in comb's rows ([0, 8T) the attention's, [8T, 16T) the FFN's)
            const int k = g.kind(il), kp = il > l0_ ? g.kind(il - 1) : 0;
            const float* y = il == l0_ ? nullptr : S->ffn;
            const int op = y == nullptr ? 0 : kp == 0 ? 1 : kp == 2 ? 3 : 2;
            q35::mhc2_rows(S->R, S->R + E, 4 * E, E, T, y, op, S->comb + (size_t) 8 * T, k == 1,
                           k != 0 ? Ly.mhc_w[0] : nullptr, Ly.mhc_b[0], g.sinkhorn_iters, Ly.attn_norm, g.norm_eps, S->x,
                           S->x16, S->comb, s);
        } else if (g.raon) {
            // raon: the last FFN written into the 4 streams (its mHC post), then the attention's read (raon_fast_path.cu's
            // order, a row at a time in one launch)
            if (!raon_prompt_coef(T, err)) return false;
            if (il > l0_) strata::kernels::raon::mhc_post(S->R, S->ffn, raon_pc_ + (size_t) 24 * T, E, s, T);
            raon_prompt_read(il, 0, T, S->R, S->x, S->x16, s);
        } else if (g.gem4) {
            // gemma4: x = rms(R) * attn_norm (R took the last layer's output after its MoE - gemma4_prefill.cu)
            if (!gem4_prompt_read(il, 0, T, S->sub, S->R, nullptr, S->x, S->x16, hy4_io(S, (size_t) S->T * E), err)) return false;
        } else if (g.giga) {
            // giga: the last FFN through its post norm into R's first stream, x = GN_attn(R) (giga_prefill.cu)
            giga_prompt_norm(il, 0, T, S->R, 4 * E, il == l0_ ? nullptr : S->ffn, S->x, S->x16, s);
        } else if (g.nh) {
            // nemotron_h: a plain residual (R's first stream) that takes the layer before's output (ffn: a layer is one
            // sublayer - nemotron_prefill.cu), x = rms(R) * attn_norm and its FP16
            q35::add_rms_rows(S->R, 4 * E, il == l0_ ? nullptr : S->ffn, Ly.attn_norm, g.norm_eps, T, E, S->x, S->x16, s);
            if (dfl_ != nullptr) dflash_capture(il, S->R, T, (size_t) 4 * E, true, s);   // DFlash 2's features
        } else if (g.nc) {
            // nemochonk (nemochonk_prefill.cu): the last FFN written into the streams (a layer may have none), a MoE
            // layer's shortcut read into R's 4th slot, the attention's read
            nc_prompt_read(il, 0, T, S->R, il > l0_ && F->L[(size_t) il - 1].nc_ffn != 0 ? S->ffn : nullptr, S->x, S->x16, s);
        } else if (g.qwen35()) {
            // a plain residual (R's first stream): it takes the last FFN, x = rms(R) * attn_norm and its FP16
            // (glm-loop: a pass' start and end - R's 2nd stream keeps the residual, the 3rd's first float its gate)
            bool gated = false;
            if (g.gl_hi > 0 && !ds32_loop_gate(ia, S->R, 4 * E, S->ffn, T, S->R + E, 4 * E, S->R + 2 * E, 4 * E, gated, err))
                return false;
            q35::add_rms_rows(S->R, 4 * E, ia == l0_ || gated ? nullptr : S->ffn, Ly.attn_norm, g.norm_eps, T, E, S->x, S->x16, s);
            // (PrismML's Ternary Bonsai: the mixer's rotated input, x and x16 both - prism_path.cu)
            if (prism_l(il) && !prism_in(S->x, E, T, E, nullptr, S->x16, E, s)) { err = "prism: the mixer's input rows"; return false; }
            if (dfl_ != nullptr) dflash_capture(il, S->R, T, (size_t) 4 * E, true, s);   // DFlash 2's features (27B)
        } else {
            hc_read(il == l0_ ? nullptr : S->ffn, Ly.hc_attn_fn, Ly.hc_attn_fn8, Ly.hc_attn_scale, Ly.hc_attn_base, Ly.attn_norm);
            if (dsp_ != nullptr && il > l0_) dspark_capture_rows(il - 1, S->R, T, s);   // DSpark's features
        }
        S->mark("hc", s);
        dump_row("attn_norm-" + std::to_string(il), S->x, E);

        // ---- the mixer, in sub-batches of S->sub tokens (the recurrences carry their state across)
        for (int t0 = 0; t0 < T; t0 += S->sub) {
            const int tn = std::min(S->sub, T - t0);
            const float* xs = S->x + (size_t) t0 * E;
            const uint16_t* x16 = S->x16 + (size_t) t0 * E;
            float* mixer = S->mixer + (size_t) t0 * E;
            if (g.ernie) {
                // ERNIE-5.5: a token at a time through the token path's attention (the HCA layers' rings and compressed
                // rows, the MLA layers' latent cache and indexer keys advance in order, as decode left them)
                for (int t = 0; t < tn; ++t) {
                    if ((t & 255) == 255) progress_beat();
                    cudaMemcpyAsync(F->x, xs + (size_t) t * E, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, s);
                    gf::quantize_q8_1(F->x, F->xq, E, s);
                    if (!fast_dsv4_attn(il, p0 + t0 + t, err)) return false;
                    cudaMemcpyAsync(mixer + (size_t) t * E, F->mixer, (size_t) E * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s);
                }
            } else if (g.v41 && S->has_dsa) {
                if (!prefill_v41_mixer(il, p0 + t0, tn, t0, x16, xs, mixer, skip_output, (void*) S->uni, err))
                    return false;
            } else if (g.v41) {
                // a token at a time through the token path's attention (its caches and rings advance in order); the
                // row's own top-k selection and candidate mask, kept across the layers (a reader layer reads what the
                // last index source chose for that row, not for the sub-batch's last row)
                const size_t vr = prefill_v41_row();
                for (int t = 0; t < tn; ++t) {
                    // the watchdog's heartbeat every 256 rows too: under memory pressure (a big copy to a network
                    // share) a layer of this loop took 210 s against 5, its launches held up, and the per-layer beat
                    // alone read that as stuck
                    if ((t & 255) == 255) progress_beat();
                    cudaMemcpyAsync(F->x, xs + (size_t) t * E, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, s);
                    gf::quantize_q8_1(F->x, F->xq, E, s);
                    pf_sel_ = (int*) (S->v41_rows + (size_t) (t0 + t) * vr);
                    pf_keep_ = (unsigned char*) (pf_sel_ + g.idx_top_k);
                    const bool ok = fast_dsv41_attn(il, p0 + t0 + t, err);
                    pf_sel_ = nullptr;
                    pf_keep_ = nullptr;
                    if (!ok) return false;
                    cudaMemcpyAsync(mixer + (size_t) t * E, F->mixer, (size_t) E * sizeof(float),
                                    cudaMemcpyDeviceToDevice, s);
                }
            } else if (g.dsv4()) {
                if (!prefill_ds4_mixer(il, p0 + t0, tn, x16, xs, mixer, skip_output, (void*) S->uni, err)) return false;
            } else if (g.laguna) {
                // laguna (fast_laguna_attn over the sub-batch's rows): the projections and the gate's logits (in qf's
                // second half), then prep + attention in slices of kLagSlice rows (a window layer's ring keeps window +
                // a slice), the per-head softplus gate, attn_output
                namespace lk = strata::kernels::lag;
                Carve c{S->uni};
                Q35Bufs B = carve_q35(c, (size_t) tn, g);
                const int64_t pt0 = p0 + t0;
                const int D = lk::kHeadDim, H = Ly.lag_heads, HDq = H * D, KV = g.attn_head_kv * D;
                float* gl = B.qf + (size_t) tn * HDq;   // (muse: HDq a row, as q35's gate half)
                const int GW = g.muse ? HDq : H;
                // (muse: the projections through MMQ / the own int8 GEMM where the dense FFN's buffers exist - the
                // weights as stored, x as q8_1, as llama.cpp; FP16 GEMMs over the dequantized weights took 2.5x the time)
                const auto proj = [&](const WSlot& w, int N, float* Y) {
                    if (!g.lag_dense() || !mmq_gemm(w, N, E, xs, Y, tn)) hgemm_q(w, N, E, x16, E, Y, N, tn, 0.0f);
                };
                proj(Ly.aq, HDq, B.qf);
                proj(Ly.ak, KV, B.k);
                proj(Ly.av, KV, B.v);
                if (!g.hyv3) proj(Ly.lag_g, GW, gl);
                S->mark("lag_proj", s);
                const bool swa = Ly.lag_swa;
                for (int a = 0; a < tn; a += Glm5Geometry::kLagSlice) {
                    const int an = std::min(Glm5Geometry::kLagSlice, tn - a);
                    // the slice's (cos, sin) once a row (rope_table: prep_kernel's own double sincos, the same values -
                    // a sincos an element in FP64 took 240 us a layer at 2K rows), in ao16 (written after the slices)
                    const int nr = swa ? g.n_rot_swa : g.n_rot;
                    float2* cs = nr > 0 ? reinterpret_cast<float2*>(B.ao16) : nullptr;
                    if (cs != nullptr)
                        lk::rope_table(swa ? F->lag_freq_swa : F->lag_freq, nr, swa ? F->lag_mscale_swa : F->lag_mscale,
                                       pt0 + a, an, cs, s);
                    lk::attn_prep_rows(B.qf + (size_t) a * HDq, B.k + (size_t) a * KV, B.v + (size_t) a * KV, Ly.q_norm,
                                       Ly.k_norm, g.norm_eps, H, g.attn_head_kv, nr,
                                       swa ? F->lag_freq_swa : F->lag_freq, swa ? F->lag_mscale_swa : F->lag_mscale,
                                       pt0 + a, an, Ly.lag_ring, Ly.kc, Ly.vc, B.q + (size_t) a * HDq, s, cs,
                                       q35_kv_, g.lag_dense());
                    // the tensor-core kernel (prompt_flash_attn), on HIP attn_amd, else (under sm_80,
                    // STRATA_PROMPT_FA_OLD=1, STRATA_AMD_PATTN=0) the CUDA-core one
                    if (!strata::kernels::fpa::attn(B.q + (size_t) a * HDq, Ly.kc, Ly.vc, Ly.lag_ring, H,
                                                    g.attn_head_kv, D, pt0 + a, an, swa ? g.n_swa : 0,
                                                    1.0f / std::sqrt((float) D), B.ao + (size_t) a * HDq, s, q35_kv_) &&
                        !strata::kernels::fpa::attn_amd(B.q + (size_t) a * HDq, Ly.kc, Ly.vc, Ly.lag_ring, H,
                                                        g.attn_head_kv, D, pt0 + a, an, swa ? g.n_swa : 0,
                                                        1.0f / std::sqrt((float) D), B.ao + (size_t) a * HDq, s, q35_kv_))
                        lk::attn(B.q + (size_t) a * HDq, Ly.kc, Ly.vc, Ly.lag_ring, H, g.attn_head_kv, pt0 + a, an,
                                 swa ? g.n_swa : 0, 1.0f / std::sqrt((float) D), nullptr, 1, B.ao + (size_t) a * HDq, s,
                                 q35_kv_);
                }
                if (g.muse) strata::kernels::muse::sigmoid_gate(B.ao, gl, (int64_t) tn * HDq, s);
                else if (!g.hyv3) lk::gate_rows(B.ao, gl, tn, H, s);
                S->mark("lag_attn", s);
                if (t0 + tn == T) dump_row("attn_gated-" + std::to_string(il), B.ao, HDq, tn - 1);
                if (!skip_output && !(g.lag_dense() && mmq_gemm(Ly.out, E, HDq, B.ao, mixer, tn))) {
                    gb::f32_to_f16(B.ao, B.ao16, (int64_t) tn * HDq, s);
                    hgemm_q(Ly.out, E, HDq, B.ao16, HDq, mixer, E, tn, 0.0f);
                }
            } else if (g.ds32) {
                // ds32 (ds32_prefill.cu): the MLA layer over the sub-batch's rows, the indexer's choice for the rows
                // past its k positions
                if ((t0 & 4095) == 0 && t0 > 0) progress_beat();
                Hy4PromptIo ds_io = hy4_io(S, (size_t) S->T * E);
                ds_io.rows = std::max(ds_io.rows, T);   // (the dense tier's chunk is longer than S->T)
                if (!ds32_prompt_mixer(il, p0 + t0, tn, x16, mixer, skip_output, ds_io, err, t0,
                                       g.app_pass(ia)))
                    return false;
            } else if (g.gem4) {
                // gemma4 (gemma4_prefill.cu): the full / window attention layer over the sub-batch's rows
                if ((t0 & 4095) == 0 && t0 > 0) progress_beat();
                if (!gem4_prompt_mixer(il, p0 + t0, tn, x16, mixer, skip_output, hy4_io(S, (size_t) S->T * E), err))
                    return false;
            } else if (g.nh) {
                // nemotron_h (nemotron_prefill.cu): the Mamba-2 / attention layer over the sub-batch's rows, its
                // output rows in ffn (a MoE layer has no mixer)
                if ((t0 & 4095) == 0 && t0 > 0) progress_beat();
                if (Ly.nh_kind != 2 &&
                    !nh_prompt_mixer(il, p0 + t0, tn, x16, S->ffn + (size_t) t0 * E, skip_output,
                                     hy4_io(S, (size_t) S->T * E), err))
                    return false;
            } else if (g.nc) {
                // nemochonk (nemochonk_prefill.cu): the GDP / MQA layer over the sub-batch's rows, the indexer's
                // choice for the rows past idx_top_k positions
                if ((t0 & 4095) == 0 && t0 > 0) progress_beat();
                Hy4PromptIo nc_io = hy4_io(S, (size_t) S->T * E);
                nc_io.i8 = gemm_i8;
                if (!nc_prompt_mixer(il, p0 + t0, tn, xs, x16, mixer, skip_output, nc_io, err))
                    return false;
            } else if (g.giga) {
                // giga (giga_prefill.cu): the delta-net / MLA layer over the sub-batch's rows, the indexer's choice
                // for the rows past idx_top_k positions
                if ((t0 & 4095) == 0 && t0 > 0) progress_beat();
                if (!giga_prompt_mixer(il, p0 + t0, tn, x16, mixer, skip_output, hy4_io(S, (size_t) S->T * E), err))
                    return false;
            } else if (g.raon) {
                // raon (raon_fast_path.cu's layers over the sub-batch's rows): the projections as GEMMs; an RDA layer's
                // conv and recurrence batched (glm_batch's, the state carried across sub-batches; the write gate folded
                // into v), an MLA layer's cache rows and its attention on tensor cores (raon_fast's, 40 heads in passes
                // of 32; else a row at a time through the token path's kernels), the output products batched
                namespace lk = strata::kernels::ling;
                namespace rk = strata::kernels::raon;
                const int H = g.n_head;
                Carve c{S->uni};
                if (Ly.recr) {
                    KdaBufs B = carve_kda(c, (size_t) tn, g);
                    hgemm_q(Ly.q, DI, E, x16, E, B.proj[0], DI, tn, 0.0f);
                    hgemm_q(Ly.k, DI, E, x16, E, B.proj[1], DI, tn, 0.0f);
                    hgemm_q(Ly.v, DI, E, x16, E, B.proj[2], DI, tn, 0.0f);
                    hgemm_q(Ly.lg_g, DI, E, x16, E, B.g2, DI, tn, 0.0f);
                    hgemm_q(Ly.lg_beta, H, E, x16, E, B.beta, H, tn, 0.0f);
                    hgemm_q(Ly.rn_rda, H, E, x16, E, B.ga, H, tn, 0.0f);
                    hgemm_q(Ly.rn_fa, 128, E, x16, E, B.fa, 128, tn, 0.0f);
                    gb::f32_to_f16(B.fa, B.out16, (int64_t) tn * 128, s);   // (out16: free until the recurrence)
                    hgemm_q(Ly.rn_fb, DI, 128, B.out16, 128, B.g1, DI, tn, 0.0f);
                    S->mark("raon_rda_proj", s);
                    const float* pr[3] = {B.proj[0], B.proj[1], B.proj[2]};
                    float* cv[3] = {B.conv[0], B.conv[1], B.conv[2]};
                    gb::kda_conv(pr, Ly.conv, Ly.gdn_conv, cv, tn, DI, g.d_conv, s);
                    gb::kda_conv_state(pr, Ly.gdn_conv, tn, DI, g.d_conv, s);
                    rk::rda_ratio(B.conv[2], B.beta, B.ga, H, g.kda_head_dim, s, tn);
                    gb::kda_rec(B.conv[0], B.conv[1], B.conv[2], B.g1, Ly.dt_bias, Ly.ssm_a, g.kda_lb, B.beta,
                                Ly.gdn_state, B.g2, Ly.ssm_norm, g.norm_eps, H, tn, B.out16, s);
                    S->mark("raon_rda_rec", s);
                    if (!skip_output) hgemm_q(Ly.out, E, DI, B.out16, DI, mixer, E, tn, 0.0f);
                } else {
                    RaonMlaBufs B = carve_raon_mla(c, (size_t) tn, g);
                    const int QD = H * lk::kQHead, HV = H * lk::kV, QL = g.q_lora;
                    hgemm_q(Ly.rn_qa, QL, E, x16, E, B.qa, QL, tn, 0.0f);
                    hgemm_q(Ly.lg_kva, lk::kRow, E, x16, E, B.kv, lk::kRow, tn, 0.0f);
                    hgemm_q(Ly.lg_gate, HV, E, x16, E, B.gate, HV, tn, 0.0f);
                    rk::rms_rows_any(B.qa, Ly.rn_qan, g.raon_lat_eps, tn, QL, B.qa, B.qa16, s);
                    hgemm_q(Ly.rn_qb, QD, QL, B.qa16, QL, B.q, QD, tn, 0.0f);
                    S->mark("raon_mla_proj", s);
                    const float scl = 1.0f / std::sqrt((float) lk::kQHead);
                    rk::mla_cache_rows(B.kv, Ly.lg_kvn, g.raon_lat_eps, tn, Ly.kc + (size_t) (p0 + t0) * lk::kRow, s);
                    static const bool pa_env = [] { const char* v = getenv("STRATA_RAON_PROMPT_ATTN"); return v == nullptr || std::atoi(v) != 0; }();
                    if (pa_env && rk::prompt_attn_ok()) {
                        // q_abs = k_b . q_nope per head (one batched product), the causal attention, o = v_b . ctx
                        blas_ck(cublasSgemmStridedBatched(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, lk::kLat, tn, lk::kNope, &one,
                                                          Ly.lg_kb, lk::kNope, (long long) lk::kLat * lk::kNope, B.q, QD,
                                                          lk::kQHead, &zero, B.qabs, H * lk::kLat, lk::kLat, H),
                                "raon q_abs");
                        rk::mla_prompt_attn(B.qabs, B.ctx, B.q, QD, Ly.kc, p0 + t0, tn, H, scl, s);
                        blas_ck(cublasSgemmStridedBatched(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, lk::kV, tn, lk::kLat, &one,
                                                          Ly.lg_vb, lk::kLat, (long long) lk::kV * lk::kLat, B.ctx,
                                                          H * lk::kLat, lk::kLat, &zero, B.o, HV, lk::kV, H),
                                "raon mla out");
                        rk::gate_rows(B.o, B.gate, (int64_t) tn * HV, s);
                    } else
                    for (int t = 0; t < tn; ++t) {
                        if ((t & 255) == 255) progress_beat();
                        const int64_t p = p0 + t0 + t;
                        float* qt = B.q + (size_t) t * QD;
                        lk::mla_absorb(qt, Ly.lg_kb, H, F->q35_q, s);
                        lk::mla_attend(F->q35_q, qt, Ly.kc, p + 1, scl, H, raon_sc_, raon_part_, F->q35_ao, s);
                        rk::mla_out_gated(F->q35_ao, Ly.lg_vb, B.gate + (size_t) t * HV, H, B.o + (size_t) t * HV, s);
                    }
                    S->mark("raon_mla_attend", s);
                    if (lk::launch_errors() != 0 || rk::launch_errors() != 0) { err = "raon: a prompt kernel launch failed"; return false; }
                    if (!skip_output) {
                        gb::f32_to_f16(B.o, B.o16, (int64_t) tn * HV, s);
                        hgemm_q(Ly.out, E, HV, B.o16, HV, mixer, E, tn, 0.0f);
                    }
                }
            } else if (g.ling) {
                // Ling (ling_fast_path.cu's layers over the sub-batch's rows): the projections as GEMMs; a KDA layer's
                // conv and recurrence batched (glm_batch's, its state carried across sub-batches), an MLA layer's
                // cache row and attention a row at a time (the token path's kernels), the output product batched
                namespace lk = strata::kernels::ling;
                const int H = g.n_head;
                Carve c{S->uni};
                if (Ly.recr) {
                    KdaBufs B = carve_kda(c, (size_t) tn, g);
                    hgemm_q(Ly.q, DI, E, x16, E, B.proj[0], DI, tn, 0.0f);
                    hgemm_q(Ly.k, DI, E, x16, E, B.proj[1], DI, tn, 0.0f);
                    hgemm_q(Ly.v, DI, E, x16, E, B.proj[2], DI, tn, 0.0f);
                    hgemm_q(Ly.lg_f, DI, E, x16, E, B.g1, DI, tn, 0.0f);
                    hgemm_q(Ly.lg_g, DI, E, x16, E, B.g2, DI, tn, 0.0f);
                    hgemm_q(Ly.lg_beta, H, E, x16, E, B.beta, H, tn, 0.0f);
                    S->mark("ling_kda_proj", s);
                    const float* pr[3] = {B.proj[0], B.proj[1], B.proj[2]};
                    float* cv[3] = {B.conv[0], B.conv[1], B.conv[2]};
                    gb::kda_conv(pr, Ly.conv, Ly.gdn_conv, cv, tn, DI, g.d_conv, s);
                    gb::kda_conv_state(pr, Ly.gdn_conv, tn, DI, g.d_conv, s);
                    gb::kda_rec(B.conv[0], B.conv[1], B.conv[2], B.g1, Ly.dt_bias, Ly.lg_a_neg, g.kda_lb, B.beta,
                                Ly.gdn_state, B.g2, Ly.ssm_norm, g.norm_eps, H, tn, B.out16, s);
                    S->mark("ling_kda_rec", s);
                    if (!skip_output) hgemm_q(Ly.out, E, DI, B.out16, DI, mixer, E, tn, 0.0f);
                } else if (g.ling_csa) {   // (Ling-3.3: ling_csa.cu)
                    if ((t0 & 4095) == 0 && t0 > 0) progress_beat();
                    if (!ling_csa_prompt_mixer(il, p0 + t0, tn, x16, mixer, skip_output, hy4_io(S, (size_t) S->T * E), err))
                        return false;
                } else {
                    LingMlaBufs B = carve_ling_mla(c, (size_t) tn, g);
                    const int QD = H * lk::kQHead, HV = H * lk::kV;
                    hgemm_q(Ly.lg_wq, QD, E, x16, E, B.q, QD, tn, 0.0f);
                    hgemm_q(Ly.lg_kva, lk::kRow, E, x16, E, B.kv, lk::kRow, tn, 0.0f);
                    hgemm_q(Ly.lg_gate, H, E, x16, E, B.gate, H, tn, 0.0f);
                    S->mark("ling_mla_proj", s);
                    float2* cs = (float2*) (ling_bias_ + g.n_expert);
                    const float scl = 1.0f / std::sqrt((float) lk::kQHead);
                    static const bool pa_env = [] { const char* v = getenv("STRATA_LING_PROMPT_ATTN"); return v == nullptr || std::atoi(v) != 0; }();
                    if (pa_env && lk::prompt_attn_ok(H)) {
                        // the rows' cache entries and q ropes, q_abs = k_b . q_nope per head (one batched product), the
                        // causal attention on tensor cores (gated), o = v_b . ctx per head
                        lk::mla_prep_rows(B.q, QD, B.kv, Ly.lg_kvn, g.norm_eps, p0 + t0, tn, (double) g.rope_base, Ly.kc, H, s);
                        blas_ck(cublasSgemmStridedBatched(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, lk::kLat, tn, lk::kNope, &one,
                                                          Ly.lg_kb, lk::kNope, (long long) lk::kLat * lk::kNope, B.q, QD,
                                                          lk::kQHead, &zero, B.qc, H * lk::kLat, lk::kLat, H),
                                "ling q_abs");
                        lk::mla_prompt_attn(B.qc, B.q, QD, Ly.kc, p0 + t0, tn, B.gate, scl, s);
                        blas_ck(cublasSgemmStridedBatched(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, lk::kV, tn, lk::kLat, &one,
                                                          Ly.lg_vb, lk::kLat, (long long) lk::kV * lk::kLat, B.qc,
                                                          H * lk::kLat, lk::kLat, &zero, B.o, HV, lk::kV, H),
                                "ling mla out");
                    } else
                    for (int t = 0; t < tn; ++t) {
                        if ((t & 255) == 255) progress_beat();
                        const int64_t p = p0 + t0 + t;
                        float* qt = B.q + (size_t) t * QD;
                        lk::rope_table(p, (double) g.rope_base, cs, s);
                        lk::mla_prep(qt, H, B.kv + (size_t) t * lk::kRow, Ly.lg_kvn, g.norm_eps, cs,
                                     Ly.kc + (size_t) p * lk::kRow, s);
                        lk::mla_absorb(qt, Ly.lg_kb, H, F->q35_q, s);
                        lk::mla_attend(F->q35_q, qt, Ly.kc, p + 1, scl, H, ling_sc_,
                                       ling_part_, F->q35_ao, s);
                        lk::mla_out(F->q35_ao, Ly.lg_vb, B.gate + (size_t) t * H, H, B.o + (size_t) t * HV, s);
                    }
                    S->mark("ling_mla_attend", s);
                    if (lk::launch_errors() != 0) { err = "ling: a prompt kernel launch failed"; return false; }
                    if (!skip_output) {
                        gb::f32_to_f16(B.o, B.o16, (int64_t) tn * HV, s);
                        hgemm_q(Ly.out, E, HV, B.o16, HV, mixer, E, tn, 0.0f);
                    }
                }
            } else if (g.qwen35()) {
                // qwen35moe: the token path's layers over the sub-batch's rows (qwen35_fast_path.cu's order), the
                // recurrence and the conv carrying their state across sub-batches, the caches' rows written in order
                Carve c{S->uni};
                Q35Bufs B = carve_q35(c, (size_t) tn, g);
                const int64_t pt0 = p0 + t0;
                const std::string Ls = std::to_string(il);
                if (Ly.recr) {
                    const int C = g.ssm_conv_dim(), V = g.ssm_inner, Sd = g.ssm_state, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
                    if (!mmq_gemm(Ly.qkv, C, E, xs, B.qkv, tn)) hgemm_q(Ly.qkv, C, E, x16, E, B.qkv, C, tn, 0.0f);
                    if (!mmq_gemm(Ly.zg, V, E, xs, B.z, tn)) hgemm_q(Ly.zg, V, E, x16, E, B.z, V, tn, 0.0f);
                    S->mark2("q35_proj.in", s);
                    hgemm_q(Ly.alpha_w, HV, E, x16, E, B.alpha, HV, tn, 0.0f);
                    hgemm_q(Ly.beta_w, HV, E, x16, E, B.beta, HV, tn, 0.0f);
                    S->mark("q35_proj", s);
                    // the whole layer between its projections in one go (gdn_prompt.cu, from Basalt); STRATA_Q35_GDN_CHUNK=0: the
                    // conv, the norms, the recurrence and the closing norm apart, FP32's level
                    static const int gdn_chunk = [] { const char* v = getenv("STRATA_Q35_GDN_CHUNK"); return v == nullptr ? -1 : std::atoi(v); }();
                    if (gdn_chunk != 0 && tn >= 32 && q35::gdn_prompt_ok(Sd, HK, HV, g.d_conv) &&
                        q35::gdn_prompt_work_bytes(tn, HV) <= (size_t) tn * C * sizeof(float)) {
                        if (!q35::gdn_prompt(Ly.gdn_state, Ly.gdn_conv, B.qkv, Ly.conv1d, B.alpha, B.beta, Ly.dt_bias, Ly.ssm_a, B.z,
                                             Ly.ssm_norm, g.norm_eps, B.conv, B.o, B.y, tn, HV, !g.q4x, s)) {
                            err = "the prompt's delta net";
                            return false;
                        }
                    } else {
                    q35::conv_rows(B.qkv, tn, C, Ly.conv1d, g.d_conv, Ly.gdn_conv, B.conv, s);
                    S->mark2("q35_gdn.conv", s);
                    q35::gdn_prep_gates(B.conv, tn, C, HK, Sd, g.norm_eps, B.alpha, B.beta, Ly.dt_bias, Ly.ssm_a, HV, s);
                    S->mark2("q35_gdn.prep", s);
                    q35::gdn_scan(Ly.gdn_state, B.conv, tn, C, B.alpha, B.beta, Sd, HK, HV, B.o, s);
                    S->mark2("q35_gdn.scan", s);
                    if (g.q4x)   // (qwen4exp: a sigmoid output gate)
                        strata::kernels::gdn_out_norm(B.o, B.z, Ly.ssm_norm, B.y, (int64_t) tn * HV, Sd, g.norm_eps,
                                                      (void*) s);
                    else
                        strata::kernels::gdn_out_norm_silu(B.o, B.z, Ly.ssm_norm, B.y, (int64_t) tn * HV, Sd, g.norm_eps,
                                                           (void*) s);
                    }
                    S->mark("q35_gdn", s);
                    if (t0 + tn == T) dump_row("final_output-" + Ls, B.y, V, tn - 1);
                    if (!skip_output && prism_l(il) && !prism_gdn(B.y, tn, V, nullptr, nullptr, 0, s)) {
                        err = "prism: ssm_out's input rows";
                        return false;
                    }
                    if (!skip_output) {
                        if (!mmq_gemm(Ly.ssm_o, E, V, B.y, mixer, tn)) {
                            gb::f32_to_f16(B.y, B.y16, (int64_t) tn * V, s);
                            hgemm_q(Ly.ssm_o, E, V, B.y16, V, mixer, E, tn, 0.0f);
                        }
                    }
                } else {
                    const int D = g.head_dim, HDq = g.n_head * D, KV = g.attn_head_kv * D;
                    if (!mmq_gemm(Ly.aq, 2 * HDq, E, xs, B.qf, tn)) hgemm_q(Ly.aq, 2 * HDq, E, x16, E, B.qf, 2 * HDq, tn, 0.0f);
                    if (!mmq_gemm(Ly.ak, KV, E, xs, B.k, tn)) hgemm_q(Ly.ak, KV, E, x16, E, B.k, KV, tn, 0.0f);
                    if (!mmq_gemm(Ly.av, KV, E, xs, B.v, tn)) hgemm_q(Ly.av, KV, E, x16, E, B.v, KV, tn, 0.0f);
                    S->mark("q35_proj", s);
                    q35::attn_prep_rows(B.qf, B.k, B.v, Ly.q_norm, Ly.k_norm, g.norm_eps, g.n_head, g.attn_head_kv, D,
                                        g.n_rot, g.rope_base, pt0, tn, Ly.kc, Ly.vc, B.q, s, q35_kv_);
                    if (g.q4x) {
                        Q4xBufs Q = carve_q4x(c, (size_t) tn, g);
                        if (!q4_attn(il, pt0, tn, xs, B.q, B.ao, Q, err)) return false;
                    } else {
                        // Qwen3.8-27B QSA (qsa27.hpp): the rows' indexer keys into the block keys; the rows up to
                        // 2,051 cells attend densely below (exact: their selection is every cell), the later ones to
                        // their own selection (q27_attn_rows; images: dense, as the reference)
                        int nd = tn;
                        Q4xBufs Q{};
                        const bool q27 = F->q27 && Ly.q4_pooled != nullptr;
                        if (q27) {
                            namespace q27k = strata::kernels::qsa27;
                            Q = carve_q4x(c, (size_t) tn, g);
                            const int ID = q27k::kDim;
                            blas_ck(cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, ID, tn, E, &one, (const float*) Ly.q4_ik.q,
                                                E, xs, E, &zero, Q.kraw, ID),
                                    "qsa27 k_proj");
                            q27k::key_append_rows(Q.kraw, ID, pt0, tn, Ly.q4_ikn, Ly.q27_kbn, g.norm_eps, Ly.q4_tail,
                                                  Ly.q4_pooled, F->q4_cos, F->q4_sin, s);
                            static const bool dense_env = [] {
                                const char* v = getenv("STRATA_Q35_QSA");
                                return v != nullptr && std::atoi(v) == 2;
                            }();
                            if (!dense_env && strata::kernels::mrope_table() == nullptr)
                                nd = (int) std::max<int64_t>(0, std::min<int64_t>(tn, (int64_t) g.idx_top_k + 3 - pt0));
                        }
                        // an FP16 or int8 cache: the one-pass tensor-core kernel (prompt_flash_attn); else (q4_0,
                        // k8v4), or with STRATA_PROMPT_FA_OLD=1 / an explicit STRATA_Q35_PATTN, attn_prompt's kernels
                        static const bool q35_pattn = getenv("STRATA_Q35_PATTN") != nullptr;
                        if (nd > 0 &&
                            ((q35_kv_ != 0 && q35_kv_ != 2) || q35_pattn ||
                             !strata::kernels::fpa::attn(B.q, Ly.kc, Ly.vc, 0, g.n_head, g.attn_head_kv, D, pt0, nd, 0,
                                                         1.0f / std::sqrt((float) D), B.ao, s, q35_kv_) &&
                              !(g.q35_dense() && strata::kernels::fpa::attn_amd(B.q, Ly.kc, Ly.vc, 0, g.n_head, g.attn_head_kv,
                                                         D, pt0, nd, 0, 1.0f / std::sqrt((float) D), B.ao, s, q35_kv_))))
                            q35::attn_prompt(B.q, Ly.kc, Ly.vc, g.n_head, g.attn_head_kv, D, pt0, nd,
                                             1.0f / std::sqrt((float) D), B.ao, s, q35_kv_);
                        if (q27 && nd < tn) {
                            namespace q27k = strata::kernels::qsa27;
                            const int ns = tn - nd, IH = q27k::kHeads, IW = IH * q27k::kDim;
                            auto& hs = S->q4_steps_h;
                            hs.assign((size_t) ns * (4 + IH), 0);
                            for (int t = 0; t < ns; ++t) {
                                q27k::step_fill(hs.data() + (size_t) t * 4, pt0 + nd + t, g.idx_top_k);
                                for (int h = 0; h < IH; ++h) hs[(size_t) ns * 4 + (size_t) t * IH + h] = (int32_t) (pt0 + nd + t);
                            }
                            cudaMemcpyAsync(Q.steps, hs.data(), (size_t) ns * 4 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
                            cudaMemcpyAsync(Q.ipos, hs.data() + (size_t) ns * 4, (size_t) ns * IH * sizeof(int32_t),
                                            cudaMemcpyHostToDevice, s);
                            blas_ck(cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, IW, ns, E, &one, (const float*) Ly.q4_iq.q,
                                                E, xs + (size_t) nd * E, E, &zero, Q.iq, IW),
                                    "qsa27 q_proj");
                            if (!q27_attn_rows(il, pt0 + nd, ns, B.q + (size_t) nd * HDq, Q.iq, Q.ipos, Q.steps,
                                               B.ao + (size_t) nd * HDq, s, err))
                                return false;
                            S->mark("q27_qsa", s);
                        }
                    }
                    q35::attn_gate_rows(B.ao, B.qf, tn, g.n_head, D, s, q35_kv_);
                    if (Ly.mt >= 0) {   // MemT: the memory read added to the gated output (a replay: the write too)
                        const auto mg = [&](const uint16_t* Wm, int N, int Kd, const float* X, float* Y, int Tn) {
                            sgemm_bf16(Wm, N, Kd, X, Kd, Y, N, Tn, 1.0f);
                        };
                        if (!memt_rows(il, xs, tn, B.ao, s, mg, err)) return false;
                        S->mark("memt", s);
                    }
                    S->mark("q35_attn", s);
                    if (t0 + tn == T) dump_row("attn_gated-" + Ls, B.ao, HDq, tn - 1);
                    if (!skip_output && prism_l(il) && !prism_in(B.ao, HDq, tn, HDq, nullptr, nullptr, 0, s)) {
                        err = "prism: attn_output's input rows";
                        return false;
                    }
                    if (!skip_output) {
                        if (!mmq_gemm(Ly.out, E, HDq, B.ao, mixer, tn)) {
                            gb::f32_to_f16(B.ao, B.ao16, (int64_t) tn * HDq, s);
                            hgemm_q(Ly.out, E, HDq, B.ao16, HDq, mixer, E, tn, 0.0f);
                        }
                    }
                }
            } else if (Ly.recr) {
                Carve c{S->uni};
                KdaBufs B = carve_kda(c, (size_t) tn, g);
                hgemm_q(Ly.q, DI, E, x16, E, B.proj[0], DI, tn, 0.0f);
                hgemm_q(Ly.k, DI, E, x16, E, B.proj[1], DI, tn, 0.0f);
                hgemm_q(Ly.v, DI, E, x16, E, B.proj[2], DI, tn, 0.0f);
                sgemm_bf16(Ly.f_a, HD, E, xs, E, B.fa, HD, tn, 1.0f, Ly.f_a8);
                sgemm_bf16(Ly.g_a, HD, E, xs, E, B.ga, HD, tn, 1.0f, Ly.g_a8);
                sgemm_bf16(Ly.beta, g.n_head, E, xs, E, B.beta, g.n_head, tn, 1.0f, Ly.beta8);
                const float* pr[3] = {B.proj[0], B.proj[1], B.proj[2]};
                float* cv[3] = {B.conv[0], B.conv[1], B.conv[2]};
                float* cst = state_ + kda_conv_[(size_t) il];
                gb::kda_conv(pr, Ly.conv, cst, cv, tn, DI, g.d_conv, s);
                gb::kda_conv_state(pr, cst, tn, DI, g.d_conv, s);
                sgemm_bf16(Ly.f_b, DI, HD, B.fa, HD, B.g1, DI, tn, 1.0f, Ly.f_b8);
                sgemm_bf16(Ly.g_b, DI, HD, B.ga, HD, B.g2, DI, tn, 1.0f, Ly.g_b8);
                S->mark("kda_proj", s);
                if (kda_rows() && tn >= 32)
                    gb::kda_rec_split(B.conv[0], B.conv[1], B.conv[2], B.g1, Ly.dt_bias, Ly.ssm_a, g.kda_lb, B.beta,
                                      state_ + kda_S_[(size_t) il], B.g2, Ly.ssm_norm, g.norm_eps, g.n_head, tn, B.out16, s);
                else
                    gb::kda_rec(B.conv[0], B.conv[1], B.conv[2], B.g1, Ly.dt_bias, Ly.ssm_a, g.kda_lb, B.beta,
                                state_ + kda_S_[(size_t) il], B.g2, Ly.ssm_norm, g.norm_eps, g.n_head, tn, B.out16, s);
                S->mark("kda_rec", s);
                if (!skip_output) hgemm_q(Ly.out, E, DI, B.out16, DI, mixer, E, tn, 0.0f);
            } else {
                Carve c{S->uni};
                DsaBufs B = carve_dsa(c, (size_t) tn, g, S->max_pools);
                const int pt = (int) (p0 + t0);
                const float prescale = 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads));
                hgemm_q(Ly.q_a, g.q_lora, E, x16, E, B.qr_raw, g.q_lora, tn, 0.0f);
                hgemm_q(Ly.kv_a, g.kv_lora, E, x16, E, B.kv_raw, g.kv_lora, tn, 0.0f);
                sgemm_bf16(Ly.idx_k, g.idx_key, E, xs, E, B.ik_raw, g.idx_key, tn, 1.0f, Ly.idx_k8);
                sgemm_bf16(Ly.idx_gate, g.idx_key, E, xs, E, B.ig_raw, g.idx_key, tn, 1.0f, Ly.idx_gate8);
                sgemm_bf16(Ly.idx_proj, g.idx_heads, E, xs, E, B.iw, g.idx_heads, tn, prescale);
                gb::DsaPrepArgs d;
                d.qr_raw = B.qr_raw;
                d.q_a_norm = Ly.q_a_norm;
                d.qr = B.qr;
                d.qr16 = B.qr16;
                d.q_lora = g.q_lora;
                d.kv_raw = B.kv_raw;
                d.kv_norm = Ly.kv_a_norm;
                d.lat = (uint16_t*) (state_ + dsa_lat_[(size_t) il]);
                d.lat_q8 = lat_q8_;
                d.kv_lora = g.kv_lora;
                d.ik_raw = B.ik_raw;
                d.k_norm_w = Ly.k_norm_w;
                d.k_norm_b = Ly.k_norm_b;
                d.ik_cache = state_ + dsa_ik_[(size_t) il];
                d.ig_raw = B.ig_raw;
                d.ig_cache = state_ + dsa_ig_[(size_t) il];
                d.idx_key = g.idx_key;
                d.ring = ik_ring_;
                d.p0 = pt;
                d.T = tn;
                d.eps = g.norm_eps;
                gb::dsa_prep(d, s);
                // the pools completed inside this sub-batch: pool pi ends at position (pi + 1) * kpool - 1
                const int kp = g.idx_kpool;
                const int pool_lo = (pt + kp) / kp - 1, pool_hi = (pt + tn) / kp - 1;
                if (pool_hi >= pool_lo)
                    gb::dsa_pool(state_ + dsa_ik_[(size_t) il], state_ + dsa_ig_[(size_t) il], Ly.ape,
                                 state_ + dsa_pool_[(size_t) il], g.idx_key, kp, pool_lo, pool_hi - pool_lo + 1, s,
                                 ik_ring_);
                hgemm_q(Ly.q_b, g.n_head * g.qk_nope, g.q_lora, B.qr16, g.q_lora, B.q, g.n_head * g.qk_nope, tn, 0.0f);
                if (Ly.idx_q_b_x.q != nullptr)   // an EXL3 pack quantizes it
                    hgemm_q(Ly.idx_q_b_x, g.idx_heads * g.idx_key, g.q_lora, B.qr16, g.q_lora, B.iq,
                            g.idx_heads * g.idx_key, tn, 0.0f);
                else
                    sgemm_bf16(Ly.idx_q_b, g.idx_heads * g.idx_key, g.q_lora, B.qr, g.q_lora, B.iq,
                               g.idx_heads * g.idx_key, tn, 1.0f, Ly.idx_q_b8);
                S->mark("dsa_proj", s);
                const int max_vis = (pt + tn) / kp;
                if (max_vis > g.top_pools_max())
                    gb::dsa_score(B.iq, state_ + dsa_pool_[(size_t) il], B.iw, g.idx_key, g.idx_heads, pt, kp, tn,
                                  max_vis, B.score, B.score_ld, s);
                gb::dsa_select(B.score, B.score_ld, pt, kp, g.top_pools_max(), g.idx_select_tail, tn, g.n_sel_max(),
                               B.cells, B.n_sel, s);
                S->mark("dsa_index", s);
                // q_abs[t][h] = wk_b[h] (kv_lora x qk_nope) . q[t][h]
#if defined(STRATA_USE_HIP)
                // FP16 products; q is packed per head into B.attn's space and the context into B.q_abs's (both idle there)
                const bool f16 = mla_f16_on() && (int64_t) g.qk_nope <= 2 * (int64_t) g.v_head;
                const MlaAttnPath attn_path = mla_attn_path();
                const bool use_f16q = f16 && attn_path == MlaAttnPath::F16Q;
                const bool use_wmma2 = attn_path == MlaAttnPath::WMMA2;
                uint16_t* const hp_q = (uint16_t*) B.attn;
                uint16_t* const hp_c = (uint16_t*) B.q_abs;
                if (f16) {
                    if (Ly.k_b8 != nullptr)
                        strata::kernels::glmf::q8_0_to_f16(Ly.k_b8, S->w16, (int64_t) g.n_head * g.kv_lora * g.qk_nope, s);
                    else
                        bf16_to_f16<<<1024, 256, 0, s>>>(Ly.k_b, S->w16, (int64_t) g.n_head * g.kv_lora * g.qk_nope);
                    pack_heads_f16<<<2048, 256, 0, s>>>(B.q, hp_q, tn, g.n_head, g.qk_nope);
                    blas_ck(cublasGemmStridedBatchedEx(S->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, g.kv_lora, tn, g.qk_nope, &one,
                                                        S->w16, HIP_R_16F, g.qk_nope, (long long) g.kv_lora * g.qk_nope,
                                                        hp_q, HIP_R_16F, g.qk_nope, (long long) tn * g.qk_nope, &zero,
                                                        B.q_abs, use_f16q ? HIP_R_16F : HIP_R_32F, g.n_head * g.kv_lora,
                                                        g.kv_lora, g.n_head, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
                            "q_abs f16");
                } else
#endif
                {
                if (Ly.k_b8 != nullptr)
                    strata::kernels::glmf::q8_0_to_f32(Ly.k_b8, S->w32, (int64_t) g.n_head * g.kv_lora * g.qk_nope, s);
                else
                    gb::bf16_to_f32(Ly.k_b, S->w32, (int64_t) g.n_head * g.kv_lora * g.qk_nope, s);
                blas_ck(cublasSgemmStridedBatched(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.kv_lora, tn, g.qk_nope, &one,
                                                  S->w32, g.qk_nope, (long long) g.kv_lora * g.qk_nope, B.q,
                                                  g.n_head * g.qk_nope, g.qk_nope, &zero, B.q_abs, g.n_head * g.kv_lora,
                                                  g.kv_lora, g.n_head),
                        "q_abs");
                }
                S->mark("dsa_qabs", s);
#if defined(STRATA_USE_HIP)
                if (use_f16q)
                    gb::mla_attn_f16q((const uint16_t*) B.q_abs, (const uint16_t*) (state_ + dsa_lat_[(size_t) il]), B.cells,
                                      B.n_sel, g.n_sel_max(), g.n_head, g.kv_lora, 1.0f / std::sqrt((float) g.qk_nope), tn,
                                      B.ctx, s, lat_q8_);
                else if (use_wmma2)
                    gb::mla_attn_wmma2(B.q_abs, (const uint16_t*) (state_ + dsa_lat_[(size_t) il]), B.cells,
                                       B.n_sel, g.n_sel_max(), g.n_head, g.kv_lora, 1.0f / std::sqrt((float) g.qk_nope), tn,
                                       B.ctx, s, lat_q8_);
                else
#endif
                gb::mla_attn(B.q_abs, (const uint16_t*) (state_ + dsa_lat_[(size_t) il]), B.cells, B.n_sel, g.n_sel_max(), g.n_head,
                             g.kv_lora, 1.0f / std::sqrt((float) g.qk_nope), tn, B.ctx, s, lat_q8_);
                S->mark("dsa_attn", s);
                // out[t][h] = wv_b[h] (v_head x kv_lora) . ctx[t][h]
#if defined(STRATA_USE_HIP)
                if (f16) {
                    if (Ly.v_b8 != nullptr)
                        strata::kernels::glmf::q8_0_to_f16(Ly.v_b8, S->w16, (int64_t) g.n_head * g.v_head * g.kv_lora, s);
                    else
                        bf16_to_f16<<<1024, 256, 0, s>>>(Ly.v_b, S->w16, (int64_t) g.n_head * g.v_head * g.kv_lora);
                    pack_heads_f16<<<2048, 256, 0, s>>>(B.ctx, hp_c, tn, g.n_head, g.kv_lora);
                    blas_ck(cublasGemmStridedBatchedEx(S->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, g.v_head, tn, g.kv_lora, &one,
                                                        S->w16, HIP_R_16F, g.kv_lora, (long long) g.v_head * g.kv_lora,
                                                        hp_c, HIP_R_16F, g.kv_lora, (long long) tn * g.kv_lora, &zero,
                                                        B.attn, HIP_R_32F, g.n_head * g.v_head, g.v_head, g.n_head,
                                                        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
                            "mla out f16");
                } else
#endif
                {
                if (Ly.v_b8 != nullptr)
                    strata::kernels::glmf::q8_0_to_f32(Ly.v_b8, S->w32, (int64_t) g.n_head * g.v_head * g.kv_lora, s);
                else
                    gb::bf16_to_f32(Ly.v_b, S->w32, (int64_t) g.n_head * g.v_head * g.kv_lora, s);
                blas_ck(cublasSgemmStridedBatched(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.v_head, tn, g.kv_lora, &one,
                                                  S->w32, g.kv_lora, (long long) g.v_head * g.kv_lora, B.ctx,
                                                  g.n_head * g.kv_lora, g.kv_lora, &zero, B.attn, g.n_head * g.v_head,
                                                  g.v_head, g.n_head),
                        "mla out");
                }
                gb::f32_to_f16(B.attn, B.attn16, (int64_t) tn * g.n_head * g.v_head, s);
                if (!skip_output)
                    hgemm_q(Ly.out, E, g.n_head * g.v_head, B.attn16, g.n_head * g.v_head, mixer, E, tn, 0.0f);
                if (t0 + tn == T) {
                    const std::string Ls = std::to_string(il);
                    dump_row("dsa_qr-" + Ls, B.qr, g.q_lora, tn - 1);
                    dump_row("dsa_q-" + Ls, B.q, g.n_head * g.qk_nope, tn - 1);
                    dump_row("dsa_iq-" + Ls, B.iq, g.idx_heads * g.idx_key, tn - 1);
#if defined(STRATA_USE_HIP)
                    if (!f16)   // with the FP16 products q_abs holds FP16 / the packed context
#endif
                    dump_row("pf_qabs-" + Ls, B.q_abs, g.n_head * g.kv_lora, tn - 1);
                    dump_row("pf_ctx-" + Ls, B.ctx, g.n_head * g.kv_lora, tn - 1);
                    dump_row("pf_attn-" + Ls, B.attn, g.n_head * g.v_head, tn - 1);
                }
            }
        }

        S->mark(Ly.recr ? "kda" : "dsa", s);
        if (skip_output) continue;   // every KDA/DSA cache update above still ran; these output rows feed nothing
        if (g.nh && Ly.nh_kind != 2) {   // (nemotron_h: a Mamba-2 / attention layer is the whole layer)
            dump_row("mixer-" + std::to_string(il), S->ffn, E);
            continue;
        }
        if (!g.nh) {
        if (g.muse) strata::kernels::muse::norm_rows(S->mixer, Ly.mu_post_a, g.muse_post_eps, T, E, s);   // (its post norm)
        abl_out(il, 0, S->mixer, T, E, s);
        dump_row("mixer-" + std::to_string(il), S->mixer, E);
        if (g.v41)
            hc_read(S->mixer, Ly.hc_ffn_fn, Ly.hc_ffn_fn8, Ly.hc_ffn_scale, Ly.hc_ffn_base, Ly.ffn_norm, S->pre, S->pre2);
        else if (g.q4x)
            q4_mix(il, 1, S->mixer, S->pre, S->post, false);
        else if (g.raon) {   // (raon: the attention's mHC post, the FFN's read)
            strata::kernels::raon::mhc_post(S->R, S->mixer, raon_pc_, E, s, T);
            raon_prompt_read(il, 1, T, S->R, S->x, S->x16, s);
        } else if (g.gem4) {   // (gemma4: the mixer's add, the dense FFN into mixer, the router's input, the experts' x)
            if (!gem4_prompt_read(il, 1, T, S->sub, S->R, S->mixer, S->x, S->x16, hy4_io(S, (size_t) S->T * E), err)) return false;
        } else if (g.giga)   // (giga: the mixer through its post norm into R, x = GN_ffn(R))
            giga_prompt_norm(il, 1, T, S->R, 4 * E, S->mixer, S->x, S->x16, s);
        else if (g.nc)   // (nemochonk: the mixer written into the streams, the FFN's read where the layer has one)
            nc_prompt_read(il, 1, T, S->R, S->mixer, S->x, S->x16, s);
        else if (g.loop && g.kind(il) != 0)   // (sensenova_loop: the attention's merge, the FFN's router)
            q35::mhc2_rows(S->R, S->R + E, 4 * E, E, T, S->mixer, 2, S->comb, false, Ly.mhc_w[1], Ly.mhc_b[1],
                           g.sinkhorn_iters, Ly.post_norm, g.norm_eps, S->x, S->x16, S->comb + (size_t) 8 * T, s);
        else if (g.qwen35()) {
            q35::add_rms_rows(S->R, 4 * E, S->mixer, Ly.post_norm, g.norm_eps, T, E, S->x, S->x16, s);
            if (prism_l(il) && !prism_in(S->x, E, T, E, nullptr, S->x16, E, s)) { err = "prism: the FFN's input rows"; return false; }
        } else
            hc_read(S->mixer, Ly.hc_ffn_fn, Ly.hc_ffn_fn8, Ly.hc_ffn_scale, Ly.hc_ffn_base, Ly.ffn_norm);
        S->mark("hc", s);
        dump_row("ffn_norm-" + std::to_string(il), S->x, E);
        }   // (!nh: its MoE layer reads the layer's x)
        }   // (!hy4)
        if (g.nc && Ly.nc_ffn != 2) {   // (nemochonk: a layer without an FFN, or its dense ReLU^2 one)
            if (Ly.nc_ffn == 1) {
                for (int t0 = 0; t0 < T; t0 += S->sub) {
                    const int tn = std::min(S->sub, T - t0);
                    Hy4PromptIo nc_io = hy4_io(S, (size_t) S->T * E);
                    nc_io.i8 = gemm_i8;
                    if (!nc_prompt_dense(il, tn, S->x16 + (size_t) t0 * E, S->ffn + (size_t) t0 * E,
                                         nc_io, err))
                        return false;
                }
                S->mark("dense_ffn", s);
                dump_row("ffn_out-" + std::to_string(ia), S->ffn, E);
            }
            continue;
        }
        // the CPU lane's x (this layer's FFN input) goes down now, under the shared expert and the routing - not
        // after the plan, where the host's experts waited for it (~40 ms of a 16K chunk's 260 MB)
        // (not when the iGPU takes them: after the plan only their rows go down, gathered - a 32K chunk's whole x is
        // 537 MB, ~80 ms over PCIe Gen4 x4, against ~70 MB for a layer's ~4K host rows)
        bool x_down = false;
        // (nemochonk: its experts read the latent rows, made after this - they go down after the plan)
        if (Ly.moe && !g.nc && !(wide_long && wide_type(Ly)) && cpu_lane(il) && !(igpu_lane(il) && S->id_h != nullptr) && cpu_bufs(0)) {
            // the host's experts read x as Q8_K (every K-quant and i-quant layer): quantized here into the mixer's
            // rows (free from hc_read on - the next layer's mixer waits for the copy) with the CPU's quantizer's
            // arithmetic, so the same bytes go down in ~28% of the floats' size (a 4K chunk of GLM-5.3: 100 -> 29 MB
            // a layer).  Not the exact prompt's lane_q81 rows, not the iGPU's floats.  STRATA_GLM_PREFILL_XQ8K=0: floats
            static const int xq8k_env = [] {
                const char* v = getenv("STRATA_GLM_PREFILL_XQ8K");
                return v == nullptr ? 1 : std::atoi(v);
            }();
            static const bool xq_check = [] {
                const char* v = getenv("STRATA_GLM_PREFILL_XQ_CHECK");
                return v != nullptr && std::atoi(v) != 0;
            }();
            const bool q8k = xq8k_env != 0 && !F->xc && !igpu_lane(il) && !g.qwen35() && !g.q4x && E % 256 == 0 &&
                             (size_t) il < F->cpu_fmt.size() && F->cpu_fmt[(size_t) il].gu_act == (int) strata::qt::Q8_K &&
                             F->cpu_fmt[(size_t) il].act_bytes == (size_t) (E / 256) * 292;
            cudaEventRecord(S->ev_x, s);
            cudaStreamWaitEvent(S->xs, S->ev_x, 0);
            if (q8k) {
                // (on the copy's stream: beside the shared expert and the routing, not before them)
                strata::kernels::quantize_q8_K(S->x, (uint8_t*) S->mixer, (int64_t) T * E, S->xs);
                cudaMemcpyAsync(S->x_h, S->mixer, (size_t) T * (size_t) (E / 256) * 292, cudaMemcpyDeviceToHost, S->xs);
                cudaEventRecord(S->ev_xd, S->xs);
                S->x_q8k = true;
                if (xq_check) {
                    S->xq_chk.resize((size_t) T * E);
                    cudaMemcpyAsync(S->xq_chk.data(), S->x, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, S->xs);
                    cudaEventRecord(S->ev_xd, S->xs);
                }
            } else {
                cudaMemcpyAsync(S->x_h, S->x, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, S->xs);
            }
            x_down = true;
        }

        // the dense qwen35's FFN in RAM (qwen35_dense_ram.cu): its weights copied into a staging buffer - the
        // products below read them there
        WSlot dffn[3] = {Ly.ffn_gate, Ly.ffn_up, Ly.ffn_down};
        const bool dram = !Ly.moe && q35d_prompt_ram(il);
        if (dram && !q35d_stage(il, s, dffn, err)) return false;
        if (!Ly.moe && !g.raon && S->dq != nullptr && S->dq_gu != nullptr && !S->dq_off && int8_dense(dffn[0].type, g.n_ff_dense, E) &&
            int8_dense(dffn[1].type, g.n_ff_dense, E) && int8_dense(dffn[2].type, E, g.n_ff_dense)) {
            // the dense qwen35: gate and up (each its own type: one product a role, x quantized for each) into the
            // halves of the GU rows, the SwiGLU in place (h in each row's first n_ff floats), h as q8_1, down into
            // S->ffn - the experts' int8 path with one "expert" whose rows are the tokens.  Each product on MMQ or on
            // the own GEMM (own_dense: gate and up of one type there in one launch with the SwiGLU)
            const int64_t FF = g.n_ff_dense;
            const bool og = own_dense(dffn[0].type, FF, E), ou = own_dense(dffn[1].type, FF, E),
                       od = own_dense(dffn[2].type, E, FF);
            if ((og || ou || od) && S->dense_own_said.insert(dffn[0].type * 10000 + dffn[1].type * 100 + dffn[2].type).second)
                std::fprintf(stderr, "glm prefill: CUDA%d dense FFN %s / %s / %s (layer %d on): own int8 GEMM for%s%s%s\n", dev_,
                             strata::qt::type_name(dffn[0].type), strata::qt::type_name(dffn[1].type),
                             strata::qt::type_name(dffn[2].type), il, og ? " gate" : "", ou ? " up" : "", od ? " down" : "");
            i8_reset();
            const void *wg = nullptr, *wu = nullptr, *wd = nullptr;
            if (S->i8_w != nullptr && i8_part != 3 && !prism_l(il) && std::isinf(g.lim_shexp(il)) && (wg = i8_pack(dffn[0], FF, E)) != nullptr &&
                (wu = i8_pack(dffn[1], FF, E)) != nullptr)
                wd = i8_pack(dffn[2], E, FF);
            for (int t0 = 0; t0 < T && wd != nullptr; t0 += S->dq_rows) {
                const int tn = std::min(S->dq_rows, T - t0);
                uint16_t* h = reinterpret_cast<uint16_t*>(S->dq_gu);
                i8t::pack_x(S->x + (size_t) t0 * E, tn, E, E, S->dq_xq, s);
                i8t::gate_up(wg, wu, FF, E, S->dq_xq, tn, h, FF, s);
                i8t::pack_x(h, tn, FF, FF, S->dq_hq, s);
                i8t::gemm(wd, E, FF, S->dq_hq, tn, S->ffn + (size_t) t0 * E, E, s);
            }
            for (int t0 = wd != nullptr ? T : 0; t0 < T; t0 += S->dq_rows) {
                const int tn = std::min(S->dq_rows, T - t0);
                const int32_t hb[2] = {0, tn};
                cudaMemcpyAsync(S->dq_bounds, hb, sizeof hb, cudaMemcpyHostToDevice, s);
                const float* xt = S->x + (size_t) t0 * E;
                mmq::Product p;
                p.w_cols = E;
                p.n = 1;
                p.xq = S->dq_xq;
                p.bounds = S->dq_bounds;
                p.ids = S->dq_iota;
                p.total_rows = tn;
                p.max_rows = tn;
                p.ld_dst = 2 * FF;
                p.w_rows = FF;
#if defined(STRATA_MOE_OWN)
                own::Set os;
                os.stride = 0;
                os.n = 1;
                os.bounds = S->dq_bounds;
                os.host_bounds = hb;
                os.row0 = 0;
                os.rows = tn;
                os.xq = S->dq_xq;
                os.ld = 2 * FF;
                const bool sums_x = (og && own::needs_sums(dffn[0].type)) || (ou && own::needs_sums(dffn[1].type));
#endif
                bool fused = false;
#if defined(STRATA_MOE_OWN)
                if (og && ou && dffn[0].type == dffn[1].type) {   // gate, up and the SwiGLU in one launch
                    own::quantize(xt, nullptr, S->dq_xq, E, E, tn, s, sums_x);
                    os.w = dffn[0].q;
                    os.dst = S->dq_gu;
                    S->oq->gate_up(os, dffn[0].type, FF, E,
                                   (size_t) ((const uint8_t*) dffn[1].q - (const uint8_t*) dffn[0].q), g.lim_shexp(il), s);
                    fused = true;
                }
#endif
                if (!fused) {
                    for (int role = 0; role < 2; ++role) {   // gate, then up: each into its half of the GU rows
                        const bool own_r = role == 0 ? og : ou;
#if defined(STRATA_MOE_OWN)
                        if (own_r) {
                            if (role == 0 || !og) own::quantize(xt, nullptr, S->dq_xq, E, E, tn, s, sums_x);
                            os.w = dffn[role].q;
                            os.dst = S->dq_gu + role * FF;
                            S->oq->down(os, dffn[role].type, FF, E, 0, s);
                            continue;
                        }
#endif
                        (void) own_r;
                        // (x in MMQ's form for this type: after an own product, or another MMQ type's)
                        if (role == 0 || og || dffn[1].type != dffn[0].type)
                            mmq::quantize(xt, nullptr, S->dq_xq, dffn[role].type, E, E, tn, s);
                        p.w = dffn[role].q;
                        p.type = dffn[role].type;
                        p.expert_bytes = mmq::matrix_bytes(p.type, FF, E);
                        p.dst = S->dq_gu + role * FF;
                        S->mq->run(p, s);
                    }
                    gb::swiglu_rows(S->dq_gu, S->dq_gu, tn, (int) FF, g.swiglu_shexp, s, (int) (2 * FF));
                }
                // (PrismML's Ternary Bonsai: down's rotated input - each row's first FF floats)
                if (prism_l(il) && !prism_in(S->dq_gu, (int) FF, tn, (int) (2 * FF), nullptr, nullptr, 0, s)) {
                    err = "prism: down's input rows";
                    return false;
                }
#if defined(STRATA_MOE_OWN)
                if (od) {
                    own::quantize(S->dq_gu, nullptr, S->dq_hq, FF, 2 * FF, tn, s, own::needs_sums(dffn[2].type));
                    os.w = dffn[2].q;
                    os.xq = S->dq_hq;
                    os.dst = S->ffn + (size_t) t0 * E;
                    os.ld = E;
                    S->oq->down(os, dffn[2].type, E, FF, 0, s);
                    continue;
                }
#endif
                (void) od;
                mmq::quantize(S->dq_gu, nullptr, S->dq_hq, dffn[2].type, FF, 2 * FF, tn, s);
                mmq::Product d = p;
                d.w = dffn[2].q;
                d.type = dffn[2].type;
                d.w_rows = E;
                d.w_cols = FF;
                d.expert_bytes = mmq::matrix_bytes(d.type, E, FF);
                d.xq = S->dq_hq;
                d.dst = S->ffn + (size_t) t0 * E;
                d.ld_dst = E;
                S->mq->run(d, s);
            }
            if (dram) q35d_unstage(il, s);
            S->mark("dense_ffn", s);
            if (g.muse) strata::kernels::muse::norm_rows(S->ffn, Ly.mu_post_f, g.muse_post_eps, T, E, s);   // (its post norm)
            abl_out(il, 1, S->ffn, T, E, s);
            dump_row("ffn_out-" + std::to_string(ia), S->ffn, E);
            continue;
        }
        if (!Ly.moe) {
            for (int t0 = 0; t0 < T; t0 += S->sub) {
                const int tn = std::min(S->sub, T - t0);
                Carve c{S->uni};
                DenseBufs B = carve_dense(c, (size_t) tn, g);
                const uint16_t* x16 = S->x16 + (size_t) t0 * E;
                hgemm_q(dffn[0], g.n_ff_dense, E, x16, E, B.dg, g.n_ff_dense, tn, 0.0f);
                hgemm_q(dffn[1], g.n_ff_dense, E, x16, E, B.du, g.n_ff_dense, tn, 0.0f);
                if (prism_l(il)) {   // (PrismML's Ternary Bonsai: the product in floats, rotated, its FP16 into dh16)
                    strata::kernels::glmf::swiglu_f32(B.dg, B.du, g.lim_shexp(il), tn * g.n_ff_dense, B.dg, s);
                    if (!prism_in(B.dg, g.n_ff_dense, tn, g.n_ff_dense, nullptr, B.dh16, g.n_ff_dense, s)) {
                        err = "prism: down's input rows";
                        return false;
                    }
                } else
                gb::swiglu_f16(B.dg, B.du, B.dh16, (int64_t) tn * g.n_ff_dense, g.lim_shexp(il), s);
                hgemm_q(dffn[2], E, g.n_ff_dense, B.dh16, g.n_ff_dense, S->ffn + (size_t) t0 * E, E, tn, 0.0f);
            }
            if (dram) q35d_unstage(il, s);
            S->mark("dense_ffn", s);
            if (g.muse) strata::kernels::muse::norm_rows(S->ffn, Ly.mu_post_f, g.muse_post_eps, T, E, s);   // (its post norm)
            abl_out(il, 1, S->ffn, T, E, s);
            dump_row("ffn_out-" + std::to_string(ia), S->ffn, E);
            continue;
        }

        // ---- MoE: the shared expert (sub-batches, straight into ffn), the routes, the expert groups
        // (ERNIE-5.5's latent MoE: the experts run at the latent's width from here - x holds the latent rows (fc1, after
        // the routers read the residual-width x), ffn the routed sum; its shared expert goes to mixer at the residual's
        // width and fc2 adds the normed sum to it at the end)
        // (nemochonk's latent MoE the same: nc_prompt_moe_pre leaves the latent rows in x - ffn_latent_down of the
        // shortcut read in R's 4th slot, which the router reads below - and the shared expert in mixer)
        if (g.nh) {   // (nemotron_h: the shared expert of x into mixer - the routed sum starts from it)
            if (!nh_prompt_shared(il, T, S->sub, S->mixer, hy4_io(S, (size_t) S->T * E), err)) return false;
            S->mark("shexp", s);
        } else if (g.nc) {
            Hy4PromptIo nc_io = hy4_io(S, (size_t) S->T * E);
            nc_io.i8 = gemm_i8;
            if (!nc_prompt_moe_pre(il, T, S->sub, S->R, S->mixer, nc_io, err)) return false;
            S->mark("shexp", s);
        }
        const int E_res = E;
        const int E = g.ernie || g.nc ? g.exp_dim() : E_res;
        Carve c{S->uni};
        MoeBufs M = carve_moe(c, (size_t) T, (size_t) S->sh_sub(), g);
        const int FF = g.n_ff_exp * g.n_shared, NE = g.n_expert, nff = g.n_ff_exp;
#if defined(STRATA_USE_HIP)
        if (hip_experts() == kXpAuto && !S->xp_checked && Ly.moe) hip_experts_check(il, T, M);
#endif
        // the shared expert: before the route (as before), or after the route's sync so its GEMMs run while the
        // host plans the expert sets (the stream was idle through the plan).  STRATA_GLM_PREFILL_SH_LATE=0: before
        static const bool sh_late = [] { const char* v = getenv("STRATA_GLM_PREFILL_SH_LATE"); return v == nullptr || std::atoi(v) != 0; }();
        bool hy4_sh_ok = true;   // (hy4: its shared expert reads x at the residual's width - hy4_prompt_shared)
        const auto shared_expert = [&] {
            if (g.nh) {   // (nemotron_h: the routed sum starts from the shared expert's rows, nh_prompt_shared's)
                cudaMemcpyAsync(S->ffn, S->mixer, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToDevice, s);
                return;
            }
            if (g.n_shared == 0) {   // (inkling: no shared expert - the routed sum starts from zero)
                cudaMemsetAsync(S->ffn, 0, (size_t) T * E * sizeof(float), s);
                return;
            }
            if (g.ernie) {   // (SiTU: the negative limit; on the residual-width x16, into mixer)
                for (int t0 = 0, shs = S->sh_sub(); t0 < T; t0 += shs) {
                    const int tn = std::min(shs, T - t0);
                    const uint16_t* x16 = S->x16 + (size_t) t0 * E_res;
                    hgemm_q(Ly.sh_gate, FF, E_res, x16, E_res, M.sh_g, FF, tn, 0.0f);
                    hgemm_q(Ly.sh_up, FF, E_res, x16, E_res, M.sh_u, FF, tn, 0.0f);
                    gb::swiglu_f16(M.sh_g, M.sh_u, M.sh16, (int64_t) tn * FF, g.lim_shexp(il), s);
                    hgemm_q(Ly.sh_down, E_res, FF, M.sh16, FF, S->mixer + (size_t) t0 * E_res, E_res, tn, 0.0f);
                }
                cudaMemsetAsync(S->ffn, 0, (size_t) T * E * sizeof(float), s);   // (the routed sum's start)
                S->mark("shexp", s);
                return;
            }
            if (g.is_hy4()) {
                hy4_sh_ok = hy4_prompt_shared(il, T, M.sh_g, M.sh_u, M.sh16, std::min(T, S->sh_sub()),
                                              hy4_io(S, (size_t) S->T * E), err);
                S->mark("shexp", s);
                return;
            }
            for (int t0 = 0, shs = S->sh_sub(); t0 < T; t0 += shs) {
                const int tn = std::min(shs, T - t0);
                const uint16_t* x16 = S->x16 + (size_t) t0 * E;
                hgemm_q(Ly.sh_gate, FF, E, x16, E, M.sh_g, FF, tn, 0.0f);
                hgemm_q(Ly.sh_up, FF, E, x16, E, M.sh_u, FF, tn, 0.0f);
                gb::swiglu_f16(M.sh_g, M.sh_u, M.sh16, (int64_t) tn * FF, g.lim_shexp(il), s);
                hgemm_q(Ly.sh_down, E, FF, M.sh16, FF, S->ffn + (size_t) t0 * E, E, tn, 0.0f);
            }
            abl_apply(il, 1, S->ffn, T, E, s);   // (S->ffn holds the shared expert alone here: the routed add later)
            if (g.qwen35() && Ly.sh_gate_w != nullptr)   // qwen35moe: the shared expert behind its sigmoid gate
                q35::shexp_gate_rows(S->x, Ly.sh_gate_w, S->ffn, T, E, s);
            S->mark("shexp", s);
        };
        if (!sh_late) shared_expert();
        if (!hy4_sh_ok) return false;
        if (g.is_hy4()) {   // (its router reads x at the residual's width)
            if (!hy4_prompt_router(il, T, M.logits, hy4_io(S, (size_t) S->T * E), err)) return false;
        } else if (g.gem4) {   // (its own input rows, R's last slot)
            if (!gem4_prompt_router(il, T, S->R, M.logits, hy4_io(S, (size_t) S->T * E), err)) return false;
        } else if (g.ernie) {
            // the two BF16 routers on the residual-width x (s = sigmoid(l0) + sigmoid(l1): gating 3), then fc1 -> the
            // latent rows into x (the routers' input is read by then; the shared expert reads x16)
            WSlot ld, lu;
            const float* lnorm = nullptr;
            const uint16_t* r1 = nullptr;
            if (!ernie_lat(il, ld, lu, lnorm, r1)) {
                err = "ernie prompt: layer " + std::to_string(il) + " has no latent weights";
                return false;
            }
            float* l1 = S->mixer;   // (free until the shared expert writes it, after the route)
            sgemm_bf16(Ly.router, NE, E_res, S->x, E_res, M.logits, NE, T, 1.0f);
            sgemm_bf16(r1, NE, E_res, S->x, E_res, l1, NE, T, 1.0f);
            strata::kernels::ernie::router2(M.logits, l1, M.logits, T * NE, s);
            hgemm_q(ld, E, E_res, S->x16, E_res, S->x, E, T, 0.0f);
        } else if (g.nc && !g.nh) {   // (nemochonk: the F32 router on the shortcut read, R's 4th slot)
            blas_ck(cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, NE, T, E_res, &one, (const float*) Ly.router, E_res,
                                S->R + (size_t) 3 * E_res, 4 * E_res, &zero, M.logits, NE),
                    "router sgemm");
        } else if (g.nh) {
            // nemotron_h: the F32 router through the tile kernel (cuBLAS's F32 GEMM took 6.5 ms a layer for this shape -
            // 8K rows x 128 experts x 2688 - 150 of an 8K prompt's 857 ms)
            gb::router_f32((const float*) Ly.router, NE, S->x, T, E, M.logits, s);
        } else if (g.q4x && Ly.router_type == gf::kTypeF32) {   // (as nemotron_h: 0.004 -> 0.001 ms a token)
#if !defined(STRATA_USE_HIP)
            // x's FP16 rows times the weights as FP16, summed in FP32 (as the projections around it): 1.4 -> 0.17 ms a
            // layer of 32K rows on an RTX 5090. STRATA_PREFILL_ROUTER_F32=1: the FP32 tile kernel
            if (!q4x_router_f32()) {
                WSlot rw;
                rw.q = decltype(rw.q)(Ly.router);
                rw.type = gf::kTypeF32;
                hgemm_q(rw, NE, E, S->x16, E, M.logits, NE, T, 0.0f);
            } else
#endif
            gb::router_f32((const float*) Ly.router, NE, S->x, T, E, M.logits, s);
        } else if (Ly.router_type == gf::kTypeF32) {   // (deepseek41, qwen35moe: an F32 router)
#if defined(STRATA_USE_HIP)
            // the engine's own tile kernel: rocBLAS's F32 GEMM took 15.7 ms a layer here (575 rows, 256 experts, 3072),
            // 751 of a 575-token prompt's 2255 ms (an AI PRO R9700), against 0.2 ms for the same shape alone
            gb::router_f32((const float*) Ly.router, NE, S->x, T, E, M.logits, s);
#else
            blas_ck(cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, NE, T, E, &one, (const float*) Ly.router, E, S->x, E,
                                &zero, M.logits, NE),
                    "router sgemm");
#endif
#if defined(STRATA_USE_HIP)
        } else if (g.q4x && Ly.router_type == gf::kTypeBF16 && hip_gfx12() && !q4x_router_f32()) {
            // (the FP32 product took 4.9 ms a layer of 30K rows on an R9700: x's FP16 rows on the matrix cores, as below)
            WSlot rw;
            rw.q = decltype(rw.q)(Ly.router);
            rw.type = gf::kTypeBF16;
            hgemm_q(rw, NE, E, S->x16, E, M.logits, NE, T, 0.0f);
#endif
        } else {
            sgemm_bf16(Ly.router, NE, E, S->x, E, M.logits, NE, T, 1.0f);
        }
        S->mark("router", s);
        gb::route(M.logits, Ly.router_bias, NE, K, g.w_scale, g.norm_w != 0, T, M.ids, M.rw, s, g.gating,
                  Ly.tid2eid, S->toks_d, Ly.router_bias_vl, S->img_on ? S->img_d : nullptr,
                  g.ling ? g.ling_group : 0, g.ling ? g.ling_topk_group : 0);
        // (shared layers: the seed moves the tiers after their last layer read them - the earlier ones are still to come)
        const bool seed_layer = seed_on && F->tier_last(il) && F->layer_rc[(size_t) F->tier_of(il)] >= 0;
        if (seed_layer) {   // (the seed's ranking: the chunk's last rows alone, before the whole chunk's count)
            const int R = std::min(T, seed_rows);
            gb::expert_count(M.ids + (size_t) (T - R) * K, R * K, NE, M.counts, M.rank, s);
            gb::copy_i32(M.counts, S->seed_h, NE, s);
        }
        gb::expert_count(M.ids, T * K, NE, M.counts, M.rank, s);
        gb::copy_i32(M.counts, S->h_counts, NE, s);   // (not a copy: the engine may be busy with x, x_down)
        S->mark("route", s);
        if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "glm prompt route/count sync", err)) return false;
        if (sh_late) shared_expert();   // (into ffn, ahead of the expert sets' combines on the same stream)
        if (!hy4_sh_ok) return false;
        int counted = 0;
        for (int e = 0; e < NE; ++e) counted += S->h_counts[e];
        if (counted != T * K) {
            err = "glm router: prompt layer " + std::to_string(il) + " invalid expert ID or non-finite score (" +
                  std::to_string(counted) + " of " + std::to_string(T * K) + " routes)";
            return false;
        }
        const auto tp = std::chrono::steady_clock::now();
        // (the split's balance measures both lanes from here: the compute stream is idle, the event is the plan's start)
        if (S->ev_c0 == nullptr) {
            cudaEventCreate(&S->ev_c0);
            cudaEventCreate(&S->ev_c1);
        }
        cudaEventRecord(S->ev_c0, s);
        if (S->trace) {
            auto& t = S->tr[(size_t) il];
            cudaEventRecord(t.plan, s);
            t.on = true;
            t.pre_left = 0;
            if (S->pre_layer == il) {
                const int np = (int) S->pre_e.size();
                t.pre_left = np;
                for (size_t k = 0; k * PrefillState::kPreEv < (size_t) np; ++k) {
                    if (cudaEventQuery(S->ev_pdone[k]) != cudaSuccess) break;
                    t.pre_left = std::max(0, np - (int) (k + 1) * PrefillState::kPreEv);
                }
            } else {
                t.pre_n = 0;
            }
        }

        // ---- the plan (host): resident experts in slot order, then the staged ones in groups
        auto& P = F->lp[(size_t) F->tier_of(il)];
        auto& RC = F->rc[(size_t) F->layer_rc[(size_t) F->tier_of(il)]];
        struct Staged {
            int e;
            const uint8_t* ram;   // the RAM tier slot (or, dev, its VRAM slot), or null: disk
            bool dev;
        };
        std::vector<Staged> staged;
        int nb = 0;   // h_bounds fill
        int rows_res = 0, max_res = 0;
        const int b_res = nb;
        // resident experts with at most light_rows rows go to the light kernels (gf::rows_experts): their rows come
        // after the MMQ product's, which sees them as empty
        static const int light_env = [] {
            const char* v = getenv("STRATA_GLM_PREFILL_LIGHT");
            return v ? std::atoi(v) : kLightRows;
        }();
        const auto lt_ok = [](int t) { return t == 16 || t == 18 || t == 19; };
        static const int light_layer = getenv("STRATA_GLM_PREFILL_LIGHT_LAYER") ? std::atoi(getenv("STRATA_GLM_PREFILL_LIGHT_LAYER")) : -1;
        // THE EXACT PROMPT (the CPU lane's exact combine on, STRATA_GLM_LANE_XC): every expert with at most xrows rows
        // of the chunk - resident, in a tail slot or in the RAM tier - is computed in the decode kernels' arithmetic,
        // on the GPU (gf::rows_experts_exact) or, from the RAM tier, on the CPU (lane_q81: the same bits), and the
        // CPU takes no other expert; the rest go through MMQ (whose rows do not depend on where an expert was).  So a
        // prompt's numbers do not depend on what was resident or on the CPU's timing-learned share.  An expert on disk
        // still goes through MMQ.  STRATA_GLM_PREFILL_XROWS=<n>: the rows bound (0: off - the timing-learned share)
        namespace kc = strata::kernels::cpu;
        static const int xrows_env = [] {
            const char* v = getenv("STRATA_GLM_PREFILL_XROWS");
            return v ? std::max(0, std::min(kLightRows, std::atoi(v))) : kLightRows;
        }();
        // (a chunk whose routed rows do not all fit the output window - over ~2,000 tokens on Qwen3.8 - adds them into
        // ffn as the window fills, in the order the experts ran: not one order anyway, so it keeps the timed share)
        // (2 n_ff > n_embd - hy4's latent experts: the light kernels keep an expert's gate/up in its n_embd-wide output
        // rows, which do not hold them; those experts go through the sets)
        const bool light_fit = 2 * nff <= E;
        const bool xact = !Ly.fitq && light_fit && F->xc && xrows_env > 0 && (size_t) T * (size_t) K <= (size_t) moe_window_rows((size_t) T, g) &&
                          gf::rows_exact_type(Ly.gu_type) && gf::rows_exact_type(Ly.d_type) &&
                          !Ly.mixed() && !Ly.exl3 && Ly.nv_host.empty() && Ly.nv_scale == nullptr &&
                          (size_t) il < F->cpu_exact.size() && F->cpu_exact[(size_t) il] != 0 &&
                          kc::lane_q81_dev_order(Ly.gu_type) && kc::lane_q81_dev_order(Ly.d_type) &&
                          kc::lane_q81_act_bytes(E) <= kc::kNativeActBytes &&
                          kc::lane_q81_act_bytes(nff) <= kc::kNativeHBytes;
        const int light_rows = xact ? xrows_env
                               : light_fit && lt_ok(Ly.gu_type) && lt_ok(Ly.d_type) && !Ly.mixed() && Ly.nv_host.empty() &&
                                     Ly.nv_scale == nullptr && (light_layer < 0 || il == light_layer)
                                   ? light_env : 0;
        if (xact && S->xl_ptrs_h.empty()) S->xl_ptrs_h.resize((size_t) kLightMax);
        int n_light = 0, rows_mmq = 0;
        int b_pre = -1, rows_pre = 0, max_pre = 0;   // the prestaged set: its bounds, rows and largest expert
        const int pre_n = S->pre_layer == il ? (int) S->pre_e.size() : 0;
        int* h_light = S->h_bounds + kLightOff;
        {
            std::lock_guard<std::mutex> lk(F->mu);
            S->h_bounds[nb++] = 0;
            for (int sl = 0; sl < P.n_main; ++sl) {
                int cnt = 0;
                if (P.st[(size_t) sl] == FastState::kResident && P.key[(size_t) sl] >= 0) {
                    const int e = P.key[(size_t) sl];
                    cnt = S->h_counts[e];
                    if (cnt > 0 && cnt <= light_rows && n_light < kLightMax) {
                        S->h_counts[e] = -cnt;   // claimed (rows assigned below)
                        if (xact) S->xl_ptrs_h[(size_t) n_light] = (unsigned long long) P.slot_ptr(sl);
                        h_light[3 * n_light] = sl;
                        h_light[3 * n_light + 1] = e;   // (the expert until its rows are known)
                        h_light[3 * n_light + 2] = cnt;
                        ++n_light;
                        cnt = 0;
                    } else if (cnt > 0) {
                        S->h_base[e] = rows_res;
                        S->h_counts[e] = -cnt;   // claimed
                    }
                }
                rows_res += std::max(0, cnt);
                max_res = std::max(max_res, cnt);
                S->h_bounds[nb++] = rows_res;
            }
            // (the exact prompt: the tail slots' lightly routed experts too, by address)
            for (int e = 0; xact && e < NE && n_light < kLightMax; ++e) {
                const int cnt = S->h_counts[e];
                if (cnt <= 0 || cnt > light_rows) continue;
                const int vs = F->slot_of[(size_t) (F->tier_of(il) * NE + e)];
                if (vs >= P.n_main && vs < P.n && P.st[(size_t) vs] == FastState::kResident && P.key[(size_t) vs] == e) {
                    S->h_counts[e] = -cnt;
                    S->xl_ptrs_h[(size_t) n_light] = (unsigned long long) P.slot_ptr(vs);
                    h_light[3 * n_light] = vs;
                    h_light[3 * n_light + 1] = e;
                    h_light[3 * n_light + 2] = cnt;
                    ++n_light;
                }
            }
            rows_mmq = rows_res;
            for (int i = 0; i < n_light; ++i) {
                const int e = h_light[3 * i + 1];
                S->h_base[e] = rows_res;
                h_light[3 * i + 1] = rows_res;
                rows_res += h_light[3 * i + 2];
            }
            // the prestaged experts this routing hit: their rows after the resident ones, computed from pbuf
            if (S->pre_layer == il) {
                b_pre = nb;
                S->h_bounds[nb++] = 0;
                for (int e : S->pre_e) {
                    const int cnt = std::max(0, S->h_counts[e]);
                    if (cnt > 0 && !(xact && cnt <= light_rows)) {   // (the exact prompt's light ones: to the CPU)
                        S->h_base[e] = rows_res + rows_pre;
                        S->h_counts[e] = -cnt;   // claimed
                        rows_pre += cnt;
                        max_pre = std::max(max_pre, cnt);
                        ++S->pre_hit;
                    }
                    S->h_bounds[nb++] = rows_pre;
                }
            }
            for (int e = 0; e < NE; ++e) {
                if (S->h_counts[e] <= 0) continue;
                const int key = F->tier_of(il) * NE + e;
                const int rs = F->ram_of[(size_t) key];
                const int vs = F->slot_of[(size_t) key];
                const uint8_t* src = nullptr;
                // still in VRAM: a tail slot past what this prompt borrows (a short prompt borrows a little of
                // the tail) - a device copy, not the disk read it used to be
                const bool dev = vs >= P.n_main && vs < P.n && P.st[(size_t) vs] == FastState::kResident &&
                                 P.key[(size_t) vs] == e;
                if (dev) src = P.slot_ptr(vs);
                else if (rs >= 0 && RC.st[(size_t) rs] == FastState::kRHold) src = RC.base + (size_t) rs * RC.stride;
                staged.push_back(Staged{e, src, dev});
            }
            // the prompt's routing feeds the LFU counts the decode's tiers evict by.  The decode halves every count
            // each 32,768 route-experts; a chunk brings that many events times its layers at once.  By default each
            // layer halves every layer's counts after adding its own, so after an 8K prompt the first layers' counts
            // are 0 and the last layers' a quarter of the chunk's (GLM-5.3: 36 of 42 MoE layers at 0, 2026-11-20) -
            // the RAM tier's evictions and fills, which compare counts across the layers sharing an arena, then throw
            // out the first layers' experts.  So every layer is aged the same (STRATA_GLM_PREFILL_FLAT_DECAY, default
            // on; 0 = the per-layer halving above): its old counts by the chunk's h halvings, the chunk's own as if its
            // tokens had been decoded one by one - the mean weight of a uniform spread under that decay,
            // (1 - 2^-h) / (h ln 2).  It moves experts between the tiers only: the one-token path's logits are the same
            // bits (Ornith-35B 16 GB, 3,071 scored tokens); the greedy tokens of the deterministic Ornith-35B check
            // change through the MTP verify windows (a 0.31 log-prob near tie at token 200).  RTX 5090 + RAM tier
            // 45 GB, 8K prompt then 512 tokens: GLM-5.3 25.6 -> 27.7 tok/s, V4.1 JA256 39.1 -> 40.4 (SSD reads
            // 6.32 -> 5.67, 3.55 -> 3.37 a token; medians of 3)
            static const bool flat_decay = [] {
                const char* v = getenv("STRATA_GLM_PREFILL_FLAT_DECAY");
                return v == nullptr || std::atoi(v) != 0;
            }();
            uint64_t ev = 0;
            for (int e = 0; e < NE; ++e) {
                const int cnt = std::abs(S->h_counts[e]);
                if (cnt == 0) continue;
                ev += (uint64_t) cnt;
                uint32_t& uu = F->usage[(size_t) F->tier_of(il) * NE + e];
                uu = (uint32_t) std::min<uint64_t>((uint64_t) uu + (uint64_t) cnt, 1u << 30);
                if (uu >= (1u << 30))
                    for (auto& u : F->usage) u >>= 1;
            }
            if (flat_decay) {
                int n_moe = 0;
                for (int l2 = l0_; l2 < l1_; ++l2) n_moe += F->L[(size_t) l2].moe ? 1 : 0;
                const double h = (double) ev * (double) std::max(1, n_moe) / 32768.0;
                const double keep0 = std::exp2(-h), keep = F->tier_of(il) == il ? keep0 : 1.0,   // (shared layers: aged once a chunk)
                             w = h > 1e-9 ? (1.0 - keep0) / (h * 0.69314718055994531) : 1.0;
                for (int e = 0; e < NE; ++e) {
                    uint32_t& cc = F->cnt[(size_t) F->tier_of(il) * NE + e];
                    const double v = std::floor((double) cc * keep) + std::nearbyint((double) std::abs(S->h_counts[e]) * w);
                    cc = (uint32_t) std::min(v, (double) (1u << 24));
                }
                F->cnt_events = (F->cnt_events + ev) % 32768;
            } else {
                for (int e = 0; e < NE; ++e) {
                    const int cnt = std::abs(S->h_counts[e]);
                    uint32_t& cc = F->cnt[(size_t) F->tier_of(il) * NE + e];
                    cc = (uint32_t) std::min<uint64_t>((uint64_t) cc + (uint64_t) cnt, 1u << 24);
                }
                F->cnt_events += ev;
                while (F->cnt_events >= 32768) {
                    F->cnt_events -= 32768;
                    for (auto& cc : F->cnt) cc >>= 1;
                }
            }
            auto& lc = S->last_cnt[(size_t) il];
            lc.resize((size_t) NE);
            for (int e = 0; e < NE; ++e) lc[(size_t) e] = std::abs(S->h_counts[e]);
        }
        // RAM-tier experts first (DMA), disk ones last (their reads overlap the earlier groups)
        std::stable_partition(staged.begin(), staged.end(), [](const Staged& x) { return x.ram != nullptr; });
        // THE CPU'S SHARE (a host whose CPU lane computes an expert faster than PCIe moves it - one GPU beside two
        // sockets: 0.15 vs 2.1 ms): the least routed RAM-tier experts are computed on the host, from the RAM tier, while
        // the copy stream stages the rest - taken in ascending row count while the host's estimated time (an expert's
        // weights + STRATA_GLM_PREFILL_CPU_ROW_MS a row, times the learned balance kappa) stays under the PCIe time of
        // what is left.  Their rows go last in the sorted order; their outputs are uploaded into OUTP before the
        // combine.  STRATA_GLM_PREFILL_CPU=0: off.
        std::vector<Staged> cpu_set;
#if defined(STRATA_MOE_OWN)
        // (the wide window below, as far as the layer alone decides it)
        const bool wide_layer = wide_type(Ly) && !xact && M.GUX == nullptr;
        const bool wide_all = wide_layer && wide_long;
#else
        constexpr bool wide_all = false;
#endif
        if (!wide_all) {
            static const char* row_env = getenv("STRATA_GLM_PREFILL_CPU_ROW_MS");
            // the planning cost of a row: the env's, else learned from the layers before (their host time less an
            // expert's weights each, over their rows; one 3090 beside 2x Xeon 6152: ~0.056 ms)
            const bool ig = igpu_lane(il);
            const double row_ms = row_env != nullptr ? std::atof(row_env) : ig ? S->row_ms_ig : S->row_ms;
            const double fix_ms = ig ? S->fix_ms_ig : 2.0 * F->cpu_c_ms;
            // (the host buffers for the most rows the CPU may take, before it takes any: when they do not allocate,
            // every expert stays on PCIe - the prompt goes on instead of failing)
            // (the exact prompt's light RAM-tier experts go to the CPU even under STRATA_GLM_PREFILL_CPU=0, which
            // STRATA_DETERMINISTIC sets: that take follows no timing, and through MMQ instead they summed in another
            // arithmetic than the resident ones beside them - a prompt's numbers then followed what was resident.
            // Measured: the second request of a deterministic run gave other tokens under two CPU plans, whose tier
            // moves had left other experts resident)
            // (and a layer the exact prompt cannot take - a type without exact rows, as UD 3.1's Q2_0 down layers -
            // in a chunk it would otherwise cover gives the CPU nothing: its timed share made such a short prompt's
            // numbers follow the run's timings and pool - two runs of the same prompt gave other tokens)
            const bool x_skip = F->xc && !xact && (size_t) T * (size_t) K <= (size_t) moe_window_rows((size_t) T, g);
            if ((xact ? cpu_lane_ok(il) : cpu_lane(il) && !x_skip) && cpu_bufs(moe_window_rows((size_t) T, g))) {
                std::vector<size_t> ram_i;
                int n_pcie = 0;
                for (size_t i = 0; i < staged.size(); ++i) {
                    if (staged[i].dev) continue;
                    ++n_pcie;
                    if (staged[i].ram != nullptr) ram_i.push_back(i);
                }
                std::sort(ram_i.begin(), ram_i.end(), [&](size_t a, size_t b) {
                    return S->h_counts[staged[a].e] < S->h_counts[staged[b].e];
                });
                // (the streaming rate: the prestage copies', else the calibration's)
                const double p_ms = S->copy_ms > 0.0 ? S->copy_ms : F->cpu_ps_ms > 0.0 ? F->cpu_ps_ms : F->cpu_p_ms;
                // the prestage copies the copy stream still owes (a mixer shorter than the buffer's copies): the
                // staged groups queue behind them
                int pre_left = 0;
                if (S->pre_layer == il) {
                    const int np = (int) S->pre_e.size();
                    pre_left = np;
                    for (size_t k = 0; k * PrefillState::kPreEv < (size_t) np; ++k) {
                        if (cudaEventQuery(S->ev_pdone[k]) != cudaSuccess) break;
                        pre_left = std::max(0, np - (int) (k + 1) * PrefillState::kPreEv);
                    }
                }
                double t_cpu = 0.0, t_pcie = (double) (n_pcie + pre_left) * p_ms;
                std::vector<char> take(staged.size(), 0);
                const int cpu_cap = moe_window_rows((size_t) T, g);   // (the device rows their outputs go up into)
                int cpu_rows_taken = 0;
                // the exact prompt: every RAM-tier expert of at most light_rows rows, whatever the times say, no other
                for (size_t i : ram_i) {
                    if (!xact) break;
                    const int cnt = S->h_counts[staged[i].e];
                    if (cnt > light_rows || cpu_rows_taken + cnt > cpu_cap) break;
                    cpu_rows_taken += cnt;
                    take[i] = 1;
                }
                for (size_t i : ram_i) {
                    if (xact) break;
                    // (an expert's fixed cost is about twice the lane's one-token expert: its weights, and the
                    // multi-row kernel's unpacking of every row)
                    const double c = S->kappa * (fix_ms + row_ms * S->h_counts[staged[i].e]);
                    if (t_cpu + c > t_pcie - p_ms) break;
                    if (cpu_rows_taken + S->h_counts[staged[i].e] > cpu_cap) break;
                    cpu_rows_taken += S->h_counts[staged[i].e];
                    take[i] = 1;
                    t_cpu += c;
                    t_pcie -= p_ms;
                }
                std::vector<Staged> rest;
                for (size_t i = 0; i < staged.size(); ++i) (take[i] ? cpu_set : rest).push_back(staged[i]);
                staged.swap(rest);
            }
        }
        int rows = rows_res + rows_pre;
        struct Group {
            int first, n, r0, nrows, max_rows, b_off;
        };
        std::vector<Group> groups;
        for (size_t i = 0; i < staged.size(); i += PrefillState::GE) {
            Group gr{(int) i, (int) std::min<size_t>(PrefillState::GE, staged.size() - i), rows, 0, 0, nb};
            S->h_bounds[nb++] = 0;
            for (int j = 0; j < gr.n; ++j) {
                const int e = staged[(size_t) gr.first + j].e;
                const int cnt = S->h_counts[e];
                S->h_base[e] = rows;
                rows += cnt;
                gr.nrows += cnt;
                gr.max_rows = std::max(gr.max_rows, cnt);
                S->h_bounds[nb++] = gr.nrows;
            }
            groups.push_back(gr);
        }
        const int cpu_r0 = rows;
        for (const auto& cx : cpu_set) {
            S->h_base[cx.e] = rows;
            rows += S->h_counts[cx.e];
        }
        const int cpu_nrows = rows - cpu_r0;
        if (rows != T * K) {
            err = "glm prefill: layer " + std::to_string(il) + " planned " + std::to_string(rows) + " of " +
                  std::to_string(T * K) + " routed rows";
            return false;
        }
        if (nb > kLightOff) {
            err = "glm prefill: the expert bounds overflowed";
            return false;
        }
        // ---- THE SEED's swaps (the prompt's last chunk, STRATA_GLM_SEED_TAIL): the staged RAM-tier experts (the
        //      groups' and pbuf's) the chunk's last rows routed most take the main slots of the residents they routed
        //      least.  The host's tiers change here (nothing reads this layer's again before the decode), the device's
        //      tables in prefill_return once the copies landed
        struct SeedSwap {
            int src, v, rs;   // src: the staged index (its group's slot), or -1 - k: pbuf slot k
        };
        std::vector<SeedSwap> seeds;
        if (seed_layer && seed_dump != nullptr) {   // (the counts of the last 128 .. 4096 rows, then the seed's again)
            if (FILE* f = std::fopen(seed_dump, "a")) {
                for (int R : {128, 256, 512, 1024, 2048, 4096}) {
                    const int r = std::min(T, R);
                    gb::expert_count(M.ids + (size_t) (T - r) * K, r * K, NE, M.counts, M.rank, s);
                    gb::copy_i32(M.counts, S->seed_h, NE, s);
                    cudaStreamSynchronize(s);
                    for (int e = 0; e < NE; ++e)
                        if (S->seed_h[e] > 0) std::fprintf(f, "%d %d %d %d\n", R, il, e, S->seed_h[e]);
                }
                std::fclose(f);
                const int r = std::min(T, seed_rows);
                gb::expert_count(M.ids + (size_t) (T - r) * K, r * K, NE, M.counts, M.rank, s);
                gb::copy_i32(M.counts, S->seed_h, NE, s);
                gb::expert_count(M.ids, T * K, NE, M.counts, M.rank, s);   // (the rank again: the scatter reads it)
                cudaStreamSynchronize(s);
            }
        }
        if (seed_layer && seed_cap > 0) {
            const int* tc = S->seed_h;
            struct Cand {
                int t, src, rs, e;
            };
            std::vector<Cand> cand;
            std::vector<std::pair<uint64_t, int>> vict;   // (tail count << 32 | LFU count, main slot)
            std::lock_guard<std::mutex> lk(F->mu);
            const auto ram_slot = [&](int e, const uint8_t* src) {
                const int rs = F->ram_of[(size_t) (F->tier_of(il) * NE + e)];
                if (rs < 0 || RC.st[(size_t) rs] != FastState::kRHold) return -1;
                return src == nullptr || RC.base + (size_t) rs * RC.stride == src ? rs : -1;
            };
            for (size_t i = 0; i < staged.size(); ++i) {
                const Staged& st = staged[i];
                if (st.dev || st.ram == nullptr || tc[st.e] < seed_margin) continue;
                const int rs = ram_slot(st.e, st.ram);
                if (rs >= 0) cand.push_back(Cand{tc[st.e], (int) i, rs, st.e});
            }
            // (a pbuf expert the plan staged or gave the host after all - the exact prompt's light ones - is not
            // one: the host reads its RAM slot while the layer runs, and the groups' copy is the staged one)
            std::vector<char> elsewhere;
            if (S->pre_layer == il) {
                elsewhere.assign((size_t) NE, 0);
                for (const Staged& st : staged) elsewhere[(size_t) st.e] = 1;
                for (const Staged& st : cpu_set) elsewhere[(size_t) st.e] = 1;
            }
            if (S->pre_layer == il)
                for (size_t k = 0; k < S->pre_e.size(); ++k) {
                    const int e = S->pre_e[k];
                    if (tc[e] < seed_margin || elsewhere[(size_t) e]) continue;
                    const int rs = ram_slot(e, nullptr);
                    if (rs >= 0) cand.push_back(Cand{tc[e], -1 - (int) k, rs, e});
                }
            if (!cand.empty())
                for (int sl = 0; sl < P.n_main; ++sl)
                    if (P.st[(size_t) sl] == FastState::kResident && P.key[(size_t) sl] >= 0) {
                        const int e = P.key[(size_t) sl];
                        vict.push_back({((uint64_t) tc[e] << 32) | F->cnt[(size_t) (F->tier_of(il) * NE + e)], sl});
                    }
            std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.t > b.t; });
            std::sort(vict.begin(), vict.end());
            const size_t n = std::min<size_t>((size_t) seed_cap, std::min(cand.size(), vict.size()));
            for (size_t j = 0; j < n; ++j) {
                const Cand& c = cand[j];
                const int v = vict[j].second, ve = P.key[(size_t) v];
                if ((uint64_t) c.t < (vict[j].first >> 32) + (uint64_t) seed_margin) break;
                const int ckey = F->tier_of(il) * NE + c.e, vkey = F->tier_of(il) * NE + ve;
                F->slot_of[(size_t) ckey] = v;
                F->slot_of[(size_t) vkey] = -1;
                P.key[(size_t) v] = c.e;
                P.tick[(size_t) v] = F->clock;
                F->ram_of[(size_t) ckey] = -1;
                S->seed_upd.push_back({F->tab_key(ckey), (unsigned long long) P.slot_ptr(v)});
                S->seed_upd.push_back({F->tab_key(vkey), 0ull});
                S->seed_upd.push_back({F->rtab_key(ckey), 0ull});
                // (a free RAM slot instead, its copy down at once beside the products, measured slower: V4 0731 4K
                // prompts 829 -> 815 tok/s - the copies down cost the link's staging copies the same either way)
                // (the full RAM tier: the resident's bytes are down there already - its slot goes live, the staged expert's
                // stays as that one's shadow, and nothing is copied down)
                const bool sh = F->ram_full && F->ram_of[(size_t) vkey] < 0 && F->shadow_ok(RC, vkey);
                const int rs = sh ? F->shadow_of[(size_t) vkey] : c.rs;
                if (sh) {
                    F->shadow_of[(size_t) vkey] = -1;
                    RC.st[(size_t) rs] = FastState::kRHold;
                    RC.st[(size_t) c.rs] = FastState::kRFree;
                    F->shadow_keep(RC, c.rs, ckey);
                    ++F->shadow_used;
                }
                F->ram_of[(size_t) vkey] = rs;
                RC.key[(size_t) rs] = vkey;
                RC.tick[(size_t) rs] = F->clock;
                S->seed_upd.push_back({F->rtab_key(vkey), (unsigned long long) (RC.base + (size_t) rs * RC.stride)});
                seeds.push_back(SeedSwap{c.src, v, sh ? -1 : c.rs});
            }
            S->seeded += seeds.size();
            S->seed_layers += !seeds.empty();
        }
        // a seed swap's copies on seed_s: the resident down into the RAM slot the expert came from once its staging
        // copy read that slot (ev; reading the resident beside the layer's products is fine), then - once the layer's
        // residents were read (ev_resdone) - the expert from its staging slot `src` over the resident
        const auto seed_down = [&](const std::vector<int>& idx, cudaEvent_t ev) {
            cudaStreamWaitEvent(S->seed_s, ev, 0);
            for (int q : idx)
                if (seeds[(size_t) q].rs >= 0)
                cudaMemcpyAsync(RC.base + (size_t) seeds[(size_t) q].rs * RC.stride, P.slot_ptr(seeds[(size_t) q].v),
                                Ly.blob, cudaMemcpyDeviceToHost, S->seed_s);
        };
        const auto seed_over = [&](const std::vector<int>& idx, const uint8_t* const* src) {
            cudaStreamWaitEvent(S->seed_s, S->ev_resdone, 0);
            for (size_t q = 0; q < idx.size(); ++q)
                cudaMemcpyAsync(P.slot_ptr(seeds[(size_t) idx[q]].v), src[q], Ly.blob, cudaMemcpyDeviceToDevice,
                                S->seed_s);
        };
        // pbuf's: down now (its copies landed during the mixer), over after the prestaged product
        std::vector<int> pidx;
        std::vector<const uint8_t*> psrc;
        for (size_t q = 0; q < seeds.size(); ++q)
            if (seeds[q].src < 0) {
                pidx.push_back((int) q);
                psrc.push_back(S->pbuf + (size_t) (-1 - seeds[q].src) * P.stride);
            }
        if (!pidx.empty()) seed_down(pidx, S->ev_pready);
        // the plan's tables go up as a kernel reading them host-mapped, not as copies: a copy queues on the one
        // host-to-device copy engine behind the prestage copies still running (the mixer shorter than them), and the
        // scatter, the products and the CPU lane's x waited for it - GLM-5.3 16K: ~60 ms a layer with the GPU idle,
        // then the staging ring stalled behind the residents.  The same bytes.  STRATA_GLM_PREFILL_PLAN_COPY=1: copies
        static const bool plan_copy = [] {
            const char* v = getenv("STRATA_GLM_PREFILL_PLAN_COPY");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (plan_copy) {
            cudaMemcpyAsync(M.base, S->h_base, (size_t) NE * sizeof(int), cudaMemcpyHostToDevice, s);
            cudaMemcpyAsync(M.bounds, S->h_bounds, (size_t) nb * sizeof(int), cudaMemcpyHostToDevice, s);
            if (n_light > 0)
                cudaMemcpyAsync(M.bounds + kLightOff, h_light, (size_t) 3 * n_light * sizeof(int), cudaMemcpyHostToDevice, s);
        } else {
            strata::kernels::copy_i32_from_mapped(M.base, S->h_base, NE, s);
            strata::kernels::copy_i32_from_mapped(M.bounds, S->h_bounds, nb, s);
            if (n_light > 0) strata::kernels::copy_i32_from_mapped(M.bounds + kLightOff, h_light, 3 * n_light, s);
        }
        if (n_light > 0 && xact) {
            if (S->xl_ptrs_d == nullptr &&
                !glmfast::cuda_ok(cudaMalloc((void**) &S->xl_ptrs_d, (size_t) kLightMax * sizeof(unsigned long long)),
                                  "glm prompt exact light rows", err))
                return false;
            // (pageable: the call returns once the bytes are staged - the host list is rewritten by the next layer)
            cudaMemcpyAsync(S->xl_ptrs_d, S->xl_ptrs_h.data(), (size_t) n_light * sizeof(unsigned long long),
                            cudaMemcpyHostToDevice, s);
        }
        gb::expert_scatter(M.ids, M.rank, M.base, T * K, K, M.row_tok, M.pos, s);
        const bool nvl = Ly.nv_scale != nullptr;   // (NVFP4: the down scales into the route weights, once)
        if (nvl) gb::nv_fold_down(M.rw, M.ids, T * K, Ly.nv_scale, s);
        if (cpu_nrows > 0) {
            if (!cpu_bufs(cpu_nrows)) {
                err = "glm prefill: the CPU experts' host buffers did not allocate";
                return false;
            }
            cudaEventRecord(S->ev_x, s);   // the scatter (and x) are done up to here
            cudaStreamWaitEvent(S->xs, S->ev_x, 0);
            // (nemochonk: gathered too - its x goes down after the plan, the host's rows only)
            S->x_gathered = !x_down && ((igpu_lane(il) && S->id_h != nullptr) || g.nc);
            if (S->x_gathered) {   // (OUTPc: the host rows' outputs come back into it later, after the combine read it)
                gather_rows<<<(unsigned) cpu_nrows, 256, 0, s>>>(S->x, M.row_tok + cpu_r0, cpu_nrows, E, M.OUTPc);
                cudaEventRecord(S->ev_x, s);
                cudaStreamWaitEvent(S->xs, S->ev_x, 0);
                cudaMemcpyAsync(S->out_h, M.OUTPc, (size_t) cpu_nrows * E * sizeof(float), cudaMemcpyDeviceToHost, S->xs);
            } else if (!x_down) {
                cudaMemcpyAsync(S->x_h, S->x, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, S->xs);
            }
            cudaMemcpyAsync(S->rt_h, M.row_tok + cpu_r0, (size_t) cpu_nrows * sizeof(int), cudaMemcpyDeviceToHost, S->xs);
            cudaEventRecord(S->ev_xd, S->xs);   // (what the host lane waits for: xs's copies, ev_xd)
        }
        S->mark("plan", s);
        S->ms_plan += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();

        // ---- the OUTPUT WINDOW: OUTP row 0 is sorted row wb; rows [w_lo, w_hi) are computed and not yet added into ffn.
        //      A set's rows go in contiguous with what it holds, else the window is added into ffn first (moe_combine_add)
        //      and starts at the set; a set larger than the window runs in parts at expert boundaries
        const int W = moe_window_rows((size_t) T, g);
        // the wide window (qwen35 / qwen4exp; every expert of the layer on the own GEMM, none on the CPU): the experts'
        // outputs as FP16 rows over OUTP and the CPU rows' unused OUTPc - four times the rows, so a 32K chunk's sets add
        // into ffn in 2-3 passes over it, not 11.  h's activations go to Xq then (x's are in x16: xq_once).
        // STRATA_PREFILL_WIDE=0: FP32 rows in OUTP
        int WW = W;
#if defined(STRATA_MOE_OWN)
        const bool wide = wide_layer && cpu_nrows == 0 && n_light == 0 &&
                          own::act_bytes(T, E, true) <= (size_t) T * E * 2 && M.OUTPc == M.OUTP + (size_t) W * E &&
                          own::act_bytes(4 * (int64_t) W, nff, own::needs_sums(Ly.d_type)) <= act_bytes(W, E) &&
                          getenv("STRATA_Q4X_FP4ACT") == nullptr && getenv("STRATA_PROMPT_OWN_DUMP") == nullptr;
        if (wide) WW = 4 * W;
#else
        constexpr bool wide = false;
#endif
        int wb = 0, w_lo = 0, w_hi = 0, n_flush = 0;
        // (the exact prompt, a chunk whose routed rows all fit the window: every row at its own place, one combine at
        // the end - the sets run in an order of their own, light before MMQ, and a window that moved with them added
        // them in groups)
        const bool xone = xact && (size_t) T * (size_t) K <= (size_t) W;
        const auto flush = [&]() {
            if (xone) return;
            if (w_hi > w_lo && wide)
                gb::moe_combine_add16((const uint16_t*) M.OUTP, wb, w_lo, w_hi, M.pos, M.rw, T, K, E, S->ffn, s);
            else if (w_hi > w_lo) gb::moe_combine_add(M.OUTP, wb, w_lo, w_hi, M.pos, M.rw, T, K, E, S->ffn, s);
            if (w_hi > w_lo) ++n_flush;
            w_lo = w_hi = 0;
        };
        const auto place = [&](int a, int n) {   // -> the OUTP row of sorted row a
            if (xone) {
                w_hi = std::max(w_hi, a + n);
                return a;
            }
            if (!(w_hi > w_lo && a == w_hi && a + n <= wb + WW)) {
                flush();
                wb = a;
                w_lo = a;
            }
            w_hi = a + n;
            return a - wb;
        };
        const size_t qblk = mmq::q8_block_bytes();
        // the SwiGLU in the gate/up product's write-back where MMQ has it: the product
        // writes T x n_ff values instead of T x 2 n_ff that a separate kernel reads back, bit-identical to it.
        // STRATA_GLM_MMQ_GLU=0: the separate kernel.
        static const bool glu_on = [] {
            const char* v = getenv("STRATA_GLM_MMQ_GLU");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool glu = glu_on && !Ly.fitq && mmq::glu_supported(Ly.gu_type, nff) && !nvl && !Ly.mixed() && !g.ink &&
                         !g.ling && !g.raon && !g.nc;   // (inkling, raon: SITU apart; ling: the llama-form limits apart; nemochonk: ReLU^2 apart)
        // the own GEMM, a product at a time: gate/up with the SwiGLU, down (each reads activations in its own form)
#if defined(STRATA_MOE_OWN)
        // (inkling: its SITU in swiglu_rows - the split products, not the fused epilogue)
        // (qwen4exp with STRATA_Q4X_FP4ACT asked for: its NVFP4 experts take the split products, where the FP4 path is)
        static const bool q4x_fp4_req = [] {
            const char* v = getenv("STRATA_Q4X_FP4ACT");
            return v != nullptr && (std::atoi(v) == 1 || std::atoi(v) == 2);
        }();
        const bool q4x_f4 = g.q4x && q4x_fp4_req && Ly.gu_type == 40;
        // (nemochonk: its ReLU^2 in swiglu_rows too, and the blob has no up rows - the gate product alone)
        const bool own_gu = !Ly.fitq && own_gate_up(Ly, g) && !g.ink && !g.ling && !g.raon && !g.nc && !q4x_f4,
                   own_dn = !Ly.fitq && own_down(Ly, g),
                   own_split = !Ly.fitq && (own_gu_split(Ly, g) ||
                                            (own_gate_up(Ly, g) && (g.ink || g.ling || g.raon || g.nc || q4x_f4)));
        // STRATA_INK_FP4ACT=1 / 2 (opt-in, lossy; default 0 = the exact int8 path): inkling's NVFP4 experts with FP4
        // activations, one term / two (x ~ q1 + q2, the residual's term), on sm_120a's block-scaled FP4 tensor cores
        // (own::fp4_built: CUDA sm_120 only).  The row scales in Xs / Hs, the codes in Xq / Hq (their bytes fit).
        const auto fp4_terms = [] {   // (read once, at the first inkling NVFP4 layer)
          static const int on = [] {
            const char* v = getenv("STRATA_INK_FP4ACT");
            const int t = v != nullptr ? std::atoi(v) : 0;
            if (t != 1 && t != 2) return 0;
            if (!own::fp4_built()) {
                std::fprintf(stderr, "glm prefill: STRATA_INK_FP4ACT=%d needs CUDA sm_120 with sm_120a code: the exact path\n", t);
                return 0;
            }
            std::fprintf(stderr, "glm prefill: inkling's NVFP4 experts take FP4 activations (%d term%s, lossy - STRATA_INK_FP4ACT)\n",
                         t, t == 2 ? "s" : "");
            return t;
          }();
          return on;
        };
        // STRATA_Q4X_FP4ACT=1 / 2: the same opt-in for qwen4exp's NVFP4 experts (RadixArk's Qwen4-35B-A3B-NVFP4, a W4A4
        // checkpoint: its activations were calibrated for FP4).  Each 16 values get their own UE4M3 scale and each row a
        // float scale, on the fly - the checkpoint's static per-tensor input_scale is not used.  Default 0: 8-bit
        const auto q4x_fp4_terms = [] {
          static const int on = [] {
            const char* v = getenv("STRATA_Q4X_FP4ACT");
            const int t = v != nullptr ? std::atoi(v) : 0;
            if (t != 1 && t != 2) return 0;
            if (!own::fp4_built()) {
                std::fprintf(stderr, "glm prefill: STRATA_Q4X_FP4ACT=%d needs CUDA sm_120 with sm_120a code: the exact path\n", t);
                return 0;
            }
            std::fprintf(stderr, "glm prefill: qwen4exp's NVFP4 experts take FP4 activations (%d term%s, lossy - STRATA_Q4X_FP4ACT)\n",
                         t, t == 2 ? "s" : "");
            return t;
          }();
          return on;
        };
        const int fp4t = (g.ink || g.q4x) && nvl && own_split && own_dn && Ly.gu_type == 40 && Ly.up_type == 40 &&
                                 Ly.d_type == 40 && own::fp4_usable(nff, E) && own::fp4_usable(E, nff) &&
                                 own::fp4_act_bytes(W, E, 2) <= act_bytes(W, E) && own::fp4_act_bytes(W, nff, 2) <= act_bytes(W, nff)
                             ? (g.ink ? fp4_terms() : q4x_fp4_terms()) : 0;
        if (q4x_f4 && fp4t == 0) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "glm prefill: STRATA_Q4X_FP4ACT: not usable here (nvl %d split %d down %d types %d/%d/%d "
                             "fp4 %d/%d acts %d/%d; n_ff %d n_embd %d W %d): the exact path\n", (int) nvl, (int) own_split,
                             (int) own_dn, Ly.gu_type, Ly.up_type, Ly.d_type, (int) own::fp4_usable(nff, E),
                             (int) own::fp4_usable(E, nff), (int) (own::fp4_act_bytes(W, E, 2) <= act_bytes(W, E)),
                             (int) (own::fp4_act_bytes(W, nff, 2) <= act_bytes(W, nff)), (int) nff, (int) E, (int) W);
            }
        }
        static const char* own_dump = getenv("STRATA_PROMPT_OWN_DUMP");
        static const int own_dump_layer = getenv("STRATA_PROMPT_OWN_DUMP_LAYER") ? std::atoi(getenv("STRATA_PROMPT_OWN_DUMP_LAYER")) : -1;
        static bool own_dumped = false;
#else
        const bool own_gu = false, own_dn = false, own_split = false;
        const int fp4t = 0;
#endif
        // one expert set through gate/up, swiglu and down: its rows [r0 + hb[0], r0 + hb[n_exp]) of the sorted order
        // (hb: the set's bounds on the host, d_bounds the same on the device), in parts of at most W rows
        // (the down matrices' over-read past their last row, see zero_tails; 0: n_ff fills MMQ's tiles)
        const bool fitq_l = Ly.fitq;
        const int64_t dn_qk = (Ly.exl3 || fitq_l) ? 0 : strata::qt::blck_size((strata::qt::Type) Ly.d_type);
        const size_t dn_end = (Ly.exl3 || fitq_l) ? 0 : Ly.down_off + (size_t) E * (size_t) (nff / dn_qk) * strata::qt::type_size((strata::qt::Type) Ly.d_type);
        const int dn_over = (Ly.exl3 || fitq_l) ? 0 : (int) glmfast::mmq_down_over(Ly.d_type, nff);   // (expert_stride leaves room for it)
        bool xq_done = false;   // (x is in x16 as int8 rows: run_set)
        (void) xq_done;
        const auto run_set = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                                 int r0) {
            // (FP4 activations: the set's matrices on 4 bytes - the kernels' loads; else this set stays exact)
            const int f4 = fp4t > 0 && (((uintptr_t) wbase | stride | Ly.down_off | (size_t) mmq::matrix_bytes(Ly.gu_type, nff, E)) & 3) == 0 ? fp4t : 0;
            for (int i0 = 0; i0 < n_exp;) {
                int i1 = i0 + 1;   // (one expert never has more rows than T <= W)
                while (i1 < n_exp && hb[i1 + 1] - hb[i0] <= WW) ++i1;
                const int a = hb[i0], nrows = hb[i1] - a;
                int max_rows = 0;
                for (int i = i0; i < i1; ++i) max_rows = std::max(max_rows, hb[i + 1] - hb[i]);
                if (nrows > 0) {
                    const int o = place(r0 + a, nrows);
                    S->mark("x_pre", s);   // (STRATA_GLM_PREFILL_PROF: the experts' products apart from the staging around them)
#if defined(STRATA_MOE_OWN)
                    // STRATA_PROMPT_OWN_DUMP=<file> [STRATA_PROMPT_OWN_DUMP_LAYER=<il>]: the first set of 200+ rows
                    // (its experts' blobs, bounds and rows of x) for tests/moe_own_test --dump
                    if (own_dump != nullptr && !own_dumped && nrows >= 200 && (own_dump_layer < 0 || own_dump_layer == il) &&
                        !Ly.mixed() && !nvl) {
                        own_dumped = true;
                        const int ne = i1 - i0;
                        std::vector<uint8_t> wh((size_t) ne * stride);
                        std::vector<float> xh((size_t) nrows * E);
                        std::vector<int> bh(hb + i0, hb + i1 + 1);
                        float* xg = nullptr;
                        cudaMalloc(&xg, xh.size() * sizeof(float));
                        gather_rows<<<(unsigned) nrows, 256, 0, s>>>(S->x, M.row_tok + r0 + a, nrows, E, xg);
                        cudaStreamSynchronize(s);
                        cudaMemcpy(xh.data(), xg, xh.size() * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(wh.data(), wbase + (size_t) i0 * stride, wh.size(), cudaMemcpyDeviceToHost);
                        cudaFree(xg);
                        if (FILE* f = std::fopen(own_dump, "wb")) {
                            const int32_t hd[8] = {0x314E574F, Ly.gu_type, Ly.d_type, (int32_t) E, (int32_t) nff, ne, nrows, a};
                            const float lim = g.lim_exp(il);
                            const uint64_t off[3] = {mmq::matrix_bytes(Ly.gu_type, nff, E), Ly.down_off, stride};
                            std::fwrite(hd, 4, 8, f);
                            std::fwrite(&lim, 4, 1, f);
                            std::fwrite(off, 8, 3, f);
                            std::fwrite(bh.data(), 4, bh.size(), f);
                            std::fwrite(wh.data(), 1, wh.size(), f);
                            std::fwrite(xh.data(), 4, xh.size(), f);
                            std::fclose(f);
                            std::fprintf(stderr, "glm prefill: layer %d: a set of %d experts, %d rows written to %s\n", il, ne,
                                         nrows, own_dump);
                        }
                    }
                    bool xq_all = false;   // (this part's activations are the chunk's, in x16)
                    own::Set os;
                    os.w = wbase + (size_t) i0 * stride;
                    os.stride = stride;
                    os.n = i1 - i0;
                    os.bounds = d_bounds + i0;
                    os.host_bounds = hb + i0;
                    os.row0 = a;
                    os.rows = nrows;
                    if (f4 > 0) {
                        own::Fp4Fold fold;   // (the experts' gate/up scales into the row scales: no nv_scale_rows)
                        fold.ids = M.ids;
                        fold.pos = M.pos;
                        fold.k = K;
                        fold.nv = Ly.nv_scale;
                        fold.row_base = r0 + a;
                        own::fp4_quantize(S->x, M.row_tok + r0 + a, M.Xq, M.Xs, E, E, nrows, f4, s, &fold);
                    }
                    else if (own_gu || own_split) {
                        const bool sums = own::needs_sums(Ly.gu_type) || own::needs_sums(Ly.up_type);
                        // every token's x quantized once a layer, the experts' products reading its row by its number: a
                        // set's rows are the same tokens K times over.  Into x16, which nothing reads after the route and
                        // the shared expert.  STRATA_PREFILL_XQ_ONCE=0: a copy a set (the same values)
                        static const bool xq_once = [] { const char* v = getenv("STRATA_PREFILL_XQ_ONCE"); return v == nullptr || std::atoi(v) != 0; }();
                        if (xq_once && g.qwen35() && S->x16 != nullptr && own::act_bytes(T, E, sums) <= (size_t) T * E * 2 &&
                            (own_gu ? own::sets_wide(Ly.gu_type, nff, E, true)
                                    : own::sets_wide(Ly.gu_type, nff, E, false) && own::sets_wide(Ly.up_type, nff, E, false))) {
                            if (!xq_done) own::quantize(S->x, nullptr, S->x16, E, E, T, s, sums);
                            xq_done = true;
                            xq_all = true;
                        } else
                        own::quantize(S->x, M.row_tok + r0 + a, M.Xq, E, E, nrows, s,
                                      sums);
                    } else
#endif
                    mmq::quantize(S->x, M.row_tok + r0 + a, M.Xq, Ly.gu_type, E, E, nrows, s, M.Xs);
                    S->mark("x_quant", s);
                    // the part's bounds are the set's (from a): the activations are addressed a rows back so that
                    // bound a is the part's first row, the destination through the row ids
                    // 2 * n_ff <= n_embd: the set's own OUTP rows hold its gate/up (else GUX: one part at a time, as
                    // the stream runs them)
                    // (wide: 2 n_ff floats fit an FP16 row)
                    float* GU = M.GUX != nullptr ? M.GUX : wide ? M.OUTP + (size_t) o * (E / 2) : M.OUTP + (size_t) o * E;
                    const int gu_ld = wide ? E / 2 : 2 * nff;
                    mmq::Product gu;
                    gu.w = wbase + (size_t) i0 * stride;
                    gu.type = Ly.gu_type;
                    gu.w_rows = 2 * nff;
                    gu.w_cols = E;
                    gu.expert_bytes = stride;
                    gu.n = i1 - i0;
                    gu.xq = (const uint8_t*) M.Xq - (size_t) a * qblk;
                    gu.bounds = d_bounds + i0;
                    // the output rows from the part's first (iota[r - a]), not a rows back from the destination: MMQ's
                    // write-back takes row * ld_dst in 32 bits, and a 32K chunk's rows times 2 n_ff pass 2^31 from row
                    // 262,144 on (nemochonk: 10 experts a token, n_ff 4096) - those rows landed 16 GB below, in the
                    // pinned RAM tier's experts
                    gu.ids = S->iota - a;
                    gu.total_rows = nrows;
                    gu.max_rows = max_rows;
                    gu.dst = GU;
                    gu.ld_dst = 2 * nff;
                    gu.y_scale = M.Xs - a;
#if defined(STRATA_MOE_OWN)
                    const auto xq_set = [&] {   // (gate / up's activations: the set's own rows, or the chunk's by number)
                        os.xq = xq_all ? (const void*) S->x16 : (const void*) M.Xq;
                        os.rows = xq_all ? T : nrows;
                        os.ids = xq_all ? M.row_tok + r0 + a : nullptr;
                    };
#endif
#if defined(STRATA_MOE_OWN) && !defined(STRATA_USE_HIP)
                    // nemochonk: ReLU^2 and the down's activations in the up product's write-back (STRATA_NC_RELU2_ACT=0: three passes)
                    static const bool relu2_env = [] { const char* v = getenv("STRATA_NC_RELU2_ACT"); return v == nullptr || std::atoi(v) != 0; }();
                    const bool relu2_1 = relu2_env && g.nc && !g.nh && !own_gu && own_split && own_dn && f4 == 0 && !nvl && !wide && nff % 128 == 0 &&
                                         g.lim_exp(il) == Glm5Geometry::kRelu2Limit && !own::needs_sums(Ly.d_type) && !own_down_tail(Ly.d_type, g);
#else
                    [[maybe_unused]] constexpr bool relu2_1 = false;
#endif
                    if (own_gu) {
#if defined(STRATA_MOE_OWN)
                        xq_set();
                        os.dst = GU;
                        os.ld = gu_ld;
                        S->oq->gate_up(os, Ly.gu_type, nff, E, mmq::matrix_bytes(Ly.gu_type, nff, E), g.lim_exp(il), s);
#endif
                    } else if (own_split) {
#if defined(STRATA_MOE_OWN)
                        // gate and up apart (two types, or NVFP4's scales before the SwiGLU): each into its half of the
                        // GU rows, as the MMQ path below
                        xq_set();
                        os.ld = 2 * nff;
                        os.dst = GU;
                        const size_t up_off = Ly.mixed() ? Ly.gu_bytes : mmq::matrix_bytes(Ly.gu_type, nff, E);
                        if (f4 > 0) {   // (gate, up, their scales and the SwiGLU in one product: h in GU's first n_ff)
                            if (!S->oq->fp4(os, M.Xs, f4, nff, E, 0, s, true, up_off, g.lim_exp(il))) {
                                std::fprintf(stderr, "glm prefill: the FP4 experts' gate/up did not fit\n");
                                std::exit(1);
                            }
                        } else {
                            if (relu2_1) {   // (h's activations straight into Hq)
                                os.relu2_act = M.Hq;
                                os.act_rows = nrows;
                            }
                            S->oq->down(os, Ly.gu_type, nff, E, 0, s);
                            os.relu2_act = nullptr;
                            if (!g.nc) {   // (nemochonk: no up rows - swiglu_rows reads the gate half alone)
                                os.dst = GU + nff;
                                S->oq->down(os, Ly.up_type, nff, E, up_off, s);
                            }
                        }
                        if (nvl && f4 == 0)
                            gb::nv_scale_rows(GU, M.ids, M.pos, T * K, r0 + a, r0 + a + nrows, 2 * nff, 2 * nff,
                                              Ly.nv_scale, s);
                        if (f4 == 0 && !relu2_1) gb::swiglu_rows(GU, GU, nrows, nff, g.lim_exp(il), s, 2 * nff);
#endif
                    } else if (glu) {
                        S->mq->run_glu(gu, g.lim_exp(il), s);   // (h in each row's first n_ff floats, as below)
                    } else if (Ly.mixed()) {
                        // gate and up of different types: one product a role, each into its half of the GU rows (gate
                        // in the first n_ff floats, up in the next, as the one product writes them); up's activations
                        // quantized for its own type
                        gu.type = Ly.gu_type;
                        gu.w_rows = nff;
                        S->mq->run(gu, s);
                        mmq::quantize(S->x, M.row_tok + r0 + a, M.Xq, Ly.up_type, E, E, nrows, s, M.Xs);
                        mmq::Product up = gu;
                        up.w = wbase + (size_t) i0 * stride + Ly.gu_bytes;
                        up.type = Ly.up_type;
                        up.dst = GU + nff;
                        S->mq->run(up, s);
                        gb::swiglu_rows(GU, GU, nrows, nff, g.lim_exp(il), s, 2 * nff);
                    } else {
                        if (g.nc) gu.w_rows = nff;   // (nemochonk: the blob's first n_ff rows are all there is)
                        S->mq->run(gu, s);
                        if (nvl)   // (NVFP4: the experts' gate/up scales, inside the SiLU)
                            gb::nv_scale_rows(GU, M.ids, M.pos, T * K, r0 + a, r0 + a + nrows, 2 * nff, 2 * nff,
                                              Ly.nv_scale, s);
                        gb::swiglu_rows(GU, GU, nrows, nff, g.lim_exp(il), s, 2 * nff);   // (in place: no T x K x n_ff buffer)
                    }
                    S->mark("x_gate_up", s);
#if defined(STRATA_MOE_OWN)
                    if (own_dn) {
                        if (f4 > 0)
                            own::fp4_quantize(GU, nullptr, M.Hq, M.Hs, nff, 2 * nff, nrows, f4, s);
                        else if (own_down_tail(Ly.d_type, g)) {
                            // (n_ff with a tail: zeros behind the rows' n_ff values up to the next 128, and behind
                            // each down matrix - the kernel's last chunk reads past the rows, see own::usable_tail)
                            own::quantize(GU, nullptr, M.Hq, (nff + 127) / 128 * 128, 2 * nff, nrows, s, false, nff);
                            if (dn_end + (size_t) dn_over > stride) {
                                static bool said = false;
                                if (!said) std::fprintf(stderr, "glm prefill: a down matrix's over-read passes its slot (stride %zu)\n", stride);
                                said = true;
                            } else
                                zero_tails<<<i1 - i0, 128, 0, s>>>(const_cast<uint8_t*>(wbase) + (size_t) i0 * stride, stride,
                                                                   dn_end, dn_over, d_bounds + i0);
                        } else if (!relu2_1)
                            own::quantize(GU, nullptr, wide ? M.Xq : M.Hq, nff, gu_ld, nrows, s, own::needs_sums(Ly.d_type));
                        S->mark("x_quant", s);
                        os.xq = wide ? M.Xq : M.Hq;
                        os.rows = nrows;
                        os.ids = nullptr;
                        os.half = wide;
                        os.dst = M.OUTP + (size_t) o * (wide ? E / 2 : E);
                        os.ld = E;
                        if (f4 > 0) {
                            if (!S->oq->fp4(os, M.Hs, f4, E, nff, Ly.down_off, s)) {
                                std::fprintf(stderr, "glm prefill: the FP4 experts' down did not fit\n");
                                std::exit(1);
                            }
                        } else if (Ly.dn_col) {   // (the tiers hold 32-column groups: back to rows, as many experts as w16 takes)
                            const int m = std::max(1, (int) ((size_t) S->w16_elems * 2 / Ly.dn_bytes));
                            own::Set od = os;
                            od.w = S->w16;
                            od.stride = Ly.dn_bytes;
                            for (int j = i0; j < i1; j += m) {
                                od.n = std::min(m, i1 - j);
                                od.bounds = d_bounds + j;
                                od.host_bounds = hb + j;
                                if (hb[j + od.n] == hb[j]) continue;
                                strata::kernels::fp4s::to_rows(wbase + (size_t) j * stride + Ly.down_off, stride, S->w16, Ly.dn_bytes, od.n, (int) E,
                                                               (int) nff, d_bounds + j, s);
                                S->mark("x_rows", s);
                                S->oq->down(od, Ly.d_type, E, nff, 0, s);
                                S->mark("x_down", s);
                            }
                        } else
                            S->oq->down(os, Ly.d_type, E, nff, Ly.down_off, s);
                        S->mark("x_down", s);
                        i0 = i1;
                        continue;
                    }
#endif
                    mmq::quantize(GU, nullptr, M.Hq, Ly.d_type, nff, 2 * nff, nrows, s, M.Hs);
                    S->mark("x_quant", s);
                    if (dn_over > 0 && dn_end + (size_t) dn_over > stride) {
                        static bool said = false;
                        if (!said) std::fprintf(stderr, "glm prefill: a down matrix's MMQ over-read passes its slot (stride %zu)\n", stride);
                        said = true;
                    } else if (dn_over > 0)
                        zero_tails<<<i1 - i0, 128, 0, s>>>(const_cast<uint8_t*>(wbase) + (size_t) i0 * stride, stride,
                                                           dn_end, dn_over, d_bounds + i0);
                    mmq::Product dn;
                    dn.w = wbase + (size_t) i0 * stride + Ly.down_off;
                    dn.type = Ly.d_type;
                    dn.w_rows = E;
                    dn.w_cols = nff;
                    dn.expert_bytes = stride;
                    dn.n = i1 - i0;
                    dn.xq = (const uint8_t*) M.Hq - (size_t) a * qblk;
                    dn.bounds = d_bounds + i0;
                    dn.ids = S->iota - a;   // (as the gate/up product's)
                    dn.total_rows = nrows;
                    dn.max_rows = max_rows;
                    dn.dst = M.OUTP + (size_t) o * E;
                    dn.ld_dst = E;
                    dn.y_scale = M.Hs - a;
                    S->mq->run(dn, s);
                    S->mark("x_down", s);
                }
                i0 = i1;
            }
        };
        // EXL3 experts (MMQ does not read their trellis), each by its row count: a lightly routed one through the
        // tensor-core kernels (sm_80+; they decode the trellis once a 32-row block - cheaper than reconstructing 50 MB
        // of FP16 for a few rows), the rest reconstructed to FP16 and multiplied by cuBLAS (the decode once, the GEMM
        // at the tensor cores' FP16 rate).  Both write the window's OUTP rows as run_set's; w16 is their scratch.
        // STRATA_GLM_EXL3_MMA_ROWS=<rows>: the largest expert the tensor-core kernels take (0: none)
        static const int mma_rows = [] {
            const char* v = getenv("STRATA_GLM_EXL3_MMA_ROWS");
            return v ? std::max(0, std::atoi(v)) : 64;
        }();
        const bool use_mma = mma_rows > 0 && strata::kernels::exl3::mma_supported();
        // experts [i0, i1) of the set through the tensor-core kernels, in parts whose rows fit the window and w16's h
        const auto run_mma = [&](const uint8_t* wbase, size_t stride, const int* d_bounds, const int* hb, int r0, int i0,
                                 int i1) {
            namespace x3 = strata::kernels::exl3;
            const int cap = std::min(W, (int) std::max<int64_t>(1, S->w16_elems / nff));
            while (i0 < i1) {
                int j = i0 + 1;
                while (j < i1 && hb[j + 1] - hb[i0] <= cap) ++j;
                const int a = hb[i0], nrows = hb[j] - a;
                int max_rows = 0;
                for (int i = i0; i < j; ++i) max_rows = std::max(max_rows, hb[i + 1] - hb[i]);
                if (nrows > 0) {
                    x3::SetArgs sa;
                    sa.wbase = wbase + (size_t) i0 * stride;
                    sa.stride = stride;
                    sa.lay = Ly.xl;
                    sa.n_exp = j - i0;
                    sa.bounds = d_bounds + i0;
                    sa.row0 = a;
                    sa.max_rows = max_rows;
                    sa.n_embd = E;
                    sa.n_ff = nff;
                    sa.limit = g.lim_exp(il);
                    const int o = place(r0 + a, nrows);
                    x3::set_gate_up(sa, S->x, E, M.row_tok + r0 + a, S->w16, nff, s);
                    x3::set_down(sa, S->w16, nff, M.OUTP + (size_t) o * E, E, s);
                }
                i0 = j;
            }
        };
        // one expert through reconstruct + cuBLAS.  By default the expert's rows are rotated instead of its weights
        // (x W = H(H(x * suh) W') * svh): the decoded W' alone goes to FP16 - a plain decode, not two 128-point
        // transforms of every weight - and the inputs and outputs of its few hundred rows take the rotations, as in
        // decode.  STRATA_GLM_EXL3_ROT=0: the weights rotated (reconstruct_rows), as before
        static const bool rot_rows = [] {
            const char* v = getenv("STRATA_GLM_EXL3_ROT");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const auto run_blas = [&](const uint8_t* blob, int a, int nrows, int r0) {
            namespace x3 = strata::kernels::exl3;
            const int64_t wgu = (int64_t) 2 * nff * E, wdn = (int64_t) E * nff;
            const int gu_rows = (int) std::max<int64_t>(1, (S->w16_elems - wgu) / (rot_rows ? 2 * E : E));
            const int dn_rows = (int) std::max<int64_t>(1, (S->w16_elems - wdn) / nff);
            const auto mat = [&](int r) {
                x3::Mat m;
                m.trellis = (const uint32_t*) (blob + Ly.xl.trellis[r]);
                m.suh = (const uint16_t*) (blob + Ly.xl.suh[r]);
                m.svh = (const uint16_t*) (blob + Ly.xl.svh[r]);
                m.k = r < 2 ? E : nff;
                m.n = r < 2 ? nff : E;
                m.K = Ly.xl.K[r];
                m.cb = Ly.xl.cb;
                return m;
            };
            const int o = place(r0 + a, nrows);
            float* GU = M.OUTP + (size_t) o * E;   // 2 * n_ff == n_embd: the expert's own OUTP rows hold its gate/up
            if (rot_rows) {
                // gate and up: W' of each, the rows rotated by each one's suh, the outputs by its svh
                for (int r = 0; r < 2; ++r) x3::reconstruct_inner_rows(mat(r), S->w16 + (size_t) r * nff * E, s);
                uint16_t* X16 = S->w16 + wgu;
                for (int c0 = 0; c0 < nrows; c0 += gu_rows) {
                    const int n = std::min(gu_rows, nrows - c0);
                    for (int r = 0; r < 2; ++r) {
                        uint16_t* Xr = X16 + (size_t) r * gu_rows * E;
                        x3::rows_rot_f16(S->x, E, M.row_tok + r0 + a + c0, n, E, mat(r).suh, Xr, s);
                        blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, nff, n, E, &one,
                                             S->w16 + (size_t) r * nff * E, CUDA_R_16F, E, Xr, CUDA_R_16F, E, &zero,
                                             GU + (size_t) c0 * E + (size_t) r * nff, CUDA_R_32F, E,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                "gemm exl3 gate/up");
                    }
                }
                for (int r = 0; r < 2; ++r) x3::rows_rot_out(GU + (size_t) r * nff, E, nrows, nff, mat(r).svh, s);
                gb::swiglu_rows(GU, GU, nrows, nff, g.lim_exp(il), s, 2 * nff);
                x3::reconstruct_inner_rows(mat(2), S->w16, s);
                uint16_t* H16 = S->w16 + wdn;
                for (int c0 = 0; c0 < nrows; c0 += dn_rows) {
                    const int n = std::min(dn_rows, nrows - c0);
                    x3::rows_rot_f16(GU + (size_t) c0 * E, E, nullptr, n, nff, mat(2).suh, H16, s);
                    blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, E, n, nff, &one, S->w16, CUDA_R_16F, nff,
                                         H16, CUDA_R_16F, nff, &zero, GU + (size_t) c0 * E, CUDA_R_32F, E,
                                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "gemm exl3 down");
                }
                x3::rows_rot_out(GU, E, nrows, E, mat(2).svh, s);
                return;
            }
            x3::reconstruct_rows(mat(0), S->w16, false, s);
            x3::reconstruct_rows(mat(1), S->w16 + (size_t) nff * E, false, s);
            uint16_t* X16 = S->w16 + wgu;
            for (int c0 = 0; c0 < nrows; c0 += gu_rows) {
                const int n = std::min(gu_rows, nrows - c0);
                x3::rows_f16(S->x, E, M.row_tok + r0 + a + c0, n, E, X16, s);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * nff, n, E, &one, S->w16, CUDA_R_16F, E,
                                     X16, CUDA_R_16F, E, &zero, GU + (size_t) c0 * E, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm exl3 gate/up");
            }
            gb::swiglu_rows(GU, GU, nrows, nff, g.lim_exp(il), s, 2 * nff);
            x3::reconstruct_rows(mat(2), S->w16, false, s);
            uint16_t* H16 = S->w16 + wdn;
            for (int c0 = 0; c0 < nrows; c0 += dn_rows) {
                const int n = std::min(dn_rows, nrows - c0);
                x3::rows_f16(GU + (size_t) c0 * E, E, nullptr, n, nff, H16, s);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, E, n, nff, &one, S->w16, CUDA_R_16F, nff, H16,
                                     CUDA_R_16F, nff, &zero, GU + (size_t) c0 * E, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm exl3 down");
            }
        };
        // in set order (the window takes the rows in order): runs of light experts to the tensor cores, the rest alone
        const auto run_set_x3 = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                                    int r0) {
            for (int i = 0; i < n_exp;) {
                const int rows = hb[i + 1] - hb[i];
                if (use_mma && rows <= mma_rows) {
                    int j = i + 1;
                    while (j < n_exp && hb[j + 1] - hb[j] <= mma_rows) ++j;
                    run_mma(wbase, stride, d_bounds, hb, r0, i, j);
                    i = j;
                } else {
                    if (rows > 0) run_blas(wbase + (size_t) i * stride, hb[i], rows, r0);
                    ++i;
                }
            }
        };
        // experts MMQ does not read (deq_expert_type): one at a time, gate and up decoded to FP16 into w16 [2 n_ff][E]
        // (the blob's gate rows, then its up rows), the expert's rows gathered to FP16 and multiplied by cuBLAS, the
        // SwiGLU, then the down [E][n_ff] the same way - the outputs land in the expert's own OUTP rows as run_blas's
        // (inkling's NVFP4 experts too where the own GEMM does not take them - ink_nv_dq_on)
        // (HIP, STRATA_HIP_EXPERTS=fp16 or its check's choice: every layer whose types dequant_f16 decodes)
        // (own chosen: the layers the own GEMM does not take whole, rather than MMQ - hip_xp_alt_f16)
        const bool hip_deq_l = (hip_experts() == kXpFp16 ||
                                (hip_experts() == kXpOwn && hip_xp_alt_f16() &&
                                 !((own_gate_up(Ly, g) || own_gu_split(Ly, g)) && own_down(Ly, g)))) &&
                               Ly.nv_scale == nullptr && S->w16 != nullptr && S->w16_elems >= ((int64_t) 2 * nff + 1) * E &&
                               S->w16_elems >= (int64_t) (E + 1) * nff && deq_expert_type(Ly.gu_type) &&
                               deq_expert_type(Ly.up_type) && deq_expert_type(Ly.d_type);
        const bool deq = !Ly.exl3 && !fitq_l && (!int8_layer(Ly, g) || ink_nv_dq_on(Ly, g) || hip_deq_l);
        const auto run_blas_dq = [&](const uint8_t* blob, int a, int nrows, int r0) {
            const int64_t wgu = (int64_t) 2 * nff * E, wdn = (int64_t) E * nff;
            const int gu_rows = (int) std::min<int64_t>(kDqRows, std::max<int64_t>(1, (S->w16_elems - wgu) / E));
            const int dn_rows = (int) std::max<int64_t>(1, (S->w16_elems - wdn) / nff);
            const size_t up_off = Ly.mixed() ? Ly.gu_bytes : mmq::matrix_bytes(Ly.gu_type, nff, E);
            const int o = place(r0 + a, nrows);
            // GU rows of 2 n_ff (gate | up) as MMQ's (2 * n_ff <= n_embd: inside the expert's own OUTP rows); the
            // down's E-wide outputs then overwrite them from the expert's first row on, so its parts run last first
            // (part c0's outputs reach only the inputs of rows past it, already multiplied)
            float* GU = M.GUX != nullptr ? M.GUX : M.OUTP + (size_t) o * E;
            float* DN = M.OUTP + (size_t) o * E;   // (the down's outputs: GU's rows when it is inside OUTP)
            const auto deq16 = [&](int ty, const uint8_t* src, int64_t rows, int64_t cols, uint16_t* dst) {
                if (ty == 40)
                    strata::kernels::dequant_nvfp4_f16(src, 0, rows, cols, dst, s);
                else
                    strata::kernels::dequant_f16(ty, src, 0, rows, cols, dst, s);
            };
            deq16(Ly.gu_type, blob, nff, E, S->w16);
            deq16(Ly.up_type, blob + up_off, nff, E, S->w16 + (size_t) nff * E);
            uint16_t* X16 = S->w16 + wgu;
            for (int c0 = 0; c0 < nrows; c0 += gu_rows) {
                const int n = std::min(gu_rows, nrows - c0);
                strata::kernels::exl3::rows_f16(S->x, E, M.row_tok + r0 + a + c0, n, E, X16, s);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * nff, n, E, &one, S->w16, CUDA_R_16F, E,
                                     X16, CUDA_R_16F, E, &zero, GU + (size_t) c0 * 2 * nff, CUDA_R_32F, 2 * nff,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm dq gate/up");
            }
            if (nvl)   // (NVFP4: the expert's gate/up scale inside the activation; the down one is in the route weights)
                gb::nv_scale_rows(GU, M.ids, M.pos, T * K, r0 + a, r0 + a + nrows, 2 * nff, 2 * nff, Ly.nv_scale, s);
            gb::swiglu_rows(GU, GU, nrows, nff, g.lim_exp(il), s, 2 * nff);
            deq16(Ly.d_type, blob + Ly.down_off, E, nff, S->w16);
            uint16_t* H16 = S->w16 + wdn;
            for (int c0 = (nrows - 1) / dn_rows * dn_rows; c0 >= 0; c0 -= dn_rows) {
                const int n = std::min(dn_rows, nrows - c0);
                strata::kernels::exl3::rows_f16(GU + (size_t) c0 * 2 * nff, 2 * nff, nullptr, n, nff, H16, s);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, E, n, nff, &one, S->w16, CUDA_R_16F, nff, H16,
                                     CUDA_R_16F, nff, &zero, DN + (size_t) c0 * E, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm dq down");
            }
        };
        const auto run_set_fitq = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* hb, int r0) -> bool {
            const auto& L = Ly.fq_lay;
            float lim = g.lim_exp(il);
            if (lim <= -Glm5Geometry::kLlamaClampBase) lim = -lim - Glm5Geometry::kLlamaClampBase;
            else if (!(lim > 0.0f) || !std::isfinite(lim)) lim = 0.0f;
            const int E = (int) g.n_embd, nff = (int) g.n_ff_exp;
            for (int i = 0; i < n_exp; ++i) {
                const int cnt = hb[i + 1] - hb[i];
                if (cnt <= 0) continue;
                const uint8_t* b = wbase + (size_t) i * stride;
                strata::kernels::fitq::PromptExpert pe;
                for (int r = 0; r < 3; ++r) {
                    pe.w[r] = b + L.w_off[r];
                    pe.s[r] = reinterpret_cast<const float*>(b + L.s_off[r]);
                    pe.os[r] = L.os_bytes[r] != 0 ? reinterpret_cast<const uint32_t*>(b + L.os_off[r]) : nullptr;
                    pe.unit[r] = L.unit[r];
                }
                pe.gu_sign_in = Ly.fq_gu_sign;
                pe.dn_sign_in = Ly.fq_dn_sign;
                pe.limit = lim;
                pe.n_embd = E;
                pe.n_ff = nff;
                const int o = place(r0 + hb[i], cnt);
                if (!strata::kernels::fitq::prompt_expert(S->x, E, M.row_tok + r0 + hb[i], cnt, pe,
                                                          M.OUTP + (size_t) o * E, E, s)) {
                    std::fprintf(stderr, "glm prefill: FITQ expert %d of layer %d failed (%d rows)\n", i, il, cnt);
                    return false;
                }
            }
            return true;
        };
        std::atomic<bool> fitq_fail{false};
        const auto run_any = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                                 int r0) -> bool {
            if (Ly.fitq) return run_set_fitq(wbase, n_exp, stride, hb, r0);
            if (Ly.exl3) {
                run_set_x3(wbase, n_exp, stride, d_bounds, hb, r0);
            } else if (deq) {
                for (int i = 0; i < n_exp; ++i)
                    if (hb[i + 1] > hb[i]) run_blas_dq(wbase + (size_t) i * stride, hb[i], hb[i + 1] - hb[i], r0);
            } else {
                run_set(wbase, n_exp, stride, d_bounds, hb, r0);
            }
            return true;
        };
        if (2 * nff > E && (M.GUX == nullptr || Ly.exl3)) {   // (deepseek41: 2 x 2304 < 5120 - the packed rows still fit)
            err = "glm prefill: 2 * n_ff_exp > n_embd (the gate/up rows would not fit the set's output rows)";
            return false;
        }
        // the disk-only experts (staged last, ascending): their indices in the reader's order - inside the segment
        // predicted one layer ago, or appended now
        std::vector<int> dlist, gidx;   // staged indices of the disk experts; their reader indices
        for (size_t i = 0; i < staged.size(); ++i)
            if (staged[i].ram == nullptr) dlist.push_back((int) i);
        int seg_end = dq.n.load();
        if (pred_layer == il) {
            size_t p = 0;
            for (int k : dlist) {
                const int e = staged[(size_t) k].e;
                while (p < pred_e.size() && pred_e[p] != e) ++p;
                if (p == pred_e.size()) break;
                gidx.push_back(pred0 + (int) p);
            }
            seg_end = pred0 + (int) pred_e.size();
            if (gidx.size() != dlist.size()) {   // (cannot happen: the plan's disk set is within the prediction)
                dq.copied.store(seg_end, std::memory_order_release);   // the predicted slots are free again
                gidx.clear();
            }
        }
        if (gidx.size() != dlist.size()) {
            for (int k : dlist) gidx.push_back(dq.push(il, staged[(size_t) k].e));
            seg_end = dq.n.load();
        }
        pred_layer = -1;
        if (pred_t > 0 && T >= pred_t && il_next < l1_ && F->L[(size_t) il_next].moe) {
            pred_e = disk_only(il_next);
            pred0 = dq.n.load();
            for (int e : pred_e) dq.push(il_next, e);
            pred_layer = il_next;
        }
        // the resident experts: the lightly routed ones through the light kernels, the rest in one MMQ product over
        // the layer's whole pool partition (the light ones empty there), while the copy stream stages
        if (n_light > 0) {
            const int o = place(rows_mmq, rows_res - rows_mmq);   // (light rows: at most kLightMax * kLightRows <= W)
            const bool lk = xact ? gf::rows_experts_exact(Ly.gu_type, Ly.d_type, P.base, P.stride, Ly.down_off,
                                                          M.bounds + kLightOff, n_light, M.row_tok, S->x, T, E, nff,
                                                          g.lim_exp(il), rows_mmq, rows_res, M.Xq, M.Hq,
                                                          M.OUTP + (size_t) (o - rows_mmq) * E, E, s, S->xl_ptrs_d)
                                 : gf::rows_experts(Ly.gu_type, Ly.d_type, P.base, P.stride, Ly.down_off,
                                                    M.bounds + kLightOff, n_light, M.row_tok, S->x, T, E, nff,
                                                    g.lim_exp(il), rows_mmq, rows_res, M.Xq, M.Hq,
                                                    M.OUTP + (size_t) (o - rows_mmq) * E, E, s);
            if (!lk) {
                err = "glm prefill: the light expert kernels refused the layer's types";
                return false;
            }
        }
        S->mark("moe_light", s);
        // STRATA_GLM_PREFILL_LIGHT_CHECK=1 (debug): the light rows again through MMQ, compared row by row
        // (it reads the light rows where they were before the output window: only before any other set ran)
        static const bool light_check = getenv("STRATA_GLM_PREFILL_LIGHT_CHECK") != nullptr;
        if (light_check && n_light > 0 && wb == rows_mmq) {
            const int nl_rows = rows_res - rows_mmq;
            std::vector<float> A((size_t) nl_rows * E), B((size_t) nl_rows * E);
            cudaStreamSynchronize(s);
            cudaMemcpy(A.data(), M.OUTP, A.size() * sizeof(float), cudaMemcpyDeviceToHost);
            int* hb = S->h_bounds + 4096;
            int nbc = 0, max_l = 0, li = 0;
            hb[nbc++] = 0;
            for (int sl = 0; sl < P.n_main; ++sl) {
                int add = 0;
                if (li < n_light && h_light[3 * li] == sl) {
                    add = h_light[3 * li + 2];
                    max_l = std::max(max_l, add);
                    ++li;
                }
                hb[nbc] = hb[nbc - 1] + add;
                ++nbc;
            }
            cudaMemcpy(M.bounds + 4096, hb, (size_t) nbc * sizeof(int), cudaMemcpyHostToDevice);
            w_lo = w_hi = 0;   // (the light rows are re-run over the same window rows: not added twice)
            run_set(P.base, P.n_main, P.stride, M.bounds + 4096, hb, rows_mmq);
            cudaStreamSynchronize(s);
            cudaMemcpy(B.data(), M.OUTP, B.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double num = 0, den = 0, worst = 0;
            for (int r = 0; r < nl_rows; ++r) {
                double rn = 0, rd = 0;
                for (int j = 0; j < E; ++j) {
                    const double dlt = (double) A[(size_t) r * E + j] - B[(size_t) r * E + j];
                    rn += dlt * dlt;
                    rd += (double) B[(size_t) r * E + j] * B[(size_t) r * E + j];
                }
                num += rn;
                den += rd;
                worst = std::max(worst, std::sqrt(rn / std::max(1e-30, rd)));
            }
            std::fprintf(stderr, "glm prefill light check layer %d: %d experts, %d rows, rel L2 %.3e, worst row %.3e\n", il,
                         n_light, nl_rows, std::sqrt(num / std::max(1e-30, den)), worst);
        }
        if (!run_any(P.base, P.n_main, P.stride, M.bounds + b_res, S->h_bounds + b_res, 0)) return false;
        if (!seeds.empty()) cudaEventRecord(S->ev_resdone, s);   // (the seed's victims may go now)
        (void) max_res;
        S->rows_resident += (uint64_t) rows_res;
        S->mark("moe_resident", s);
        if (S->pre_layer == il) {
            if (rows_pre > 0) {
                // in pieces of kPreEv experts as their copies land (STRATA_GLM_PRESTAGE_PIECES=0: after the last)
                static const bool pieces = [] { const char* v = getenv("STRATA_GLM_PRESTAGE_PIECES"); return v == nullptr || std::atoi(v) != 0; }();
                const int npre = (int) S->pre_e.size();
                if (pieces) {
                    // nemochonk: the pieces whose copies have landed already run as one set (small sets leave the GPU's
                    // tiles idle); STRATA_GLM_PRESTAGE_PIECES=1 or STRATA_DETERMINISTIC: always piece by piece
                    static const bool join = getenv("STRATA_GLM_PRESTAGE_PIECES") == nullptr &&
                                             !strata::core::env_on("STRATA_DETERMINISTIC");
                    const int n_pc = (npre + PrefillState::kPreEv - 1) / PrefillState::kPreEv;
                    for (int k = 0; k < n_pc;) {
                        int k1 = k + 1;
                        if (g.nc && !g.nh && join)
                            for (int q = n_pc; q > k + 1 && k1 == k + 1; --q)   // (the copies land in order: the last one landed)
                                if (cudaEventQuery(S->ev_pdone[(size_t) q - 1]) == cudaSuccess) k1 = q;
                        const int k0 = k * PrefillState::kPreEv, cnt = std::min(k1 * PrefillState::kPreEv, npre) - k0;
                        cudaStreamWaitEvent(s, S->ev_pdone[(size_t) k1 - 1], 0);
                        if (!run_any(S->pbuf + (size_t) k0 * P.stride, cnt, P.stride, M.bounds + b_pre + k0,
                                     S->h_bounds + b_pre + k0, rows_res))
                            return false;
                        k = k1;
                    }
                } else {
                    cudaStreamWaitEvent(s, S->ev_pready, 0);
                    if (!run_any(S->pbuf, npre, P.stride, M.bounds + b_pre, S->h_bounds + b_pre, rows_res)) return false;
                }
                S->pre_rows += (uint64_t) rows_pre;
            }
            if (!pidx.empty()) {   // the seed's pbuf experts (the next layer's prestage waits for ev_seedp too)
                seed_over(pidx, psrc.data());
                cudaEventRecord(S->ev_seedp, S->seed_s);
            }
            cudaEventRecord(S->ev_pfree, s);   // (the next layer's prestage overwrites pbuf after this)
            S->pre_layer = -1;
            S->mark("moe_prestaged", s);
        }
        int dk = 0;   // the next disk expert (index into dlist / gidx)
        int n_staged_pcie = 0;   // (the split's balance: the copy stream's time when the host computes experts too)
        for (const auto& st : staged) n_staged_pcie += st.dev ? 0 : 1;
        // THE DISK GROUPS BEHIND THE HOST: a layer with CPU experts whose next group waits for a disk read leaves that
        // group and the ones after it to the feeder thread (below), which issues them as their experts land - the host
        // starts its experts at once instead of after the layer's disk reads (16 GB VRAM, a 4K prompt: up to 160 ms a
        // layer).  The same copies and products in the same order on the same streams.  STRATA_GLM_PREFILL_DISK_DEFER=0:
        // the host waits for them as before
        static const bool disk_defer = [] {
            const char* v = getenv("STRATA_GLM_PREFILL_DISK_DEFER");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const auto group_landed = [&](size_t gi) {   // (group gi's disk experts all landed; dk: its first)
            const Group& gr = groups[gi];
            int need = -1, d = dk;
            for (int j = 0; j < gr.n; ++j)
                if (staged[(size_t) gr.first + j].ram == nullptr) need = gidx[(size_t) d++];
            return need < 0 || dq.landed.load(std::memory_order_acquire) > need;
        };
        // the groups from g0 on; may_defer: stop at the first whose disk experts have not all landed (returned)
        const auto run_groups = [&](size_t g0, bool may_defer, bool deferred) {
            for (size_t gi = g0; gi < groups.size(); ++gi) {
                if (may_defer && !group_landed(gi)) return gi;
                const Group& gr = groups[gi];
                const int b = (int) (gi % PrefillState::NG);
                // group buffer b starts at b x GE slots of the largest stride (gstride), whatever this layer's: at
                // the layer's own stride a larger-stride layer's buffer 0 reached into the layer before's buffers 1-2,
                // and its copies waited only for buffer 0's events - they overwrote experts the seed's copies (and
                // that layer's products) had still to read (mixed-type V4 0731 files: VRAM experts with garbage,
                // "invalid expert ID or non-finite score" a few tokens on)
                uint8_t* gdst = S->gbuf + (size_t) b * PrefillState::GE * std::max(S->gstride, P.stride);
                cudaStreamWaitEvent(F->copy, S->ev_free[b], 0);
                if (S->seed_s != nullptr) cudaStreamWaitEvent(F->copy, S->ev_seed[b], 0);   // (the seed's copies out)
                for (int j = 0; j < gr.n; ++j) {
                    const Staged& st = staged[(size_t) gr.first + j];
                    const uint8_t* src = st.ram;
                    if (src == nullptr) {
                        const int gi2 = gidx[(size_t) dk];
                        // every index below this one was copied (its event recorded) or predicted and never routed:
                        // released, so the reader can get to this one however far the prediction's gaps put it
                        if (dq.copied.load() < gi2) dq.copied.store(gi2, std::memory_order_release);
                        if (dq.landed.load(std::memory_order_acquire) <= gi2) {
                            const auto td = std::chrono::steady_clock::now();
                            // (the feeder thread - the host's experts run meanwhile: it sleeps between looks
                            // instead of spinning a core away from them, which slowed the CPU lane's rows ~30%)
                            while (dq.landed.load(std::memory_order_acquire) <= gi2) {
                                if (may_defer || !deferred) glmfast::cpu_relax();
                                else std::this_thread::sleep_for(std::chrono::microseconds(20));
                            }
                            S->ms_disk += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
                        }
                        src = S->gpin + (size_t) (gi2 % KL) * S->gstride;
                        ++dk;
                    }
                    cudaMemcpyAsync(gdst + (size_t) j * P.stride, src, Ly.blob,
                                    st.dev ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, F->copy);
                    if (st.ram == nullptr) {   // its landing slot is free once this copy ran
                        cudaEventRecord(S->ev_land[gidx[(size_t) dk - 1] % KL], F->copy);
                        dq.copied.store(gidx[(size_t) dk - 1] + 1, std::memory_order_release);
                    }
                    S->staged_ram += st.ram != nullptr && !st.dev;
                    S->staged_vram += st.dev;
                }
                cudaEventRecord(S->ev_ready[b], F->copy);
                if (!seeds.empty()) {   // the seed's experts of this group (staged indices gr.first ..)
                    std::vector<int> gidx_s;
                    std::vector<const uint8_t*> gsrc;
                    for (size_t q = 0; q < seeds.size(); ++q)
                        if (seeds[q].src >= gr.first && seeds[q].src < gr.first + gr.n) {
                            gidx_s.push_back((int) q);
                            gsrc.push_back(gdst + (size_t) (seeds[q].src - gr.first) * P.stride);
                        }
                    if (!gidx_s.empty()) {
                        seed_down(gidx_s, S->ev_ready[b]);
                        seed_over(gidx_s, gsrc.data());
                        cudaEventRecord(S->ev_seed[b], S->seed_s);
                    }
                }
                cudaStreamWaitEvent(s, S->ev_ready[b], 0);
                if (!run_any(gdst, gr.n, P.stride, M.bounds + gr.b_off, S->h_bounds + gr.b_off, gr.r0)) {
                    fitq_fail.store(true);
                    return groups.size();
                }
                cudaEventRecord(S->ev_free[b], s);
                S->rows_staged += (uint64_t) gr.nrows;
            }
            return groups.size();
        };
        const auto groups_end = [&] {
            dq.copied.store(std::max(dq.copied.load(), seg_end), std::memory_order_release);   // predicted, never routed
            S->staged_disk += dlist.size();
            if (cpu_nrows > 0) cudaEventRecord(S->ev_c1, F->copy);
            if (S->trace) {
                auto& t = S->tr[(size_t) il];
                cudaEventRecord(t.c1, F->copy);
                t.grp = n_staged_pcie;
                t.ncpu = (int) cpu_set.size();
                t.crows = cpu_nrows;
                t.dl = t.dcpu = 0.0;
            }
        };
        const size_t g_def = run_groups(0, disk_defer && cpu_nrows > 0 && !dlist.empty(), false);
        if (fitq_fail.load()) return false;
        if (g_def == groups.size()) groups_end();
        // the next MoE layer's prestage: its copies run once this layer's are done - during the next mixer.  With
        // CPU experts it is queued after their outputs' upload, on the same stream: an upload on a stream of its own
        // waited out the whole prestage (one copy engine a direction), and the combine with it
        if (cpu_nrows == 0) prestage(next_moe(il_next));
        // THE EARLY PRESTAGE: while the host computes its experts, a feeder thread waits for the staged copies to end
        // (ev_c1) and then feeds the next MoE layer's prestage copies kFeed at a time, each once the one before landed -
        // so the link moves the next layer's experts instead of idling until the host is done, and the host's outputs
        // queue behind at most a piece.  The same experts in the same slots as the prestage after the uploads (which
        // issues the rest): only when their copies run changes.  STRATA_GLM_PRESTAGE_EARLY=0: after the uploads only
        static const bool pre_early = [] {
            const char* v = getenv("STRATA_GLM_PRESTAGE_EARLY");
            return v == nullptr || std::atoi(v) != 0;
        }();
        PrePlan fplan;
        std::atomic<bool> fstop{false};
        std::thread feeder;
        const auto feed_stop = [&] {
            fstop.store(true, std::memory_order_release);
            if (feeder.joinable()) feeder.join();
        };
        struct FeedJoin {
            const std::function<void()> f;
            ~FeedJoin() { f(); }
        } feed_join{feed_stop};   // (an error return below: the feeder stops before the plan it fills goes)
        const bool feed = cpu_nrows > 0 && pre_early && S->pbuf != nullptr && S->ev_feed != nullptr;
        if (feed || g_def < groups.size()) {
            const int nx = next_moe(il_next);
            feeder = std::thread([&, nx, feed, g_def] {
                cudaSetDevice(dev_);
                if (g_def < groups.size()) {   // the disk groups first, whatever fstop says (the combine needs them)
                    run_groups(g_def, false, true);
                    groups_end();
                }
                if (!feed) return;
                for (;;) {   // the staged copies' end
                    if (fstop.load(std::memory_order_acquire)) return;
                    const cudaError_t q = cudaEventQuery(S->ev_c1);
                    if (q == cudaSuccess) break;
                    if (q != cudaErrorNotReady) return;
                    std::this_thread::sleep_for(std::chrono::microseconds(30));
                }
                pre_plan(nx, fplan);
                while (fplan.n > 0 && fplan.issued < fplan.n && !fstop.load(std::memory_order_acquire)) {
                    pre_issue(fplan, std::min(fplan.n, fplan.issued + PrefillState::kFeed));
                    cudaEventRecord(S->ev_feed, F->copy);
                    while (!fstop.load(std::memory_order_acquire) && cudaEventQuery(S->ev_feed) == cudaErrorNotReady)
                        std::this_thread::sleep_for(std::chrono::microseconds(20));
                }
            });
        }
        if (cpu_nrows > 0) {
            namespace kc = strata::kernels::cpu;
            const auto tc = std::chrono::steady_clock::now();
            const auto& nf = F->cpu_fmt[(size_t) il];
            constexpr size_t kA = kc::kNativeActBytes;
            // (an h quant's bytes: the lane's - nemochonk's n_ff 4096 is past kNativeHBytes, FastState::cpu_hb)
            // the experts' width (in and out): n_embd, nemochonk's latent - its rows sit at n_embd's stride all the same
            const int XEc = g.nc ? g.exp_dim() : E;
            // nemochonk's host rows in the token path's arithmetic (the default, STRATA_NC_PREFILL_CPU=2; lane_q81: q8_1
            // activations, the device kernels' integer and float steps); 1: ggml-cpu's dots (native_expert)
            static const int nc_cpu_mode = [] { const char* v = getenv("STRATA_NC_PREFILL_CPU"); return v ? std::atoi(v) : 2; }();
            const bool ncq = g.nc && nc_cpu_mode != 1 && kc::lane_q81_fast(nf.gu_type) && (Ly.dn_col || kc::lane_q81_fast(nf.d_type)) &&
                             kc::lane_q81_act_bytes(XEc) <= kA;
            const size_t kH = std::max<size_t>(std::max<size_t>(kc::kNativeHBytes, F->cpu_hb),
                                               ncq ? (kc::lane_q81_act_bytes(nff) + 63) & ~(size_t) 63 : 0);
            constexpr int kGu = 32, kDn = 64;
            if (S->c_act.size() < (size_t) cpu_nrows * kA) S->c_act.resize((size_t) cpu_nrows * kA);
            if (S->c_hq.size() < (size_t) cpu_nrows * kH) S->c_hq.resize((size_t) cpu_nrows * kH);
            if (S->c_ff.size() < (size_t) cpu_nrows * nff) S->c_ff.resize((size_t) cpu_nrows * nff);
            if (!glmfast::cuda_ok(cudaEventSynchronize(S->ev_xd), "glm prompt CPU rows", err)) return false;
            const int ncx = (int) cpu_set.size();
            std::vector<int> r_of((size_t) ncx);   // each expert's first row in the CPU segment
            for (int j = 0; j < ncx; ++j) r_of[(size_t) j] = S->h_base[cpu_set[(size_t) j].e] - cpu_r0;
            const auto up = [&](int ra, int rb) {
                if (rb == cpu_nrows) feed_stop();   // (the last upload: no piece after it)
                if (rb > ra)
                    cudaMemcpyAsync(M.OUTPc + (size_t) ra * E, S->out_h + (size_t) ra * E,
                                    (size_t) (rb - ra) * E * sizeof(float), cudaMemcpyHostToDevice, F->copy);
            };
            // the iGPU first: the whole set in one call, the outputs straight into out_h
            bool on_igpu = false;
            if (igpu_lane(il) && !xact) {
                std::vector<const void*> bl((size_t) ncx);
                std::vector<int> nr((size_t) ncx);
                for (int j = 0; j < ncx; ++j) {
                    bl[(size_t) j] = cpu_set[(size_t) j].ram;
                    nr[(size_t) j] = S->h_counts[cpu_set[(size_t) j].e];
                }
                // (gathered: x row r is out_h row r, read before the outputs overwrite it)
                const int rc = S->x_gathered
                    ? F->igpu_rows(Ly.gu_type, Ly.d_type, E, nff, Ly.down_off, g.lim_exp(il), ncx, bl.data(), r_of.data(),
                                   nr.data(), S->id_h, S->out_h, cpu_nrows, 0, cpu_nrows, S->out_h, E)
                    : F->igpu_rows(Ly.gu_type, Ly.d_type, E, nff, Ly.down_off, g.lim_exp(il), ncx, bl.data(), r_of.data(),
                                   nr.data(), S->rt_h, S->x_h, T, 0, cpu_nrows, S->out_h, E);
                if (rc == 0) {
                    on_igpu = true;
                    S->ig_experts += (uint64_t) ncx;
                    S->ig_rows += (uint64_t) cpu_nrows;
                    up(0, cpu_nrows);
                } else if (rc < 0) {
                    std::fprintf(stderr, "glm prefill: the iGPU failed on the prompt's experts - the CPU threads compute\n");
                    F->igpu_rows = nullptr;
                }
            }
            if (!on_igpu && (xact || ncq)) {
                // the exact prompt's CPU share: the decode lane's rows (lane_q81), an expert's rows as columns
                F->cpu_pool->run(cpu_nrows, [&](int r) {
                    const float* xr = S->x_gathered ? S->out_h + (size_t) r * E : S->x_h + (size_t) S->rt_h[r] * E;
                    kc::lane_q81_quant(xr, XEc, S->c_act.data() + (size_t) r * kA);
                });
                F->cpu_pool->run(ncx * (nff / kGu), [&](int job) {
                    const int j = job % ncx, r0 = (job / ncx) * kGu, b = r_of[(size_t) j];
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    const uint8_t* blob = cpu_set[(size_t) j].ram;
                    thread_local std::vector<const void*> a;
                    thread_local std::vector<float*> o;
                    a.resize((size_t) cnt);
                    o.resize((size_t) cnt);
                    for (int t = 0; t < cnt; ++t) {
                        a[(size_t) t] = S->c_act.data() + (size_t) (b + t) * kA;
                        o[(size_t) t] = S->c_ff.data() + (size_t) (b + t) * nff;
                    }
                    // (lane_q81's vector rows take 64 tokens a call)
                    for (int t0 = 0; t0 < cnt; t0 += 64)
                        kc::lane_q81_gu_rows(nf.gu_type, nf.gu_type, blob, nf.gu_row, blob + Ly.gu_bytes, nf.gu_row, XEc,
                                             a.data() + t0, std::min(64, cnt - t0), o.data() + t0, r0, r0 + kGu,
                                             g.lim_exp(il), 1.0f);
                });
                F->cpu_pool->run(cpu_nrows, [&](int r) {
                    kc::lane_q81_quant(S->c_ff.data() + (size_t) r * nff, nff, S->c_hq.data() + (size_t) r * kH);
                });
                F->cpu_pool->run(ncx * (XEc / kDn), [&](int job) {
                    const int j = job % ncx, r0 = (job / ncx) * kDn, b = r_of[(size_t) j];
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    thread_local std::vector<const void*> h;
                    thread_local std::vector<float*> o;
                    h.resize((size_t) cnt);
                    o.resize((size_t) cnt);
                    for (int t = 0; t < cnt; ++t) {
                        h[(size_t) t] = S->c_hq.data() + (size_t) (b + t) * kH;
                        o[(size_t) t] = S->out_h + (size_t) (b + t) * E;
                    }
                    if (Ly.dn_col)
                        kc::fp4_colmajor_rows(cpu_set[(size_t) j].ram + Ly.down_off, XEc, (int) nff, h.data(), cnt, o.data(), r0, r0 + kDn);
                    else for (int t0 = 0; t0 < cnt; t0 += 64)
                        kc::lane_q81_rows(nf.d_type, cpu_set[(size_t) j].ram + Ly.down_off, nf.d_row, nff, h.data() + t0,
                                          std::min(64, cnt - t0), o.data() + t0, r0, r0 + kDn);
                });
                up(0, cpu_nrows);
            } else if (!on_igpu) {
                if (S->x_q8k && !S->x_gathered) {
                    // (x came down as Q8_K: a row's activation is its token's blocks - the bytes native_quant_act makes)
                    const size_t ab = nf.act_bytes;
                    F->cpu_pool->run(cpu_nrows, [&](int r) {
                        std::memcpy(S->c_act.data() + (size_t) r * kA, (const uint8_t*) S->x_h + (size_t) S->rt_h[r] * ab, ab);
                    });
                    if (!S->xq_chk.empty()) {   // STRATA_GLM_PREFILL_XQ_CHECK=1: the CPU's quantizer on the floats
                        std::vector<uint8_t> ref(ab);
                        for (int r = 0; r < cpu_nrows; ++r) {
                            kc::native_quant_act(nf, S->xq_chk.data() + (size_t) S->rt_h[r] * E, ref.data());
                            const uint8_t* got = S->c_act.data() + (size_t) r * kA;
                            bool bad = false;
                            for (size_t b = 0; b < ab && !bad; b += 292) {
                                float d;
                                std::memcpy(&d, ref.data() + b, 4);
                                // (an all-zero block: ggml leaves its bsums unwritten - only d and qs are compared)
                                bad = std::memcmp(ref.data() + b, got + b, d == 0.0f ? 260 : 292) != 0;
                            }
                            ++S->xq_rows;
                            if (bad) ++S->xq_bad;
                        }
                    }
                } else {
                F->cpu_pool->run(cpu_nrows, [&](int r) {
                    const float* xr = S->x_gathered ? S->out_h + (size_t) r * E : S->x_h + (size_t) S->rt_h[r] * E;
                    kc::native_quant_act(nf, xr, S->c_act.data() + (size_t) r * kA);
                });
                }
                // experts with enough rows take the multi-row AVX-512 kernel (a weight row unpacked once for all of them,
                // ~2x ggml's per-pair dots from 8 rows on - kq_avx512.hpp); their activations packed once each
                static const bool kq_on = [] {
                    const char* v = getenv("STRATA_GLM_KQ");
                    return kc::kq_avx512_ok() && (v == nullptr || std::atoi(v) != 0);
                }();
                const auto kq_use = [&](int type, int act_type, int cnt) {
                    // (nemochonk: [up | down] with ReLU^2 - only native_gu_rows_split knows that form)
                    return kq_on && !g.nc && kc::kq_type_ok(type) && act_type == 15 /* Q8_K */ && cnt >= (type == 11 ? 8 : 12);
                };
                // the i-quant rows (IQ2_XXS/XS/S, IQ3_XXS/S) of an expert with 2+ rows: the AVX-512 multi-token kernel
                // (iq_avx512.cpp, a weight block decoded once for 4 tokens) - DeepSeek V4's IQ2_XS gate/up and IQ3_XXS
                // down on a Ryzen AI Max+ 395, one thread: 1.2 ms a token through an expert by ggml's dots, 0.52 from 4
                // tokens on.  STRATA_GLM_PREFILL_IQ512=0: ggml's (A/B)
                static const bool iq_on = [] {
                    const char* v = getenv("STRATA_GLM_PREFILL_IQ512");
                    return kc::cpu_avx512_ok() && (v == nullptr || std::atoi(v) != 0);
                }();
                const auto iq_use = [&](int type, int act_type, int cnt) {
                    return iq_on && !g.nc && kc::iq512_supported(type) && act_type == 15 /* Q8_K */ && cnt >= 2;
                };
                std::vector<size_t> off_a((size_t) ncx, SIZE_MAX), off_h((size_t) ncx, SIZE_MAX);
                size_t pack_a = 0, pack_h = 0;
                for (int j = 0; j < ncx; ++j) {
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    if (kq_use(nf.gu_type, nf.gu_act, cnt) && kq_use(nf.up_type, nf.gu_act, cnt)) {   // (both roles)
                        off_a[(size_t) j] = pack_a;
                        pack_a += (kc::kq_act_bytes(cnt, E) + 63) & ~(size_t) 63;
                    }
                    if (kq_use(nf.d_type, nf.d_act, cnt)) {
                        off_h[(size_t) j] = pack_h;
                        pack_h += (kc::kq_act_bytes(cnt, nff) + 63) & ~(size_t) 63;
                    }
                }
                if (S->c_pack.size() < pack_a + pack_h + 64) S->c_pack.resize(pack_a + pack_h + 64);
                uint8_t* pk = (uint8_t*) (((uintptr_t) S->c_pack.data() + 63) & ~(uintptr_t) 63);
                uint8_t* pk_h = pk + pack_a;
                const auto pack = [&](bool gu) {
                    F->cpu_pool->run(ncx, [&](int j) {
                        const size_t off = gu ? off_a[(size_t) j] : off_h[(size_t) j];
                        if (off == SIZE_MAX) return;
                        const int cnt = S->h_counts[cpu_set[(size_t) j].e], b = r_of[(size_t) j];
                        thread_local std::vector<const void*> a;
                        a.resize((size_t) cnt);
                        for (int t = 0; t < cnt; ++t)
                            a[(size_t) t] = gu ? (const void*) (S->c_act.data() + (size_t) (b + t) * kA)
                                               : (const void*) (S->c_hq.data() + (size_t) (b + t) * kH);
                        kc::kq_pack_act(a.data(), cnt, gu ? E : nff, (gu ? pk : pk_h) + off);
                    });
                };
                if (pack_a > 0) pack(true);
                F->cpu_pool->run(ncx * (nff / kGu), [&](int job) {
                    const int j = job % ncx, r0 = (job / ncx) * kGu, b = r_of[(size_t) j];
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    const uint8_t* blob = cpu_set[(size_t) j].ram;
                    if (off_a[(size_t) j] != SIZE_MAX) {
                        // gate and up rows [r0, r0 + kGu) for every row of the expert, then the clamped swiglu
                        thread_local std::vector<float> gu_t;
                        thread_local std::vector<float*> go, uo;
                        gu_t.resize((size_t) 2 * cnt * kGu);
                        go.resize((size_t) cnt);
                        uo.resize((size_t) cnt);
                        for (int t = 0; t < cnt; ++t) {
                            go[(size_t) t] = gu_t.data() + (size_t) t * kGu;
                            uo[(size_t) t] = gu_t.data() + (size_t) (cnt + t) * kGu;
                        }
                        const void* pa = pk + off_a[(size_t) j];
                        kc::kq_rows_packed(nf.gu_type, blob + (size_t) r0 * nf.gu_row, nf.gu_row, E, pa, cnt, go.data(), 0,
                                           kGu);
                        kc::kq_rows_packed(nf.up_type, blob + Ly.gu_bytes + (size_t) r0 * nf.up_row, nf.up_row, E, pa,
                                           cnt, uo.data(), 0, kGu);
                        const float lim = g.lim_exp(il);
                        for (int t = 0; t < cnt; ++t) {
                            float* ff = S->c_ff.data() + (size_t) (b + t) * nff + r0;
                            for (int r = 0; r < kGu; ++r) {
                                if (lim <= -Glm5Geometry::kLlamaClampBase) {   // (Ling: the llama.cpp form)
                                    const float l = -lim - Glm5Geometry::kLlamaClampBase, gv = go[(size_t) t][r];
                                    ff[r] = std::fmin(gv / (1.f + std::exp(-gv)), l) *
                                            std::fmin(std::fmax(uo[(size_t) t][r], -l), l);
                                    continue;
                                }
                                if (lim < 0.0f) {   // (Inkling's SITU)
                                    ff[r] = neg_host(lim, go[(size_t) t][r], uo[(size_t) t][r]);
                                    continue;
                                }
                                const float gg = std::fmin(go[(size_t) t][r], lim);
                                const float uu = std::fmin(std::fmax(uo[(size_t) t][r], -lim), lim);
                                ff[r] = (gg / (1.f + std::exp(-gg))) * uu;
                            }
                        }
                        return;
                    }
                    thread_local std::vector<const void*> a;
                    thread_local std::vector<float*> o;
                    a.resize((size_t) cnt);
                    o.resize((size_t) cnt);
                    for (int t = 0; t < cnt; ++t) {
                        a[(size_t) t] = S->c_act.data() + (size_t) (b + t) * kA;
                        o[(size_t) t] = S->c_ff.data() + (size_t) (b + t) * nff;
                    }
                    if (iq_use(nf.gu_type, nf.gu_act, cnt) && iq_use(nf.up_type, nf.gu_act, cnt)) {
                        // gate and up rows [r0, r0 + kGu) for every token of the expert, then the clamped swiglu
                        thread_local std::vector<float> gu_t;
                        thread_local std::vector<float*> go, uo;
                        gu_t.resize((size_t) 2 * cnt * kGu);
                        go.resize((size_t) cnt);
                        uo.resize((size_t) cnt);
                        for (int t = 0; t < cnt; ++t) {
                            go[(size_t) t] = gu_t.data() + (size_t) t * kGu;
                            uo[(size_t) t] = gu_t.data() + (size_t) (cnt + t) * kGu;
                        }
                        kc::iq512_rows(nf.gu_type, blob + (size_t) r0 * nf.gu_row, nf.gu_row, E, a.data(), cnt, go.data(),
                                       0, kGu);
                        kc::iq512_rows(nf.up_type, blob + Ly.gu_bytes + (size_t) r0 * nf.up_row, nf.up_row, E, a.data(),
                                       cnt, uo.data(), 0, kGu);
                        const float lim = g.lim_exp(il);
                        const bool clamp = lim != std::numeric_limits<float>::infinity();
                        for (int t = 0; t < cnt; ++t)
                            for (int r = 0; r < kGu; ++r) {
                                float gg = go[(size_t) t][r], uu = uo[(size_t) t][r];
                                if (lim <= -Glm5Geometry::kLlamaClampBase) {   // (Ling: the llama.cpp form)
                                    const float l = -lim - Glm5Geometry::kLlamaClampBase;
                                    o[(size_t) t][r0 + r] = std::fmin(gg / (1.f + std::exp(-gg)), l) *
                                                            std::fmin(std::fmax(uu, -l), l);
                                    continue;
                                }
                                if (lim < 0.0f) {   // (Inkling's SITU)
                                    o[(size_t) t][r0 + r] = neg_host(lim, gg, uu);
                                    continue;
                                }
                                if (clamp) {
                                    gg = std::fmin(gg, lim);
                                    uu = std::fmin(std::fmax(uu, -lim), lim);
                                }
                                o[(size_t) t][r0 + r] = (gg / (1.f + std::exp(-gg))) * uu;
                            }
                        return;
                    }
                    kc::native_gu_rows_split(nf, blob, blob + Ly.gu_bytes, a.data(), cnt, o.data(), r0, r0 + kGu,
                                             g.lim_exp(il));
                });
                F->cpu_pool->run(cpu_nrows, [&](int r) {
                    kc::native_quant_h(nf, S->c_ff.data() + (size_t) r * nff, S->c_hq.data() + (size_t) r * kH);
                });
                if (pack_h > 0) pack(false);
                // the down rows in two parts: the first part's outputs (about two thirds of the rows) go up on the copy
                // stream while the second part computes
                int j_split = ncx;
                for (int j = 0; j < ncx; ++j)
                    if (r_of[(size_t) j] >= cpu_nrows * 2 / 3) {
                        j_split = j;
                        break;
                    }
                const auto down = [&](int j0, int j1) {
                  const int nj = j1 - j0;
                  if (nj <= 0) return;
                  F->cpu_pool->run(nj * (XEc / kDn), [&](int job) {
                    const int j = j0 + job % nj, r0 = (job / nj) * kDn, b = r_of[(size_t) j];
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    thread_local std::vector<const void*> h;
                    thread_local std::vector<float*> o;
                    h.resize((size_t) cnt);
                    o.resize((size_t) cnt);
                    const uint8_t* down = cpu_set[(size_t) j].ram + Ly.down_off;
                    if (off_h[(size_t) j] != SIZE_MAX) {
                        for (int t = 0; t < cnt; ++t) o[(size_t) t] = S->out_h + (size_t) (b + t) * E + r0;
                        kc::kq_rows_packed(nf.d_type, down + (size_t) r0 * nf.d_row, nf.d_row, nff, pk_h + off_h[(size_t) j],
                                           cnt, o.data(), 0, kDn);
                        return;
                    }
                    for (int t = 0; t < cnt; ++t) {
                        h[(size_t) t] = S->c_hq.data() + (size_t) (b + t) * kH;
                        o[(size_t) t] = S->out_h + (size_t) (b + t) * E;
                    }
                    if (iq_use(nf.d_type, nf.d_act, cnt)) {   // (out[t][r] for r in [r0, r0 + kDn), as the split's)
                        kc::iq512_rows(nf.d_type, down, nf.d_row, nff, h.data(), cnt, o.data(), r0, r0 + kDn);
                        return;
                    }
                    kc::native_down_rows_split(nf, down, h.data(), cnt, o.data(), r0, r0 + kDn);
                  });
                };
                const int r_split = j_split < ncx ? r_of[(size_t) j_split] : cpu_nrows;
                down(0, j_split);
                up(0, r_split);
                down(j_split, ncx);
                up(r_split, cpu_nrows);
            }
            feed_stop();
            cudaEventRecord(S->ev_out, F->copy);
            cudaStreamWaitEvent(s, S->ev_out, 0);   // (the combine reads them; the next layer's x overwrites x after)
            // (the host's time, from the plan and from its experts' start, before any wait on the copies below)
            const auto th = std::chrono::steady_clock::now();
            const double dt = std::chrono::duration<double, std::milli>(th - tc).count();
            const double dl_host = std::chrono::duration<double, std::milli>(th - tp).count();
            // the prestage count: the copy stream idle before the plan (the copies landed early) -> as many more as
            // that time moves; every other expert on the CPU and it still done before the copies -> fewer by the
            // difference; else (the plan balanced the two) the same
            // (not the chunk's first MoE layer: its copies had the dense layers before it too).  Measured before the next
            // layer's prestage is queued: it records the same events (ev_pstart, ev_pready) again, and read after it
            // they were not ready - the count stayed at the buffer's cap whatever the lanes did
            if (pre_n > 0 && il != next_moe(l0_)) {
                const double dl = dl_host;
                cudaEventSynchronize(S->ev_c1);
                float landed = 0.0f, pc = 0.0f, pt = 0.0f;
                if (cudaEventElapsedTime(&landed, S->ev_c0, S->ev_pready) == cudaSuccess &&
                    cudaEventElapsedTime(&pc, S->ev_c0, S->ev_c1) == cudaSuccess &&
                    cudaEventElapsedTime(&pt, S->ev_pstart, S->ev_pready) == cudaSuccess) {
                    // (the copies ran back to back from ev_pstart: all of them, or an early prestage's rest)
                    const double cm = S->pre_tail >= 4 ? pt / S->pre_tail : 0.0;
                    if (cm > 0.2 && cm < 20.0) S->copy_ms = S->copy_ms > 0.0 ? 0.8 * S->copy_ms + 0.2 * cm : cm;
                    const double pm = S->copy_ms > 0.0 ? S->copy_ms : 1.6;
                    double nn = pre_n;
                    if (landed < -3.0f) nn = pre_n + 0.8 * (-landed) / pm;
                    else if (dl + 5.0 < pc) nn = pre_n - 0.8 * (pc - dl) / pm;
                    double& r = S->pre_rate[Ly.recr ? 0 : 1];
                    r = r > 0.0 ? 0.5 * r + 0.5 * nn / T : nn / T;
                }
            }
            prestage_rest(fplan, next_moe(il_next));
            S->cpu_experts += (uint64_t) ncx;
            S->cpu_rows += (uint64_t) cpu_nrows;
            S->ms_cpu += dt;
            if (S->trace) {
                S->tr[(size_t) il].dcpu = dt;
                S->tr[(size_t) il].dl = dl_host;
            }
            if (cpu_nrows >= 64 && on_igpu)   // (a layer with a few rows says little about the per-row cost)
                S->row_ms_ig = 0.5 * S->row_ms_ig +
                               0.5 * std::max(0.002, (dt - (double) ncx * S->fix_ms_ig) / (double) cpu_nrows);
            else if (cpu_nrows >= 64)
                S->row_ms = 0.5 * S->row_ms +
                            0.5 * std::max(0.005, (dt - 2.0 * (double) ncx * F->cpu_c_ms) / (double) cpu_nrows);
            // the balance: when the copy stream's staged copies ended against when the host's experts did, both from
            // the plan's start (prestage copies it still owed and x's way down included)
            if (n_staged_pcie > 0) {
                const double dl = dl_host;
                cudaEventSynchronize(S->ev_c1);
                float pc = 0.0f;
                if (cudaEventElapsedTime(&pc, S->ev_c0, S->ev_c1) == cudaSuccess && pc > 1.0f && dl > 1.0)
                    S->kappa = std::min(4.0, std::max(0.25, S->kappa * std::min(1.25, std::max(0.8, std::sqrt(dl / pc)))));
            }
        }
        S->mark("moe_staged", s);
        dump_row("pf_shexp-" + std::to_string(il), S->ffn, E);
        if (xact && n_flush == 0) {
            // the exact prompt: the window and the CPU's rows in one combine, each token's routes in plan order (two
            // adds - the window's, then the CPU's - grouped them by where the experts ran).  A chunk whose rows did
            // not fit one window was added as it filled: in the order the experts were placed (STRATA_GLM_PREFILL_WINDOW=0
            // keeps one window)
            gb::moe_combine_add2(M.OUTP, wb, w_lo, xone ? std::min(w_hi, cpu_r0) : w_hi, M.OUTPc, cpu_r0, cpu_r0,
                                 cpu_nrows > 0 ? rows : cpu_r0, M.pos, M.rw, T, K, E, S->ffn, s);
            w_lo = w_hi = 0;
        } else {
            if (xact) ++S->x_flushed;
            flush();
            if (cpu_nrows > 0) gb::moe_combine_add(M.OUTPc, cpu_r0, cpu_r0, rows, M.pos, M.rw, T, K, E, S->ffn, s);
        }
        if (g.ernie) {
            // the routed sum's RMSNorm (the latent norm) -> x / x16 at the latent's width, fc2 added onto the shared
            // expert in mixer, which becomes the FFN's output
            WSlot ld, lu;
            const float* lnorm = nullptr;
            const uint16_t* r1 = nullptr;
            ernie_lat(il, ld, lu, lnorm, r1);
            q35::add_rms_rows(S->ffn, E, nullptr, lnorm, g.norm_eps, T, E, S->x, S->x16, s);
            hgemm_q(lu, E_res, E, S->x16, E, S->mixer, E_res, T, 1.0f);
            cudaMemcpyAsync(S->ffn, S->mixer, (size_t) T * E_res * sizeof(float), cudaMemcpyDeviceToDevice, s);
            S->mark("ernie_fc2", s);
        } else if (g.nc && !g.nh) {
            // nemochonk: the routed sum's norm, ffn_latent_up onto the shared expert (mixer) -> the FFN's output
            if (!nc_prompt_moe_post(il, T, S->mixer, hy4_io(S, (size_t) S->T * E_res), err)) return false;
            S->mark("nc_lat_up", s);
        }
        abl_out(il, 1, S->ffn, T, E_res, s);   // (the whole FFN: shared + routed + the CPU lane's rows)
        if (g.raon && Ly.rn_steer != nullptr && raon_alpha_ != 0.0f)   // (raon: the reasoning-effort vector)
            strata::kernels::raon::axpy(S->ffn, Ly.rn_steer, raon_alpha_, E, s, T);
        S->mark("combine", s);
        if (S->trace) cudaEventRecord(S->tr[(size_t) il].end, s);
        dump_row("ffn_out-" + std::to_string(ia), S->ffn, E_res);
        if (g.is_hy4()) {   // routed_up, the shared expert, post_ffw_norm and the streams' add
            if (!hy4_prompt_ffn_out(il, T, hy4_io(S, (size_t) S->T * E), err)) return false;
            S->mark("hy4_out", s);
        } else if (g.gem4) {   // R = (R + rms(the dense FFN + the MoE) * post_ffw_norm) * the layer's scale
            if (!gem4_prompt_ffn_out(il, T, S->R, S->mixer, S->ffn, err)) return false;
            S->mark("gem4_out", s);
        } else if (g.ink) {   // the FFN's post conv and add (the last application: the head's rows)
            if (!ink_prompt_ffn_out(ia, T, hy4_io(S, (size_t) S->T * E), err)) return false;
            S->mark("ink_out", s);
        }
    }
    // the last layer's write half: R = post x ffn + comb . R (qwen35moe's plain residual has none: the NextN rows below
    // add the last FFN themselves - this update, run with the hyper-connections' unset post / comb, broke R and with it
    // every prompt position's draft cache, so the drafter's confidences stayed under its threshold after a prompt)
    // qwen4exp, an earlier part of a split: the last FFN's combine into R, which the next part's first layer reads
    if (inkd_ != nullptr && kv_cut < 0) {   // Inkling's DSpark: the head rows' tap (output_norm), the chunk's commit
        ink_tap(48, ink_prompt_final(), E, T, w_.at("output_norm.weight"), true, s);
        if (!inkd_commit(p0, T, true, s)) {
            err = "ink dspark: the prompt's context commit";
            return false;
        }
    }
    if (dfl_ != nullptr && kv_cut < 0) {   // DFlash 2: the chunk's last rows (up to its window) into its context
        const int n = std::min(T, 2048);
        if (!dflash_commit(p0 + T - n, n, true, s)) {
            err = "dflash: the prompt's context commit";
            return false;
        }
    }
    if (!tail_skip && g.q4x && l1_ < g.n_layers && kv_cut < 0) q4_mix(l1_ - 1, 0, S->ffn, S->post, nullptr, true);
    // raon: the last FFN's mHC post - R's rows are the head's input (the prompt-path logits)
    if (!tail_skip && g.raon && kv_cut < 0) strata::kernels::raon::mhc_post(S->R, S->ffn, raon_pc_ + (size_t) 24 * T, E, s, T);
    // nemochonk: the last FFN written into the streams - R's rows are the head's input
    if (!tail_skip && g.nc && !g.nh && kv_cut < 0) nc_prompt_read(l1_ - 1, 2, T, S->R, S->ffn, S->x, S->x16, s);
    // giga: the last FFN's post norm (in place) - the head's rows add it to R (giga_prompt_head)
    if (!tail_skip && g.giga && kv_cut < 0) giga_prompt_norm(l1_ - 1, 2, T, S->R, 4 * E, S->ffn, S->x, S->x16, s);
    // the other qwen35 family on a split's earlier part (#55): the rows' residual takes the last FFN here - the next
    // part's first layer reads R as it is (one device adds it at the next layer's norm, the same float sum)
    if (g.qwen35() && !g.q4x && !g.ink && !g.gem4 && l1_ < g.n_layers && kv_cut < 0)
        strata::kernels::ink::add_rows(S->R, (int64_t) 4 * E, S->ffn, E, E, T, s);
    if (!tail_skip && !g.qwen35() && !g.is_hy4() && kv_cut < 0) {   // (hy4: each layer added its own; inkling is qwen35)
        gb::hc_update(S->ffn, S->R, S->post, S->comb, nullptr, T, E, s);
        S->mark("hc", s);
        if (dsp_ != nullptr) {   // DSpark: the chunk's last rows into its context
            dspark_capture_rows(l1_ - 1, S->R, T, s);
            const int n = std::min(T, 128);
            if (!dspark_commit(p0 + T - n, n, true, s)) {
                err = "dspark: the prompt's context commit";
                return false;
            }
        }
    }
    // qwen4exp's draft layer over rows [0, n) of R, a mixer sub-batch at a time with the trunk's matrix products (its
    // own path: 64 rows a call through the decode's GEMVs and a wait each - an eighth of a 64K prompt on an R9700).
    // Only drafts read these rows.  STRATA_Q4X_MTP_GEMM: 1 / 0 (default: a GGUF's block on AMD).  1 done, 0 not taken, -1 err
    const auto q4_mtp_gemm = [&](int64_t at, int n, const int32_t* next, std::string& e) -> int {
        static const int env = [] { const char* v = getenv("STRATA_Q4X_MTP_GEMM"); return v == nullptr ? -1 : std::atoi(v); }();
        Q4xMtpRowSet r;
        if (env == 0 || g.hc != 4 || E % 8 != 0 || !q4x_mtp_row_set(r)) return 0;
#if defined(STRATA_USE_HIP)
        const bool dflt = r.eh.q != nullptr;   // (a GGUF's block; Flash-Next's runtime files were not run on AMD: 1 asks)
#else
        const bool dflt = false;
#endif
        if (env < 0 && !dflt) return 0;
        const int HC = g.hc, HE = HC * E, LR = g.hc_lr, KV = g.attn_head_kv * g.head_dim;
        struct Bufs { float *emb, *hn, *R, *lo, *x, *k, *v; uint16_t *emb16, *cat, *lo16, *x16; } b{};
        const auto carve = [&](Carve& c, size_t t) {
            b.emb = c.take<float>(t * E);           // (then the embedding branch's rows)
            b.emb16 = c.take<uint16_t>(t * E);
            b.hn = c.take<float>(t * HE);           // (then the hidden branch's rows, then the gates)
            b.R = c.take<float>(t * HE);
            b.cat = c.take<uint16_t>(t * HE * 3);   // (the hidden rows as FP16, then eh_proj's input; the normed streams)
            b.lo = c.take<float>(t * LR);
            b.lo16 = c.take<uint16_t>(t * LR);
            b.x = c.take<float>(t * E);
            b.x16 = c.take<uint16_t>(t * E);
            b.k = c.take<float>(t * KV);
            b.v = c.take<float>(t * KV);
        };
        Carve head{S->uni};
        int* tok = head.take<int>((size_t) n);
        int step = std::min(S->sub, n);
        for (;; step /= 2) {
            if (step < 64) return 0;
            Carve q = head;
            carve(q, (size_t) step);
            if (q.off <= S->uni_bytes) break;
        }
        if (n < 64) return 0;
        S->mtp_next.assign(next, next + n);
        cudaMemcpyAsync(tok, S->mtp_next.data(), (size_t) n * sizeof(int), cudaMemcpyHostToDevice, s);
        S->wc_at.clear();   // (the last layer's widened weights: no reader left)
        S->wc_used = 0;
        for (int t0 = 0; t0 < n; t0 += step) {
            const int tn = std::min(step, n - t0);
            Carve c = head;
            carve(c, (size_t) tn);
            if (!strata::kernels::glmf::embed_rows_q(F->emb_tab_d ? pack_emb_type_ : 8, F->emb_tab_d ? F->emb_tab_d : F->emb_q8_d, tok + t0, tn,
                                       E, b.emb, s)) { e = "q4x mtp: the embedding rows"; return -1; }
            strata::kernels::rms_norm_weighted(b.emb, r.enorm, tn, E, g.norm_eps, (void*) s);
            gb::f32_to_f16(b.emb, b.emb16, (int64_t) tn * E, s);
            cudaMemcpyAsync(b.hn, S->R + (size_t) t0 * HE, (size_t) tn * HE * 4, cudaMemcpyDeviceToDevice, s);
            strata::kernels::rms_norm_weighted(b.hn, r.hnorm, tn, HE, g.norm_eps, (void*) s);
            uint16_t* hn16 = b.cat + (size_t) tn * HE * 2;
            gb::f32_to_f16(b.hn, hn16, (int64_t) tn * HE, s);
            if (r.eh.q != nullptr) {
                cat_streams_kernel<<<tn * HC, 128, 0, s>>>(b.emb16, hn16, b.cat, E, HC, r.eh_swap);
                for (int i = 0; i < HC; ++i)   // (tn rows a product, as every other one here)
                    hgemm_q(r.eh, E, 2 * E, b.cat + (size_t) i * tn * 2 * E, 2 * E, b.R + (size_t) i * tn * E, E, tn, 0.0f);
            } else {
                hgemm_q(r.fe, E, E, b.emb16, E, b.emb, E, tn, 0.0f);
                for (int i = 0; i < HC; ++i)
                    hgemm_q(r.fh, E, E, hn16 + (size_t) i * tn * E, E, b.hn + (size_t) i * tn * E, E, tn, 0.0f);
                strata::kernels::add_streams_broadcast(b.hn, b.emb, b.R, E, HC, tn, (void*) s);
            }
            uint16_t* xn16 = b.cat;
            q35::hc4_combine_norm16(b.R, nullptr, nullptr, HC, r.hc_norm, g.norm_eps, E, HC, tn, xn16, s);
            hgemm_q(r.down, LR, HE, xn16, HE, b.lo, LR, tn, 0.0f);
            q35::silu_scale(b.lo, tn * LR, 1.0f / (float) HC, s);
            gb::f32_to_f16(b.lo, b.lo16, (int64_t) tn * LR, s);
            hgemm_q(r.up, HE, LR, b.lo16, LR, b.hn, HE, tn, 0.0f);
            q35::hc4_mix16(xn16, b.hn, E, HC, tn, b.x, b.x16, s);
            hgemm_q(r.k, KV, E, b.x16, E, b.k, KV, tn, 0.0f);
            hgemm_q(r.v, KV, E, b.x16, E, b.v, KV, tn, 0.0f);
            q35::attn_kv_rows(b.k, b.v, r.k_norm, g.norm_eps, g.attn_head_kv, g.head_dim, g.n_rot, g.rope_base, at + t0, tn,
                              r.kc, r.vc, s);
        }
        q35_row_done_ = std::max(q35_row_done_, at + n - 1);
        return 1;
    };
    // ---- the NextN block's caches for these positions (the half that carries it): position p reads h_p and the
    //      embedding of the token at p + 1, so only the cache-writing half of the block runs - eh_proj, the attention
    //      norm, kv_a and the indexer's key/gate - no queries, no attention, no FFN
    if (q4d_ != nullptr && next_ids != nullptr && kv_cut < 0) {
        // qwen4exp's draft layer: its K / V rows from the rows' final residuals (the last FFN combined into R here: the
        // chunk's R has no other reader - the prompt's last token runs on the token path) and their next tokens
        int Tv = 0;
        while (Tv < T && next_ids[Tv] >= 0) ++Tv;
        if (Tv > 0) {
            // (the combine's normed rows are not read: a group of rows at a time in the per-layer region - the
            // chunk's Tv rows at once overran it past ~20K tokens into the decode's resident experts after the lent
            // bytes; Swift IQ2_XS + MTP from 24K: a router's non-finite score in the first window)
            const size_t row_b = (size_t) g.hc * E * sizeof(float);
            const int grp = (int) std::max<size_t>(1, std::min<size_t>((size_t) Tv, (S->uni_bytes - 256) / row_b));
            float* xn = (float*) S->uni;
            for (int r0 = 0; r0 < Tv; r0 += grp)
                q35::hc4_combine_norm(S->R + (size_t) r0 * g.hc * E, S->ffn + (size_t) r0 * E, S->post + (size_t) r0 * g.hc,
                                      g.hc, F->q4_head[0], g.norm_eps, E, g.hc, std::min(grp, Tv - r0), xn, s);
            std::vector<int32_t> nx(next_ids, next_ids + Tv);
            const int done = q4_mtp_gemm(p0, Tv, nx.data(), err);
            if (done < 0 || (done == 0 && !q4x_mtp_rows(p0, Tv, S->R, (size_t) g.hc * E, nx.data(), err))) return false;
            S->mark("mtp_rows", s);
        }
    }
    if ((gigad_ != nullptr || ds32d_ != nullptr) && next_ids != nullptr && kv_cut < 0) {   // (gigachat4's / xing4.1's drafter; giga: S->ffn is post-normed above)
        int Tv = 0;
        while (Tv < T && next_ids[Tv] >= 0) ++Tv;
        if (Tv > 0 && !(gigad_ != nullptr ? giga_mtp_prompt(p0, Tv, S->R, (size_t) 4 * E, S->ffn, next_ids, err)
                                          : ds32_mtp_prompt(p0, Tv, S->R, (size_t) 4 * E, S->ffn, next_ids, err))) return false;
        S->mark("mtp_rows", s);
    }
    if (mtp_il_ >= 0 && next_ids != nullptr && kv_cut < 0) {
        int Tv = 0;   // rows whose next token is known (all but possibly the prompt's last)
        while (Tv < T && next_ids[Tv] >= 0) ++Tv;
        if (g.ling && Tv > 0) {
            // ling (STRATA_LING_MTP): h = output_norm(R + the last layer's FFN) a row (on a copy: R stays as it is), then
            // the block's latent rows through the drafter's own row kernels (ling_mtp_rows)
            Carve c{S->uni};
            float* hr = c.take<float>((size_t) Tv * E);
            float* h = c.take<float>((size_t) Tv * E);
            uint16_t* h16 = c.take<uint16_t>((size_t) Tv * E);
            cudaMemcpy2DAsync(hr, (size_t) E * sizeof(float), S->R, (size_t) 4 * E * sizeof(float), (size_t) E * sizeof(float),
                              (size_t) Tv, cudaMemcpyDeviceToDevice, s);
            q35::add_rms_rows(hr, E, S->ffn, w_.at("output_norm.weight"), g.norm_eps, Tv, E, h, h16, s);
            if (!ling_mtp_rows(p0, Tv, h, (size_t) E, next_ids, err)) return false;
            S->mark("mtp_rows", s);
        } else if (g.nc && Tv > 0) {
            // nemochonk: h = the head's read of R's rows (read(hc_head_read, output_norm): the last FFN is in the streams
            // - nc_prompt_read's site 2 above), then the block's K / V and indexer-key rows (nc_mtp_rows)
            Carve c{S->uni};
            float* h = c.take<float>((size_t) Tv * E);
            strata::kernels::nc::hc_read_rows(S->R, 4 * E, nc_head_read_, w_.at("output_norm.weight"), g.norm_eps, g.hc,
                                              E, Tv, h, E, nullptr, s);
            if (!nc_mtp_rows(p0, Tv, h, (size_t) E, next_ids, err)) return false;
            S->mark("mtp_rows", s);
        } else if (g.qwen35() && Tv > 0) {
            // qwen35moe: the block's K / V rows alone - eh_proj of [enorm(the next token's embedding) | hnorm(the trunk's
            // normed hidden)], the attention norm, k / v (k_norm, RoPE) into its caches at the rows' positions
            const auto& Ly = F->L[(size_t) mtp_il_];
            const strata::qt::Traits* tt = strata::qt::traits((strata::qt::Type) pack_emb_type_);
            if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
                err = "glm prefill: no embedding dequantizer for the draft block";
                return false;
            }
            const size_t row_b = strata::qt::row_size((strata::qt::Type) pack_emb_type_, E);
            if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "glm prompt mtp embedding", err)) return false;
            for (int t = 0; t < Tv; ++t)
                tt->to_float(pack_emb_src_ + (size_t) next_ids[t] * row_b, S->emb_h + (size_t) t * E, E);
            const int KVq = g.attn_head_kv * g.head_dim;
            Carve c{S->uni};
            float* h = c.take<float>((size_t) Tv * E);
            uint16_t* h16 = c.take<uint16_t>((size_t) Tv * E);
            float* emb = c.take<float>((size_t) Tv * E);
            uint16_t* cat16 = c.take<uint16_t>((size_t) Tv * 2 * E);
            float* hid = c.take<float>((size_t) Tv * E);
            float* kq = c.take<float>((size_t) Tv * KVq);
            float* vq = c.take<float>((size_t) Tv * KVq);
            cudaMemcpyAsync(emb, S->emb_h, (size_t) Tv * E * sizeof(float), cudaMemcpyHostToDevice, s);
            if (!prism_emb(emb, Tv, E, s)) { err = "prism: the draft block's embedding rows"; return false; }
            // h = output_norm(R + the last layer's FFN) a row (the tail skip is off with a draft block)
            q35::add_rms_rows(S->R, 4 * E, S->ffn, w_.at("output_norm.weight"), g.norm_eps, Tv, E, h, h16, s);
            gb::mtp_in_rows(emb, h, Ly.enorm, Ly.hnorm, g.norm_eps, Tv, E, cat16, s);
            hgemm_q(Ly.eh, E, 2 * E, cat16, 2 * E, hid, E, Tv, 0.0f);
            gb::rms_rows(hid, Ly.attn_norm, g.norm_eps, Tv, E, S->x, S->x16, s);
            hgemm_q(Ly.ak, KVq, E, S->x16, E, kq, KVq, Tv, 0.0f);
            hgemm_q(Ly.av, KVq, E, S->x16, E, vq, KVq, Tv, 0.0f);
            q35::attn_kv_rows(kq, vq, Ly.k_norm, g.norm_eps, g.attn_head_kv, g.head_dim, g.n_rot, g.rope_base, p0, Tv,
                              Ly.kc, Ly.vc, s, q35_kv_);
            q35_row_done_ = std::max(q35_row_done_, p0 + Tv - 1);
            S->mark("mtp_rows", s);
        } else if (Tv > 0) {
            const auto& Ly = F->L[(size_t) mtp_il_];
            const strata::qt::Traits* tt = strata::qt::traits((strata::qt::Type) pack_emb_type_);
            if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
                err = "glm prefill: no embedding dequantizer for the draft block";
                return false;
            }
            const size_t row_b = strata::qt::row_size((strata::qt::Type) pack_emb_type_, E);
            if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "glm prompt mtp embedding", err)) return false;
            for (int t = 0; t < Tv; ++t)
                tt->to_float(pack_emb_src_ + (size_t) next_ids[t] * row_b, S->emb_h + (size_t) t * E, E);
            Carve c{S->uni};
            float* h = c.take<float>((size_t) Tv * E);
            float* emb = c.take<float>((size_t) Tv * E);
            uint16_t* cat16 = c.take<uint16_t>((size_t) Tv * 2 * E);
            float* hid = c.take<float>((size_t) Tv * E);
            float* kv = c.take<float>((size_t) Tv * g.kv_lora);
            float* ik = c.take<float>((size_t) Tv * g.idx_key);
            float* ig = c.take<float>((size_t) Tv * g.idx_key);
            cudaMemcpyAsync(emb, S->emb_h, (size_t) Tv * E * sizeof(float), cudaMemcpyHostToDevice, s);
            gb::head_rows(S->R, w_.at("output_norm.weight"), g.norm_eps, Tv, E, h, s);
            gb::mtp_in_rows(emb, h, Ly.enorm, Ly.hnorm, g.norm_eps, Tv, E, cat16, s);
            hgemm_q(Ly.eh, E, 2 * E, cat16, 2 * E, hid, E, Tv, 0.0f);
            gb::rms_rows(hid, Ly.attn_norm, g.norm_eps, Tv, E, S->x, S->x16, s);
            hgemm_q(Ly.kv_a, g.kv_lora, E, S->x16, E, kv, g.kv_lora, Tv, 0.0f);
            sgemm_bf16(Ly.idx_k, g.idx_key, E, S->x, E, ik, g.idx_key, Tv, 1.0f, Ly.idx_k8);
            sgemm_bf16(Ly.idx_gate, g.idx_key, E, S->x, E, ig, g.idx_key, Tv, 1.0f, Ly.idx_gate8);
            gb::DsaPrepArgs d;
            d.kv_raw = kv;
            d.kv_norm = Ly.kv_a_norm;
            d.lat = (uint16_t*) (state_ + dsa_lat_[(size_t) mtp_il_]);
            d.lat_q8 = lat_q8_;
            d.kv_lora = g.kv_lora;
            d.ik_raw = ik;
            d.k_norm_w = Ly.k_norm_w;
            d.k_norm_b = Ly.k_norm_b;
            d.ik_cache = state_ + dsa_ik_[(size_t) mtp_il_];
            d.ig_raw = ig;
            d.ig_cache = state_ + dsa_ig_[(size_t) mtp_il_];
            d.idx_key = g.idx_key;
            d.ring = ik_ring_;
            d.eps = g.norm_eps;
            // in pieces the indexer's key / gate ring holds with the open pool before them (a one-GPU chunk is up to
            // 32K positions, the ring ~8K): each piece's rows are pooled before the next one overwrites the ring
            const int kp = g.idx_kpool;
            const int piece = std::max(kp, ik_ring_ - 64);
            for (int t0 = 0; t0 < Tv; t0 += piece) {
                const int tn = std::min(piece, Tv - t0);
                d.kv_raw = kv + (size_t) t0 * g.kv_lora;
                d.ik_raw = ik + (size_t) t0 * g.idx_key;
                d.ig_raw = ig + (size_t) t0 * g.idx_key;
                d.p0 = (int) p0 + t0;
                d.T = tn;
                gb::dsa_prep(d, s);
                const int pool_lo = (int) ((p0 + t0 + kp) / kp - 1), pool_hi = (int) ((p0 + t0 + tn) / kp - 1);
                if (pool_hi >= pool_lo)
                    gb::dsa_pool(state_ + dsa_ik_[(size_t) mtp_il_], state_ + dsa_ig_[(size_t) mtp_il_], Ly.ape,
                                 state_ + dsa_pool_[(size_t) mtp_il_], g.idx_key, kp, pool_lo, pool_hi - pool_lo + 1, s,
                                 ik_ring_);
            }
            S->mark("mtp_cache", s);
        }
    }
    const auto half_t2 = std::chrono::steady_clock::now();
    S->collect();
    if (half_verbose) {
        cudaStreamSynchronize(s);
        const auto half_t3 = std::chrono::steady_clock::now();
        const auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr, "glm prefill: a chunk of %d tokens: %.0f ms before its layers, %.0f ms in them (the host), "
                             "%.0f ms more for the stream\n", T, ms(half_t0, half_t1), ms(half_t1, half_t2),
                     ms(half_t2, half_t3));
    }
    if (S->trace) {
        cudaStreamSynchronize(s);
        cudaStreamSynchronize(F->copy);
        const auto el = [](cudaEvent_t a, cudaEvent_t b) {
            float v = 0.0f;
            return cudaEventElapsedTime(&v, a, b) == cudaSuccess ? (double) v : -1.0;
        };
        std::fprintf(stderr, "glm prefill trace CUDA%d, a chunk of %d tokens (ms; plan = the routing known, the lanes "
                             "from there):\n", dev_, T);
        for (int il = l0_; il < l1_; ++il) {
            const auto& t = S->tr[(size_t) il];
            if (!t.on) continue;
            std::fprintf(stderr, "  layer %2d: start->plan %6.1f | prestage %3d, %3d left at plan, landed plan%+7.1f | copies "
                                 "%3d end plan+%6.1f | cpu %3d experts %5d rows end plan+%6.1f (compute %6.1f) | layer "
                                 "end plan+%6.1f\n",
                         il, el(t.start, t.plan), t.pre_n, t.pre_left, t.pre_n > 0 ? el(t.plan, t.pre) : 0.0, t.grp,
                         el(t.plan, t.c1), t.ncpu, t.crows, t.dl, t.dcpu, el(t.plan, t.end));
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("glm prefill: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool Glm5Model::dump_state(const std::string& path) {
    int half = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++half) {
        cudaSetDevice(m->dev_);
        cudaDeviceSynchronize();
        std::vector<float> buf(m->state_bytes_ / sizeof(float));
        if (cudaMemcpy(buf.data(), m->state_, buf.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        const std::string base = path + "." + std::to_string(half);
        FILE* f = std::fopen((base + ".bin").c_str(), "wb");
        if (f == nullptr) return false;
        std::fwrite(buf.data(), sizeof(float), buf.size(), f);
        std::fclose(f);
        FILE* t = std::fopen((base + ".txt").c_str(), "w");
        if (t == nullptr) return false;
        std::fprintf(t, "max_ctx %lld pos %lld\n", (long long) m->max_ctx_, (long long) m->pos_);
        for (int il = m->l0_; il < m->l1_; ++il)
            std::fprintf(t, "%d %lld %lld %lld %lld %lld %lld\n", il, (long long) m->kda_S_[(size_t) il],
                         (long long) m->kda_conv_[(size_t) il], (long long) m->dsa_lat_[(size_t) il],
                         (long long) m->dsa_ik_[(size_t) il], (long long) m->dsa_ig_[(size_t) il],
                         (long long) m->dsa_pool_[(size_t) il]);
        std::fclose(t);
    }
    cudaSetDevice(dev_);
    return true;
}

// ---------------------------------------------------------------- a short append through the verify window
// STRATA_GLM_APPEND_WINDOW=<n> (default 31; 0 off): a prompt part of 2..n tokens - a conversation's
// next turn after the server's reuse, a tool result, the generation prompt's few tokens - goes through the verify
// window (dsv4_verify.cu) kVerifyMax tokens at a time with every column kept, instead of the token path a token at a
// time (parts under STRATA_GLM_PREFILL_MIN).  RTX 5090 + RAM tier after an 8K conversation (2026-11-29, median of 3):
// V4 0731 8 / 16 tokens 149 / 290 -> 93 / 170 ms to the first token, GLM-5.3-Flash 205 / 366 -> 144 / 234 ms; from 32
// tokens the batched path is as fast or faster (V4 32 / 64: 309 / 462 against the window's 311 / 551 ms), so it keeps
// them.  A window's columns are the token path's bits (STRATA_DS4_VERIFY_EXACT for V4 0731, mvn_mv for GLM): the
// answers equal the token path's (md5 under STRATA_DETERMINISTIC=1).  DeepSeek V4 0731 and GLM-5.3-Flash only (their
// decode's window, one part); V4.1's window can still swap a close first choice under STRATA_DETERMINISTIC, so V4.1
// and the other models keep the token path as before.
static int64_t append_window_max() {
    static const int64_t n = [] {
        const char* v = getenv("STRATA_GLM_APPEND_WINDOW");
        return v != nullptr && v[0] != 0 ? std::max<int64_t>(0, std::atoll(v)) : (int64_t) 31;
    }();
    return n;
}

bool Glm5Model::append_window_ok(int64_t n) const {
    if (n < 2 || n > append_window_max() || split_next_ != nullptr || next_port_ != nullptr) return false;
    const Glm5Geometry& g = g_;
    const bool v4 = g.dsv4() && !g.v41 && !g.ernie && !g.memt && !g.raon && !g.giga && !g.ink && !g.ling &&
                    g.prism_block == 0;
    const bool glm = g.arch == 0 && glm_window() && !g.memt && !g.raon && !g.giga && g.prism_block == 0;
    if (!(v4 || glm) || abl_loaded()) return false;
    return verify_ready();
}

bool Glm5Model::append_window(const std::vector<int32_t>& tokens, std::string& err) {
    const int64_t n = (int64_t) tokens.size(), p_start = pos_;
    static const bool trace = getenv("STRATA_GLM_APPEND_TRACE") != nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> win;
    for (int64_t i = 0; i < n;) {
        const int T = (int) std::min<int64_t>(kVerifyMax, n - i);
        win.assign(tokens.begin() + (long) i, tokens.begin() + (long) (i + T));
        const int64_t p0 = pos_;
        if (!verify(win, err)) return false;
        spec_rewind(p0 + T);   // (every column kept: the window's states and the drafter's context past it)
        i += T;
        if (prefill_progress && i < n && !prefill_progress(pos_ - p_start, n)) {
            err = "cancelled";
            return false;
        }
    }
    if (trace)
        std::fprintf(stderr, "glm append window: %lld tokens at %lld, %lld windows, %.1f ms\n", (long long) n,
                     (long long) p_start, (long long) ((n + kVerifyMax - 1) / kVerifyMax),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

// ---------------------------------------------------------------- the prompt
bool Glm5Model::prefill(const std::vector<int32_t>& tokens, std::string& err, int32_t next_token) {
    err.clear();
    prefill_next_ = next_token;
    pf_stop_pos_ = -1;
    if (fast_ == nullptr || tokens.empty()) return false;
    if (!kv_ensure(pos_ + (int64_t) tokens.size(), err)) return false;   // (elastic KV: the prompt's rows mapped first)
    dspark_settle();
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())   // (a tail lent to the vision encoder: the
        if (m->pf_ == nullptr || m->fast_ == nullptr || m->vis_lent_) return false;   // token path, until it is back)
    // a short append (a conversation's next turn, a tool result) through the verify window (append_window)
    if (!prefill_logits && append_window_ok((int64_t) tokens.size())) return append_window(tokens, err);
    // a handful of tokens costs less through the token path (the batched path streams every expert they touch)
    int64_t min_n = 32;
    if (const char* mn = getenv("STRATA_GLM_PREFILL_MIN")) min_n = std::max<int64_t>(1, std::atoll(mn));
    if (!prefill_logits && (int64_t) tokens.size() < min_n) return false;
    if (prefill_logits && (!(g_.v41 || g_.ernie || g_.ink || g_.ling || g_.raon || g_.giga || g_.nc || g_.gem4 || g_.ds32 || g_.lag_dense() || (g_.memt && !g_.dsv4()) || g_.prism_block > 0) || split_next_ ||
                           l0_ != 0 || l1_ != g_.n_layers)) {
        err = "prefill logits requires single-device DeepSeek V4.1, Inkling, Ling or MemT"; return false;
    }
    if (g_.gem4 && has_image_rows())   // (gemma4: an image's rows see each other in the window layers - the token path's)
        for (int64_t i = 0; i < (int64_t) tokens.size(); ++i)
            if (image_row(pos_ + i) != nullptr) return false;
    // the chunk for this prompt: no bigger than it needs (rounded up to 64), so it borrows only that much; a prompt
    // longer than the largest chunk is cut into EQUAL chunks (the parts of a split pipeline chunks)
    int Tmax = pf_->T;
    for (Glm5Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) Tmax = std::min(Tmax, m->pf_->T);
    const int64_t nn = (int64_t) tokens.size();
    // the dense tier (STRATA_GLM_PREFILL_DENSE_TIER, DenseTier): =1 a prompt longer than the chunk runs in the longer
    // chunks it lays out; =2 (a test) every batched prompt takes it at the plain chunk (the same arithmetic: its
    // tokens must match =0's bit for bit)
    bool dt = false;
    if (const int dtm = dt_mode(); dtm > 0 && split_next_ == nullptr && !dt_failed_ && memt_cap_ == 0) {
        if (dt_ == nullptr) {
            std::string why;
            if (!dt_prepare(why)) {
                dt_failed_ = true;
                std::fprintf(stderr, "glm prefill: CUDA%d dense tier off: %s\n", dev_, why.c_str());
            }
        }
        if (dt_ != nullptr) {
            if (dtm == 2) {
                dt = true;
            } else if (nn > Tmax) {
                const int Td = dt_chunk();
                if (Td > Tmax) {
                    Tmax = Td;
                    dt = true;
                }
            }
        }
    }
    const int64_t nchunks = (nn + Tmax - 1) / Tmax;
    // one GPU has no pipeline to balance: full chunks and the remainder last - every chunk stages nearly every expert,
    // so 8449 tokens as 8192 + 257 cost about one chunk's experts, as two equal 4225s about two (240 -> ~300 tok/s)
    int Trun = split_next_ == nullptr ? (int) std::min<int64_t>(Tmax, (nn + 63) / 64 * 64)
                                      : (int) std::min<int64_t>(Tmax, ((nn + nchunks - 1) / nchunks + 63) / 64 * 64);
    if (dt) {
        PrefillState* S = pf_;
        int place = 0;
        // (the embedding rows' pinned staging for the longer chunk; it stays that size for the next ones)
        if (Trun > S->emb_T) {
            bool nb_pageable = false;
            float* nb = (float*) glmfast::host_staging_alloc((size_t) Trun * g_.n_embd * sizeof(float), nb_pageable,
                                                             "the prompt's embedding rows");
            if (nb != nullptr) {
                glmfast::host_staging_free(S->emb_h, S->emb_pageable);
                S->emb_h = nb;
                S->emb_pageable = nb_pageable;
                S->emb_T = Trun;
            } else {
                dt = false;
            }
        }
        if (dt && !dt_fits(Trun, place)) dt = false;
        // (GLM-5.4, Xing4.1-Flash: the chunk's chosen positions, VRAM beside the borrowed rows; none left - the plain chunk)
        if (dt && (g_.ds32_wide || g_.ds32_share) && !ds32_psel_rows(Trun, err)) {
            err.clear();
            dt = false;
        }
        if (!dt) {
            Trun = (int) std::min<int64_t>(pf_->T, (nn + 63) / 64 * 64);
        } else {
            S->dt_on = true;
            S->dt_place = place;
            dt_->dirty = true;
            for (int b = 0; b < 2; ++b) {
                cudaEventRecord(dt_->ev_free[b], fast_->cs);
                cudaEventRecord(dt_->ev_ready[b], fast_->cs);
            }
        }
    }
    // a MemT-1.0-Flash replay holds the tail's end (memt4_take level 2): the chunk stays below it (a longer replay runs
    // in more chunks)
    if (memt_cap_ > 0 && !dt) {
        const size_t lim = fast_->xpool_bytes > memt_cap_ ? fast_->xpool_bytes - memt_cap_ : 0;
        while (Trun > 64 && prefill_carve(Trun) > lim) Trun = std::max(64, (Trun / 2 + 63) / 64 * 64);
        if (prefill_carve(Trun) > lim) {
            err = "memt: the expert pool's tail has no room for the replay's prompt beside the memory's write side";
            return false;
        }
    }
    bool ok = true;
    // STRATA_GLM_PREFILL_VERBOSE: the prompt's host-side phases (lend / run / return), ms
    const bool pv = getenv("STRATA_GLM_PREFILL_VERBOSE") != nullptr;
    const auto pv_t0 = std::chrono::steady_clock::now();
    progress_at("the prompt: lending the expert pool's tail");   // (the serve watchdog's stages, issue #40)
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (dt && dt_mode() == 2) {
            // (the test: the tail lends what the plain layout does - the same experts stay resident, staged the same
            // way, so only the dense tier's own work differs from =0)
            PrefillState* S = m->pf_;
            S->dt_on = false;
            m->prefill_carve(Trun);
            const size_t need0 = S->need;
            S->dt_on = true;
            m->prefill_carve(Trun);
            S->need = S->carved = std::max(S->need, need0);
        } else {
            m->prefill_carve(Trun);
        }
        if (!m->prefill_lend(err)) { ok = false; break; }
    }
    // STRATA_GLM_STALL_TEST=<s> (a test of the serve watchdog): every batched prompt stops here for s seconds
    static const int stall_test = [] {
        const char* v = getenv("STRATA_GLM_STALL_TEST");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    if (ok && stall_test > 0) {
        progress_at("the prompt: STRATA_GLM_STALL_TEST's pause");
        std::this_thread::sleep_for(std::chrono::seconds(stall_test));
    }
    const auto pv_t1 = std::chrono::steady_clock::now();
    if (ok) ok = prefill_run(tokens, err);
    const auto pv_t2 = std::chrono::steady_clock::now();
    if (pf_->dt_on) {   // (the dense rows back before anything else reads the arena)
        std::string dt_err;
        if (!dt_restore(dt_err)) {
            if (ok) err = dt_err;
            ok = false;
            pf_stop_pos_ = -1;
        }
    }
    progress_at("the prompt: returning the expert pool's tail");
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        std::string return_err;
        if (!m->prefill_return(return_err)) {
            if (ok) err = return_err;
            ok = false;
            pf_stop_pos_ = -1;   // (a cancelled prompt whose pool did not come back: nothing to continue from)
        }
    }
    cudaSetDevice(dev_);
    if (pv) {
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::fprintf(stderr, "glm prefill: %lld tokens: lend %.0f ms, run %.0f ms, return %.0f ms\n", (long long) nn,
                     ms(pv_t0, pv_t1), ms(pv_t1, pv_t2), ms(pv_t2, std::chrono::steady_clock::now()));
    }
    return ok;
}

bool Glm5Model::prefill_run(const std::vector<int32_t>& tokens, std::string& err) {
    const Glm5Geometry& g = g_;
    const int64_t n = (int64_t) tokens.size();
    if (pos_ + n > max_ctx_) {
        err = "glm prefill: the prompt (" + std::to_string(pos_ + n) + " positions) exceeds the context (" +
              std::to_string(max_ctx_) + ")";
        return false;
    }
    const strata::qt::Traits* tt = strata::qt::traits((strata::qt::Type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm prefill: no embedding dequantizer";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int E = g.n_embd;
    const size_t row_b = strata::qt::row_size((strata::qt::Type) pack_emb_type_, E);
    int Tc = pf_->T_bound;
    for (Glm5Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) Tc = std::min(Tc, m->pf_->T_bound);
    const int64_t pos_start = pos_;
    // a long deepseek41 prompt's skip: the layers from the first compress-ratio-1 layer on (V4.1: 20-39) read the
    // earlier positions only through that layer's compressed KV and index keys (they own none), and each looks back
    // one window (n_swa - 1 positions) more than the layer before - so only the last keep = (n_layers - yl) (n_swa - 1)
    // + n_swa rows need them for the prompt's last row and the window rings the decode reads (exact up to the
    // experts' summing order).  The rows before the cut stop at layer yl's attention (pf_kv_cut_).  One device, the
    // whole trunk; STRATA_GLM_PROMPT_SKIP=0: off
    int yl = -1;
    int64_t cut = 0;
    static const bool skip_on = [] { const char* v = getenv("STRATA_GLM_PROMPT_SKIP"); return v == nullptr || std::atoi(v) != 0; }();
    if (skip_on && !prefill_logits && g.v41 && split_next_ == nullptr && l0_ == 0 && l1_ == g.n_layers && mtp_il_ < 0) {
        for (int il = 0; il < g.n_layers && yl < 0; ++il)
            if (g.ratio(il) == 1) yl = il;
        bool ok = yl > 0 && g.kv_src[(size_t) yl];
        for (int il = yl + 1; ok && il < g.n_layers; ++il) ok = g.ratio(il) == 1 && !g.kv_src[(size_t) il];
        const int64_t keep = (int64_t) (g.n_layers - yl) * (g.n_swa - 1) + g.n_swa;
        if (ok && n - keep >= 1024) cut = n - keep;
    }
    // the chunks' starts (every Tc rows; with a cut, the chunks before it end at it)
    std::vector<int64_t> cs;
    for (int64_t x = 0; x < cut; x += Tc) cs.push_back(x);
    for (int64_t x = cut; x < n; x += Tc) cs.push_back(x);
    cs.push_back(n);
    const int nc = (int) cs.size() - 1;
    const auto chunk_len = [&](int c) { return (int) (cs[(size_t) c + 1] - cs[(size_t) c]); };
    if (cut > 0 && getenv("STRATA_GLM_PREFILL_VERBOSE") != nullptr)
        std::fprintf(stderr, "glm prefill: prompt skip - %lld of %lld rows stop at layer %d's attention\n",
                     (long long) cut, (long long) n, yl);
    // the token after every position of chunk c (the draft block's caches read it): the prompt's own next token,
    // the caller's for the last position (-1: unknown - that position is filled by the first draft of the decode)
    const auto next_of = [&](int c, std::vector<int32_t>& out) {
        const int T = chunk_len(c);
        out.resize((size_t) T);
        for (int t = 0; t < T; ++t) {
            const int64_t j = cs[(size_t) c] + t + 1;
            out[(size_t) t] = j < n ? tokens[(size_t) j] : prefill_next_;
        }
    };
    // chunk c's embedding rows into this half's R (host-dequantized from the shard mapping)
    const auto embed = [&](int c) -> bool {
        PrefillState* S = pf_;
        const int T = chunk_len(c);
        const int64_t i = cs[(size_t) c];
        if (g.is_hy4())   // (rows of the residual's width into its own streams; the Engram rows read)
            return hy4_prompt_embed(tokens.data() + i, pos_start + i, T, hy4_io(S, (size_t) S->T * E), err);
        // muse: the rows on the GPU from the host-mapped table (the token path's embed_rows_q, the same dequantization)
        // - the host's rows and their 54 MB copy took 13 ms of a 2K prompt's 480, the GPU idle
        if (g.muse && fast_->emb_tab_d != nullptr && S->toks_d != nullptr && !has_image_rows() && !prism_on()) {
            cudaMemcpyAsync(S->toks_d, tokens.data() + i, (size_t) T * sizeof(int), cudaMemcpyHostToDevice, fast_->cs);
            if (!strata::kernels::glmf::embed_rows_q(pack_emb_type_, fast_->emb_tab_d, S->toks_d, T, E, S->x, fast_->cs)) {
                err = "muse: the prompt's embedding rows (no GPU kernel for the table's type)";
                return false;
            }
            S->img_on = false;
            abl_res(S->x, T, E, fast_->cs);
            strata::kernels::muse::norm_rows(S->x, nullptr, g.norm_eps, T, E, fast_->cs);   // (rms, no weight)
            gb::embed_rows(S->x, S->R, T, E, fast_->cs);
            return true;
        }
        const auto emb_ta = std::chrono::steady_clock::now();
        if (!glmfast::cuda_ok(cudaStreamSynchronize(fast_->cs), "glm prompt embedding", err)) return false;
        const auto emb_tb = std::chrono::steady_clock::now();
        // the rows by the disk workers' threads (a 32K chunk's rows took ~100 ms on one thread, the GPU idle);
        // STRATA_GLM_PREFILL_EMB_PAR=0: one thread
        static const bool emb_par = [] { const char* v = getenv("STRATA_GLM_PREFILL_EMB_PAR"); return v == nullptr || std::atoi(v) != 0; }();
        // (qwen35 and its relatives: the table's rows as they are stored, decoded on the GPU - R holds nothing yet)
        const bool raw = raw_rows_on() && g.qwen35() && strata::kernels::dequant_bf16_supported(pack_emb_type_) && E % 256 == 0 &&
                         row_b <= (size_t) E * sizeof(float) && !has_image_rows() && !prism_on();
        const auto row = [&](int t) {
            if (raw) {
                std::memcpy(reinterpret_cast<uint8_t*>(S->emb_h) + (size_t) t * row_b,
                            pack_emb_src_ + (size_t) tokens[(size_t) (i + t)] * row_b, row_b);
                return;
            }
            tt->to_float(pack_emb_src_ + (size_t) tokens[(size_t) (i + t)] * row_b, S->emb_h + (size_t) t * E, E);
            if (const float* img = image_row(pos_start + i + t))   // an image's row in place of its <|image|> token
                std::memcpy(S->emb_h + (size_t) t * E, img, (size_t) E * sizeof(float));
            else if (prism_on())   // (PrismML's Ternary Bonsai: the table's rows stored rotated - restored, the GPU's bits)
                prism_emb_host(S->emb_h + (size_t) t * E);
        };
        if (emb_par && fast_->workers != nullptr && T >= 256) {
            const int nj = 8;
            fast_->workers->run(nj, [&](int job) { for (int t = job; t < T; t += nj) row(t); });
        } else {
            for (int t = 0; t < T; ++t) row(t);
        }
        if (getenv("STRATA_GLM_PREFILL_VERBOSE") != nullptr)
            std::fprintf(stderr, "glm prefill: the chunk's embedding rows (type %d, %zu bytes a row): %.0f ms for the "
                                 "stream before them, %.0f ms the rows\n", pack_emb_type_, row_b,
                         std::chrono::duration<double, std::milli>(emb_tb - emb_ta).count(),
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - emb_tb).count());
        // the embedding lands in x (free until the first layer's gates write it) and fans out to the 4 streams
        if (raw) {
            cudaMemcpyAsync(S->R, S->emb_h, (size_t) T * row_b, cudaMemcpyHostToDevice, fast_->cs);
            strata::kernels::dequant_f32(pack_emb_type_, S->R, 0, T, E, S->x, fast_->cs);
        } else
            cudaMemcpyAsync(S->x, S->emb_h, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, fast_->cs);
        if (S->toks_d != nullptr)   // (pageable source: the copy completes before the call returns)
            cudaMemcpyAsync(S->toks_d, tokens.data() + i, (size_t) T * sizeof(int), cudaMemcpyHostToDevice, fast_->cs);
        // deepseek41: which rows of the chunk are images (the router's exp_probs_b_vl); none: route takes the plain bias
        S->img_on = false;
        if (g.v41 && S->img_d != nullptr && has_image_rows()) {
            std::vector<unsigned char> fl((size_t) T, 0);
            for (int t = 0; t < T; ++t)
                if (is_image_pos(pos_start + i + t)) { fl[(size_t) t] = 1; S->img_on = true; }
            if (S->img_on)   // (pageable source: the copy completes before the call returns)
                cudaMemcpyAsync(S->img_d, fl.data(), (size_t) T, cudaMemcpyHostToDevice, fast_->cs);
        }
        abl_res(S->x, T, E, fast_->cs);
        if (g.muse) strata::kernels::muse::norm_rows(S->x, nullptr, g.norm_eps, T, E, fast_->cs);   // (muse: rms, no weight)
        if (g.gem4) strata::kernels::gem4::scale(S->x, g.gem_emb_scale, T * E, fast_->cs);
        gb::embed_rows(S->x, S->R, T, E, fast_->cs);
        if (g.v41 || g.q4x) S->toks_h.assign(tokens.begin() + i, tokens.begin() + i + T);
        return true;
    };
    // a later part's copy of the chunk's token ids (deepseek4's hash-routed layers read them; embed() fills only the
    // first part's): on its own stream, before its layers.  (A split whose later part starts below hash_layers routed
    // those layers by whatever its buffer held.)
    const auto toks_to = [&](Glm5Model* m, int c) {
        if (m->pf_ == nullptr || m->pf_->toks_d == nullptr) return;
        cudaMemcpyAsync(m->pf_->toks_d, tokens.data() + cs[(size_t) c], (size_t) chunk_len(c) * sizeof(int),
                        cudaMemcpyHostToDevice, m->fast_->cs);
    };
    std::vector<Glm5Model*> parts;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) parts.push_back(m);
    const int np = (int) parts.size();
    const bool pipelined = np > 1 && nc > 1 && getenv("STRATA_GLM_PREFILL_SERIAL") == nullptr;
    bool cancelled = false;
    if (!pipelined) {
        // one half after the other, chunk by chunk
        for (int c = 0; c < nc; ++c) {
            const int T = chunk_len(c);
            const int64_t p0 = pos_start + cs[(size_t) c];
            if (prefill_logits)
                std::fprintf(stderr, "LOGPOS prefill chunk: position %lld length %d\n", (long long) p0, T);
            cudaSetDevice(dev_);
            const auto emb_t0 = std::chrono::steady_clock::now();
            if (!embed(c)) return false;
            if (getenv("STRATA_GLM_PREFILL_VERBOSE") != nullptr)
                std::fprintf(stderr, "glm prefill: the chunk's embedding rows: %.0f ms on the host\n",
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - emb_t0).count());
            std::vector<int32_t> nx0;
            if (mtp_il_ >= 0 || q4d_ != nullptr || gigad_ != nullptr || ds32d_ != nullptr) next_of(c, nx0);   // a single device carries the draft block itself
            pf_kv_cut_ = cs[(size_t) c + 1] <= cut ? yl : -1;
            pf_ahead_toks_.clear();
            if (g.v41 && c + 1 < nc) {   // (deepseek41: the next chunk's Engram rows prefetched, dsv41_engram_hash)
                pf_ahead_toks_.assign(tokens.begin() + cs[(size_t) c + 1], tokens.begin() + cs[(size_t) c + 2]);
                pf_ahead_p0_ = pos_start + cs[(size_t) c + 1];
            }
            // the seed (STRATA_GLM_SEED_TAIL): the last chunk of a one-GPU prompt
            pf_->seed_chunk = c + 1 == nc && split_next_ == nullptr && next_port_ == nullptr && !fast_->ram_resident &&
                              !pf_->own;
            const bool half_ok = prefill_half(p0, T, err, nx0.empty() ? nullptr : nx0.data());
            pf_->seed_chunk = false;
            pf_kv_cut_ = -1;
            pf_ahead_toks_.clear();
            if (!half_ok) return false;
            if (next_port_ != nullptr) {   // (qwen4exp's split: the chunk's rows to the next part, which runs the rest)
                std::vector<int32_t> nx;
                next_of(c, nx);
                if (!hop_link_->send(HopLink::kPrompt, pf_->R, (size_t) T * 4 * E * sizeof(float), fast_->cs, err) ||
                    !next_port_->prompt(HopLink::kPrompt, p0, T, tokens.data() + cs[(size_t) c], nx.data(), true, err))
                    return false;
                cudaSetDevice(dev_);
            }
            Glm5Model* prev = this;
            for (Glm5Model* m = next_port_ != nullptr ? nullptr : split_next_.get(); m != nullptr;
                 m = m->split_next_.get()) {
                PrefillState* SP = prev->pf_;
                const size_t hop = (size_t) T * 4 * E * sizeof(float);
                if (!prev->hop_link_->send(HopLink::kPrompt, SP->R, hop, prev->fast_->cs, err) ||
                    !prev->hop_link_->recv(HopLink::kPrompt, m->pf_->R, hop, m->fast_->cs, err))
                    return false;
                cudaSetDevice(m->dev_);
                m->pos_ = p0;
                toks_to(m, c);
                std::vector<int32_t> nx;
                if (m->mtp_il_ >= 0 || m->q4d_ != nullptr) next_of(c, nx);
                if (!m->prefill_half(p0, T, err, nx.empty() ? nullptr : nx.data())) return false;
                prev = m;
            }
            if (prefill_logits) {
                namespace d41 = strata::kernels::dsv41;
                namespace gf = strata::kernels::glmf;
                const WSlot& ow = ws_map_.at("output.weight");
                std::vector<float> logits((size_t) g.n_vocab);
                for (int t = 0; t < T; ++t) {
                    if (g.ink)   // (inkling: the head's mix rows of the last application, output_norm)
                        gf::rms_q8(const_cast<float*>(ink_prompt_final()) + (size_t) t * E, nullptr,
                                   w_.at("output_norm.weight"), g.norm_eps, E, fast_->head_x, fast_->head_xq,
                                   fast_->cs);
                    else if (g.giga)   // (giga: R's row takes the post-normed last FFN, GN_output - the token path's head)
                        giga_prompt_head(pf_->R + (size_t) t * 4 * E, pf_->ffn + (size_t) t * E, fast_->cs);
                    else if (g.gem4)   // (gemma4: R's row, output_norm)
                        gf::rms_q8(pf_->R + (size_t) t * 4 * E, nullptr, w_.at("output_norm.weight"), g.norm_eps, E,
                                   fast_->head_x, fast_->head_xq, fast_->cs);
                    else if (g.nc && !g.nh)   // (nemochonk: the head's read of R's row, output_norm - the token path's)
                        nc_prompt_head(pf_->R + (size_t) t * 4 * E, fast_->cs);
                    else if (g.ernie)   // (ernie: R's row through the deepseek4 head's hc collapse, dsv4_head's)
                        strata::kernels::dsv4::head_prep(pf_->R + (size_t) t * 4 * E, w16_.at("output_hc_fn.weight"),
                                                         w_.at("output_hc_scale.weight"), w_.at("output_hc_base.weight"),
                                                         g.hc_eps, w_.at("output_norm.weight"), g.norm_eps, E,
                                                         fast_->head_x, fast_->head_xq, fast_->cs);
                    else if (g.raon)   // (raon: the mean of the row's 4 streams, output_norm - the token path's head_prep)
                        gf::head_prep(pf_->R + (size_t) t * 4 * E, w_.at("output_norm.weight"), g.norm_eps, E,
                                      fast_->head_x, fast_->head_xq, fast_->cs);
                    else if (g.nh || g.ling || g.ds32 || g.lag_dense() || (g.memt && !g.dsv4()) || g.prism_block > 0) {   // (ling, ds32, muse, MemT's qwen35moe, the prism
                        // dense qwen35: R's row takes the last FFN, output_norm - the token path's head input)
                        gf::rms_q8(pf_->R + (size_t) t * 4 * E, pf_->ffn + (size_t) t * E, w_.at("output_norm.weight"),
                                   g.norm_eps, E, fast_->head_x, fast_->head_xq, fast_->cs);
                        if (!prism_q8(fast_->head_x, E, 1, fast_->head_xq, fast_->cs)) { err = "prism: the head rows"; return false; }
                    }
                    else
                    d41::head_prep(pf_->R + (size_t) t * 4 * E, pf_->pre2 + (size_t) t * 4,
                                   w_.at("output_norm.weight"), g.norm_eps, E,
                                   fast_->head_x, fast_->head_xq, fast_->cs);
                    gf::MvJob job = {ow.q, fast_->head_xq, fast_->head_x, sc_ + sc_logits, nullptr,
                                     1.0f, ow.type, E, g.n_vocab};
                    if (ow.type == 0) job.w = ow.f32;
                    const bool hd = q35d_head_split() ? q35d_head(fast_->head_xq, 1, sc_ + sc_logits, fast_->cs, err, fast_->head_x)
                                                      : gf::mv(&job, 1, fast_->cs);
                    if (hd && g.softcapped()) strata::kernels::ink::softcap(sc_ + sc_logits, g.n_vocab, g.ink_softcap, fast_->cs, g.logit_scale());
                    if (hd && g.ernie) ernie_multimax(sc_ + sc_logits, fast_->cs);
                    if (!hd ||
                        !glmfast::cuda_ok(cudaMemcpyAsync(logits.data(), sc_ + sc_logits,
                            logits.size() * sizeof(float), cudaMemcpyDeviceToHost, fast_->cs),
                            "prefill logits copy", err) ||
                        !glmfast::cuda_ok(cudaStreamSynchronize(fast_->cs), "prefill logits", err)) {
                        if (err.empty()) err = "prefill output head failed";
                        return false;
                    }
                    if (!prefill_logits(p0 + t, logits, err)) return false;
                }
            }
            pos_ = p0 + T;
            for (Glm5Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) m->pos_ = pos_;
            ++pf_->chunks;
            if (prefill_progress && c + 1 < nc && !prefill_progress(pos_ - pos_start, n)) {
                cancelled = true;
                break;
            }
        }
    } else {
        // THE PIPELINE: part k reads chunk c while part k - 1 reads chunk c + 1 - the residual rows cross each
        // boundary through the earlier part's two pinned host slots (slot c & 1 is free again once the next part has
        // copied chunk c - 2 in).  This thread runs the first part, one thread each the later ones.
        std::mutex mu;
        std::condition_variable cv;
        // produced[k]: chunks part k has put in its slots; consumed[k]: chunks part k + 1 has copied out of them
        std::vector<int> produced((size_t) np, 0), consumed((size_t) np, 0);
        bool stop = false;
        std::string stage_err;
        const auto fail = [&](std::string e) {
            std::lock_guard<std::mutex> lk(mu);
            if (stage_err.empty()) stage_err = std::move(e);
            stop = true;
            cv.notify_all();
        };
        // part k has read chunk c: its rows into its slot for part k + 1
        const auto hand_on = [&](int k, int c, int T) -> bool {
            Glm5Model* m = parts[(size_t) k];
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return consumed[(size_t) k] >= c - 1 || stop; });
                if (stop) return false;
            }
            std::string e;
            if (!m->hop_link_->send(HopLink::kPipe0 + (c & 1), m->pf_->R, (size_t) T * 4 * E * sizeof(float),
                                    m->fast_->cs, e)) {
                fail(e);
                return false;
            }
            if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prompt hop out", e)) {
                fail(e);
                return false;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                produced[(size_t) k] = c + 1;
            }
            cv.notify_all();
            return true;
        };
        std::vector<std::thread> later;
        for (int k = 1; k < np; ++k)
            later.emplace_back([&, k] {
                Glm5Model* m = parts[(size_t) k];
                const Glm5Model* up = parts[(size_t) k - 1];
                cudaSetDevice(m->dev_);
                for (int c = 0; c < nc; ++c) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return produced[(size_t) k - 1] > c || stop; });
                        if (stop) return;
                    }
                    const int T = chunk_len(c);
                    const int64_t p0 = pos_start + cs[(size_t) c];
                    std::string e2;
                    if (!up->hop_link_->recv(HopLink::kPipe0 + (c & 1), m->pf_->R, (size_t) T * 4 * E * sizeof(float),
                                             m->fast_->cs, e2)) {
                        fail(e2);
                        return;
                    }
                    if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prompt hop in", e2)) {
                        fail(e2);
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        consumed[(size_t) k - 1] = c + 1;
                    }
                    cv.notify_all();
                    std::vector<int32_t> nx;
                    bool ran;
                    if (up->next_port_ != nullptr) {   // (qwen4exp's split: the rows are in - the part runs them)
                        next_of(c, nx);
                        ran = up->next_port_->prompt(-1, p0, T, tokens.data() + cs[(size_t) c], nx.data(), false, e2);
                        cudaSetDevice(m->dev_);
                    } else {
                        m->pos_ = p0;
                        toks_to(m, c);
                        if (m->mtp_il_ >= 0 || m->q4d_ != nullptr) next_of(c, nx);
                        ran = m->prefill_half(p0, T, e2, nx.empty() ? nullptr : nx.data());
                    }
                    if (!ran) {
                        fail(e2.empty() ? "glm prefill: part " + std::to_string(k) + " failed" : e2);
                        return;
                    }
                    if (k + 1 < np) {
                        if (!hand_on(k, c, T)) return;
                        continue;
                    }
                    if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prompt pipeline", e2)) {
                        fail(e2);
                        return;
                    }
                    if (prefill_progress && c + 1 < nc &&
                        !prefill_progress(cs[(size_t) c + 1], n)) {
                        fail("cancelled");
                        return;
                    }
                }
            });
        cudaSetDevice(dev_);
        for (int c = 0; c < nc; ++c) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (stop) break;
            }
            const int T = chunk_len(c);
            const int64_t p0 = pos_start + cs[(size_t) c];
            if (!embed(c)) { fail(err); break; }
            std::string e1;
            if (!prefill_half(p0, T, e1)) {
                fail(e1.empty() ? "glm prefill: the head half failed" : e1);
                break;
            }
            if (!hand_on(0, c, T)) break;
            ++pf_->chunks;
        }
        for (auto& t : later) t.join();
        if (stop) {
            if (stage_err == "cancelled") {
                cancelled = true;
            } else {
                err = stage_err;
                return false;
            }
        }
        pos_ = pos_start + n;
        for (Glm5Model* m : parts) m->pos_ = pos_;
    }
    if (cancelled) {
        // a one-GPU (or serial split) prompt stops only between chunks, every layer of each part through the last
        // chunk read: its streams drained and no launch failed, the state is the one a prompt ending there leaves -
        // the caller may keep it (prefill_stopped_at).  The pipeline stops mid-chunk; V4.1's skip leaves the rows
        // before its end partial (the layers past yl need its last `keep` rows whole): neither is kept
        bool whole = !pipelined && cut == 0 && !prefill_logits;
        for (Glm5Model* m = this; whole && m != nullptr; m = m->split_next_.get()) {
            cudaSetDevice(m->dev_);
            whole = cudaStreamSynchronize(m->fast_->cs) == cudaSuccess &&
                    cudaStreamSynchronize(m->fast_->copy) == cudaSuccess;
        }
        cudaSetDevice(dev_);
        if (whole && gb::launch_errors() == 0 && strata::kernels::glmf::launch_errors() == 0) pf_stop_pos_ = pos_;
        err = "cancelled";
        return false;
    }
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prefill compute", err) ||
            !glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->copy), "glm prefill copies", err)) {
            cudaSetDevice(dev_);
            return false;
        }
    }
    if (gb::launch_errors() > 0 || strata::kernels::glmf::launch_errors() > 0) {
        err = "glm prefill: " + std::to_string(gb::launch_errors() + strata::kernels::glmf::launch_errors()) +
              " kernel launch(es) failed (see stderr)";
        return false;
    }
    cudaSetDevice(dev_);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pf_->ms += ms;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) m->pf_->tokens += n;
    if (pf_->xq_rows > 0)
        std::fprintf(stderr, "glm prefill: Q8_K x check: %llu of %llu host rows differ from the CPU quantizer's bytes\n",
                     (unsigned long long) pf_->xq_bad, (unsigned long long) pf_->xq_rows);
    static const bool verbose = getenv("STRATA_GLM_PREFILL_VERBOSE") != nullptr;
    if (verbose) {
        uint64_t sr = 0, sv = 0, sd = 0, rr = 0, rs = 0, ce = 0, cr = 0, pi = 0, pf = 0, ph = 0, pr = 0, ige = 0, igr = 0;
        double plan = 0, mc = 0;
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            sr += m->pf_->staged_ram;
            sv += m->pf_->staged_vram;
            ce += m->pf_->cpu_experts;
            cr += m->pf_->cpu_rows;
            mc += m->pf_->ms_cpu;
            sd += m->pf_->staged_disk;
            rr += m->pf_->rows_resident;
            rs += m->pf_->rows_staged;
            plan += m->pf_->ms_plan;
            pi += m->pf_->pre_issued;
            pf += m->pf_->pre_fed;
            ph += m->pf_->pre_hit;
            pr += m->pf_->pre_rows;
            ige += m->pf_->ig_experts;
            igr += m->pf_->ig_rows;
        }
        std::fprintf(stderr, "glm prefill: %lld tokens in %.1f ms (%.2f ms/token, %.0f tok/s) | staged experts: %llu vram, %llu "
                             "ram, %llu disk, %llu on the host (%llu rows, %.0f ms; %llu experts / %llu rows of them on the iGPU, %.4f ms a "
                             "row; split kappa %.2f, %.3f ms a CPU row), %llu prestaged "
                             "(%llu early, %llu routed, %llu rows) | rows resident %.1f%% | plan %.1f ms (cumulative)\n",
                     (long long) n, ms, ms / (double) n, 1000.0 * (double) n / ms, (unsigned long long) sv,
                     (unsigned long long) sr, (unsigned long long) sd, (unsigned long long) ce, (unsigned long long) cr, mc,
                     (unsigned long long) ige, (unsigned long long) igr, pf_->row_ms_ig, pf_->kappa,
                     pf_->row_ms, (unsigned long long) pi, (unsigned long long) pf, (unsigned long long) ph, (unsigned long long) pr,
                     100.0 * (double) rr / (double) std::max<uint64_t>(1, rr + rs), plan);
        if (pf_->x_flushed > 0)
            std::fprintf(stderr, "glm prefill: the exact prompt's combine ran as the window filled in %llu layers (not one "
                                 "order: STRATA_GLM_PREFILL_WINDOW=0 keeps one window)\n",
                         (unsigned long long) pf_->x_flushed);
    }
    // STRATA_GLM_PREFILL_PROF=1: the stages' GPU time so far, after every prompt, on one line --bench's report keeps
    // (the table at exit never reached a server's log: issue #43's 14 tok/s prompts on an RX 9060 XT had no breakdown)
    if (pf_->prof && !pf_->pacc.empty()) {
        std::vector<std::pair<double, std::string>> v;
        double tot = 0.0;
        for (auto& kv : pf_->pacc) {
            v.push_back({kv.second, kv.first});
            tot += kv.second;
        }
        std::sort(v.rbegin(), v.rend());
        const double nt = (double) std::max<int64_t>(1, pf_->tokens);
        std::string line;
        char buf[96];
        for (size_t i = 0; i < v.size() && i < 24; ++i) {
            std::snprintf(buf, sizeof buf, "%s%s %.3f", i ? ", " : "", v[i].second.c_str(), v[i].first / nt);
            line += buf;
        }
        std::fprintf(stderr, "glm prefill: %lld tokens so far, GPU stages %.3f ms a token (STRATA_GLM_PREFILL_PROF): %s | "
                             "host waits on disk %.3f, plan %.3f ms a token\n", (long long) pf_->tokens, tot / nt,
                     line.c_str(), pf_->ms_disk / nt, pf_->ms_plan / nt);
    }
    return true;
}


// a later part's side of PartPort::prompt (qwen4exp's splits): the chunk's rows from `in` (slot < 0: already in), its
// tokens, the layers here with the drafter's next tokens; chain: the rows on to the next part, which runs the rest
bool Glm5Model::part_prompt(HopLink* in, int slot, int64_t p0, int T, const int32_t* toks, const int32_t* next,
                            bool chain, std::string& err) {
    PrefillState* S = pf_;
    if (S == nullptr) {
        err = "glm split: a later part has no prompt path";
        return false;
    }
    const size_t hop = (size_t) T * 4 * g_.n_embd * sizeof(float);
    if (slot >= 0 && !in->recv(slot, S->R, hop, fast_->cs, err)) return false;
    cudaSetDevice(dev_);
    pos_ = p0;
    if (S->toks_d != nullptr)   // (pageable source: the copy completes before the call returns)
        cudaMemcpyAsync(S->toks_d, toks, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, fast_->cs);
    if (g_.v41 || g_.q4x) S->toks_h.assign(toks, toks + T);
    const bool drafter = mtp_il_ >= 0 || q4d_ != nullptr;
    if (!prefill_half(p0, T, err, drafter ? next : nullptr)) return false;
    if (!chain || next_port_ == nullptr) return true;
    const int s2 = slot >= 0 ? slot : (int) HopLink::kPrompt;
    return hop_link_->send(s2, S->R, hop, fast_->cs, err) && next_port_->prompt(s2, p0, T, toks, next, true, err);
}

}  // namespace strata::core
