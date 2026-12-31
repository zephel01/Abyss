// src/core/dsv4_verify.cu - deepseek4's verify window: T (1..kVerifyMax) tokens through the fast path at once, for
// speculative decoding (the engine's n-gram drafts, src/program/generate.cpp).
//
// The layer loop of fast_layers with T columns.  What is shared by the window:
//   * every dense GEMV (attention projections, q_b, wo_a / wo_b, the router and the shared expert's gate/up, the
//     output head) is one gf::mvn launch over the T columns - the weights are read once (DeepSeek V4 Flash's 6.7 GB
//     of them: 4.99 ms for one token, 5.10 for two on an RTX 5090);
//   * the CPU lane's requests: every token's route of a layer is issued before the first answer is awaited, so the
//     host works through the window's RAM-tier experts while the device runs the resident ones.
// What stays per token: the mHC reads, the attention's prep / compress / q_prep / indexer / attend (in position order:
// token t sees exactly positions <= p0 + t - a later token's ring rows and compressed rows are not visible to it), a
// route each, the resident experts' kernels and the CPU-lane combine.
// STRATA_DS4_SPEC_PIPE (default 1): the PIPELINED window instead - each token on its own stream through the
// single-token kernels, token t + 1 a stage behind token t: its attention of a layer runs while the CPU lane computes
// token t's RAM-tier experts of that layer, and token t's next layer runs while the lane does token t + 1's.  The
// dense weights are read once a token (no GEMV sharing), but the host's expert work - the window's largest cost -
// overlaps the device's instead of adding to it.  The order that keeps it exact: a token's attention of a layer
// waits for the previous token's (ring rows, compressor state), and the routes run in (layer, token) order (the
// request counter, the tier tables, the host's in-order answers).
// Rejected tokens are dropped by spec_rewind (the position only): the window ring has kSpecSlack spare rows, and the
// compressor rings / compressed caches are rewritten in position order before anything reads them.
// A layer split: the parts one after another (verify_part), as a token's - each part's last layer writes its columns'
// complete residuals, which cross to the next part through a pinned host buffer, the copies ordered by an event; the
// last part runs the head and keeps the logits and the argmax (verify_argmax / _sample / _logits read its buffers).
// deepseek41 (verify_part_v41, verify_attn_v41; one part, pipelined or batched as deepseek4's): fast_dsv41_attn's attention with the
// dense GEMVs over the columns; per column its two lagged pre buffers, its index selection and candidate blocks (a
// later layer of the same column reads them), and its Engram rows - read for every column before the layers, the
// n-gram history advancing over the window's tokens.  A rejected column leaves nothing a later position reads: the
// window ring has kSpecSlack spare rows, a KV slot's rows are written at their position's row and become visible only
// past it, and a ratio-2 slot parks a pair's first token in the pair's own entry (kV41PendRing).
#include "gemma4_state.hpp"
#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "nemochonk_carve.hpp"
#include "strata/kernels/nemotron_fast.hpp"
#include "strata/kernels/inkling_fast.hpp"
#include "strata/kernels/qsa27.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/dsv41_fast.hpp"
#include "strata/kernels/dsv4_fast.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/token_ban.hpp"
#include "strata/kernels/laguna_fast.hpp"
#include "strata/kernels/muse_fast.hpp"
#include "strata/kernels/ling_fast.hpp"
#include "strata/kernels/ling_fitq2_moe.hpp"
#include "strata/kernels/giga_fast.hpp"
#include "strata/kernels/ds32_fast.hpp"
#include "strata/kernels/raon_fast.hpp"
#include "strata/kernels/nemochonk_fast.hpp"
#include "strata/kernels/fp4_sparse_down.hpp"
#include "strata/kernels/qwen35_fast.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <map>
#include <vector>

namespace strata::core {

namespace gf = strata::kernels::glmf;
namespace ds = strata::kernels::dsv4;
namespace d41 = strata::kernels::dsv41;
namespace q35 = strata::kernels::q35;

namespace {
constexpr size_t kQ8 = 36;   // bytes of a q8_1 block (32 values)

ds::Rope layer_rope_v(const Glm5Geometry& g, bool comp) {
    if (!comp) return ds::make_rope(g.n_rot, g.rope_base, 1.0f, 0.0f, 0, 0.0f, 0.0f);
    return ds::make_rope(g.n_rot, g.comp_rope_base, 1.0f / g.yarn_factor, 1.0f, g.yarn_orig_ctx, g.yarn_beta_fast,
                         g.yarn_beta_slow);
}

// the window's buffers: [kVerifyMax] columns of each per-token activation, contiguous (column t at + t * width)
struct VerifyBuf {
    int TM = 0;
    float *R = nullptr;                       // [TM][2][hc * n_embd]: each token's residual pair
    float *x = nullptr, *mixer = nullptr, *ffn = nullptr, *pre = nullptr, *post = nullptr, *comb = nullptr;
    float* post_defer = nullptr;   // expert deferral: a column's FFN write weights of the layer whose part is deferred
    void* xq = nullptr;
    float *qr_raw = nullptr, *qr = nullptr, *kv_raw = nullptr, *iw = nullptr, *q = nullptr, *iq = nullptr;
    void* qr_q = nullptr;
    float *ckv[2] = {nullptr, nullptr}, *csc[2] = {nullptr, nullptr};
    float *o = nullptr, *oa = nullptr;
    void *oq = nullptr, *oaq = nullptr;
    float *rlog = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_out = nullptr;
    void* sh_hq = nullptr;
    float *head_x = nullptr, *logits = nullptr, *emb = nullptr;
    void* head_xq = nullptr;
    int* tok = nullptr;                       // device argmax per column
    int* tok_h = nullptr;                     // pinned, host-mapped (tok_hd: its device address)
    int* tok_hd = nullptr;
    // a sampled window's draws (verify_sample): all T columns in one sampler launch at column 0 into tok_h[32..],
    // row t with counter c0 + t - the same Philox draws the column-at-a-time path made (sp.counter + 1 a column)
    uint64_t samp_c0 = 0;
    uint64_t samp_gen = 0;   // the bias set's generation the draws were made under (token_ban.hpp)
    bool samp_ok = false;
    int* tok_in_h = nullptr;                  // the window's tokens, host-mapped for the embedding kernel
    int* tok_in_d = nullptr;
    float* emb_h = nullptr;                   // pinned [TM][n_embd]
    float* hop_h = nullptr;                   // a split: pinned [TM][hc * n_embd], the columns' residuals to the next part
    cudaEvent_t ev_hop = nullptr;
    std::vector<gf::MoeDev> md;               // a route plan per column (the shared tables, own plan arrays)
    gf::MoeColArgs* cols_d = nullptr;         // ... their plan / CPU-lane fields on the device (the column-batched experts)
    gf::MoeDev* md_d = nullptr;               // ... the columns' plans as set up (device: moe_wait_fetch_cols)
    unsigned int* route_sync = nullptr;       // [2] device, zero: moe_route_cols' ticket and turn counters
    std::vector<cudaGraphExec_t> q4g;         // qwen4exp: a layer's graph a window width ([layer][T], verify_part_q4x)
    std::vector<unsigned char> q4g_n;         // ... the windows seen before its capture (255: it did not capture)
    std::vector<uint64_t> q4g_sig;            // ... the route arguments it was captured with
    unsigned long long q4g_rep = 0, q4g_eager = 0, q4g_recap = 0;   // layers replayed / launched, re-captures
    unsigned long long q4g_pdl_ok = 0, q4g_pdl_no = 0;   // captures with PDL edges taken / refused (STRATA_Q4X_GRAPH_PDL)
    float* ffn_chk = nullptr;                 // STRATA_DS4_WIN_COLS_CHECK: the batched launch's FFN rows, then compared
    uint64_t chk_calls = 0, chk_cols = 0, chk_diff = 0;
    // per column, for the pipelined window's concurrent tokens: the mHC partials, the routed experts' h, the
    // indexer's scores / selection, the fetched experts' scratch slots (column 0: the token path's)
    float* hpart = nullptr;
    unsigned int* hcnt = nullptr;
    void* hq = nullptr;
    float* score = nullptr;
    int* sel = nullptr;
    void* scr = nullptr;
    size_t hpart_n = 0, hq_n = 0, score_n = 0;
    bool pipe = false;                        // the per-column scratch slots allocated: the pipelined window possible
    bool pipe_now = true;                     // this window pipelined (verify's choice, STRATA_DS4_SPEC_PIPE)
    // (the first part's) the kind kept on this machine, a width each (-1: still timing both): the kinds are close at
    // 3 columns and far apart at 6 (61 against 75 ms) - a choice made at one width does not hold at another
    int pipe_choice[Glm5Model::kVerifyMax + 1] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};
    // ... the timed windows' ms of each kind, by width (windows of different widths are not comparable: DSpark's
    // vary 2..6 columns, and 3 + 3 of mixed widths once kept the batched window at 78 ms against 56)
    std::vector<double> ms_pipe[Glm5Model::kVerifyMax + 1], ms_batch[Glm5Model::kVerifyMax + 1];
    cudaStream_t st[Glm5Model::kVerifyMax] = {};   // column t's stream (st[0]: the compute stream)
    cudaEvent_t ev_attn[Glm5Model::kVerifyMax] = {}, ev_route[Glm5Model::kVerifyMax] = {},
                ev_fin[Glm5Model::kVerifyMax] = {}, ev_start = nullptr;
    cudaEvent_t done = nullptr;
    int T = 0;                                // the last window's size
    // column t's CPU-lane answer of the last layer, left to its next attention-side hc3 read (verify_moe, as fast_moe's
    // STRATA_GLM_HC_CPU) - and the paced promotion copies, which go out after that read
    bool hc_cpu[Glm5Model::kVerifyMax] = {}, bg_after[Glm5Model::kVerifyMax] = {};
    // the pipelined window's scratch slot sets (8 VRAM slots a set): set 0 the token path's, sets 1..n_scr the
    // window's own - a group of columns runs on one stream, so its columns share their group's set.  deepseek41 (the
    // batched window only): a set a column up to kScrSets + 1 columns, so their SSD reads stay apart until the
    // column-batched expert launches read them (V4's pipelined window keeps 3 sets)
    static constexpr int kScrSets = 5;
    static constexpr int kScrMax = Glm5Model::kVerifyMax - 1;   // (inkling: a set every column of an 8-wide window)
    unsigned long long* scr_set[kScrMax + 1] = {};
    int n_scr = 0;
    // deepseek41, a column each: its two pre buffers ([0, 4) the attention side's, [4, 8) the FFN side's - the lagged
    // collapse), its index scores (ctx + 1), block maxima, chosen blocks and candidate mask (fast_dsv41_attn's v41_*)
    float* v41_pre = nullptr;
    float *v41_score = nullptr, *v41_bscore = nullptr;
    int* v41_bsel = nullptr;
    unsigned char* v41_keep = nullptr;
    size_t v41_score_n = 0, v41_b_n = 0;
    // qwen35moe: the window's rows a delta-net layer (its conv inputs, its prepped conv rows, its gates: the rewind
    // replays the kept rows from them), the states before the window (every delta-net layer's state and conv state),
    // the attention and recurrence scratch over the columns, the shared expert's gate logit a column
    int q35_layers = 0;                       // delta-net layers in this part
    int64_t q35_p0 = -1;                      // the last window's first position (-1: none)
    int32_t q35_toks[Glm5Model::kVerifyMax] = {};   // ... its tokens (the drafter's rows take the next ones)
    float *q35_qkv = nullptr, *q35_rows = nullptr, *q35_alpha = nullptr, *q35_beta = nullptr;
    float *q35_snap = nullptr, *q35_csnap = nullptr;
    float *q35_z = nullptr, *q35_o = nullptr, *q35_y = nullptr, *q35_qf = nullptr, *q35_k = nullptr, *q35_v = nullptr,
          *q35_q = nullptr, *q35_ao = nullptr, *q35_shg = nullptr, *q35_part = nullptr;
    float* lag_part = nullptr;                // laguna: the attention's key-split scratch over the columns
    void *q35_yq = nullptr, *q35_aoq = nullptr;
    float* lg_scr = nullptr;                  // ling: a column's KDA prep out (q | k | v) and its log decay (4 d_inner)
    // qwen4exp, a column each: the hyper-connection's normed streams (and q8_1), low rank, gates and the two injects;
    // the PLE's embedding rows, keys, values, postops scratch (q4_ple_qn ends as the rows the conv history takes - the
    // rewind replays the kept ones onto the history kept before the window, q4_ple_snap); the QSA indexer's raw keys,
    // queries, step records and query positions (and their pinned source)
    float *q4_xn = nullptr, *q4_lo = nullptr, *q4_gate = nullptr, *q4_inj[2] = {nullptr, nullptr}, *q4_sc = nullptr;
    void *q4_xnq = nullptr, *q4_loq = nullptr, *q4_embq = nullptr;
    float *q4_emb = nullptr, *q4_key = nullptr, *q4_val = nullptr, *q4_qn = nullptr, *q4_gated = nullptr,
          *q4_g4 = nullptr, *q4_ple_snap = nullptr, *q4_iraw = nullptr, *q4_iq = nullptr;
    int32_t *q4_steps = nullptr, *q4_steps_h = nullptr;
    // ... and a QSA layer each: its raw-key tail before the window and the columns' raw keys (a rejected column past a
    // block's end overwrote tail slots the block's kept cells still need: the rewind puts the tail back and appends
    // the kept columns' keys again)
    int q4_nattn = 0;
    float *q4_tsnap = nullptr, *q4_rawk = nullptr;
    bool q4_ple_on = false;                   // the last window ran the PLE (its rows and snapshot are valid)
    // glm5-next (verify_part_glm), a column each: the KDA layers' gated output (q8_1); the DSA layers' raw latent,
    // indexer key / gate rows, q, the attention's q8_1, its cells and pool scores; the dense FFN's gate / up / h.
    // A KDA layer x a column: its inputs (q, k, v, f_a, g_a, beta: glm_ki floats) - the rewind replays the kept columns
    // from them through the token path's kda_prep / kda_rec onto the state kept after column 0 (kda_bak_)
    int glm_rec = 0;                          // KDA layers in this part
    std::vector<int> glm_li;                  // layer -> its KDA index (-1: a DSA layer)
    size_t glm_ki = 0, glm_run = 0;           // floats: a (layer, column)'s inputs; a layer's S + conv state
    float* glm_kin = nullptr;
    void* glm_gq = nullptr;
    size_t glm_gq_b = 0, glm_aq_b = 0, glm_score_n = 0;
    float *glm_kv = nullptr, *glm_ik = nullptr, *glm_ig = nullptr, *glm_q = nullptr, *glm_score = nullptr;
    void* glm_aq = nullptr;
    int* glm_cells = nullptr;
    int glm_nsel = 0;
    float *glm_dg = nullptr, *glm_du = nullptr;
    void* glm_dhq = nullptr;
    int64_t glm_p0 = -1;                      // the last window's first position (-1: none)
    int32_t glm_toks[Glm5Model::kVerifyMax] = {};
    // the checks (STRATA_GLM_WINDOW_CHECK / _REWIND_CHECK / _MVN_CHECK): the KDA states before and after the window, a
    // replay's scratch state, a mv() reference's outputs
    float *chk_pre = nullptr, *chk_post = nullptr, *chk_ref = nullptr, *mvn_ref = nullptr;
    size_t mvn_ref_n = 0;
    // nemotron_h: a Mamba-2 layer x a column, ssm_in's rows (the rewind replays the kept ones); the layers' scan and conv
    // states before the window; the mixer's y, the shared expert's hidden (and q8_1), the attention's partials
    float *nh_zx = nullptr, *nh_snap = nullptr, *nh_csnap = nullptr, *nh_y = nullptr, *nh_sh = nullptr, *nh_part = nullptr;
    void *nh_yq = nullptr, *nh_shq = nullptr;
    void* q4pack = nullptr;   // muse: the window's Q4_K activations packed a dot call (gf::mvn_pack_scratch)
    size_t q4pack_n = 0;
    bool chk_pre_ok = false;
};
}  // namespace

static bool q35_exact(const Glm5Geometry& g);   // (qwen35's verify window: q35_mvn below)

bool Glm5Model::verify_ready() const {
    // every part of a split (the window runs part after part): the fast path, no draft block, prefetch or lookahead,
    // MoE layers; the head's weights on the last
    for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        const FastState* F = m->fast_;
        // (MemT, Nano and Flash: the windows do not read the memory - while a memory is on (ZERO / LOAD / a commit)
        // no drafts of any kind, n-gram ones included, a token at a time so a memory's answer is the token path's;
        // with the memory off (MEMT OFF, or none loaded yet) the windows as for the backbone alone.  Asked again at
        // every request, so OFF -> LOAD -> OFF switches them off and on)
        if (m->g_.memt && m->memt_using()) return false;
        if (m->g_.ernie) return false;   // (ERNIE-5.5: no verify window yet - every token on the token path)
        if (m->g_.gem4 && (m->split_next_ != nullptr || m != this || m->abl_loaded())) return false;   // (one part, no refusal edit)
        // (Muse-Glimmer: verify_part_q35's laguna columns with the token path's fused post norms - not with the refusal
        // edit, which works between them)
        if (m->g_.muse && m->abl_loaded()) return false;
        // (inkling: its window opt-in - STRATA_INK_DRAFT=1, ink_window; one part, no prefetch / lookahead)
        // (--parallel's lanes: the batch steps are windows too - ink_batch_step)
        if (m->g_.ink && (!(ink_draft_env() || inkd_ != nullptr || ink_par_ > 1) || m->split_next_ != nullptr || m != this))
            return false;
        if (F != nullptr && m->g_.arch == 0) {
            // glm5-next: one part, the batched window (STRATA_GLM_WINDOW=1); its NextN block allowed (the drafter);
            // no prefetch / lookahead / deferral / refusal edit; no EXL3 layers (verify_moe runs the ggml experts)
            if (!m->glm_window() || F->max_pf > 0 || F->n_ahead > 0 || F->defer || m->split_next_ != nullptr ||
                m != this || m->next_port_ != nullptr || m->abl_loaded())
                return false;
            for (int il = m->l0_; il < m->l1_; ++il)
                if (F->L[(size_t) il].exl3 || F->L[(size_t) il].idx_q_b_x.q != nullptr ||
                    F->L[(size_t) il].out.type == gf::kTypeBF16 || F->L[(size_t) il].ffn_down.type == gf::kTypeBF16)
                    return false;   // (a BF16 attn_output / dense ffn_down reads floats, the window's columns keep q8_1)
            continue;
        }
        if (m->g_.is_hy4()) {   // (hy4: verify_part_hy4, with or without its drafter; one part.  STRATA_HY4_WINDOW=0: off)
            static const bool on = [] { const char* v = getenv("STRATA_HY4_WINDOW"); return v == nullptr || std::atoi(v) != 0; }();
            if (!on || F == nullptr || F->max_pf > 0 || F->n_ahead > 0 || F->defer || m->split_next_ != nullptr || m != this ||
                m->next_port_ != nullptr || m->abl_loaded())
                return false;
            continue;
        }
        if (F == nullptr || !(m->g_.dsv4() || m->g_.qwen35()) || (m->mtp_il_ >= 0 && !m->g_.qwen35()) || F->max_pf > 0 ||
            F->n_ahead > 0) return false;
        if ((m->g_.v41 || m->g_.qwen35()) && F->defer) return false;   // (no deferral)
        // (one part; qwen4exp's window crosses a split as its token does: verify_part_q4x's hop)
        if ((m->g_.v41 || (m->g_.qwen35() && !m->g_.q4x)) && (m->split_next_ != nullptr || m != this)) return false;
        // (ling: one part, no refusal edit; the window serves its NextN drafter and the n-gram/copy repeats even
        // without a drafter - FITQ layers run through the FITQ expert path below)
        if (m->g_.ling && (m->split_next_ != nullptr || m != this || m->abl_loaded())) return false;
        // (nemochonk: the window only with its MTP drafter - verify_part_nc; one part, no refusal edit)
        if (m->g_.nh) {   // (nemotron_h: verify_part_nh - with or without a drafter; STRATA_NH_WINDOW=0: a token at a time)
            static const bool on = [] { const char* v = getenv("STRATA_NH_WINDOW"); return v == nullptr || std::atoi(v) != 0; }();
            if (!on || m->split_next_ != nullptr || m != this || m->abl_loaded() || F->cpu_plan != 0ull) return false;
        } else if (m->g_.nc && (m->mtp_il_ < 0 || m->nc_mt_ == nullptr || m->split_next_ != nullptr || m != this || m->abl_loaded()))
            return false;
        if (m->g_.ds32 && (m->g_.ds32_wide || m->split_next_ != nullptr || m != this || m->abl_loaded())) return false;   // (glm-loop: no window)
        if (m->g_.giga && (m->split_next_ != nullptr || m != this || m->abl_loaded())) return false;   // (one part, no refusal edit)
        for (int il = m->l0_; il < m->l1_; ++il)
            if (!F->L[(size_t) il].moe && !m->g_.q35_dense() && !m->g_.laguna && !m->g_.ling && !m->g_.nc && !m->g_.giga && !m->g_.ds32)   // (the dense
                return false;                  // qwen35: every layer dense; laguna, ling: the lead; nemochonk: by layer)
    }
    const Glm5Model* tail = verify_tail();
    const auto it = tail->ws_map_.find("output.weight");
    return it != tail->ws_map_.end() && it->second.type != 0;
}

bool Glm5Model::verify_warm(std::string& err) {
    bool ok = true;
    for (Glm5Model* m = this; m != nullptr && ok; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        ok = m->verify_alloc(err);
    }
    if (!ok) cudaGetLastError();   // (a failed cudaMalloc leaves its error behind)
    cudaSetDevice(dev_);
    return ok;
}

const Glm5Model* Glm5Model::verify_tail() const {
    const Glm5Model* t = this;
    while (t->split_next_) t = t->split_next_.get();
    return t;
}

// STRATA_GLM_WINDOW_PIPE (default 1): GLM-5.3's verify window pipelined (verify_part_glm: the columns in two groups on
// their own streams, one group's attention while the host computes the other's RAM-tier experts - the same tokens);
// 0: the batched window on one stream (the opt-in STRATA_GLM_WINDOW=2 window of v1.3.145 - v1.3.166)
static bool glm_window_pipe() {
    static const bool on = [] {
        const char* v = getenv("STRATA_GLM_WINDOW_PIPE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool Glm5Model::verify_alloc(std::string& err) {
    if (vb_ != nullptr) return true;
    const Glm5Geometry& g = g_;
    auto* V = new VerifyBuf();
    const int TM = kVerifyMax;
    V->TM = TM;
    const size_t E = (size_t) g.n_embd, D = (size_t) g.head_dim, HD = (size_t) g.n_head * D,
                 OL = (size_t) g.o_groups * g.o_lora, FF = (size_t) g.n_ff_exp * g.n_shared;
    bool ok = true;
    const auto f = [&](float*& p, size_t n) { ok = ok && cudaMalloc((void**) &p, n * TM * sizeof(float)) == cudaSuccess; };
    const auto b = [&](void*& p, size_t n) { ok = ok && cudaMalloc(&p, n * TM) == cudaSuccess; };
    ok = cudaMalloc((void**) &V->R, (size_t) TM * 2 * g.hc * E * sizeof(float)) == cudaSuccess;
    f(V->x, E); f(V->mixer, E); f(V->ffn, E); f(V->pre, 8); f(V->post, 8); f(V->comb, 16); f(V->post_defer, 8);
    b(V->xq, E / 32 * kQ8);
    f(V->qr_raw, g.q_lora); f(V->qr, g.q_lora); b(V->qr_q, (size_t) g.q_lora / 32 * kQ8);
    f(V->kv_raw, D); f(V->iw, g.idx_heads); f(V->q, HD); f(V->iq, (size_t) g.idx_heads * g.idx_key);
    for (int i = 0; i < 2; ++i) { f(V->ckv[i], 2 * D); f(V->csc[i], 2 * D); }
    f(V->o, HD); b(V->oq, HD / 32 * kQ8); f(V->oa, OL); b(V->oaq, OL / 32 * kQ8);
    f(V->rlog, g.n_expert); f(V->sh_g, FF); f(V->sh_u, FF); f(V->sh_out, E); b(V->sh_hq, FF / 32 * kQ8);
    f(V->head_x, E); b(V->head_xq, E / 32 * kQ8); f(V->logits, (size_t) g.n_vocab); f(V->emb, E);
    ok = ok && cudaMalloc((void**) &V->tok, 64 * sizeof(int)) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &V->tok_h, 64 * sizeof(int), cudaHostAllocMapped) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &V->tok_in_h, 64 * sizeof(int), cudaHostAllocMapped) == cudaSuccess;
    ok = ok && cudaHostGetDevicePointer((void**) &V->tok_hd, V->tok_h, 0) == cudaSuccess;
    ok = ok && cudaHostGetDevicePointer((void**) &V->tok_in_d, V->tok_in_h, 0) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &V->emb_h, (size_t) TM * E * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
    ok = ok && cudaEventCreateWithFlags(&V->done, cudaEventDisableTiming) == cudaSuccess;
    V->hpart_n = (size_t) (4 * E / 512) * 36 + 64;
    const int KS = std::max(8, g.n_exp_used);   // a column's route slots (8, or the top-k above it: qwen4exp 10)
    V->hq_n = (size_t) KS * g.n_ff_exp / 32 * kQ8;
    V->score_n = (size_t) std::max<int64_t>(64, max_ctx_ / 4 + 64);
    ok = ok && cudaMalloc((void**) &V->hpart, V->hpart_n * TM * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &V->hcnt, (size_t) 64 * TM) == cudaSuccess;
    ok = ok && cudaMalloc(&V->hq, V->hq_n * TM) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &V->score, V->score_n * TM * sizeof(float)) == cudaSuccess;
    ok = ok && cudaMalloc((void**) &V->sel, (size_t) g.idx_top_k * TM * sizeof(int)) == cudaSuccess;
    if (ok) cudaMemset(V->hcnt, 0, (size_t) 64 * TM);
    if (ok && g.qwen35()) {
        const size_t C = (size_t) g.ssm_conv_dim(), Vd = (size_t) g.ssm_inner, Sd = (size_t) g.ssm_state,
                     HV = (size_t) g.ssm_v_heads, KV = (size_t) g.attn_head_kv * D;
        int nrec = 0;
        for (int il = l0_; il < l1_; ++il) nrec += fast_->L[(size_t) il].recr ? 1 : 0;
        V->q35_layers = nrec;
        const size_t L = (size_t) std::max(nrec, 1);
        ok = cudaMalloc((void**) &V->q35_qkv, L * TM * C * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->q35_rows, L * TM * C * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->q35_alpha, L * TM * HV * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->q35_beta, L * TM * HV * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->q35_snap, L * Sd * HV * Sd * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->q35_csnap, L * C * (size_t) (g.d_conv - 1) * sizeof(float)) == cudaSuccess;
        f(V->q35_z, Vd); f(V->q35_o, Vd); f(V->q35_y, Vd); b(V->q35_yq, Vd / 32 * kQ8);
        f(V->q35_qf, 2 * HD); f(V->q35_k, KV); f(V->q35_v, KV); f(V->q35_q, HD); f(V->q35_ao, HD); b(V->q35_aoq, HD / 32 * kQ8);
        f(V->q35_shg, 1);
        ok = ok && cudaMalloc((void**) &V->q35_part,
                              (g.ling || g.nc || g.giga || g.ds32 ? (size_t) 64   // (ling: its MLA attends with ling_sc_ / ling_part_; nemochonk: a column at a time)
                                      : q35::attn_window_floats(g.n_head, (int) D, (int) std::max<int64_t>(max_ctx_, 1), (int) TM)) *
                                  sizeof(float)) == cudaSuccess;
        if (ok && g.ling) {   // ling: a column's KDA scratch, the dense lead layers' FFN rows
            ok = cudaMalloc((void**) &V->lg_scr, (size_t) 4 * g.d_inner() * sizeof(float)) == cudaSuccess;
            f(V->glm_dg, (size_t) g.n_ff_dense); f(V->glm_du, (size_t) g.n_ff_dense);
            b(V->glm_dhq, (size_t) g.n_ff_dense / 32 * kQ8);
        }
    }
    if (ok && g.gem4 && !gem4_win_alloc(err)) return false;
    if (ok && g.is_hy4() && !hy4_win_alloc(err)) return false;
    if (ok && g.nh) {
        size_t nm = 0;
        for (int il = l0_; il < l1_; ++il) nm += fast_->L[(size_t) il].nh_kind == 0 ? 1 : 0;
        nm = std::max<size_t>(nm, 1);
        const size_t DI = (size_t) g.nh_inner, FS = (size_t) g.n_ff_shexp;
        ok = cudaMalloc((void**) &V->nh_zx, nm * TM * (size_t) g.nh_in_proj() * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->nh_snap, nm * (size_t) g.ssm_state * DI * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->nh_csnap, nm * (size_t) g.nh_conv_ch() * (size_t) (g.d_conv - 1) * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->nh_part, strata::kernels::lag::attn_part_floats(TM, g.n_head, strata::kernels::lag::kMaxSplits) *
                                                  sizeof(float)) == cudaSuccess;
        f(V->nh_y, DI); b(V->nh_yq, DI / 32 * kQ8); f(V->nh_sh, FS); b(V->nh_shq, FS / 32 * kQ8);
    }
    if (ok && (g.giga || g.ds32)) {   // gigachat4, xing4.1: the dense lead layers' FFN rows
        f(V->glm_dg, (size_t) g.n_ff_dense); f(V->glm_du, (size_t) g.n_ff_dense);
        b(V->glm_dhq, (size_t) g.n_ff_dense / 32 * kQ8);
    }
    if (ok && g.q4x) {
        const size_t HE = (size_t) g.hc * E, LR = (size_t) g.hc_lr, ID = (size_t) g.idx_key, IH = (size_t) g.idx_heads;
        f(V->q4_xn, HE); b(V->q4_xnq, HE / 32 * kQ8); f(V->q4_lo, LR); b(V->q4_loq, (LR + 31) / 32 * kQ8);
        f(V->q4_gate, HE); f(V->q4_inj[0], 4); f(V->q4_inj[1], 4); f(V->q4_sc, 4);
        f(V->q4_emb, E); b(V->q4_embq, E / 32 * kQ8); f(V->q4_key, HE); f(V->q4_val, E); f(V->q4_qn, HE);
        f(V->q4_gated, HE); f(V->q4_g4, 4); f(V->q4_iraw, ID); f(V->q4_iq, IH * ID);
        ok = ok && cudaMalloc((void**) &V->q4_ple_snap, (size_t) strata::kernels::NG_HIST * HE * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->q4_steps, (size_t) TM * (4 + IH) * sizeof(int32_t)) == cudaSuccess &&
             cudaHostAlloc((void**) &V->q4_steps_h, (size_t) TM * (4 + IH) * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess;
        int na = 0;
        for (int il = l0_; il < l1_; ++il) na += fast_->L[(size_t) il].q4_tail != nullptr ? 1 : 0;
        V->q4_nattn = na;
        const size_t tail_rows = (size_t) strata::kernels::qsa_real_shapes().idx_block - 1;
        if (na > 0)
            ok = ok && cudaMalloc((void**) &V->q4_tsnap, (size_t) na * tail_rows * ID * sizeof(float)) == cudaSuccess &&
                 cudaMalloc((void**) &V->q4_rawk, (size_t) na * TM * ID * sizeof(float)) == cudaSuccess;
    }
    if (ok && g.qsa27 && !g.q4x && fast_->q27) {
        // Qwen3.8-27B QSA: the columns' indexer queries, step records and query positions, and each QSA layer's raw-key
        // tail before the window and the columns' raw keys (verify_rewind_q35)
        const size_t ID = (size_t) g.idx_key, IH = (size_t) g.idx_heads;
        f(V->q4_iq, IH * ID);
        ok = ok && cudaMalloc((void**) &V->q4_steps, (size_t) TM * (4 + IH) * sizeof(int32_t)) == cudaSuccess &&
             cudaHostAlloc((void**) &V->q4_steps_h, (size_t) TM * (4 + IH) * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess;
        int na = 0;
        for (int il = l0_; il < l1_; ++il) na += fast_->L[(size_t) il].q4_tail != nullptr ? 1 : 0;
        V->q4_nattn = na;
        if (na > 0)
            ok = ok && cudaMalloc((void**) &V->q4_tsnap, (size_t) na * 3 * ID * sizeof(float)) == cudaSuccess &&
                 cudaMalloc((void**) &V->q4_rawk, (size_t) na * TM * ID * sizeof(float)) == cudaSuccess;
    }
    if (ok && g.v41) {
        const size_t ctx = (size_t) std::max<int64_t>(max_ctx_, 1);
        V->v41_score_n = ctx + 1;
        V->v41_b_n = ctx / (size_t) g.cand_bs + 2;
        ok = cudaMalloc((void**) &V->v41_pre, (size_t) TM * 8 * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->v41_score, V->v41_score_n * TM * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->v41_bscore, V->v41_b_n * TM * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->v41_bsel, (size_t) g.cand_blocks * TM * sizeof(int)) == cudaSuccess &&
             cudaMalloc((void**) &V->v41_keep, V->v41_b_n * TM) == cudaSuccess;
        if (ok) cudaMemset(V->v41_keep, 0, V->v41_b_n * TM);
    }
    if (ok && g.arch == 0) {
        const size_t DI = (size_t) g.d_inner(), HDk = (size_t) g.kda_head_dim;
        V->glm_li.assign((size_t) g.n_layers + 1, -1);
        int nrec = 0;
        for (int il = l0_; il < l1_; ++il)
            if (fast_->L[(size_t) il].recr) V->glm_li[(size_t) il] = nrec++;
        V->glm_rec = nrec;
        V->glm_ki = (3 * DI + 2 * HDk + (size_t) g.n_head + 63) / 64 * 64;
        V->glm_run = DI * HDk + 3 * DI * (size_t) (g.d_conv - 1);
        V->glm_gq_b = DI / 32 * kQ8;
        V->glm_aq_b = (size_t) g.n_head * g.v_head / 32 * kQ8;
        V->glm_nsel = g.n_sel_max();
        V->glm_score_n = (size_t) std::max<int64_t>(64, max_ctx_ / std::max(1, g.idx_kpool) + 64);
        const size_t L = (size_t) std::max(nrec, 1);
        ok = cudaMalloc((void**) &V->glm_kin, L * TM * V->glm_ki * sizeof(float)) == cudaSuccess &&
             cudaMalloc((void**) &V->glm_cells, (size_t) V->glm_nsel * TM * sizeof(int)) == cudaSuccess &&
             cudaMalloc((void**) &V->glm_score, V->glm_score_n * TM * sizeof(float)) == cudaSuccess;
        b(V->glm_gq, V->glm_gq_b);
        f(V->glm_kv, (size_t) g.kv_lora); f(V->glm_ik, (size_t) g.idx_key); f(V->glm_ig, (size_t) g.idx_key);
        f(V->glm_q, (size_t) g.n_head * g.qk_nope); b(V->glm_aq, V->glm_aq_b);
        f(V->glm_dg, (size_t) g.n_ff_dense); f(V->glm_du, (size_t) g.n_ff_dense);
        b(V->glm_dhq, (size_t) g.n_ff_dense / 32 * kQ8);
        // the state after column 0 (the rewind's start): kda_bak_, the two-part decode's buffer (one layout)
        if (ok && nrec > 0 && kda_bak_ == nullptr)
            ok = cudaMalloc((void**) &kda_bak_, (size_t) nrec * V->glm_run * sizeof(float)) == cudaSuccess;
        std::fprintf(stderr, "glm verify: CUDA%d the window's buffers - %d KDA layers' replay inputs %.0f MB, the state "
                             "after column 0 %.0f MB\n", dev_, nrec,
                     (double) L * TM * V->glm_ki * 4 / 1048576.0, (double) nrec * V->glm_run * 4 / 1048576.0);
    }
    if (ok && g.laguna)
        ok = cudaMalloc((void**) &V->lag_part, strata::kernels::lag::attn_part_floats(TM, g.n_head,
                                                                                    strata::kernels::lag::kMaxSplits) *
                                                   sizeof(float)) == cudaSuccess;
    if (ok && (g.q35_dense() || g.laguna)) {   // the dense qwen35's FFN a column (laguna's layer 0): gate / up rows and the q8_1 h for down
        f(V->glm_dg, (size_t) g.n_ff_dense); f(V->glm_du, (size_t) g.n_ff_dense);
        b(V->glm_dhq, (size_t) g.n_ff_dense / 32 * kQ8);
    }
    // muse: the scratch of the window's packed Q4_K GEMVs (mvn_kernel_q4p) - a call's widest activations, the FFN's h
    if (ok && g.lag_dense()) {
        V->q4pack_n = gf::mvn_pack_bytes(std::max((int) g.n_ff_dense, (int) g.n_embd), TM);
        if (cudaMalloc(&V->q4pack, V->q4pack_n) != cudaSuccess) {
            cudaGetLastError();
            V->q4pack = nullptr;
            V->q4pack_n = 0;
        }
    }
    V->st[0] = fast_->cs;
    for (int t = 0; t < TM && ok; ++t) {
        if (t > 0) ok = cudaStreamCreateWithFlags(&V->st[t], cudaStreamNonBlocking) == cudaSuccess;
        for (cudaEvent_t* e : {&V->ev_attn[t], &V->ev_route[t], &V->ev_fin[t]})
            ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaEventCreateWithFlags(&V->ev_start, cudaEventDisableTiming) == cudaSuccess;
    // the per-column route plans: everything the route / wait / fetch / gate_up / down / cpu_wait kernels write per
    // route; the tables, the request counter, the rings, the scratch slots and the route counts stay shared
    V->md.assign((size_t) TM, fast_->md);
    for (int t = 0; t < TM && ok; ++t) {
        gf::MoeDev& m = V->md[(size_t) t];
        uint8_t* blk = nullptr;
        const size_t u = (size_t) KS * sizeof(unsigned long long);   // (64 bytes at 8 slots, as before)
        const size_t nb = 4 * u + 3 * 64 + E * sizeof(float);
        ok = cudaMalloc((void**) &blk, nb) == cudaSuccess;
        if (!ok) break;
        cudaMemset(blk, 0, nb);
        m.plan_ptr = (unsigned long long*) blk;
        m.fetch_src = (unsigned long long*) (blk + u);
        m.plan_w = (float*) (blk + 2 * u);
        m.plan_id = (int*) (blk + 3 * u);
        m.wait_seq = (unsigned int*) (blk + 4 * u);
        m.cpu_flag = (int*) (blk + 4 * u + 64);
        m.cpu_part = (float*) (blk + 4 * u + 192);
        if (fast_->md.cpu_seq != nullptr) m.cpu_seq = (unsigned int*) (blk + 4 * u + 128);
        m.xpart = nullptr;   // (the exact combine: a column's own fixed-point sum, STRATA_GLM_LANE_XC)
        if (fast_->xc && m.cpu_seq != nullptr) {
            const size_t xb = gf::xpart_floats(g.n_embd) * sizeof(float);
            ok = cudaMalloc((void**) &m.xpart, xb) == cudaSuccess;
            if (!ok) break;
            cudaMemset(m.xpart, 0, xb);
        }
        m.pf_src = fast_->pf_buf[0];
        m.pf_dst = fast_->pf_buf[0] + 8;
        m.pf_n = fast_->pf_n_buf[0];
    }
    if (ok) {   // the columns' plans for the experts in one launch a group (moe_gate_up_cols / moe_down_cols)
        std::vector<gf::MoeColArgs> ca((size_t) TM);
        for (int t = 0; t < TM; ++t) {
            const gf::MoeDev& m = V->md[(size_t) t];
            ca[(size_t) t] = gf::MoeColArgs{m.plan_ptr, m.plan_w, m.cpu_flag, m.cpu_part, m.plan_id, m.xpart, m.cpu_seq, m.cpu_ans};
        }
        ok = cudaMalloc((void**) &V->cols_d, ca.size() * sizeof(gf::MoeColArgs)) == cudaSuccess &&
             cudaMemcpy(V->cols_d, ca.data(), ca.size() * sizeof(gf::MoeColArgs), cudaMemcpyHostToDevice) == cudaSuccess;
        // (the fields the wait and the fetch read - the plan, the fetch sources, wait_seq, the response ring, the
        // tables - are fixed a column from here on)
        ok = ok && cudaMalloc((void**) &V->md_d, (size_t) TM * sizeof(gf::MoeDev)) == cudaSuccess &&
             cudaMemcpy(V->md_d, V->md.data(), (size_t) TM * sizeof(gf::MoeDev), cudaMemcpyHostToDevice) == cudaSuccess;
        ok = ok && cudaMalloc((void**) &V->route_sync, 256) == cudaSuccess && cudaMemset(V->route_sync, 0, 256) == cudaSuccess;
    }
    // the pipelined window's scratch slots (8 an extra column, an expert blob each): without them, the batched window
    size_t blob_max = 0;
    for (int il = l0_; il < l1_; ++il) blob_max = std::max(blob_max, fast_->L[(size_t) il].blob);
    const size_t sstride = (blob_max + 255u) & ~(size_t) 255u;
    // (sets for up to 4 groups: the 8-column window keeps 4 columns' worth, 192 MB a 8 MB blob)
    // (deepseek41, qwen35moe / qwen4exp: their windows are batched only - a set a column, up to kScrSets + 1 columns)
    // (inkling: every column its own set, so a full 8-row window - --parallel's batch above all - runs its experts in
    // the column-batched launches too; 7 columns and more went a launch a column, 4 launches each a layer)
    // (and Qwen4-35B-A3B with its DFlash 2, whose 7 drafts make 8 columns: 7-8 columns took ~2 ms a window more)
    const int NS = std::min(TM - 1, g.ink || g.nh || g.is_hy4() || (g.q4x && dflash_cut_width()) ? (int) VerifyBuf::kScrMax
                                          : g.v41 || g.qwen35() || g.arch == 0 ? (int) VerifyBuf::kScrSets : 3);
    V->scr_set[0] = fast_->md.scratch;
    if (ok && sstride > 0 && cudaMalloc(&V->scr, (size_t) NS * KS * sstride) == cudaSuccess) {
        for (int k = 1; k <= NS && ok; ++k) {
            std::vector<unsigned long long> sp((size_t) KS);
            for (int i = 0; i < KS; ++i)
                sp[(size_t) i] = (unsigned long long) ((uint8_t*) V->scr + ((size_t) (k - 1) * KS + i) * sstride);
            unsigned long long* d = nullptr;
            const size_t spb = sp.size() * sizeof(unsigned long long);
            ok = cudaMalloc((void**) &d, spb) == cudaSuccess &&
                 cudaMemcpy(d, sp.data(), spb, cudaMemcpyHostToDevice) == cudaSuccess;
            V->scr_set[k] = d;
        }
        for (int t = 1; t < TM; ++t) V->md[(size_t) t].scratch = V->scr_set[std::min(t, NS)];
        V->n_scr = NS;
        V->pipe = ok && (g.arch != 0 || glm_window_pipe());   // (glm5-next: STRATA_GLM_WINDOW_PIPE)
    } else {
        cudaGetLastError();
        std::fprintf(stderr, "deepseek4 verify: no VRAM for the pipelined window's scratch slots (%.0f MB) - batched\n",
                     (double) NS * KS * sstride / 1048576.0);
    }
    if (!ok) {
        cudaGetLastError();
        err = "deepseek4 verify: the window's buffers did not allocate";
        delete V;
        return false;
    }
    vb_ = V;
    return true;
}

bool Glm5Model::verify_attn(int il, int64_t p0, int tb, int T, cudaStream_t s, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const int D = g.head_dim, r = Ly.ratio, E = g.n_embd;
    const ds::Rope rope = layer_rope_v(g, r != 0), crope = layer_rope_v(g, true);
    const int HD = g.n_head * D, OL = g.o_groups * g.o_lora;
    // the columns tb.. (the window's buffers from column tb on)
    const size_t q8e = (size_t) (E / 32) * kQ8;
    void* const xq = (uint8_t*) V->xq + tb * q8e;
    float* const x = V->x + (size_t) tb * E;
    float* const qr_raw = V->qr_raw + (size_t) tb * g.q_lora;
    float* const qr = V->qr + (size_t) tb * g.q_lora;
    void* const qr_qb = (uint8_t*) V->qr_q + (size_t) tb * (g.q_lora / 32) * kQ8;
    float* const kv_raw = V->kv_raw + (size_t) tb * D;
    float* const iwb = V->iw + (size_t) tb * g.idx_heads;
    float* const ckv0 = V->ckv[0] + (size_t) tb * 2 * D;
    float* const csc0 = V->csc[0] + (size_t) tb * 2 * D;
    float* const ckv1 = V->ckv[1] + (size_t) tb * 2 * D;
    float* const csc1 = V->csc[1] + (size_t) tb * 2 * D;
    float* const qb = V->q + (size_t) tb * HD;
    float* const iqb = V->iq + (size_t) tb * g.idx_heads * g.idx_key;
    float* const ob = V->o + (size_t) tb * HD;
    void* const oqb = (uint8_t*) V->oq + (size_t) tb * (HD / 32) * kQ8;
    float* const oab = V->oa + (size_t) tb * OL;
    void* const oaqb = (uint8_t*) V->oaq + (size_t) tb * (OL / 32) * kQ8;
    float* const mixer = V->mixer + (size_t) tb * E;
    // 1. the projections of x, every column at once
    gf::MvJob j[gf::kMaxMvJobs];
    int nj = 0;
    const int cw = r == 4 ? 2 * D : D;
    j[nj++] = {Ly.q_a.q, xq, x, qr_raw, nullptr, 1.0f, Ly.q_a.type, E, g.q_lora};
    j[nj++] = {Ly.kv.q, xq, x, kv_raw, nullptr, 1.0f, Ly.kv.type, E, D};
    if (r != 0) {
        j[nj++] = {Ly.comp_kv.q, xq, x, ckv0, nullptr, 1.0f, Ly.comp_kv.type, E, cw, 0, 2 * D};
        j[nj++] = {Ly.comp_gate.q, xq, x, csc0, nullptr, 1.0f, Ly.comp_gate.type, E, cw, 0, 2 * D};
    }
    if (r == 4) {
        j[nj++] = {Ly.idx_comp_kv.q, xq, x, ckv1, nullptr, 1.0f, Ly.idx_comp_kv.type, E, 2 * g.idx_key, 0, 2 * D};
        j[nj++] = {Ly.idx_comp_gate.q, xq, x, csc1, nullptr, 1.0f, Ly.idx_comp_gate.type, E, 2 * g.idx_key, 0, 2 * D};
        j[nj++] = {Ly.idx_proj_f, nullptr, x, iwb, nullptr, 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads)),
                   gf::kTypeF32, E, g.idx_heads};
    }
    if (!ds_mvn(j, nj, T, s)) { err = "deepseek4 verify: attention projections"; return false; }
    // 2. per token, in position order: norms, RoPE, the ring writes, a block end's compression
    for (int t = 0; t < T; ++t) {
        const int p = (int) (p0 + tb + t);
        ds::PrepArgs a;
        a.qr_raw = qr_raw + (size_t) t * g.q_lora;
        a.q_a_norm = Ly.q_a_norm;
        a.qr = qr + (size_t) t * g.q_lora;
        a.qr_q = (uint8_t*) qr_qb + (size_t) t * (g.q_lora / 32) * kQ8;
        a.q_lora = g.q_lora;
        a.kv_raw = kv_raw + (size_t) t * D;
        a.kv_norm = Ly.kv_a_norm;
        a.raw = Ly.raw;
        a.ring = ds_ring_;
        a.head_dim = D;
        a.n_rot = g.n_rot;
        a.rope = rope;
        a.comp_rope = crope;
        a.p = p;
        a.eps = g.norm_eps;
        if (r != 0) {
            ds::Comp& c = a.comp[a.n_comp];
            c.ring_kv = Ly.ring_kv;
            c.ring_sc = Ly.ring_sc;
            c.cache = Ly.comp_cache;
            c.ape = Ly.comp_ape;
            c.norm = Ly.comp_norm;
            c.D = D;
            c.ratio = r;
            c.overlap = r == 4;
            a.comp_kv[a.n_comp] = ckv0 + (size_t) t * 2 * D;
            a.comp_sc[a.n_comp] = csc0 + (size_t) t * 2 * D;
            ++a.n_comp;
        }
        if (r == 4) {
            ds::Comp& c = a.comp[a.n_comp];
            c.ring_kv = Ly.iring_kv;
            c.ring_sc = Ly.iring_sc;
            c.cache = Ly.idx_cache;
            c.ape = Ly.idx_comp_ape;
            c.norm = Ly.idx_comp_norm;
            c.D = g.idx_key;
            c.ratio = 4;
            c.overlap = 1;
            a.comp_kv[a.n_comp] = ckv1 + (size_t) t * 2 * D;
            a.comp_sc[a.n_comp] = csc1 + (size_t) t * 2 * D;
            ++a.n_comp;
        }
        ds::prep(a, s);
        if (r != 0 && (p + 1) % r == 0) ds::compress(a, s);
    }
    // 3. q_b (and the indexer's q), every column at once
    gf::MvJob j2[2];
    int nj2 = 0;
    j2[nj2++] = {Ly.q_b.q, qr_qb, qr, qb, nullptr, 1.0f, Ly.q_b.type, g.q_lora, HD};
    if (r == 4)
        j2[nj2++] = {Ly.idx_q_b_q.q, qr_qb, qr, iqb, nullptr, 1.0f, Ly.idx_q_b_q.type, g.q_lora,
                     g.idx_heads * g.idx_key};
    if (!ds_mvn(j2, nj2, T, s)) { err = "deepseek4 verify: q_b"; return false; }
    // 4. per token: the per-head norm + RoPE, the indexer's top-k, the attention
    for (int t = 0; t < T; ++t) {
        const int c = tb + t, p = (int) (p0 + c);
        float* q = qb + (size_t) t * HD;
        float* iq = iqb + (size_t) t * g.idx_heads * g.idx_key;
        ds::q_prep(q, g.n_head, D, g.n_rot, rope, r == 4 ? iq : nullptr, g.idx_heads, g.idx_key, crope, p, g.norm_eps,
                   s);
        const int n_raw = std::min(p + 1, g.n_swa);
        int n_comp = 0;
        const int* sel = nullptr;
        if (r != 0) {
            const int n_vis = (p + 1) / r;
            static const bool idx_all = getenv("STRATA_DS4_IDX_ALL") != nullptr && std::atoi(getenv("STRATA_DS4_IDX_ALL")) != 0;
            if (r == 4 && n_vis > 0 && (idx_all || n_vis > g.idx_top_k)) {   // (as the token path: all rows below top_k)
                int* cs = V->sel + (size_t) c * g.idx_top_k;
                ds::indexer(iq, Ly.idx_cache, iwb + (size_t) t * g.idx_heads, g.idx_heads, g.idx_key, n_vis,
                            g.idx_top_k, V->score + (size_t) c * V->score_n, cs, s);
                n_comp = std::min(n_vis, g.idx_top_k);
                sel = cs;
            } else {
                n_comp = n_vis;
            }
        }
        ds::attend(q, Ly.raw, ds_ring_, n_raw, Ly.comp_cache, sel, n_comp, Ly.sinks, g.n_head, D, g.n_rot, rope, p,
                   ob + (size_t) t * HD, s, c, (uint8_t*) oqb + (size_t) t * (HD / 32) * kQ8);
    }
    // 5. the grouped output LoRA, every column at once (a group's rows of column t at o + t * HD + gi * gin)
    const int gin = g.n_head / g.o_groups * D;
    const size_t wrow = gf::row_bytes(Ly.out_a.type, gin);
    if (wrow == 0 || g.o_groups > gf::kMaxMvJobs) { err = "deepseek4 verify: wo_a type"; return false; }
    gf::MvJob jo[gf::kMaxMvJobs];
    for (int gi = 0; gi < g.o_groups; ++gi)
        jo[gi] = {(const uint8_t*) Ly.out_a.q + (size_t) gi * g.o_lora * wrow,
                  (const uint8_t*) oqb + (size_t) gi * (gin / 32) * kQ8, ob + (size_t) gi * gin,
                  oab + (size_t) gi * g.o_lora, nullptr, 1.0f, Ly.out_a.type, gin, g.o_lora, HD / 32, OL};
    if (!ds_mvn(jo, g.o_groups, T, s)) { err = "deepseek4 verify: wo_a"; return false; }
    gf::quantize_q8_1(oab, oaqb, T * OL, s);
    gf::MvJob jb = {Ly.out_b.q, oaqb, oab, mixer, nullptr, 1.0f, Ly.out_b.type, OL, E};
    if (!ds_mvn(&jb, 1, T, s)) { err = "deepseek4 verify: wo_b"; return false; }
    return true;
}

// deepseek41's attention for columns tb.. (fast_dsv41_attn with the dense GEMVs over the columns): the projections,
// then a token at a time in position order the norms, RoPE and window ring rows, a KV source's slot row (its pending
// pair in the pair's own ring entry), q's RoPE, the index scores / candidate blocks / top-k of an index source (into the
// column's own selection: the layers after it read that), the attention; then the output LoRA over the columns
bool Glm5Model::verify_attn_v41(int il, int64_t p0, int tb, int T, cudaStream_t s, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const int D = g.head_dim, r = Ly.ratio, E = g.n_embd;
    const ds::Rope rope = layer_rope_v(g, r != 0), crope = layer_rope_v(g, true);
    const int HD = g.n_head * D, OL = g.o_groups * g.o_lora;
    const size_t q8e = (size_t) (E / 32) * kQ8;
    void* const xq = (uint8_t*) V->xq + tb * q8e;
    float* const x = V->x + (size_t) tb * E;
    float* const qr_raw = V->qr_raw + (size_t) tb * g.q_lora;
    float* const qr = V->qr + (size_t) tb * g.q_lora;
    void* const qr_qb = (uint8_t*) V->qr_q + (size_t) tb * (g.q_lora / 32) * kQ8;
    float* const kv_raw = V->kv_raw + (size_t) tb * D;
    float* const iwb = V->iw + (size_t) tb * g.idx_heads;
    float* const ckv0 = V->ckv[0] + (size_t) tb * 2 * D;
    float* const csc0 = V->csc[0] + (size_t) tb * 2 * D;
    float* const qb = V->q + (size_t) tb * HD;
    float* const iqb = V->iq + (size_t) tb * g.idx_heads * g.idx_key;
    float* const ob = V->o + (size_t) tb * HD;
    void* const oqb = (uint8_t*) V->oq + (size_t) tb * (HD / 32) * kQ8;
    float* const oab = V->oa + (size_t) tb * OL;
    void* const oaqb = (uint8_t*) V->oaq + (size_t) tb * (OL / 32) * kQ8;
    float* const mixer = V->mixer + (size_t) tb * E;
    // 1. the projections of x: q_a, kv, the compressor (KV sources), the indexer's weights (index sources)
    gf::MvJob j[gf::kMaxMvJobs];
    int nj = 0;
    j[nj++] = {Ly.q_a.q, xq, x, qr_raw, nullptr, 1.0f, Ly.q_a.type, E, g.q_lora};
    j[nj++] = {Ly.kv.q, xq, x, kv_raw, nullptr, 1.0f, Ly.kv.type, E, D};
    if (Ly.kv_src) {
        j[nj++] = {Ly.comp_kv.q, xq, x, ckv0, nullptr, 1.0f, Ly.comp_kv.type, E, D, 0, 2 * D};
        if (r == 2) j[nj++] = {Ly.comp_gate.q, xq, x, csc0, nullptr, 1.0f, Ly.comp_gate.type, E, D, 0, 2 * D};
    }
    if (Ly.idx_src)
        j[nj++] = {Ly.idx_proj_f, nullptr, x, iwb, nullptr, 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads)),
                   gf::kTypeF32, E, g.idx_heads};
    if (!ds_mvn(j, nj, T, s)) { err = "deepseek41 verify: attention projections"; return false; }
    // 2. per token, in position order: qr's norm, kv's norm + RoPE into the window ring, then the KV source's row
    for (int t = 0; t < T; ++t) {
        const int p = (int) (p0 + tb + t);
        ds::PrepArgs a;
        a.qr_raw = qr_raw + (size_t) t * g.q_lora;
        a.q_a_norm = Ly.q_a_norm;
        a.qr = qr + (size_t) t * g.q_lora;
        a.qr_q = (uint8_t*) qr_qb + (size_t) t * (g.q_lora / 32) * kQ8;
        a.q_lora = g.q_lora;
        a.kv_raw = kv_raw + (size_t) t * D;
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
            pa.v = ckv0 + (size_t) t * 2 * D;
            pa.g = r == 2 ? csc0 + (size_t) t * 2 * D : nullptr;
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
    }
    // 3. q_b (and the indexer's q), every column at once
    gf::MvJob j2[2];
    int nj2 = 0;
    j2[nj2++] = {Ly.q_b.q, qr_qb, qr, qb, nullptr, 1.0f, Ly.q_b.type, g.q_lora, HD};
    if (Ly.idx_src)
        j2[nj2++] = {Ly.idx_q_b_q.q, qr_qb, qr, iqb, nullptr, 1.0f, Ly.idx_q_b_q.type, g.q_lora,
                     g.idx_heads * g.idx_key};
    if (!ds_mvn(j2, nj2, T, s)) { err = "deepseek41 verify: q_b"; return false; }
    // 4. per token: RoPE (no per-head norm), the keys - the window, and the slot's visible rows (all of them up to
    // top_k; beyond, the column's top-k: this layer's own when it is an index source, its last index source's
    // otherwise) - and the attention
    for (int t = 0; t < T; ++t) {
        const int c = tb + t, p = (int) (p0 + c);
        float* q = qb + (size_t) t * HD;
        float* iq = iqb + (size_t) t * g.idx_heads * g.idx_key;
        d41::q_rope(q, g.n_head, D, g.n_rot, rope, Ly.idx_src ? iq : nullptr, g.idx_heads, g.idx_key, crope, p, s);
        const int n_raw = std::min(p + 1, g.n_swa);
        int n_comp = 0;
        const int* sel = nullptr;
        if (r != 0) {
            const int n_vis = (p + 1) / r;
            if (n_vis > g.idx_top_k) {
                int* cs = V->sel + (size_t) c * g.idx_top_k;
                if (Ly.idx_src) {
                    float* sc = V->v41_score + (size_t) c * V->v41_score_n;
                    unsigned char* keep = V->v41_keep + (size_t) c * V->v41_b_n;
                    ds::indexer_scores(iq, Ly.idx_cache, iwb + (size_t) t * g.idx_heads, g.idx_heads, n_vis, sc, s);
                    if (il == g.cand_layer && n_vis > g.cand_blocks * g.cand_bs)
                        d41::candidates(sc, n_vis, g.cand_bs, g.cand_blocks, V->v41_bscore + (size_t) c * V->v41_b_n,
                                        V->v41_bsel + (size_t) c * g.cand_blocks, keep, s);
                    if (il > g.cand_layer && n_vis > g.cand_blocks * g.cand_bs)
                        d41::candidate_mask(sc, n_vis, g.cand_bs, keep, s);
                    ds::indexer_select(sc, n_vis, g.idx_top_k, cs, s);
                }
                n_comp = g.idx_top_k;
                sel = cs;
            } else {
                n_comp = n_vis;
            }
        }
        ds::attend(q, Ly.raw, ds_ring_, n_raw, Ly.comp_cache, sel, n_comp, Ly.sinks, g.n_head, D, g.n_rot, rope, p,
                   ob + (size_t) t * HD, s, c, (uint8_t*) oqb + (size_t) t * (HD / 32) * kQ8);
    }
    // 5. the grouped output LoRA, every column at once (a group's rows of column t at o + t * HD + gi * gin)
    const int gin = g.n_head / g.o_groups * D;
    const size_t wrow = gf::row_bytes(Ly.out_a.type, gin);
    if (wrow == 0 || g.o_groups > gf::kMaxMvJobs) { err = "deepseek41 verify: wo_a type"; return false; }
    gf::MvJob jo[gf::kMaxMvJobs];
    for (int gi = 0; gi < g.o_groups; ++gi)
        jo[gi] = {(const uint8_t*) Ly.out_a.q + (size_t) gi * g.o_lora * wrow,
                  (const uint8_t*) oqb + (size_t) gi * (gin / 32) * kQ8, ob + (size_t) gi * gin,
                  oab + (size_t) gi * g.o_lora, nullptr, 1.0f, Ly.out_a.type, gin, g.o_lora, HD / 32, OL};
    if (!ds_mvn(jo, g.o_groups, T, s)) { err = "deepseek41 verify: wo_a"; return false; }
    gf::quantize_q8_1(oab, oaqb, T * OL, s);
    gf::MvJob jb = {Ly.out_b.q, oaqb, oab, mixer, nullptr, 1.0f, Ly.out_b.type, OL, E};
    if (!ds_mvn(&jb, 1, T, s)) { err = "deepseek41 verify: wo_b"; return false; }
    abl_apply(il, 0, mixer, T, E, s);
    return true;
}

// verify_moe's first launch: the router's logits (and, STRATA_GLM_SH_LATE=0, the shared expert's gate / up) of the
// columns tb .. tb + T - 1 - apart, so a layer's graph can carry it (verify_part_q4x)
// the shared expert's gate row goes with the router's launch (verify_moe_router): the router alone there and in floats
// (one mvn_kernel_f launch for both).  STRATA_GLM_SHG_EARLY=0: a launch of its own in verify_moe
template <typename G, typename L>
static bool verify_sh_gate_early(const G& g, const L& Ly, bool router_alone) {
    static const bool on = [] { const char* v = getenv("STRATA_GLM_SHG_EARLY"); return v == nullptr || std::atoi(v) != 0; }();
    return on && router_alone && g.qwen35() && Ly.sh_gate_w != nullptr &&
           (Ly.router_type == gf::kTypeF32 || Ly.router_type == gf::kTypeBF16);
}
// STRATA_Q4X_HEAD_COLS (default 1): a window's router, routes and shared expert's gate / up in one launch
// (gf::moe_route_cols' head: the same bits), Qwen4-35B-A3B's shapes on NVIDIA sm_90+
bool Glm5Model::q4x_head_cols(int il, int T) const {
#if defined(STRATA_USE_HIP)
    (void) il; (void) T;
    return false;
#else
    static const bool on = [] {
        const char* v = getenv("STRATA_Q4X_HEAD_COLS");
        int dev = 0, cc = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev);
        // (the settings with which moe_route_cols does not launch, or is not asked to: the launches one by one)
        const auto set = [](const char* n) { const char* e = getenv(n); return e != nullptr && std::atof(e) > 0.0; };
        const char* rc = getenv("STRATA_GLM_ROUTE_COLS");
        return cc >= 9 && (v == nullptr || std::atoi(v) != 0) && (rc == nullptr || std::atoi(rc) != 0) &&
               !set("STRATA_GLM_ROUTE_EARLY") && !set("STRATA_GLM_ROUTE_AFFINITY") && !set("STRATA_GLM_ROUTE_AFFINITY_RAM");
    }();
    const Glm5Geometry& g = g_;
    const auto& Ly = fast_->L[(size_t) il];
    const auto* V = (const VerifyBuf*) vb_;
    return on && g.q4x && T >= 2 && T <= 8 && g.n_embd == 2048 && g.n_expert == 256 && g.n_ff_exp * g.n_shared == 512 &&
           Ly.router_type == gf::kTypeF32 && Ly.sh_gate_w != nullptr && Ly.sh_gate.type == 8 && Ly.sh_up.type == 8 &&
           ((uintptr_t) Ly.sh_gate.q & 1) == 0 && ((uintptr_t) Ly.sh_up.q & 1) == 0 && Ly.sh_down.q != nullptr &&
           Ly.sh_down.type != gf::kTypeBF16 && Ly.sh_down.type != gf::kTypeF32 && Ly.tid2eid == nullptr &&
           g.n_exp_used == 8 && g.gating == 2 && Ly.router_bias == nullptr &&
           verify_sh_late() && V->route_sync != nullptr && !fast_->prof_on;
#endif
}
bool Glm5Model::verify_moe_router(int il, int tb, int T, cudaStream_t s, std::string& err) {
    FastState* F = fast_;
    if (tb == 0 && q4x_head_cols(il, T)) return true;   // (verify_moe's one launch)
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, FFs = g.n_ff_exp * g.n_shared;
    const size_t q8e = (size_t) (E / 32) * kQ8;
    gf::MvJob j[3];
    j[0] = {Ly.router, nullptr, V->x + (size_t) tb * E, V->rlog + (size_t) tb * g.n_expert, nullptr, 1.0f,
            Ly.router_type, E, g.n_expert};   // (as fast_moe: deepseek4's BF16, deepseek41's F32)
    j[1] = {Ly.sh_gate.q, (uint8_t*) V->xq + tb * q8e,
            Ly.sh_gate.type == strata::kernels::fitq::kTypeFITQ ? V->x + (size_t) tb * E : nullptr,
            V->sh_g + (size_t) tb * FFs, nullptr, 1.0f, Ly.sh_gate.type, E, FFs};
    j[2] = {Ly.sh_up.q, (uint8_t*) V->xq + tb * q8e,
            Ly.sh_up.type == strata::kernels::fitq::kTypeFITQ ? V->x + (size_t) tb * E : nullptr,
            V->sh_u + (size_t) tb * FFs, nullptr, 1.0f, Ly.sh_up.type, E, FFs};
    int nj = verify_sh_late() && FFs > 0 ? 1 : 3;
    // the shared expert's gate row with the router's (as fast_moe): a launch of its own - one block, one row - held the
    // experts' launch back ~6 us a layer (RTX 5090)
    if (verify_sh_gate_early(g, Ly, nj == 1))
        j[nj++] = {Ly.sh_gate_w, nullptr, V->x + (size_t) tb * E, V->q35_shg + tb, nullptr, 1.0f, gf::kTypeF32, E, 1};
    if (!(g.arch == 0 || g.ink || g.ling || g.giga || g.ds32 ? glm_mvn(j, nj, T, s) : g.q4x ? q4x_mvn(j, nj, T, s) : g.dsv4() ? ds_mvn(j, nj, T, s) : q35_mvn(j, nj, T, s))) { err = "deepseek4 verify: router / shared expert"; return false; }
    return true;
}

void Glm5Model::verify_report() const {
    const auto* V = (const VerifyBuf*) vb_;
    if (V == nullptr || V->q4g_rep + V->q4g_eager == 0) return;
    size_t n = 0;
    for (auto e : V->q4g) n += e != nullptr;
    std::fprintf(stderr, "qwen4exp verify graphs CUDA%d: %llu layer segments replayed, %llu launched (%.1f%% replayed), %zu "
                         "graphs, %llu re-captured for new route arguments; captures with PDL edges %llu, refused %llu\n",
                 dev_, V->q4g_rep, V->q4g_eager, 100.0 * (double) V->q4g_rep / (double) (V->q4g_rep + V->q4g_eager), n,
                 V->q4g_recap, V->q4g_pdl_ok, V->q4g_pdl_no);
}

bool Glm5Model::verify_sh_late() {
    static const bool sh_late = [] {
        const char* v = getenv("STRATA_GLM_SH_LATE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return sh_late;
}

bool Glm5Model::verify_moe(int il, int tb, int T, const std::vector<int32_t>& toks, cudaStream_t s,
                           cudaEvent_t wait_ev, cudaEvent_t done_ev, std::string& err, bool router_done, bool graphed) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const bool own_sh = g.is_hy4();   // (hy4: its shared expert reads the residual, not the latent - hy4_win_*'s own)
    const int E = g.n_embd, FFs = own_sh ? 0 : g.n_ff_exp * g.n_shared, k = g.n_exp_used;
    const size_t q8e = (size_t) (E / 32) * kQ8;
    const auto* shd_q = own_sh ? nullptr : Ly.sh_down.q;
    // (ling: its per-layer SwiGLU limits, as fast_moe - the other models keep the one value they always passed)
    const float lim_e = g.ling ? g.lim_exp(il) : g.swiglu_exp, lim_s = g.ling ? g.lim_shexp(il) : g.swiglu_shexp;
    const bool fitq_l = Ly.fitq;
    const float lim_fq = [&] {
        float lim = lim_e;
        if (lim <= -1048576.0f) lim = -lim - 1048576.0f;
        else if (!(lim > 0.0f) || !std::isfinite(lim)) lim = 0.0f;
        return lim;
    }();
    gf::MvJob j[3];
    j[0] = {Ly.router, nullptr, V->x + (size_t) tb * E, V->rlog + (size_t) tb * g.n_expert, nullptr, 1.0f,
            Ly.router_type, E, g.n_expert};   // (as fast_moe: deepseek4's BF16, deepseek41's F32)
    j[1] = {Ly.sh_gate.q, (uint8_t*) V->xq + tb * q8e, nullptr, V->sh_g + (size_t) tb * FFs, nullptr, 1.0f,
            Ly.sh_gate.type, E, FFs};
    j[2] = {Ly.sh_up.q, (uint8_t*) V->xq + tb * q8e, nullptr, V->sh_u + (size_t) tb * FFs, nullptr, 1.0f,
            Ly.sh_up.type, E, FFs};
    // the shared expert's gate/up after the routes, as the token path does (fast_moe, STRATA_GLM_SH_LATE)
    // a BF16 / F32 shared expert (hy_v3's GGUFs): its GEMVs read floats - a column at a time below (fast_moe's sh_f),
    // its down not in the experts' launches
    const bool sh_f = FFs > 0 && shd_q != nullptr &&
                      (Ly.sh_down.type == gf::kTypeBF16 || Ly.sh_down.type == gf::kTypeF32 ||
                       Ly.sh_down.type == strata::kernels::fitq::kTypeFITQ);
    const bool late = (verify_sh_late() || sh_f) && FFs > 0;
    const void* sh_dn = sh_f ? nullptr : shd_q;   // (the down the experts' launches compute)
    if (!router_done && !verify_moe_router(il, tb, T, s, err)) return false;
    const bool lane = F->cpu_plan != 0ull && F->cpu_fmt[(size_t) il].n_ff > 0;
    static const int promote_min = [] {
        const char* v = getenv("STRATA_GLM_PROMOTE_MIN");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    static const int pf_rank = [] {
        const char* v = getenv("STRATA_GLM_PREFETCH_RANK");
        return v != nullptr ? std::max(1, std::atoi(v)) : 0;
    }();
    // every token's route first: the CPU lane has the whole window's RAM-tier experts queued before any wait
    if (wait_ev != nullptr) cudaStreamWaitEvent(s, wait_ev, 0);
    // the expert helper's experts go to the CPU lane's request too (it hands them to the helper GPU, #24)
    const uint8_t* helper_owned = F->expert_helper && F->expert_helper->active && !F->expert_helper->failed ?
                                  F->expert_helper->owned_d : nullptr;
    const unsigned int helper_promote = helper_owned ? expert_helper_promote() : 0u;
    for (int t = tb; t < tb + T; ++t) {
        V->md[(size_t) t].helper_owned = helper_owned;
        V->md[(size_t) t].helper_promote = helper_promote;
    }
    // STRATA_GLM_ROUTE_COLS (default on for qwen4exp): the columns' routes in one launch (gf::moe_route_cols: the same
    // plans in the same order; a launch a column took 48 x T launches a window, ~13 us each on a DGX Spark)
    static const int route_cols = [] {
        const char* v = getenv("STRATA_GLM_ROUTE_COLS");
        return v == nullptr ? -1 : std::atoi(v) != 0 ? 1 : 0;
    }();
    // STRATA_GLM_ROUTE_QUIET (default on for inkling and qwen4exp): a launch whose columns write no shared state (every expert
    // resident, no CPU lane) routes them all at once - the same plans and requests (gf::moe_route_cols' quiet)
    static const int route_quiet = [] {
        const char* v = getenv("STRATA_GLM_ROUTE_QUIET");
        return v == nullptr ? -1 : std::atoi(v) != 0 ? 1 : 0;
    }();
    // (from STRATA_GLM_ROUTE_QUIET_MIN columns, default 4: at 2 the meeting cost more than the one turn it saves -
    // 7.82 -> 8.02 ms a step; 4: 11.03 -> 10.97, 8: 16.96 -> 16.42, inkling --parallel, RTX 5090)
    // (qwen4exp: on from 2 columns - with the routes' plan early the meeting costs less than one turn: MTP 3-column
    // windows and DFlash 2's, RTX 5090)
    static const int route_quiet_min = [] { const char* v = getenv("STRATA_GLM_ROUTE_QUIET_MIN"); return v ? std::atoi(v) : -1; }();
    const int quiet_min = route_quiet_min >= 0 ? route_quiet_min : g.q4x ? 2 : 4;
    bool routed = false, headed = false;
    if ((route_cols < 0 ? g.q4x || g.ink || g.gem4 || g.giga || g.is_hy4() : route_cols != 0) && !g.ling && T > 1 && (late || FFs == 0) && V->route_sync != nullptr &&
        !F->prof_on) {
        const int* hid[8] = {};
        for (int t = 0; t < T && t < 8; ++t)
            hid[t] = Ly.tid2eid != nullptr ? Ly.tid2eid + (size_t) toks[(size_t) (tb + t)] * k : nullptr;
        gf::HeadCols hc{};
        const bool head = tb == 0 && q4x_head_cols(il, T);
        if (head)
            hc = {(const float*) Ly.router, (const float*) Ly.sh_gate_w, Ly.sh_gate.q, Ly.sh_up.q, V->xq, V->q35_shg, V->sh_g,
                  V->sh_u, V->sh_hq, lim_s};
        routed = gf::moe_route_cols(V->rlog + (size_t) tb * g.n_expert, (size_t) g.n_expert, Ly.router_bias, g.n_expert,
                                    k, g.w_scale, g.norm_w != 0, F->tier_of(il), V->x + (size_t) tb * E, (size_t) E,
                                    V->md.data() + tb, T, V->route_sync, s, fast_skip_from(il),
                                    lane ? F->cpu_plan : 0ull, promote_min, pf_rank, g.gating, hid, fast_skip_w(il),
                                    F->tail_skip_disk ? 1 : 0, (route_quiet < 0 ? g.ink || g.q4x || g.gem4 || g.giga || g.is_hy4() : route_quiet != 0) && T >= quiet_min,
                                    head ? &hc : nullptr);
        if (routed) F->expected += T;
        headed = head && routed;
        if (head && !routed) { err = "verify: the window's one-launch routes"; return false; }
    }
    for (int t = tb; t < tb + T && !routed; ++t) {
        // (ling: the groups' mask on the column's selection, as fast_moe - ling_bias_ is one buffer, the routes in order)
        const float* rbias = g.ling && g.ling_group > 1
                                 ? ling_group_bias(il, V->rlog + (size_t) t * g.n_expert, Ly.router_bias, s)
                                 : Ly.router_bias;
        gf::moe_route(V->rlog + (size_t) t * g.n_expert, rbias, g.n_expert, k, g.w_scale, g.norm_w != 0, F->tier_of(il),
                      V->x + (size_t) t * E, E, V->md[(size_t) t], late ? nullptr : V->sh_g + (size_t) t * FFs,
                      late ? nullptr : V->sh_u + (size_t) t * FFs, lim_s, late ? 0 : FFs,
                      (uint8_t*) V->sh_hq + (size_t) t * (FFs / 32) * kQ8,
                      s, nullptr, nullptr, 0, nullptr, nullptr, 0, fast_skip_from(il), lane ? F->cpu_plan : 0ull, promote_min, pf_rank,
                      g.gating, Ly.tid2eid != nullptr ? Ly.tid2eid + (size_t) toks[(size_t) t] * k : nullptr,
                      fast_skip_w(il), F->tail_skip_disk ? 1 : 0, nullptr, tb + T - 1 - t);   // (the columns after
                                    // this one: the CPU lane answers a batched window's columns together; the disk
                                    // tail skip as the token path's)
        ++F->expected;
    }
    if (late && sh_f) {
        for (int t = tb; t < tb + T; ++t) {
            float* sg = V->sh_g + (size_t) t * FFs;
            gf::MvJob sj[2] = {{Ly.sh_gate.q, (uint8_t*) V->xq + t * q8e, V->x + (size_t) t * E, sg, nullptr, 1.0f,
                                Ly.sh_gate.type, E, FFs},
                               {Ly.sh_up.q, (uint8_t*) V->xq + t * q8e, V->x + (size_t) t * E, V->sh_u + (size_t) t * FFs,
                                nullptr, 1.0f, Ly.sh_up.type, E, FFs}};
            if (!gf::mv(sj, 2, s)) { err = "verify: shared expert"; return false; }
            gf::swiglu_f32(sg, V->sh_u + (size_t) t * FFs, lim_s, FFs, sg, s);
            const gf::MvJob sd = {shd_q, (uint8_t*) V->sh_hq + (size_t) t * (FFs / 32) * kQ8, sg,
                                  V->sh_out + (size_t) t * E, nullptr, 1.0f, Ly.sh_down.type, FFs, E};
            if (!gf::mv(&sd, 1, s)) { err = "verify: shared expert down"; return false; }
        }
    } else if (late && !headed) {
        if (!(g.arch == 0 || g.ink || g.ling || g.giga || g.ds32 ? glm_mvn(j + 1, 2, T, s) : g.q4x ? q4x_mvn(j + 1, 2, T, s) : g.dsv4() ? ds_mvn(j + 1, 2, T, s) : q35_mvn(j + 1, 2, T, s))) { err = "deepseek4 verify: shared expert"; return false; }
        gf::sh_swiglu(V->sh_g + (size_t) tb * FFs, V->sh_u + (size_t) tb * FFs, lim_s, T * FFs,
                      (uint8_t*) V->sh_hq + (size_t) tb * (FFs / 32) * kQ8, s);
    }
    if (F->prof_on) F->mark("vm_route_shexp");
    // ... then each token's resident experts (its own plan and h) ...
    static const bool wait_fetch = [] {   // STRATA_GLM_WAIT_FETCH, as fast_moe's
        const char* v = getenv("STRATA_GLM_WAIT_FETCH");
#if defined(STRATA_USE_HIP)
        return v == nullptr || std::atoi(v) != 0;
#else
        return v != nullptr && std::atoi(v) != 0;
#endif
    }();
    // STRATA_DS4_WIN_COLS (default 1): the columns' resident experts in one gate/up and one down launch (the same
    // blocks as a launch a column: the same sums) - a column's ~4 resident experts a layer left the GPU half idle
    static const bool win_cols = [] {
        const char* v = getenv("STRATA_DS4_WIN_COLS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // (deepseek41: its SSD reads land in the column's scratch set - a column a set up to 1 + n_scr columns; a longer
    // window keeps each column's experts right after its own fetch)
    bool cols = win_cols && T > 1 && V->cols_d != nullptr && !F->prof_on && T <= 1 + V->n_scr && !fitq_l;
    for (int a = tb; a < tb + T && cols; ++a)   // (and each column its own scratch set - see verify_part)
        for (int b = tb; b < a && cols; ++b) cols = V->md[(size_t) a].scratch != V->md[(size_t) b].scratch;
    // (any model: a fetch with no spare left lands in its column's scratch set, so two columns sharing a set would
    // have the later fetch overwrite the earlier one's experts before the batched launches read them - qwen4exp's
    // 5-column MTP windows shared set 3 among columns 3-5 until 2026-10-31; a launch a column reads each in time)
    if (g.qwen35() && Ly.sh_gate_w != nullptr && !verify_sh_gate_early(g, Ly, verify_sh_late() && FFs > 0)) {   // the shared expert's gate logit a column (sigmoid below)
        gf::MvJob jg = {Ly.sh_gate_w, nullptr, V->x + (size_t) tb * E, V->q35_shg + tb, nullptr, 1.0f, gf::kTypeF32, E, 1};
        if (!(g.ink ? glm_mvn(&jg, 1, T, s) : g.q4x ? q4x_mvn(&jg, 1, T, s) : q35_mvn(&jg, 1, T, s))) { err = "qwen35 verify: the shared expert's gate"; return false; }
    }
    // STRATA_DS4_WIN_COLS_CHECK=1: every 16th group of columns also through a launch a column, compared bit by bit
    static const bool cols_chk = getenv("STRATA_DS4_WIN_COLS_CHECK") != nullptr && std::atoi(getenv("STRATA_DS4_WIN_COLS_CHECK")) != 0;
    const bool chk = cols && cols_chk && (V->chk_calls++ % 16) == 0;
    if (chk && V->ffn_chk == nullptr && cudaMalloc((void**) &V->ffn_chk, (size_t) kVerifyMax * E * sizeof(float)) != cudaSuccess) {
        err = "deepseek4 verify: the check buffer";
        return false;
    }
    // STRATA_GLM_FETCH_COLS (default 1): with the column-batched experts, the columns' waits and fetches in one
    // launch (moe_wait_fetch_cols: the same copies); 0: a moe_wait and a moe_fetch a column
    // (default on for qwen4exp only: DeepSeek V4/V4.1's SSD-streamed fetches share the SMs differently - not measured)
    static const int fetch_cols = [] {
        const char* v = getenv("STRATA_GLM_FETCH_COLS");
        return v == nullptr ? -1 : std::atoi(v) != 0 ? 1 : 0;
    }();
    const bool fcols = (fetch_cols < 0 ? g.q4x || g.ink || g.gem4 || g.giga || g.is_hy4() : fetch_cols != 0) && cols && V->md_d != nullptr && !F->prof_on;
    if (fcols) {
        if (F->stream_fetch)
            gf::moe_wait_fetch_cols(V->md_d + tb, T, E, k, Ly.blob, s, Ly.gu_bytes, Ly.dn_bytes, F->read_chunks,
                                    Ly.up_bytes);
        else
            gf::moe_wait_fetch_cols(V->md_d + tb, T, E, k, Ly.blob, s);
        if (done_ev != nullptr) cudaEventRecord(done_ev, s);
    }
    for (int t = tb; t < tb + T && !fcols; ++t) {
        gf::MoeDev md = V->md[(size_t) t];
        md.nv_scale = Ly.nv_scale;   // (NVFP4 experts; null otherwise)
        float* sh_out = V->sh_out + (size_t) t * E;
        void* hq = (uint8_t*) V->hq + (size_t) t * V->hq_n;
        if (wait_fetch && !F->prof_on) {   // (one launch: gf::moe_wait_fetch, as fast_moe; streamed as its)
            if (F->stream_fetch) gf::moe_wait_fetch(md, E, k, Ly.blob, s, Ly.gu_bytes, Ly.dn_bytes, F->read_chunks,
                                                    Ly.up_bytes);
            else gf::moe_wait_fetch(md, E, k, Ly.blob, s);
        } else {
            gf::moe_wait(md, E, s);
            if (F->prof_on) F->mark("vm_wait");
            if (F->stream_fetch) gf::moe_fetch(md, k, Ly.blob, s, Ly.gu_bytes, Ly.dn_bytes, F->read_chunks,
                                                    Ly.up_bytes);
            else gf::moe_fetch(md, k, Ly.blob, s);
            if (F->prof_on) F->mark("vm_fetch");
        }
        // the next route may find this one's promotions resident: it goes after their copies have landed
        if (done_ev != nullptr && t == tb + T - 1) cudaEventRecord(done_ev, s);
        if (cols) continue;   // (the batched launches below; the check runs these after them)
        if (fitq_l) {
            strata::kernels::fitq::MoeArgs fa;
            fa.plan_ptr = md.plan_ptr;
            fa.plan_w = md.plan_w;
            fa.lay = Ly.fq_lay;
            fa.gu_sign_in = Ly.fq_gu_sign;
            fa.dn_sign_in = Ly.fq_dn_sign;
            fa.k = k;
            fa.n_embd = (int) E;
            fa.n_ff = (int) g.n_ff_exp;
            fa.limit = lim_fq;
            if (shd_q != nullptr) abl_apply(il, 1, sh_out, 1, E, s);
            if (!strata::kernels::fitq::moe_gate_up(fa, V->x + (size_t) t * E, s)) {
                err = "ling verify: FITQ expert gate/up";
                return false;
            }
            if (!strata::kernels::fitq::moe_down(fa, shd_q != nullptr ? sh_out : nullptr, V->ffn + (size_t) t * E, s)) {
                err = "ling verify: FITQ expert down";
                return false;
            }
        } else {
            gf::moe_gate_up(Ly.gu_type, md, k, E, g.n_ff_exp, lim_e, (const uint8_t*) V->xq + (size_t) t * q8e,
                            hq, sh_dn, Ly.sh_down.type, (const uint8_t*) V->sh_hq + (size_t) t * (FFs / 32) * kQ8,
                            FFs, sh_out, s, Ly.up_type);
            if (shd_q != nullptr) abl_apply(il, 1, sh_out, 1, E, s);
            if (g.qwen35() && shd_q != nullptr && Ly.sh_gate_w != nullptr)   // (as fast_moe)
                q35::scale_sigmoid(sh_out, E, V->q35_shg + t, s);
            gf::moe_down(Ly.d_type, md, k, E, g.n_ff_exp, Ly.down_off, hq, shd_q != nullptr ? sh_out : nullptr,
                         V->ffn + (size_t) t * E, s);
        }
        if (F->prof_on) F->mark("vm_experts");
    }
    if (cols) {
        const size_t shq = (size_t) (FFs / 32) * kQ8;
        float* sh_out = V->sh_out + (size_t) tb * E;
        void* hq = (uint8_t*) V->hq + (size_t) tb * V->hq_n;
        gf::moe_gate_up_cols(Ly.gu_type, V->cols_d + tb, T, k, E, g.n_ff_exp, lim_e,
                             (const uint8_t*) V->xq + (size_t) tb * q8e, q8e, hq, V->hq_n, sh_dn, Ly.sh_down.type,
                             (const uint8_t*) V->sh_hq + (size_t) tb * shq, shq, FFs, sh_out, E, s, Ly.nv_scale,
                             Ly.up_type);
        if (shd_q != nullptr) abl_apply(il, 1, sh_out, T, E, s);
        if (g.qwen35() && shd_q != nullptr && Ly.sh_gate_w != nullptr)   // (the shared expert's gate a column)
            q35::scale_sigmoid_rows(sh_out, T, E, V->q35_shg + tb, s);
        gf::moe_down_cols(Ly.d_type, V->cols_d + tb, T, k, E, g.n_ff_exp, Ly.down_off, hq, V->hq_n,
                          shd_q != nullptr ? sh_out : nullptr, chk ? V->ffn_chk : V->ffn + (size_t) tb * E, E, s,
                          Ly.nv_scale);
        if (chk) {   // the same inputs through a launch a column into V->ffn, then the rows compared
            for (int t = tb; t < tb + T; ++t) {
                gf::MoeDev md = V->md[(size_t) t];
        md.nv_scale = Ly.nv_scale;   // (NVFP4 experts; null otherwise)
                float* sh_o = V->sh_out + (size_t) t * E;
                void* hq1 = (uint8_t*) V->hq + (size_t) t * V->hq_n;
                gf::moe_gate_up(Ly.gu_type, md, k, E, g.n_ff_exp, lim_e, (const uint8_t*) V->xq + (size_t) t * q8e,
                                hq1, sh_dn, Ly.sh_down.type, (const uint8_t*) V->sh_hq + (size_t) t * shq, FFs, sh_o, s,
                                Ly.up_type);
                if (shd_q != nullptr) abl_apply(il, 1, sh_o, 1, E, s);
                if (g.qwen35() && shd_q != nullptr && Ly.sh_gate_w != nullptr)
                    q35::scale_sigmoid(sh_o, E, V->q35_shg + t, s);
                gf::moe_down(Ly.d_type, md, k, E, g.n_ff_exp, Ly.down_off, hq1, shd_q != nullptr ? sh_o : nullptr,
                             V->ffn + (size_t) t * E, s);
            }
            std::vector<float> a((size_t) T * E), b((size_t) T * E);
            cudaMemcpyAsync(a.data(), V->ffn_chk, a.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(b.data(), V->ffn + (size_t) tb * E, b.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            for (int t = 0; t < T; ++t) {
                ++V->chk_cols;
                if (std::memcmp(a.data() + (size_t) t * E, b.data() + (size_t) t * E, (size_t) E * sizeof(float)) != 0) ++V->chk_diff;
            }
            if ((V->chk_calls & 1023) == 1)
                std::fprintf(stderr, "deepseek4 verify: column-batched experts checked - %llu columns, %llu differ\n",
                             (unsigned long long) V->chk_cols, (unsigned long long) V->chk_diff);
        }
    }
    // ... and the CPU lane's answers, in request order.  Deferred (F->defer, as fast_ffn): a column's part is
    // written into its streams after the next layer's attention (verify's hc_defer_add) with these write weights,
    // saved now; the trunk's (or this part's) last layer waits for its own
    static const bool hc_cpu_env = [] {   // STRATA_GLM_HC_CPU, as fast_moe's
        const char* v = getenv("STRATA_GLM_HC_CPU");
#if defined(STRATA_USE_HIP)
        return v == nullptr || std::atoi(v) != 0;
#else
        return v != nullptr && std::atoi(v) != 0;
#endif
    }();
    const bool hc_cpu = lane && hc_cpu_env && !F->xc && !F->defer && !Ly.mtp && !F->prof_on && !g.is_hy4() && il != l1_ - 1 && !abl_full() &&
                        !(g.v41 && F->L[(size_t) il + 1].eng >= 0) && gf::hc_fuses_cpu(E);   // (as fast_moe)
    if (F->defer && Ly.moe && !Ly.mtp && il != l1_ - 1) {
        if (lane)
            for (int t = tb; t < tb + T; ++t) gf::copy_floats(V->post_defer + (size_t) t * 8, V->post + (size_t) t * 8, 8, s);
    } else if (hc_cpu) {
        for (int t = tb; t < tb + T; ++t) V->hc_cpu[t] = true;
    } else if (lane) {
        // STRATA_GLM_CPU_WAIT_COLS=1/0: the columns' answers in one launch (the same adds) / a launch a column.
        // Default: on for qwen4exp only (measured there)
        static const int wait_cols = [] {
            const char* v = getenv("STRATA_GLM_CPU_WAIT_COLS");
            return v == nullptr ? -1 : std::atoi(v) != 0 ? 1 : 0;
        }();
        if ((wait_cols < 0 ? g.q4x || g.ink || g.gem4 || g.giga || g.is_hy4() : wait_cols != 0) && T > 1 && T <= 8 && V->md[(size_t) tb].cpu_seq != nullptr) {
            gf::CpuWaitCols c;
            c.n = T;
            c.k = k;
            for (int t = 0; t < T; ++t) {
                c.seq[t] = V->md[(size_t) (tb + t)].cpu_seq;
                c.out[t] = V->ffn + (size_t) (tb + t) * E;
                c.xpart[t] = V->md[(size_t) (tb + t)].xpart;
            }
            gf::moe_cpu_wait_cols(c, V->md[(size_t) tb].cpu_ans, E, s);
        } else {
            for (int t = tb; t < tb + T; ++t) gf::moe_cpu_wait(V->md[(size_t) t], E, V->ffn + (size_t) t * E, s, 1, k);
        }
        if (F->prof_on) F->mark("vm_cpu_wait");
    }
    abl_out(il, 1, V->ffn + (size_t) tb * E, T, (int) E, s);   // (complete: an edit keeps hc_cpu off)
    if (graphed && (hc_cpu || (F->defer && Ly.moe && !Ly.mtp && il != l1_ - 1))) {
        err = "a deferred or hc-fused CPU-lane answer";   // (host state the next layer reads: not in a graph)
        return false;
    }
    if (hc_cpu) V->bg_after[tb] = true;
    else if (!graphed) F->bg_drain(s, F->bg_pace);   // the paced promotions' next bytes, as fast_moe (graphed: the caller)
    return true;
}

bool Glm5Model::verify(const std::vector<int32_t>& toks, std::string& err) {
    const int T = (int) toks.size();
    if (T < 1 || T > kVerifyMax) {
        err = "deepseek4 verify: 1.." + std::to_string(kVerifyMax) + " tokens";
        return false;
    }
    if (!verify_ready()) {
        err = "deepseek4 verify: not available (deepseek4 fast path, no MTP / prefetch / lookahead)";
        return false;
    }
    if (pos_ + T > max_ctx_) {
        err = "deepseek4 verify: the window exceeds max_ctx";
        return false;
    }
    if (!kv_ensure(pos_ + T, err)) return false;   // (elastic KV)
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (!m->verify_alloc(err)) return false;
    }
    cudaSetDevice(dev_);
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    // the window's kind: STRATA_DS4_SPEC_PIPE=1 pipelined, 0 batched (2: pipelined on one stream, debug), auto: the
    // faster on this machine - the first windows alternate, 3 of each, then the kind with the lower median time a token
    // stays.  Unset: auto on HIP, pipelined on NVIDIA (the timing is not checked on an NVIDIA card yet).  An RTX 5090 +
    // iGPU lane: pipelined (90 against 73 tok/s on swe-bench prompts).  An AI PRO R9700 + iGPU lane: batched (2-token
    // windows 30.6 against 44.5 ms, swe-bench 6 tasks 42 -> 46-50 tok/s) - HIP put every stream in one hardware queue,
    // so the pipelined window's tokens ran one after another, each reading the dense weights
    static const int pipe_env = [] {
        const char* v = getenv("STRATA_DS4_SPEC_PIPE");
        if (v != nullptr) return std::strcmp(v, "auto") == 0 ? -1 : std::atoi(v);
#if defined(STRATA_USE_HIP)
        return -1;
#else
        return 1;
#endif
    }();
    bool timed = pipe_env < 0 && V->pipe_choice[T] < 0 && T > 1 && !F->prof_on && !g.qwen35() && g.arch != 0 && !g.is_hy4();
    const bool use_pipe = g.qwen35() || g.is_hy4() ? false   // (qwen35moe: batched)
                        : g.arch == 0 ? glm_window_pipe()   // (glm5-next: STRATA_GLM_WINDOW_PIPE)
                        : pipe_env >= 0 ? pipe_env != 0
                        : V->pipe_choice[T] >= 0 ? V->pipe_choice[T] != 0
                        : V->ms_pipe[T].size() <= V->ms_batch[T].size();   // (timing: alternate a width, pipelined first)
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        auto* VM = (VerifyBuf*) m->vb_;
        VM->pipe_now = use_pipe;
        timed = timed && VM->pipe;   // (no scratch slots: every window is batched)
    }
    dspark_settle();
    const int64_t p0 = pos_;
    pos_ += T;
    dspark_window(p0, T);   // (DSpark: the kept columns into its context at spec_rewind)
    const bool gp = F->gap_on && split_next_ == nullptr;   // (as the token path: one device's events)
    if (gp) {
        cudaEventRecord(F->ev_g0, s);
        if (F->gap_live)
            F->gap_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - F->t_ready).count();
    }
    // between windows (every device idle): finished promotions go live in the device tables - unless the token before
    // ran this position's boundary during its head (STRATA_Q4X_EARLY_BOUNDARY with DFlash 2: fast_token)
    if (F->early_b_pos >= 0 && F->early_b_pos == p0 && next_port_ == nullptr && split_next_ == nullptr) {
        F->early_b_pos = -1;
    } else {
        F->early_b_pos = -1;
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            cudaSetDevice(m->dev_);
            if (!m->fast_boundary(err)) return false;
        }
    }
    cudaSetDevice(dev_);
    const auto t0 = std::chrono::steady_clock::now();
    // STRATA_DS4_WIN_TIMING=1 (investigation): the host's time a window - to the layers' first launch, the launches,
    // the wait for the device - as means every 32 windows
    static const bool win_timing = getenv("STRATA_DS4_WIN_TIMING") != nullptr && std::atoi(getenv("STRATA_DS4_WIN_TIMING")) != 0;
    static double wt_pre = 0.0, wt_eng = 0.0, wt_launch = 0.0, wt_wait = 0.0;
    static int wt_n = 0;
    auto wt_mark = std::chrono::steady_clock::now();
    const auto wt_lap = [&](double& acc) {
        const auto now = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(now - wt_mark).count();
        wt_mark = now;
    };
    // ---- the embedding rows -> each token's 4 streams (the first part's columns)
    const strata::qt::Traits* tt = strata::qt::traits((strata::qt::Type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "deepseek4 verify: no embedding dequantizer";
        return false;
    }
    const size_t E = (size_t) g.n_embd, HCE = (size_t) g.hc * E;
    if (g.is_hy4()) {   // (its rows are of hy_dim, its streams the window's own)
        if (!hy4_win_embed(toks.data(), p0, T, err)) return false;
    } else if (F->emb_tab_d != nullptr) {
        for (int t = 0; t < T; ++t) V->tok_in_h[t] = toks[(size_t) t];
        gf::embed_rows_q(pack_emb_type_, F->emb_tab_d, V->tok_in_d, T, g.n_embd, V->emb, s);
    } else {
        for (int t = 0; t < T; ++t)
            tt->to_float(pack_emb_src_ + (size_t) toks[(size_t) t] * strata::qt::row_size((strata::qt::Type) pack_emb_type_, g.n_embd),
                         V->emb_h + (size_t) t * E, g.n_embd);
        cudaMemcpyAsync(V->emb, V->emb_h, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, s);
    }
    if (!g.is_hy4()) abl_res(V->emb, T, (int) E, s);
    if (prism_on() && !prism_emb(V->emb, T, (int) E, s)) { err = "prism: the window's embedding rows"; return false; }
    if (g.muse) strata::kernels::muse::norm_rows(V->emb, nullptr, g.norm_eps, T, (int) E, s);   // (rms, no weight: fast_token's)
    for (int t = 0; t < T && !g.is_hy4(); ++t) {
        if (g.q4x)   // qwen4exp: four streams a column, the columns contiguous (hc n_embd apart)
            gf::embed_streams(V->emb + (size_t) t * E, V->R + (size_t) t * HCE, g.n_embd, s);
        else if (g.qwen35())   // a plain residual: column t's first stream (embed_streams writes four)
            cudaMemcpyAsync(V->R + (size_t) t * 2 * HCE, V->emb + (size_t) t * E, E * sizeof(float),
                            cudaMemcpyDeviceToDevice, s);
        else
            gf::embed_streams(V->emb + (size_t) t * E, V->R + (size_t) t * 2 * HCE, g.n_embd, s);
    }
    if (g.v41) {   // every column's Engram rows (read while the embedding runs), layer 0's one-hot pre
        static const float onehot[4] = {1.0f, 0.0f, 0.0f, 0.0f};   // (as fast_token: layer 0 collapses stream 0)
        for (int t = 0; t < T; ++t)
            cudaMemcpyAsync(V->v41_pre + (size_t) t * 8 + 4, onehot, sizeof(onehot), cudaMemcpyHostToDevice, s);
        wt_lap(wt_pre);
        if (!dsv41_engram_window(toks.data(), p0, T, err)) return false;
        wt_lap(wt_eng);
    }
    if (gp) {
        cudaEventRecord(F->ev_gs, s);
        F->gap_emb += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    // ---- the parts in order (one part: this one's layers and the head; qwen4exp's split: this part's, which hands the
    //      columns to the next part's port)
    if (next_port_ != nullptr) {
        V->T = T;
        if (!verify_part_q4x(toks, p0, err)) return false;
    }
    for (Glm5Model* m = next_port_ != nullptr ? nullptr : this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        m->pos_ = pos_;
        ((VerifyBuf*) m->vb_)->T = T;
        if (!(g.arch == 0 ? m->verify_part_glm(toks, p0, err)
              : g.ink ? m->verify_part_ink(toks, p0, err)
              : g.v41 ? m->verify_part_v41(toks, p0, err) : g.q4x ? m->verify_part_q4x(toks, p0, err)
              : g.ling ? m->verify_part_ling(toks, p0, err)
              : g.nh ? m->verify_part_nh(toks, p0, err)
              : g.nc ? m->verify_part_nc(toks, p0, err)
              : g.gem4 ? m->verify_part_gem4(toks, p0, err)
              : g.giga ? m->verify_part_giga(toks, p0, err)
              : g.ds32 ? m->verify_part_ds32(toks, p0, err)
              : g.is_hy4() ? m->verify_part_hy4(toks, p0, err)
              : g.qwen35() ? m->verify_part_q35(toks, p0, err)
                                                                       : m->verify_part(toks, p0, err))) return false;
    }
    wt_lap(wt_launch);
    cudaSetDevice(dev_);
    const Glm5Model* tail = verify_tail();
    auto* VT = (VerifyBuf*) tail->vb_;
    if (gp) cudaEventRecord(F->ev_ge[F->gap_par], s);
    { auto* VS = (VerifyBuf*) verify_tail()->vb_; if (VS) VS->samp_ok = false; }   // (a new window: no stale draws)
    // the drafter's expert-cache uploads (the misses its last draft found) while the window runs: its own slots and
    // table on its own stream, which the next draft waits for (ev_up) - generate.cpp's call after verify() was serial
    if (dsp_ != nullptr) dspark_upload();
    const auto tw = std::chrono::steady_clock::now();
    if (next_port_ != nullptr) {   // (the last part's argmax per column, through the port)
        if (!next_port_->window_wait(win_tok_, err)) return false;
        cudaSetDevice(dev_);
    } else {
        cudaError_t done;
        while ((done = cudaEventQuery(VT->done)) == cudaErrorNotReady) {
            if (F->token_spin) glmfast::cpu_relax(); else std::this_thread::yield();
        }
        if (!glmfast::cuda_ok(done, "deepseek4 verify completion", err)) return false;
    }
    if (win_timing) {
        wt_lap(wt_wait);
        if (++wt_n % 32 == 0)
            std::fprintf(stderr, "deepseek4 verify timing: %d windows, a window: %.2f ms to the layers (Engram rows %.2f), "
                                 "%.2f ms launching them, %.2f ms waiting for the device\n", wt_n, wt_pre / wt_n,
                         wt_eng / wt_n, wt_launch / wt_n, wt_wait / wt_n);
    }
    for (Glm5Model* m = this; m != nullptr; m = next_port_ != nullptr ? nullptr : m->split_next_.get())
        if (!m->fast_->route_ok(err)) return false;   // (the port's parts: in window_wait)
    if (g_.v41 && !dsv41_engram_ok(err)) return false;   // (a window's Engram row the reader never delivered)
    if (gf::launch_errors() > 0) {
        err = "deepseek4 verify: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    const double wms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    F->ms += wms;
    if (timed) {   // (the window kind still being timed: 3 of each at one width decide)
        (use_pipe ? V->ms_pipe[T] : V->ms_batch[T]).push_back(wms);
        if (V->ms_pipe[T].size() >= 3 && V->ms_batch[T].size() >= 3) {
            const auto median = [](std::vector<double> v) {
                std::sort(v.begin(), v.end());
                return v[v.size() / 2];
            };
            const double mp = median(V->ms_pipe[T]), mb = median(V->ms_batch[T]);
            V->pipe_choice[T] = mp <= mb ? 1 : 0;
            std::fprintf(stderr, "deepseek4 verify: the %s window here at %d columns (%.1f ms against %.1f %s) - kept "
                                 "(STRATA_DS4_SPEC_PIPE=0 batched, 1 pipelined)\n",
                         V->pipe_choice[T] ? "pipelined" : "batched", T, std::min(mp, mb), std::max(mp, mb),
                         V->pipe_choice[T] ? "batched" : "pipelined");
        }
    }
    for (Glm5Model* m = this; m != nullptr; m = next_port_ != nullptr ? nullptr : m->split_next_.get())
        if (m->fast_->prof_on) {
            cudaSetDevice(m->dev_);
            m->fast_->collect();
        }
    if (next_port_ != nullptr) next_port_->collect();
    cudaSetDevice(dev_);
    last_tok_ = next_port_ != nullptr ? win_tok_[(size_t) T - 1] : VT->tok_h[T - 1];
    for (int t = 0; t < T; ++t)   // (a column whose logits were all NaN: the argmax's "no pick" - stop, once)
        if (!glmfast::token_ok(next_port_ != nullptr ? win_tok_[(size_t) t] : VT->tok_h[t], g.n_vocab, p0 + t, err))
            return false;
    if (gp) fast_gap_mark(tw);
    if (g.arch == 0 && !glm_window_check(toks, p0, err)) return false;   // (STRATA_GLM_WINDOW_CHECK; off: nothing)
    return true;
}

bool Glm5Model::verify_part(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T;
    const bool last = split_next_ == nullptr;
    const size_t E = (size_t) g.n_embd, HCE = (size_t) g.hc * E;
    std::vector<float*> Rc((size_t) T), Ro((size_t) T);
    for (int t = 0; t < T; ++t) {
        Rc[(size_t) t] = V->R + (size_t) t * 2 * HCE;
        Ro[(size_t) t] = Rc[(size_t) t] + HCE;
    }
    const auto hc_read = [&](int il, int t, const float* block_out, bool attn, cudaStream_t hs) {
        const auto& Ly = F->L[(size_t) il];
        gf::HcArgs h;
        h.block_out = block_out;
        h.R_old = Rc[(size_t) t];
        h.R_new = Ro[(size_t) t];
        h.post_in = V->post + (size_t) t * 8;
        h.comb_in = V->comb + (size_t) t * 16;
        h.pre = V->pre + (size_t) t * 8;
        h.post = V->post + (size_t) t * 8;
        h.comb = V->comb + (size_t) t * 16;
        h.w_fn = attn ? Ly.hc_attn_fn : Ly.hc_ffn_fn;
        h.w_scale = attn ? Ly.hc_attn_scale : Ly.hc_ffn_scale;
        h.w_base = attn ? Ly.hc_attn_base : Ly.hc_ffn_base;
        h.norm_w = attn ? Ly.attn_norm : Ly.ffn_norm;
        h.norm_eps = g.norm_eps;
        h.hc_eps = g.hc_eps;
        h.iters = g.sinkhorn_iters;
        h.n_embd = g.n_embd;
        h.x = V->x + (size_t) t * E;
        h.xq = (uint8_t*) V->xq + (size_t) t * (E / 32) * kQ8;
        h.part = V->hpart + (size_t) t * V->hpart_n;
        h.counter = V->hcnt + (size_t) t * 16;
        const bool cpu = attn && block_out != nullptr && V->hc_cpu[t];   // the column's last MoE answer, added here
        if (cpu) {
            h.cpu_seq = V->md[(size_t) t].cpu_seq;
            h.cpu_ans = V->md[(size_t) t].cpu_ans;
            V->hc_cpu[t] = false;
        }
        gf::hc(h, hs);
        if (block_out != nullptr) std::swap(Rc[(size_t) t], Ro[(size_t) t]);
        if (attn && V->bg_after[t]) {
            V->bg_after[t] = false;
            F->bg_drain(hs, F->bg_pace);
        }
    };
    // expert deferral (F->defer, as fast_layers): the layer before's CPU-lane part of column t into its streams after
    // this layer's attention, with the weights verify_moe saved (its own md: the last route is the layer before's)
    const auto defer_add = [&](int il, int t, cudaStream_t hs) {
        if (!F->defer || il <= g.dense_lead || il <= l0_ || !F->L[(size_t) il].moe) return;
        gf::hc_defer_add(V->md[(size_t) t], V->post_defer + (size_t) t * 8, g.n_embd, Rc[(size_t) t], hs);
    };
    // STRATA_GLM_PROF (as the token path's): the window's phases, marked v<T>_* so the two kinds stay apart
    // the pipelined window (verify's choice, V->pipe_now; not with PROF - its marks are one stream's)
    static const bool pipe_env1 = getenv("STRATA_DS4_SPEC_PIPE") != nullptr && std::atoi(getenv("STRATA_DS4_SPEC_PIPE")) == 2;
    const bool pipe = V->pipe_now && V->pipe && T > 1 && !F->prof_on;
    // STRATA_DS4_SPEC_GROUP=<n>: the pipelined window's columns a group; default two groups of ceil(T / 2) (the two
    // hardware queues), so a 2-column window keeps a column a group
    static const int grp_env = [] {
        const char* v = getenv("STRATA_DS4_SPEC_GROUP");
        return v != nullptr ? std::max(1, std::atoi(v)) : 0;
    }();
    int grp = !pipe ? T : grp_env > 0 ? std::min(grp_env, T) : (T + 1) / 2;
    while ((T + grp - 1) / grp > 1 + V->n_scr) ++grp;   // (a scratch set a group)
    const int n_grp = (T + grp - 1) / grp;
    // (a batched window: a set a column again - a pipelined window before left its groups' sets in md).  A pipelined
    // window takes a set a column too while there are sets enough (a group's columns go through the column-batched
    // expert launches, which need each column's fetches in their own set: two columns of a group sharing one had the
    // later fetch overwrite the earlier one's experts - V4 0731's 3-column windows parted from the plain answer at
    // token 16, 2026-11-14); a longer window a set a group (verify_moe then launches its columns one at a time)
    const bool set_col = !pipe || T <= 1 + V->n_scr;
    for (int t = 0; t < T; ++t) V->md[(size_t) t].scratch = V->scr_set[set_col ? std::min(t, V->n_scr) : t / grp];
    const bool prof = F->prof_on;
    const std::string vt = "v" + std::to_string(T) + "_";
    static std::vector<std::string> names;   // (mark keeps the pointer)
    if (prof && names.empty())
        for (int n = 1; n <= kVerifyMax; ++n)
            for (const char* ph : {"hc_attn", "attn", "hc_ffn", "moe"}) names.push_back("v" + std::to_string(n) + "_" + ph);
    const auto mark = [&](int ph) { if (prof) F->mark(names[(size_t) (T - 1) * 4 + ph].c_str()); };
    if (prof) F->mark("v_start");
    for (int t = 0; t < kVerifyMax; ++t) V->hc_cpu[t] = V->bg_after[t] = false;
    if (pipe) {
        // group g of the columns (gs a group, the last one the rest) on stream g, after the embedding; per layer, its
        // attention after group g - 1's (ring rows, compressor state) and its routes after group g - 1's (group 0:
        // after the last group's of the layer before).  Inside a group the columns go together, as the batched
        // window's (the dense weights read once a group); across groups the host's experts of one group are computed
        // while the device runs another's attention.  gs = 1: a column a stream (the window before groups)
        cudaEventRecord(V->ev_start, s);
        for (int gi = 1; gi < n_grp; ++gi) cudaStreamWaitEvent(V->st[gi], V->ev_start, 0);
        for (int il = l0_; il < l1_; ++il)
            for (int gi = 0; gi < n_grp; ++gi) {
                const int c0 = gi * grp, nc = std::min(grp, T - c0);
                cudaStream_t st = pipe_env1 ? s : V->st[gi];
                if (gi > 0) cudaStreamWaitEvent(st, V->ev_attn[gi - 1], 0);
                for (int t = c0; t < c0 + nc; ++t) hc_read(il, t, il == l0_ ? nullptr : V->ffn + (size_t) t * E, true, st);
                if (!verify_attn(il, p0, c0, nc, st, err)) return false;
                cudaEventRecord(V->ev_attn[gi], st);
                for (int t = c0; t < c0 + nc; ++t) defer_add(il, t, st);
                if (dsp_ != nullptr && il > l0_)   // DSpark's features: the layer before's complete output
                    for (int t = c0; t < c0 + nc; ++t) dspark_capture(il - 1, Rc[(size_t) t], t, st);
                abl_out(il, 0, V->mixer + (size_t) c0 * E, nc, (int) E, st);
                for (int t = c0; t < c0 + nc; ++t) hc_read(il, t, V->mixer + (size_t) t * E, false, st);
                cudaEvent_t after = gi > 0 ? V->ev_route[gi - 1] : il > l0_ ? V->ev_route[n_grp - 1] : nullptr;
                if (!verify_moe(il, c0, nc, toks, st, after, V->ev_route[gi], err)) return false;
            }
    } else {
        for (int il = l0_; il < l1_; ++il) {
            for (int t = 0; t < T; ++t) hc_read(il, t, il == l0_ ? nullptr : V->ffn + (size_t) t * E, true, s);
            mark(0);
            if (!verify_attn(il, p0, 0, T, s, err)) return false;
            mark(1);
            for (int t = 0; t < T; ++t) defer_add(il, t, s);
            if (dsp_ != nullptr && il > l0_)
                for (int t = 0; t < T; ++t) dspark_capture(il - 1, Rc[(size_t) t], t, s);
            abl_out(il, 0, V->mixer, T, (int) E, s);
            for (int t = 0; t < T; ++t) hc_read(il, t, V->mixer + (size_t) t * E, false, s);
            mark(2);
            if (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err)) return false;
            mark(3);
        }
    }
    // (verify_moe leaves no answer to a read past the part's last layer; the check is for safety)
    for (int t = 0; t < T; ++t) {
        cudaStream_t st = pipe && !pipe_env1 ? V->st[t / grp] : s;
        if (V->hc_cpu[t]) {
            gf::moe_cpu_wait(V->md[(size_t) t], g.n_embd, V->ffn + (size_t) t * E, st);
            V->hc_cpu[t] = false;
        }
        if (V->bg_after[t]) {
            V->bg_after[t] = false;
            F->bg_drain(st, F->bg_pace);
        }
    }
    // the last layer's write half; a part before the last: the columns' residuals to the next part (as a token's hop);
    // the last: the head, the output rows (every column at once) and each column's argmax
    if (!last) {
        Glm5Model* B = split_next_.get();
        auto* VB = (VerifyBuf*) B->vb_;
        for (int t = 0; t < T; ++t) {
            cudaStream_t st = pipe && !pipe_env1 ? V->st[t / grp] : s;
            gf::hc_post(V->ffn + (size_t) t * E, Rc[(size_t) t], V->post + (size_t) t * 8, V->comb + (size_t) t * 16,
                        g.n_embd, Ro[(size_t) t], st);
            if (pipe && t / grp > 0) {
                cudaEventRecord(V->ev_fin[t / grp], st);
                cudaStreamWaitEvent(s, V->ev_fin[t / grp], 0);
            }
        }
        HopLink* L = hop_link_.get();
        const size_t pb = HCE * sizeof(float);
        if (!L->reserve(HopLink::kWindow, (size_t) T * pb, err)) return false;
        for (int t = 0; t < T; ++t)
            if (!L->put(HopLink::kWindow, (size_t) t * pb, Ro[(size_t) t], pb, s, err)) return false;
        if (!L->ship(HopLink::kWindow, (size_t) T * pb, s, err)) return false;
        cudaStream_t sb = B->fast_->cs;
        if (!L->arrive(HopLink::kWindow, sb, err)) return false;
        for (int t = 0; t < T; ++t)
            if (!L->get(HopLink::kWindow, (size_t) t * pb, VB->R + (size_t) t * 2 * HCE, pb, sb, err)) return false;
        cudaSetDevice(B->dev_);
        return true;
    }
    const auto fn = w16_.find("output_hc_fn.weight");
    const auto sc = w_.find("output_hc_scale.weight");
    const auto bs = w_.find("output_hc_base.weight");
    const auto nw = w_.find("output_norm.weight");
    if (fn == w16_.end() || sc == w_.end() || bs == w_.end() || nw == w_.end()) {
        err = "deepseek4 verify: the head's tensors";
        return false;
    }
    for (int t = 0; t < T; ++t) {
        cudaStream_t st = pipe && !pipe_env1 ? V->st[t / grp] : s;
        gf::hc_post(V->ffn + (size_t) t * E, Rc[(size_t) t], V->post + (size_t) t * 8, V->comb + (size_t) t * 16,
                    g.n_embd, Ro[(size_t) t], st);
        if (dsp_ != nullptr) dspark_capture(l1_ - 1, Ro[(size_t) t], t, st);
        ds::head_prep(Ro[(size_t) t], fn->second, sc->second, bs->second, g.hc_eps, nw->second, g.norm_eps, g.n_embd,
                      V->head_x + (size_t) t * E, (uint8_t*) V->head_xq + (size_t) t * (E / 32) * kQ8, st);
        if (pipe && t / grp > 0) {
            cudaEventRecord(V->ev_fin[t / grp], st);
            cudaStreamWaitEvent(s, V->ev_fin[t / grp], 0);
        }
    }
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, g.n_embd, g.n_vocab};
    if (gf::mvn_supported(ow.type)) {
        if (!ds_mvn(&o, 1, T, s)) { err = "deepseek4 verify: output head"; return false; }
    } else {
        for (int t = 0; t < T; ++t) {
            gf::MvJob ot = o;
            ot.xq = (const uint8_t*) V->head_xq + (size_t) t * (E / 32) * kQ8;
            ot.xf = V->head_x + (size_t) t * E;
            ot.y = V->logits + (size_t) t * g.n_vocab;
            if (!gf::mv(&ot, 1, s)) { err = "deepseek4 verify: output head (type " + std::to_string(ow.type) + ")"; return false; }
        }
    }
    if (F->zero_copy) {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok_hd + t, s);
    } else {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok + t, s);
        cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    }
    cudaEventRecord(V->done, s);
    return true;
}

// deepseek41's window (one part; pipelined - the columns in groups on their own streams, as verify_part's - or batched):
// fast_layers' V4.1 layer loop with the columns side by side -
// an Engram layer writes the previous FFN alone, adds the column's rows, then reads without a write; the reads
// collapse with the previous sublayer's pre (each column's pair of buffers, layer 0's one-hot set by verify); then
// the last write half, the head's collapse with the last FFN's pre, the output rows of every column at once and each
// column's argmax
bool Glm5Model::verify_part_v41(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T;
    const size_t E = (size_t) g.n_embd, HCE = (size_t) g.hc * E, q8e = (E / 32) * kQ8;
    std::vector<float*> Rc((size_t) T), Ro((size_t) T);
    for (int t = 0; t < T; ++t) {
        Rc[(size_t) t] = V->R + (size_t) t * 2 * HCE;
        Ro[(size_t) t] = Rc[(size_t) t] + HCE;
    }
    const auto hc_args = [&](int il, int t, const float* block_out, bool attn) {
        const auto& Ly = F->L[(size_t) il];
        float* pp = V->v41_pre + (size_t) t * 8;   // [0, 4) the attention side's pre, [4, 8) the FFN side's
        gf::HcArgs h;
        h.block_out = block_out;
        h.R_old = Rc[(size_t) t];
        h.R_new = Ro[(size_t) t];
        h.post_in = V->post + (size_t) t * 8;
        h.comb_in = V->comb + (size_t) t * 16;
        h.pre = attn ? pp : pp + 4;
        h.pre_use = attn ? pp + 4 : pp;
        h.post = V->post + (size_t) t * 8;
        h.comb = V->comb + (size_t) t * 16;
        h.w_fn = attn ? Ly.hc_attn_fn : Ly.hc_ffn_fn;
        h.w_scale = attn ? Ly.hc_attn_scale : Ly.hc_ffn_scale;
        h.w_base = attn ? Ly.hc_attn_base : Ly.hc_ffn_base;
        h.norm_w = attn ? Ly.attn_norm : Ly.ffn_norm;
        h.norm_eps = g.norm_eps;
        h.hc_eps = g.hc_eps;
        h.iters = g.sinkhorn_iters;
        h.n_embd = g.n_embd;
        h.x = V->x + (size_t) t * E;
        h.xq = (uint8_t*) V->xq + (size_t) t * q8e;
        h.part = V->hpart + (size_t) t * V->hpart_n;
        h.counter = V->hcnt + (size_t) t * 16;
        if (attn && block_out != nullptr && V->hc_cpu[t]) {   // the column's last MoE answer, added here
            h.cpu_seq = V->md[(size_t) t].cpu_seq;
            h.cpu_ans = V->md[(size_t) t].cpu_ans;
            V->hc_cpu[t] = false;
        }
        return h;
    };
    // columns [c0, c0 + nc)'s reads in one launch (gf::hc_cols); out: each column's block output (row t), or null
    const auto hc_read = [&](int il, int c0, int nc, const float* out, bool attn, cudaStream_t hs) {
        for (int a = c0; a < c0 + nc; a += gf::kHcCols) {
            const int n = std::min(gf::kHcCols, c0 + nc - a);
            gf::HcArgs h[gf::kHcCols];
            for (int i = 0; i < n; ++i) h[i] = hc_args(il, a + i, out != nullptr ? out + (size_t) (a + i) * E : nullptr, attn);
            gf::hc_cols(h, n, hs);
        }
        for (int t = c0; t < c0 + nc; ++t) {
            if (out != nullptr) std::swap(Rc[(size_t) t], Ro[(size_t) t]);
            if (attn && V->bg_after[t]) {
                V->bg_after[t] = false;
                F->bg_drain(hs, F->bg_pace);
            }
        }
    };
    // an Engram layer's adds (the previous FFN written alone first), then the attention side's reads
    const auto attn_in = [&](int il, int c0, int nc, cudaStream_t hs) -> bool {
        bool wrote = il != l0_;
        if (F->L[(size_t) il].eng >= 0) {
            for (int t = c0; t < c0 + nc; ++t) {
                if (il != l0_) {   // (verify_moe leaves no answer for a read before an Engram layer)
                    gf::hc_post(V->ffn + (size_t) t * E, Rc[(size_t) t], V->post + (size_t) t * 8, V->comb + (size_t) t * 16,
                                g.n_embd, Ro[(size_t) t], hs);
                    std::swap(Rc[(size_t) t], Ro[(size_t) t]);
                }
                if (!dsv41_engram_window_add(il, t, Rc[(size_t) t], err, hs)) return false;
                abl_res(Rc[(size_t) t], g.hc, g.n_embd, hs);   // (Engram's rows are a residual write too)
            }
            wrote = false;
        }
        hc_read(il, c0, nc, wrote ? V->ffn : nullptr, true, hs);
        return true;
    };
    // the pipelined window (verify's choice, V->pipe_now; not with PROF), as verify_part's: the columns in groups on
    // their own streams, a group's attention of a layer after the group before's (the window ring, the pending pairs,
    // the KV slots' rows, the compressor's state - all written in position order), its routes after the group before's
    // (group 0: after the last group's of the layer before).  The host computes one group's RAM-tier experts while the
    // device runs the next group's attention.  An Engram add waits for the group before's attention too (the add's
    // engram_kv output and Q8_1 rows are one buffer)
    static const bool pipe_env1 = getenv("STRATA_DS4_SPEC_PIPE") != nullptr && std::atoi(getenv("STRATA_DS4_SPEC_PIPE")) == 2;
    const bool pipe = V->pipe_now && V->pipe && T > 1 && !F->prof_on;
    static const int grp_env = [] {
        const char* v = getenv("STRATA_DS4_SPEC_GROUP");
        return v != nullptr ? std::max(1, std::atoi(v)) : 0;
    }();
    int grp = !pipe ? T : grp_env > 0 ? std::min(grp_env, T) : (T + 1) / 2;
    while ((T + grp - 1) / grp > 1 + V->n_scr) ++grp;
    const int n_grp = (T + grp - 1) / grp;
    const bool set_col = !pipe || T <= 1 + V->n_scr;   // (a scratch set a column: the column-batched experts)
    for (int t = 0; t < T; ++t) V->md[(size_t) t].scratch = V->scr_set[set_col ? std::min(t, V->n_scr) : t / grp];
    const auto st_of = [&](int t) { return pipe && !pipe_env1 ? V->st[t / grp] : s; };
    // STRATA_GLM_PROF (as the token path's): the window's phases, marked v<T>_*
    const bool prof = F->prof_on;
    static std::vector<std::string> names;   // (mark keeps the pointer)
    if (prof && names.empty())
        for (int n = 1; n <= kVerifyMax; ++n)
            for (const char* ph : {"hc_attn", "attn", "hc_ffn", "moe", "head"}) names.push_back("v" + std::to_string(n) + "_" + ph);
    const auto mark = [&](int ph) { if (prof) F->mark(names[(size_t) (T - 1) * 5 + ph].c_str()); };
    if (prof) F->mark("v_start");
    for (int t = 0; t < kVerifyMax; ++t) V->hc_cpu[t] = V->bg_after[t] = false;
    if (pipe) {
        cudaEventRecord(V->ev_start, s);
        for (int gi = 1; gi < n_grp; ++gi) cudaStreamWaitEvent(V->st[gi], V->ev_start, 0);
        for (int il = l0_; il < l1_; ++il)
            for (int gi = 0; gi < n_grp; ++gi) {
                const int c0 = gi * grp, nc = std::min(grp, T - c0);
                cudaStream_t st = pipe_env1 ? s : V->st[gi];
                if (gi > 0) cudaStreamWaitEvent(st, V->ev_attn[gi - 1], 0);
                if (!attn_in(il, c0, nc, st)) return false;
                if (!verify_attn_v41(il, p0, c0, nc, st, err)) return false;
                cudaEventRecord(V->ev_attn[gi], st);
                if (dsp_ != nullptr && il > l0_)
                    for (int t = c0; t < c0 + nc; ++t) dspark_capture(il - 1, Rc[(size_t) t], t, st);
                abl_out(il, 0, V->mixer + (size_t) c0 * E, nc, (int) E, st);
                hc_read(il, c0, nc, V->mixer, false, st);
                cudaEvent_t after = gi > 0 ? V->ev_route[gi - 1] : il > l0_ ? V->ev_route[n_grp - 1] : nullptr;
                if (!verify_moe(il, c0, nc, toks, st, after, V->ev_route[gi], err)) return false;
            }
    } else {
        for (int il = l0_; il < l1_; ++il) {
            if (!attn_in(il, 0, T, s)) return false;
            mark(0);
            if (!verify_attn_v41(il, p0, 0, T, s, err)) return false;
            mark(1);
            if (dsp_ != nullptr && il > l0_)   // DSpark's features: the layer before's output, each column's
                for (int t = 0; t < T; ++t) dspark_capture(il - 1, Rc[(size_t) t], t, s);
            abl_out(il, 0, V->mixer, T, (int) E, s);
            hc_read(il, 0, T, V->mixer, false, s);
            mark(2);
            if (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err)) return false;
            mark(3);
        }
    }
    for (int t = 0; t < T; ++t) {   // (verify_moe leaves no answer past the last layer; the check is for safety)
        if (V->hc_cpu[t]) {
            gf::moe_cpu_wait(V->md[(size_t) t], g.n_embd, V->ffn + (size_t) t * E, st_of(t));
            V->hc_cpu[t] = false;
        }
        if (V->bg_after[t]) {
            V->bg_after[t] = false;
            F->bg_drain(st_of(t), F->bg_pace);
        }
    }
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "deepseek41 verify: output_norm.weight"; return false; }
    for (int t = 0; t < T; ++t) {
        cudaStream_t st = st_of(t);
        gf::hc_post(V->ffn + (size_t) t * E, Rc[(size_t) t], V->post + (size_t) t * 8, V->comb + (size_t) t * 16,
                    g.n_embd, Ro[(size_t) t], st);
        // the last sublayer (layer n-1's FFN) wrote its pre into the column's FFN-side buffer
        d41::head_prep(Ro[(size_t) t], V->v41_pre + (size_t) t * 8 + 4, nw->second, g.norm_eps, g.n_embd,
                       V->head_x + (size_t) t * E, (uint8_t*) V->head_xq + (size_t) t * q8e, st);
        if (st != s && (t == T - 1 || st_of(t + 1) != st)) {   // (a group's last column: the head waits for it)
            cudaEventRecord(V->ev_fin[t / grp], st);
            cudaStreamWaitEvent(s, V->ev_fin[t / grp], 0);
        }
    }
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, g.n_embd, g.n_vocab};
    if (gf::mvn_supported(ow.type)) {
        if (!ds_mvn(&o, 1, T, s)) { err = "deepseek41 verify: output head"; return false; }
    } else {
        for (int t = 0; t < T; ++t) {
            gf::MvJob ot = o;
            ot.xq = (const uint8_t*) V->head_xq + (size_t) t * q8e;
            ot.xf = V->head_x + (size_t) t * E;
            ot.y = V->logits + (size_t) t * g.n_vocab;
            if (!gf::mv(&ot, 1, s)) { err = "deepseek41 verify: output head (type " + std::to_string(ow.type) + ")"; return false; }
        }
    }
    if (F->zero_copy) {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok_hd + t, s);
    } else {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok + t, s);
        cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    }
    mark(4);
    cudaEventRecord(V->done, s);
    return true;
}

// qwen35moe's window (one part, batched): the token path's layers over the T columns - the dense GEMVs one mvn launch
// over the columns, the plain residual's reads a column (rms_q8), the delta-net rows and the attention rows the prompt
// path's row kernels (the recurrence and the conv carry their state through the window's rows in order), the MoE
// verify_moe's.  The states before the window are kept, and every delta-net layer's conv inputs, prepped rows and
// gates: spec_rewind replays the kept rows from them (verify_rewind_q35).
bool Glm5Model::verify_part_q35(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T, TM = V->TM;
    const size_t E = (size_t) g.n_embd, q8e = (E / 32) * kQ8;
    const int C = g.ssm_conv_dim(), Vd = g.ssm_inner, Sd = g.ssm_state, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
    const int D = g.head_dim, HD = g.n_head * D, KV = g.attn_head_kv * D;
    const size_t state_n = (size_t) Sd * HV * Sd, conv_n = (size_t) C * (g.d_conv - 1);
    const auto Rt = [&](int t) { return V->R + (size_t) t * 2 * E; };   // (its pair's first half)
    const bool prof = F->prof_on;
    // muse: the window's Q4_K GEMVs with the activations packed a dot call (the same sums; glm_fast.cu mvn_kernel_q4p)
    struct PackOn {
        bool on;
        PackOn(void* p, size_t n) : on(p != nullptr) { if (on) gf::mvn_pack_scratch(p, n); }
        ~PackOn() { if (on) gf::mvn_pack_scratch(nullptr, 0); }
    } pack_on(g.lag_dense() ? V->q4pack : nullptr, V->q4pack_n);
    static std::vector<std::string> names;
    if (prof && names.empty())
        for (int n = 1; n <= kVerifyMax; ++n)
            for (const char* ph : {"norm", "mixer", "norm2", "moe", "head"}) names.push_back("v" + std::to_string(n) + "_" + ph);
    const auto mark = [&](int ph) { if (prof) F->mark(names[(size_t) (T - 1) * 5 + ph].c_str()); };
    if (prof) F->mark("v_start");
    // STRATA_Q35_VERIFY_ROWS (default 1): the columns' norms one rms_q8_rows launch (each block rms_q8's math) and the
    // SwiGLU one launch over the columns (elementwise) - the same values as the launches a column, ~5 ms less on an
    // 8-column window of Qwen3.8-27B (64 layers x 2 norms x 8 columns of ~5 us launches); 0: a launch a column
    static const bool rows1 = [] { const char* v = getenv("STRATA_Q35_VERIFY_ROWS"); return v == nullptr || std::atoi(v) != 0; }();
    // muse: the sublayer's output through its post norm inside the next norm's launch (gf::rms_q8_post, the token
    // path's fused launch - a column the token's bits)
    const auto norm_post = [&](const float* add, const float* pw, const float* w, float* x, void* xq) {
        gf::rms_q8_post(Rt(0), (int64_t) 2 * E, add, (int64_t) E, pw, g.muse_post_eps, w, g.norm_eps, (int) E, x,
                        (int64_t) E, xq, (int64_t) (E / 32), T, s);
    };
    const auto norm_cols = [&](const float* add, const float* w, float* x, void* xq) {
        if (rows1) {
            gf::rms_q8_rows(Rt(0), (int64_t) 2 * E, add, (int64_t) E, w, g.norm_eps, (int) E, x, (int64_t) E, xq,
                            (int64_t) (E / 32), T, s);
            return;
        }
        for (int t = 0; t < T; ++t)
            gf::rms_q8(Rt(t), add == nullptr ? nullptr : add + (size_t) t * E, w, g.norm_eps, (int) E, x + (size_t) t * E,
                       (uint8_t*) xq + (size_t) t * q8e, s);
    };
    V->q35_p0 = p0;
    for (int t = 0; t < T; ++t) V->q35_toks[t] = toks[(size_t) t];
    if (q35_mtp_on() && !q35_mtp_pend_commit(toks[0], err)) return false;   // (the drafter: the last position's row)
    int li = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.recr) continue;
        cudaMemcpyAsync(V->q35_snap + (size_t) li * state_n, Ly.gdn_state, state_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(V->q35_csnap + (size_t) li * conv_n, Ly.gdn_conv, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        ++li;
    }
    if (F->q27 && V->q4_tsnap != nullptr) {   // Qwen3.8-27B QSA: every QSA layer's raw-key tail as before the window
        const size_t tail_n = (size_t) 3 * g.idx_key;
        int la = 0;
        for (int il = l0_; il < l1_; ++il) {
            const auto& Ly = F->L[(size_t) il];
            if (Ly.q4_tail == nullptr) continue;
            cudaMemcpyAsync(V->q4_tsnap + (size_t) la * tail_n, Ly.q4_tail, tail_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
            ++la;
        }
    }
    li = 0;
    int qa = 0;   // (the QSA layers so far: their raw keys' rows in q4_rawk)
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        const int mk = g.kind(il), mkp = il > l0_ ? g.kind(il - 1) : 0;
        if (mk != 0 || mkp != 0) {   // sensenova_loop's mHC block (fast_loop_layers): stream 1 is each column's pair half
            const float* y = il == l0_ ? nullptr : V->ffn;
            const int op = y == nullptr ? 0 : mkp == 0 ? 1 : mkp == 2 ? 3 : 2;
            q35::mhc2_rows(V->R, V->R + E, (int) (2 * E), (int) E, T, y, op, V->comb + (size_t) 8 * T, mk == 1,
                           mk != 0 ? Ly.mhc_w[0] : nullptr, Ly.mhc_b[0], g.sinkhorn_iters, Ly.attn_norm, g.norm_eps,
                           V->x, nullptr, V->comb, s);
            gf::quantize_q8_1(V->x, V->xq, T * (int) E, s);
        } else {
            if (g.muse && il > l0_)
                norm_post(V->ffn, F->L[(size_t) il - 1].mu_post_f, Ly.attn_norm, V->x, V->xq);
            else
                norm_cols(il == l0_ ? nullptr : V->ffn, Ly.attn_norm, V->x, V->xq);
            if (prism_l(il) && !prism_in(V->x, (int) E, T, (int) E, V->xq, nullptr, 0, s)) { err = "prism: window x"; return false; }
            if (dfl_ != nullptr) dflash_capture(il, Rt(0), T, (size_t) 2 * E, false, s);   // (DFlash 2: the 27B's)
        }
        mark(0);
        if (Ly.recr) {
            float* qkv = V->q35_qkv + (size_t) li * TM * C;
            float* rows = V->q35_rows + (size_t) li * TM * C;
            float* alpha = V->q35_alpha + (size_t) li * TM * HV;
            float* beta = V->q35_beta + (size_t) li * TM * HV;
            gf::MvJob j[4];
            j[0] = {Ly.qkv.q, V->xq, V->x, qkv, nullptr, 1.0f, Ly.qkv.type, (int) E, C};
            j[1] = {Ly.zg.q, V->xq, V->x, V->q35_z, nullptr, 1.0f, Ly.zg.type, (int) E, Vd};
            j[2] = {Ly.alpha_w.q, V->xq, V->x, alpha, nullptr, 1.0f, Ly.alpha_w.type, (int) E, HV};
            j[3] = {Ly.beta_w.q, V->xq, V->x, beta, nullptr, 1.0f, Ly.beta_w.type, (int) E, HV};
            if (!q35_mvn(j, 4, T, s)) { err = "qwen35 verify: the delta-net projections"; return false; }
            q35::conv_rows(qkv, T, C, Ly.conv1d, g.d_conv, Ly.gdn_conv, rows, s);
            q35::gdn_prep_gates(rows, T, C, HK, Sd, g.norm_eps, alpha, beta, Ly.dt_bias, Ly.ssm_a, HV, s);
            q35::gdn_scan(Ly.gdn_state, rows, T, C, alpha, beta, Sd, HK, HV, V->q35_o, s);
            strata::kernels::gdn_out_norm_silu(V->q35_o, V->q35_z, Ly.ssm_norm, V->q35_y, (int64_t) T * HV, Sd, g.norm_eps,
                                               (void*) s);
            if (prism_l(il)) {
                if (!prism_gdn(V->q35_y, T, Vd, V->q35_yq, nullptr, 0, s)) { err = "prism: window ssm_out input"; return false; }
            } else
            gf::quantize_q8_1(V->q35_y, V->q35_yq, T * Vd, s);
            gf::MvJob o = {Ly.ssm_o.q, V->q35_yq, V->q35_y, V->mixer, nullptr, 1.0f, Ly.ssm_o.type, Vd, (int) E};
            if (!q35_mvn(&o, 1, T, s)) { err = "qwen35 verify: ssm_out"; return false; }
            ++li;
        } else if (g.laguna) {   // fast_laguna_attn over the columns (the window layers' rings keep their 512 rows)
            namespace lk = strata::kernels::lag;
            const int H = Ly.lag_heads, HDl = H * lk::kHeadDim;
            float* gl = V->q35_qf + (size_t) TM * HD;   // (the gate logits: q35_qf's second half)
            // (muse: fast_laguna_attn's - mv's sums a column (q35_mvn, the token path's 2 warps a row on Q4_K), the gate
            // a channel's sigmoid, NORM RoPE pairs, attn_rows' per-row splits: a column the token's bits)
            const bool mu = g.lag_dense(), sp2 = mu && Ly.aq.type == 12 && Ly.out.type == 12;
            const auto mvl = [&](const gf::MvJob* jj, int n) { return mu ? q35_mvn(jj, n, T, s) : gf::mvn(jj, n, T, s); };
            gf::MvJob j[4];
            j[0] = {Ly.aq.q, V->xq, V->x, V->q35_qf, nullptr, 1.0f, Ly.aq.type, (int) E, HDl};
            j[1] = {Ly.ak.q, V->xq, V->x, V->q35_k, nullptr, 1.0f, Ly.ak.type, (int) E, KV};
            j[2] = {Ly.av.q, V->xq, V->x, V->q35_v, nullptr, 1.0f, Ly.av.type, (int) E, KV};
            j[3] = {Ly.lag_g.q, V->xq, V->x, gl, nullptr, 1.0f, Ly.lag_g.type, (int) E, g.muse ? HDl : H};
            if (sp2) gf::mv_force_split(g.q4k_split());
            const bool pok = mvl(j, g.hyv3 ? 3 : 4);
            if (sp2) gf::mv_force_split(-1);
            if (!pok) { err = "laguna verify: the attention projections"; return false; }
            const bool swa = Ly.lag_swa;
            lk::attn_prep_rows(V->q35_qf, V->q35_k, V->q35_v, Ly.q_norm, Ly.k_norm, g.norm_eps, H, g.attn_head_kv,
                               swa ? g.n_rot_swa : g.n_rot, swa ? F->lag_freq_swa : F->lag_freq,
                               swa ? F->lag_mscale_swa : F->lag_mscale, p0, T, Ly.lag_ring, Ly.kc, Ly.vc, V->q35_q, s,
                               nullptr, q35_kv_, mu);
            if (!(mu && lk::attn_rows(V->q35_q, Ly.kc, Ly.vc, Ly.lag_ring, H, g.attn_head_kv, p0, T, swa ? g.n_swa : 0,
                                      1.0f / std::sqrt((float) lk::kHeadDim), V->lag_part, lk::kMaxSplits, V->q35_ao, s,
                                      q35_kv_)))
                lk::attn(V->q35_q, Ly.kc, Ly.vc, Ly.lag_ring, H, g.attn_head_kv, p0, T, swa ? g.n_swa : 0,
                         1.0f / std::sqrt((float) lk::kHeadDim), V->lag_part, lk::kMaxSplits, V->q35_ao, s, q35_kv_);
            if (g.muse) strata::kernels::muse::sigmoid_gate(V->q35_ao, gl, (int64_t) T * HDl, s);
            else if (!g.hyv3) lk::gate_rows(V->q35_ao, gl, T, H, s);
            gf::quantize_q8_1(V->q35_ao, V->q35_aoq, T * HDl, s);
            gf::MvJob o = {Ly.out.q, V->q35_aoq, V->q35_ao, V->mixer, nullptr, 1.0f, Ly.out.type, HDl, (int) E};
            if (sp2) gf::mv_force_split(g.q4k_split());
            const bool ook = mvl(&o, 1);
            if (sp2) gf::mv_force_split(-1);
            if (!ook) { err = "laguna verify: attn_output"; return false; }
        } else {
            gf::MvJob j[3];
            j[0] = {Ly.aq.q, V->xq, V->x, V->q35_qf, nullptr, 1.0f, Ly.aq.type, (int) E, 2 * HD};
            j[1] = {Ly.ak.q, V->xq, V->x, V->q35_k, nullptr, 1.0f, Ly.ak.type, (int) E, KV};
            j[2] = {Ly.av.q, V->xq, V->x, V->q35_v, nullptr, 1.0f, Ly.av.type, (int) E, KV};
            if (!q35_mvn(j, 3, T, s)) { err = "qwen35 verify: the attention projections"; return false; }
            q35::attn_prep_rows(V->q35_qf, V->q35_k, V->q35_v, Ly.q_norm, Ly.k_norm, g.norm_eps, g.n_head, g.attn_head_kv, D,
                                g.n_rot, g.rope_base, p0, T, Ly.kc, Ly.vc, V->q35_q, s, q35_kv_);
            // Qwen3.8-27B QSA (fast_qwen35_attn's): the columns' indexer keys (kept for the rewind) into the block keys,
            // then the columns past the dense window attend to their selections, the others as below
            int t_sel = T;   // (the first column with a selection)
            if (F->q27 && Ly.q4_pooled != nullptr && V->q4_rawk != nullptr) {
                namespace q27k = strata::kernels::qsa27;
                const int ID = q27k::kDim, IH = q27k::kHeads;
                float* rawk = V->q4_rawk + (size_t) qa++ * TM * ID;
                gf::MvJob ij[2];
                ij[0] = {Ly.q4_ik.q, nullptr, V->x, rawk, nullptr, 1.0f, Ly.q4_ik.type, (int) E, ID};
                ij[1] = {Ly.q4_iq.q, nullptr, V->x, V->q4_iq, nullptr, 1.0f, Ly.q4_iq.type, (int) E, IH * ID};
                for (int t = 0; t < T; ++t) {   // (F32 rows: a column at a time, mv's sums - the token path's)
                    gf::MvJob c[2] = {ij[0], ij[1]};
                    c[0].xf = V->x + (size_t) t * E;
                    c[0].y = rawk + (size_t) t * ID;
                    c[1].xf = V->x + (size_t) t * E;
                    c[1].y = V->q4_iq + (size_t) t * IH * ID;
                    if (!gf::mv(c, 2, s)) { err = "qwen35 verify: the QSA indexer projections"; return false; }
                }
                q27k::key_append_rows(rawk, ID, p0, T, Ly.q4_ikn, Ly.q27_kbn, g.norm_eps, Ly.q4_tail, Ly.q4_pooled,
                                      F->q4_cos, F->q4_sin, s);
                static const bool dense_env = [] { const char* v = getenv("STRATA_Q35_QSA"); return v != nullptr && std::atoi(v) == 2; }();
                if (!dense_env && strata::kernels::mrope_table() == nullptr) {
                    t_sel = 0;
                    while (t_sel < T && q27k::dense_at(p0 + t_sel, g.idx_top_k)) ++t_sel;
                }
                if (t_sel < T) {
                    const int ns = T - t_sel;
                    int32_t* hs = V->q4_steps_h;
                    for (int t = 0; t < ns; ++t) {
                        q27k::step_fill(hs + (size_t) t * 4, p0 + t_sel + t, g.idx_top_k);
                        for (int h = 0; h < IH; ++h) hs[(size_t) ns * 4 + (size_t) t * IH + h] = (int32_t) (p0 + t_sel + t);
                    }
                    cudaMemcpyAsync(V->q4_steps, hs, (size_t) ns * (4 + IH) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
                    if (!q27_attn_rows(il, p0 + t_sel, ns, V->q35_q + (size_t) t_sel * HD, V->q4_iq + (size_t) t_sel * IH * ID,
                                       V->q4_steps + (size_t) ns * 4, V->q4_steps, V->q35_ao + (size_t) t_sel * HD, s, err))
                        return false;
                }
            }
            if (t_sel == 0) {
            } else if (t_sel < T || (q35_exact(g) && !q35::attn_window_exact(g.n_head, g.attn_head_kv, p0, T))) {
                // qwen35 (STRATA_Q35_VERIFY_EXACT): the token path's attention a column (attn_decode over the
                // column's own p + 1 keys, the window's rows already in the cache).  attn_window sums a row's keys in
                // another order (Qwen3.8-27B's 6 heads a KV head: 128 keys a block in order, where the token's
                // attn_part_kernel takes 256 a block over 4 warps), so a column's mixer parted from the token path's in
                // its last bits now and then and greedy answers with drafts parted from the ones without.  Where both
                // take the same chunks (attn_window_exact: 8 heads a KV head, as Ornith-1.5-35B's) the window's one
                // launch gives the same bits and stays
                // (a window across the dense window's end: its dense columns the same way)
                for (int t = 0; t < t_sel; ++t)
                    q35::attn_decode(V->q35_q + (size_t) t * HD, Ly.kc, Ly.vc, g.n_head, g.attn_head_kv, D, (int) (p0 + t + 1),
                                     1.0f / std::sqrt((float) D), V->q35_part, V->q35_ao + (size_t) t * HD, s, q35_kv_);
            } else {
                q35::attn_window(V->q35_q, Ly.kc, Ly.vc, g.n_head, g.attn_head_kv, D, p0, T, 1.0f / std::sqrt((float) D),
                                 V->q35_part, V->q35_ao, s, q35_kv_);
            }
            q35::attn_gate_rows(V->q35_ao, V->q35_qf, T, g.n_head, D, s, q35_kv_);
            if (prism_l(il)) {
                if (!prism_in(V->q35_ao, HD, T, HD, V->q35_aoq, nullptr, 0, s)) { err = "prism: window attn_output input"; return false; }
            } else
            gf::quantize_q8_1(V->q35_ao, V->q35_aoq, T * HD, s);
            gf::MvJob o = {Ly.out.q, V->q35_aoq, V->q35_ao, V->mixer, nullptr, 1.0f, Ly.out.type, HD, (int) E};
            if (!q35_mvn(&o, 1, T, s)) { err = "qwen35 verify: attn_output"; return false; }
        }
        mark(1);
        abl_out(il, 0, V->mixer, T, (int) E, s);
        if (mk != 0) {
            q35::mhc2_rows(V->R, V->R + E, (int) (2 * E), (int) E, T, V->mixer, 2, V->comb, false, Ly.mhc_w[1],
                           Ly.mhc_b[1], g.sinkhorn_iters, Ly.post_norm, g.norm_eps, V->x, nullptr,
                           V->comb + (size_t) 8 * T, s);
            gf::quantize_q8_1(V->x, V->xq, T * (int) E, s);
        } else if (g.muse) {
            norm_post(V->mixer, Ly.mu_post_a, Ly.post_norm, V->x, V->xq);
        } else {
            norm_cols(V->mixer, Ly.post_norm, V->x, V->xq);
            if (prism_l(il) && !prism_in(V->x, (int) E, T, (int) E, V->xq, nullptr, 0, s)) { err = "prism: window x"; return false; }
        }
        mark(2);
        if (!Ly.moe) {   // the dense qwen35 (Qwen3.8-27B): fast_dense_ffn over the columns
            // the first FF rows (all of them, or a split layer's GPU part; the CPU's in RAM, qwen35_dense_ram.cu)
            const auto rows = [&](int FF) {
                const size_t hq = (size_t) FF / 32 * kQ8;
                // mvn: one launch over the columns where it has the type (Q3_K not: mv a column, as the token path)
                const auto mvc = [&](const gf::MvJob* j, int n, const char* what) {
                    bool all = true;
                    for (int i = 0; i < n; ++i) all = all && gf::mvn_supported(j[i].type);
                    if (all || q35_exact(g)) {
                        if (!q35_mvn(j, n, T, s)) { err = std::string("qwen35 verify: ") + what; return false; }
                        return true;
                    }
                    for (int i = 0; i < n; ++i) {
                        const size_t xb = (size_t) j[i].n_in / 32 * kQ8;   // (a column's q8_1 row)
                        for (int t = 0; t < T; ++t) {
                            gf::MvJob c = j[i];
                            c.xq = (const uint8_t*) j[i].xq + (size_t) t * xb;
                            if (j[i].xf != nullptr) c.xf = j[i].xf + (size_t) t * j[i].n_in;
                            c.y = j[i].y + (size_t) t * j[i].n_out;
                            if (!gf::mv(&c, 1, s)) { err = std::string("qwen35 verify: ") + what; return false; }
                        }
                    }
                    return true;
                };
                gf::MvJob jd[2];
                jd[0] = {Ly.ffn_gate.q, V->xq, V->x, V->glm_dg, nullptr, 1.0f, Ly.ffn_gate.type, (int) E, FF};
                jd[1] = {Ly.ffn_up.q, V->xq, V->x, V->glm_du, nullptr, 1.0f, Ly.ffn_up.type, (int) E, FF};
                if (!mvc(jd, 2, "dense ffn gate / up")) return false;
                // (a BF16 / F32 down reads h as floats, kept in glm_dg - unsloth's BF16 file)
                const bool hf = Ly.ffn_down.type == gf::kTypeBF16 || Ly.ffn_down.type == gf::kTypeF32;
                if (prism_l(il)) {   // (PrismML: h in floats, rotated, then its q8_1 - the token path's order)
                    gf::swiglu_f32(V->glm_dg, V->glm_du, g.swiglu_shexp, T * FF, V->glm_dg, s);
                    if (!prism_in_ff(V->glm_dg, FF, T, FF, V->glm_dhq, s)) { err = "prism: window down input"; return false; }
                    gf::MvJob dn = {Ly.ffn_down.q, V->glm_dhq, V->glm_dg, V->ffn, nullptr, 1.0f, Ly.ffn_down.type, FF, (int) E};
                    return mvc(&dn, 1, "dense ffn down");
                }
                // (the columns contiguous - FF floats, FF / 32 q8_1 blocks apart: one launch is the launches a column)
                for (int t = 0; t < (rows1 ? 1 : T); ++t) {
                    const int nn = rows1 ? T * FF : FF;
                    if (hf)
                        gf::swiglu_f32(V->glm_dg + (size_t) t * FF, V->glm_du + (size_t) t * FF, g.swiglu_shexp, nn,
                                       V->glm_dg + (size_t) t * FF, s);
                    else
                        gf::swiglu_q8(V->glm_dg + (size_t) t * FF, V->glm_du + (size_t) t * FF, g.swiglu_shexp, nn,
                                      (uint8_t*) V->glm_dhq + (size_t) t * hq, s);
                }
                gf::MvJob dn = {Ly.ffn_down.q, V->glm_dhq, hf ? V->glm_dg : nullptr, V->ffn, nullptr, 1.0f,
                                Ly.ffn_down.type, FF, (int) E};
                const bool sp2 = g.lag_dense() && Ly.ffn_down.type == 12;   // (fast_dense_ffn's: 2 warps a row)
                if (sp2) gf::mv_force_split(g.q4k_split());
                const bool dok = mvc(&dn, 1, "dense ffn down");
                if (sp2) gf::mv_force_split(-1);
                return dok;
            };
            if (q35d_ram(il) ? !q35d_cpu_ffn(il, V->xq, T, V->ffn, s, err, rows) : !rows(g.n_ff_dense)) return false;
        } else if (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err)) {
            return false;
        }
        mark(3);
    }
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "qwen35 verify: output_norm.weight"; return false; }
    if (g.muse)
        norm_post(V->ffn, F->L[(size_t) l1_ - 1].mu_post_f, nw->second, V->head_x, V->head_xq);
    else
        norm_cols(V->ffn, nw->second, V->head_x, V->head_xq);
    if (prism_on() && !prism_q8(V->head_x, (int) E, T, V->head_xq, s)) { err = "prism: window head input"; return false; }
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, (int) E, g.n_vocab};
    if (q35d_head_split()) {   // (the dense qwen35 on an 8 GB card: the head's last rows on the CPU)
        if (!q35d_head(V->head_xq, T, V->logits, s, err, V->head_x)) return false;
    } else if (gf::mvn_supported(ow.type)) {
        if (!q35_mvn(&o, 1, T, s)) { err = "qwen35 verify: output head"; return false; }
    } else {
        for (int t = 0; t < T; ++t) {
            gf::MvJob ot = o;
            ot.xq = (const uint8_t*) V->head_xq + (size_t) t * q8e;
            ot.xf = V->head_x + (size_t) t * E;
            ot.y = V->logits + (size_t) t * g.n_vocab;
            if (!gf::mv(&ot, 1, s)) { err = "qwen35 verify: output head (type " + std::to_string(ow.type) + ")"; return false; }
        }
    }
    if (g.softcapped())   // (muse: the logit scale and the softcap, fast_token's)
        strata::kernels::ink::softcap(V->logits, (int64_t) T * g.n_vocab, g.ink_softcap, s, g.logit_scale());
    if (F->zero_copy) {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok_hd + t, s);
    } else {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok + t, s);
        cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    }
    mark(4);
    cudaEventRecord(V->done, s);
    return true;
}

// gemma4's (one part): every column the token path's sums (fast_gem4_layers), through the _cols / _rows kernels - a
// window layer's column reads the ring as it was at its own position (gk::attend_cols: a later column's row from the
// rows ring_rows kept).  The rewind puts the dropped columns' rows back; nothing else has a state.
bool Glm5Model::verify_part_gem4(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    namespace gk = strata::kernels::gem4;
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    Gem4& G = *F->gem4;
    Gem4::Win& W = G.win;
    const int T = V->T, E = g.n_embd, H = g.n_head, FD = g.n_ff_dense, NE = g.n_expert;
    if (W.base == nullptr) { err = "gemma4 verify: no window scratch"; return false; }
    const auto quant = [](int type) { return type != gf::kTypeBF16 && type != gf::kTypeF32; };
    const float inv_sqrt_e = 1.0f / std::sqrt((float) E);
    for (int t = 0; t < T; ++t) V->md[(size_t) t].scratch = V->scr_set[std::min(t, V->n_scr)];
    V->q35_p0 = p0;
    for (int t = 0; t < T; ++t) V->q35_toks[t] = toks[(size_t) t];
    if (q35_mtp_on() && !q35_mtp_pend_commit(toks[0], err)) return false;
    G.span.next = -1;
    for (int t = 0; t < T; ++t) gk::scale(V->R + (size_t) t * 2 * E, g.gem_emb_scale, E, s);
    gk::ring_rows(W.rings, W.n_rings, p0, 0, T, W.save, W.row_w, kVerifyMax, false, s);
    gk::rope_cols(p0, T, G.freq, g.head_dim / 2, W.cs, s);
    gk::rope_cols(p0, T, G.freq_swa, g.gem_hd_swa / 2, W.cs_swa, s);
    if (F->prof_on) F->mark("gw_start");
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        const auto& L = G.l[(size_t) il];
        const int HD = L.hd, KV = L.kv, ri = W.ri[(size_t) il];
        gf::rms_q8_rows(V->R, 2 * E, nullptr, E, Ly.attn_norm, g.norm_eps, E, V->x, E, V->xq, E / 32, T, s);
        gf::MvJob j[3];
        int nj = 0;
        j[nj++] = {Ly.aq.q, V->xq, V->x, W.qraw, nullptr, 1.0f, Ly.aq.type, E, H * HD};
        j[nj++] = {Ly.ak.q, V->xq, V->x, W.kraw, nullptr, 1.0f, Ly.ak.type, E, KV * HD};
        if (!L.v_is_k) j[nj++] = {Ly.av.q, V->xq, V->x, W.vraw, nullptr, 1.0f, Ly.av.type, E, KV * HD};
        if (!glm_mvn(j, nj, T, s)) { err = "gemma4 verify: the attention projections"; return false; }
        const uint16_t* sk = ri < 0 ? nullptr : W.save + (size_t) ri * 2 * kVerifyMax * W.row_w;
        gk::head_prep_cols(W.qraw, W.kraw, L.v_is_k ? W.kraw : W.vraw, Ly.q_norm, Ly.k_norm, g.norm_eps, H, KV, HD,
                           ri < 0 ? W.cs : W.cs_swa, W.qr, Ly.kc, Ly.vc, p0, Ly.lag_ring, T, s);
        gk::attend_cols(W.qr, Ly.kc, Ly.vc, sk, ri < 0 ? nullptr : sk + (size_t) kVerifyMax * W.row_w, p0, Ly.lag_ring, T, H,
                        KV, HD, 1.0f, W.att, W.ao, s);
        gf::quantize_q8_1(W.ao, W.aoq, T * H * HD, s);
        gf::MvJob o = {Ly.out.q, W.aoq, W.ao, V->mixer, nullptr, 1.0f, Ly.out.type, H * HD, E};
        if (!glm_mvn(&o, 1, T, s)) { err = "gemma4 verify: the attention output"; return false; }
        gk::add_norm_rows(V->R, 2 * E, V->mixer, nullptr, Ly.post_norm, g.norm_eps, E, T, nullptr, s);
        if (F->prof_on) F->mark("gw_attn");
        // the dense FFN
        gf::rms_q8_rows(V->R, 2 * E, nullptr, E, Ly.ffn_norm, g.norm_eps, E, V->x, E, V->xq, E / 32, T, s);
        gf::MvJob d[2] = {{Ly.ffn_gate.q, V->xq, V->x, W.dg, nullptr, 1.0f, Ly.ffn_gate.type, E, FD},
                          {Ly.ffn_up.q, V->xq, V->x, W.du, nullptr, 1.0f, Ly.ffn_up.type, E, FD}};
        if (!glm_mvn(d, 2, T, s)) { err = "gemma4 verify: the dense FFN's gate / up"; return false; }
        const bool hq = quant(Ly.ffn_down.type);
        if (hq) gf::swiglu_q8(W.dg, W.du, g.swiglu_shexp, T * FD, W.dhq, s);
        else gf::swiglu_f32(W.dg, W.du, g.swiglu_shexp, T * FD, W.dg, s);
        gf::MvJob dn = {Ly.ffn_down.q, W.dhq, hq ? nullptr : W.dg, V->ffn, nullptr, 1.0f, Ly.ffn_down.type, FD, E};
        if (!glm_mvn(&dn, 1, T, s)) { err = "gemma4 verify: the dense FFN's down"; return false; }
        gk::norm_rows(V->ffn, E, L.post1, 1.0f, g.norm_eps, E, T, W.d1, s);
        // the MoE: the router on its own input, the experts on theirs
        gk::norm_rows(V->R, 2 * E, L.rsc, inv_sqrt_e, g.norm_eps, E, T, W.rx, s);
        gf::rms_q8_rows(V->R, 2 * E, nullptr, E, L.pre2, g.norm_eps, E, V->x, E, V->xq, E / 32, T, s);
        gf::MvJob r = {Ly.router, nullptr, W.rx, V->rlog, nullptr, 1.0f, Ly.router_type, E, NE};
        if (!glm_mvn(&r, 1, T, s)) { err = "gemma4 verify: the router"; return false; }
        if (F->prof_on) F->mark("gw_dense");
        if (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err, true)) return false;
        gk::norm_rows(V->ffn, E, L.post2, 1.0f, g.norm_eps, E, T, W.d2, s);
        gk::add_norm_rows(V->R, 2 * E, W.d1, W.d2, L.postf, g.norm_eps, E, T, L.lsc, s);
        if (F->prof_on) F->mark("gw_moe");
    }
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "gemma4 verify: output_norm.weight"; return false; }
    const WSlot& ow = ws_map_.at("output.weight");
    gf::rms_q8_rows(V->R, 2 * E, nullptr, E, nw->second, g.norm_eps, E, V->head_x, E, V->head_xq, E / 32, T, s);
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!glm_mvn(&o, 1, T, s)) { err = "gemma4 verify: output head"; return false; }
    strata::kernels::ink::softcap(V->logits, (int64_t) T * g.n_vocab, g.ink_softcap, s, g.logit_scale());
    gf::argmax_cols(V->logits, g.n_vocab, (size_t) g.n_vocab, T, F->zero_copy ? V->tok_hd : V->tok, nullptr, s);
    if (!F->zero_copy) cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    if (F->prof_on) F->mark("gw_head");
    if (gk::launch_errors() != 0) { err = "gemma4 verify: a kernel launch failed"; return false; }
    cudaEventRecord(V->done, s);
    return true;
}

// gigachat4's (one part): fast_giga_layers over the columns - the GEMVs through glm_mvn (mv()'s sums a column, the
// weights read once), the GatedNorms, the delta-net's conv / gates / recurrence and the MLA's cache rows through the row
// kernels, the indexer's choice and the latent attention a column at a time (column t sees positions <= p0 + t; a later
// column's row is past its count).  Kept for the rewind: the delta-net states before the window (q35_snap / q35_csnap),
// the columns' projections (q35_qkv), prepped rows (q35_rows) and gates (q35_alpha / q35_beta).
bool Glm5Model::verify_part_giga(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    namespace gk = strata::kernels::giga;
    namespace lk = strata::kernels::ling;
    namespace rk = strata::kernels::raon;
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T, TM = V->TM, E = g.n_embd, H = g.n_head, FD = g.n_ff_dense;
    const int C = g.ssm_conv_dim(), Vd = g.ssm_inner, Sd = g.ssm_state, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
    const int QL = g.q_lora, HQ = H * gk::kQHead, HO = H * lk::kV, IH = g.idx_heads, K = g.idx_top_k;
    const size_t state_n = (size_t) Sd * HV * Sd, conv_n = (size_t) C * (g.d_conv - 1);
    if (giga_buf_ == nullptr || HO > Vd) { err = "gigachat4 verify: no scratch"; return false; }
    if (p0 + T > std::max<int64_t>(max_ctx_, 1)) { err = "gigachat4 verify: past the context"; return false; }
    const GigaScr S = giga_scr();
    const double* freq = giga_freq();
    const auto gn = [&](const auto& n, float* h, int ldh, const float* add, int lda, int len, float* y, int ldy) {
        gk::gated_norm_ld(h, ldh, add, lda, n.w, n.up, n.down, g.giga_gate_w, g.norm_eps, len, g.giga_rank, 6, y, ldy, s, T);
    };
    for (int t = 0; t < T; ++t) V->md[(size_t) t].scratch = V->scr_set[std::min(t, V->n_scr)];
    V->q35_p0 = p0;
    for (int t = 0; t < T; ++t) V->q35_toks[t] = toks[(size_t) t];
    if (q35_mtp_on() && !q35_mtp_pend_commit(toks[0], err)) return false;   // (the drafter: the last position's row)
    if (F->prof_on) F->mark("vg_start");
    int li = 0, mla = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        gn(Ly.gn[0], V->R, 2 * E, il == l0_ ? nullptr : V->ffn, E, E, V->x, E);
        gf::quantize_q8_1(V->x, V->xq, T * E, s);
        if (Ly.recr) {
            float* qkv = V->q35_qkv + (size_t) li * TM * C;
            float* rows = V->q35_rows + (size_t) li * TM * C;
            float* alpha = V->q35_alpha + (size_t) li * TM * HV;
            float* beta = V->q35_beta + (size_t) li * TM * HV;
            cudaMemcpyAsync(V->q35_snap + (size_t) li * state_n, Ly.gdn_state, state_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
            cudaMemcpyAsync(V->q35_csnap + (size_t) li * conv_n, Ly.gdn_conv, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
            gf::MvJob j[4];
            j[0] = {Ly.qkv.q, V->xq, V->x, qkv, nullptr, 1.0f, Ly.qkv.type, E, C};
            j[1] = {Ly.zg.q, V->xq, V->x, V->q35_z, nullptr, 1.0f, Ly.zg.type, E, Vd};
            j[2] = {Ly.alpha_w.q, V->xq, V->x, alpha, nullptr, 1.0f, Ly.alpha_w.type, E, HV};
            j[3] = {Ly.beta_w.q, V->xq, V->x, beta, nullptr, 1.0f, Ly.beta_w.type, E, HV};
            if (!glm_mvn(j, 4, T, s)) { err = "gigachat4 verify: the delta-net projections"; return false; }
            q35::conv_rows(qkv, T, C, Ly.conv1d, g.d_conv, Ly.gdn_conv, rows, s);
            q35::gdn_prep_gates(rows, T, C, HK, Sd, g.norm_eps, alpha, beta, Ly.dt_bias, Ly.ssm_a, HV, s);
            giga_scan(rows, alpha, beta, T, il, S.exp);
            gk::gdn_out(V->q35_o, V->q35_z, Ly.ssm_norm, V->q35_y, HV, Sd, g.norm_eps, g.giga_gdn_gate, false, s, T);
            gf::quantize_q8_1(V->q35_y, V->q35_yq, T * Vd, s);
            gf::MvJob o = {Ly.ssm_o.q, V->q35_yq, V->q35_y, V->mixer, nullptr, 1.0f, Ly.ssm_o.type, Vd, E};
            if (!glm_mvn(&o, 1, T, s)) { err = "gigachat4 verify: ssm_out"; return false; }
            ++li;
            if (F->prof_on) F->mark("vg_gdn");
        } else {
            const bool pick = p0 + T > (int64_t) K;   // (some column has more positions than the indexer keeps)
            float* gate = V->q35_y;
            float* ikraw = V->q35_v;
            uint16_t* keys = giga_keys(mla++);
            gf::MvJob j[5];
            j[0] = {Ly.rn_qa.q, V->xq, V->x, V->qr_raw, nullptr, 1.0f, Ly.rn_qa.type, E, QL};
            j[1] = {Ly.lg_kva.q, V->xq, V->x, V->q35_k, nullptr, 1.0f, Ly.lg_kva.type, E, gk::kRow};
            j[2] = {Ly.lg_gate.q, V->xq, V->x, gate, nullptr, 1.0f, Ly.lg_gate.type, E, HO};
            j[3] = {Ly.gi_ik.q, V->xq, V->x, ikraw, nullptr, 1.0f, Ly.gi_ik.type, E, gk::kIdxKey};
            j[4] = {Ly.gi_iproj.q, V->xq, V->x, V->iw, nullptr, 1.0f, Ly.gi_iproj.type, E, IH};
            if (!glm_mvn(j, pick ? 5 : 4, T, s)) { err = "gigachat4 verify: the MLA projections"; return false; }
            gn(Ly.gn_qa, V->qr_raw, QL, nullptr, 0, QL, V->qr, QL);
            gk::scale(V->qr, std::sqrt((float) E / (float) QL), T * QL, s);
            gf::quantize_q8_1(V->qr, V->qr_q, T * QL, s);
            gf::MvJob qb[2];
            qb[0] = {Ly.rn_qb.q, V->qr_q, V->qr, V->q35_qf, nullptr, 1.0f, Ly.rn_qb.type, QL, HQ};
            qb[1] = {Ly.gi_iqb.q, V->qr_q, V->qr, V->iq, nullptr, 1.0f, Ly.gi_iqb.type, QL, IH * gk::kIdxKey};
            if (!glm_mvn(qb, pick ? 2 : 1, T, s)) { err = "gigachat4 verify: the MLA q_b"; return false; }
            // the latent in place in kv_a's rows [512 | 64 rope], then the caches' rows of every column
            float* lat = V->q35_o;   // (rows of kLat; the attention's output takes the buffer after)
            gn(Ly.gn_kva, V->q35_k, gk::kRow, nullptr, 0, gk::kLat, lat, gk::kLat);
            gk::scale(lat, std::sqrt((float) E / (float) gk::kLat), T * gk::kLat, s);
            gk::mla_prep_rows(V->q35_qf, HQ, H, lat, V->q35_k, freq, p0, T, Ly.kc + (size_t) p0 * gk::kRow, s);
            gk::idx_keys_rows(ikraw, Ly.gi_ikn, g.norm_eps, freq, p0, T, keys + (size_t) p0 * gk::kIdxKey, s);
            if (pick) gk::idx_q_rope_rows(V->iq, IH, freq, p0, T, s);
            if (F->prof_on) F->mark("vg_mla_mv");
            for (int t = 0; t < T; ++t) {
                const int64_t n = p0 + t + 1;
                const float* qf = V->q35_qf + (size_t) t * HQ;
                lk::mla_absorb(qf, Ly.lg_kb, H, V->q35_q, s);
                const uint16_t* cache = Ly.kc;
                int64_t rows = n;
                if (n > (int64_t) K) {
                    gk::idx_score(V->iq + (size_t) t * IH * gk::kIdxKey, V->iw + (size_t) t * IH, keys, n, 1.0f, S.score, s);
                    gk::idx_topk(S.score, n, K, S.sel, s);
                    gk::gather_rows(Ly.kc, S.sel, K, S.comp, s);
                    cache = S.comp;
                    rows = K;
                }
                lk::mla_attend(V->q35_q, qf, cache, rows, S.scale, H, giga_sc_, giga_part_, V->q35_ao, s);
                rk::mla_out_gated(V->q35_ao, Ly.lg_vb, gate + (size_t) t * HO, H, V->q35_o + (size_t) t * HO, s);
            }
            gf::quantize_q8_1(V->q35_o, V->q35_aoq, T * HO, s);
            gf::MvJob o = {Ly.out.q, V->q35_aoq, V->q35_o, V->mixer, nullptr, 1.0f, Ly.out.type, HO, E};
            if (!glm_mvn(&o, 1, T, s)) { err = "gigachat4 verify: the MLA output"; return false; }
            if (F->prof_on) F->mark("vg_mla");
        }
        gn(Ly.gn[1], V->mixer, E, nullptr, 0, E, V->mixer, E);
        gn(Ly.gn[2], V->R, 2 * E, V->mixer, E, E, V->x, E);
        gf::quantize_q8_1(V->x, V->xq, T * E, s);
        if (!Ly.moe) {   // (fast_dense_ffn's, as ling's)
            gf::MvJob jd[2];
            jd[0] = {Ly.ffn_gate.q, V->xq, V->x, V->glm_dg, nullptr, 1.0f, Ly.ffn_gate.type, E, FD};
            jd[1] = {Ly.ffn_up.q, V->xq, V->x, V->glm_du, nullptr, 1.0f, Ly.ffn_up.type, E, FD};
            if (!glm_mvn(jd, 2, T, s)) { err = "gigachat4 verify: the dense FFN's gate / up"; return false; }
            const bool hf = Ly.ffn_down.type == gf::kTypeBF16 || Ly.ffn_down.type == gf::kTypeF32;
            if (hf) gf::swiglu_f32(V->glm_dg, V->glm_du, g.swiglu_shexp, T * FD, V->glm_dg, s);
            else gf::swiglu_q8(V->glm_dg, V->glm_du, g.swiglu_shexp, T * FD, V->glm_dhq, s);
            gf::MvJob dn = {Ly.ffn_down.q, V->glm_dhq, hf ? V->glm_dg : nullptr, V->ffn, nullptr, 1.0f, Ly.ffn_down.type, FD, E};
            if (!glm_mvn(&dn, 1, T, s)) { err = "gigachat4 verify: the dense FFN's down"; return false; }
        } else if (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err)) {
            return false;
        }
        gn(Ly.gn[3], V->ffn, E, nullptr, 0, E, V->ffn, E);
        if (F->prof_on) F->mark("vg_ffn");
    }
    FastState::Layer::GatedNorm on;
    on.w = giga_out_w_;
    on.down = giga_out_down_;
    on.up = giga_out_up_;
    gn(on, V->R, 2 * E, V->ffn, E, E, V->head_x, E);
    gf::quantize_q8_1(V->head_x, V->head_xq, T * E, s);
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!glm_mvn(&o, 1, T, s)) { err = "gigachat4 verify: output head"; return false; }
    if (g.softcapped()) strata::kernels::ink::softcap(V->logits, (int64_t) T * g.n_vocab, g.ink_softcap, s, g.logit_scale());
    gf::argmax_cols(V->logits, g.n_vocab, (size_t) g.n_vocab, T, F->zero_copy ? V->tok_hd : V->tok, nullptr, s);
    if (!F->zero_copy) cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    if (F->prof_on) F->mark("vg_head");
    if (gk::launch_errors() != 0 || lk::launch_errors() != 0 || rk::launch_errors() != 0) {
        err = "gigachat4 verify: a kernel launch failed";
        return false;
    }
    cudaEventRecord(V->done, s);
    return true;
}

// the recurrence over prepped rows, with q / k written once a value head where the model repeats them (fast path: giga_gdn)
void Glm5Model::giga_scan(const float* rows, const float* alpha, const float* beta, int T, int il, float* exp) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    const auto& Ly = F->L[(size_t) il];
    const int C = g.ssm_conv_dim(), Vd = g.ssm_inner, Sd = g.ssm_state, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
    if (HK == HV) {
        q35::gdn_scan(Ly.gdn_state, rows, T, C, alpha, beta, Sd, HK, HV, V->q35_o, F->cs);
        return;
    }
    for (int t = 0; t < T; ++t) {   // (exp: a token's room)
        strata::kernels::giga::gdn_expand(rows + (size_t) t * C, exp, HK, HV, Sd, F->cs);
        q35::gdn_scan(Ly.gdn_state, exp, 1, 3 * Vd, alpha + (size_t) t * HV, beta + (size_t) t * HV, Sd, HV, HV,
                      V->q35_o + (size_t) t * Vd, F->cs);
    }
}

// gigachat4: the delta-net states back to before the window, then the kept columns replayed from their prepped rows; the
// MLA layers' latent rows and indexer keys past the kept columns are written over later
void Glm5Model::verify_rewind_giga(int kept) {
    auto* V = (VerifyBuf*) vb_;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int TM = V->TM, C = g.ssm_conv_dim(), Sd = g.ssm_state, HV = g.ssm_v_heads;
    const size_t state_n = (size_t) Sd * HV * Sd, conv_n = (size_t) C * (g.d_conv - 1);
    const GigaScr S = giga_scr();
    int li = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.recr) continue;
        cudaMemcpyAsync(Ly.gdn_state, V->q35_snap + (size_t) li * state_n, state_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(Ly.gdn_conv, V->q35_csnap + (size_t) li * conv_n, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        if (kept > 0) {
            q35::conv_state_rows(V->q35_qkv + (size_t) li * TM * C, kept, C, g.d_conv, Ly.gdn_conv, s);
            giga_scan(V->q35_rows + (size_t) li * TM * C, V->q35_alpha + (size_t) li * TM * HV,
                      V->q35_beta + (size_t) li * TM * HV, kept, il, S.exp);
        }
        ++li;
    }
}

// xing4.1's (one part): fast_qwen35_layers' ds32 layers over the columns - the GEMVs through glm_mvn (mv()'s sums a column,
// the weights read once), the norms and the cache rows through the row kernels, the indexer's choice and the latent
// attention a column at a time (column t sees positions <= p0 + t; a later column's row is past its count)
bool Glm5Model::verify_part_ds32(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    namespace gk = strata::kernels::giga;
    namespace lk = strata::kernels::ling;
    namespace dk = strata::kernels::ds32;
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T, E = g.n_embd, H = g.n_head, FD = g.n_ff_dense, QL = g.q_lora, HQ = H * gk::kQHead, HO = H * g.ling_v,
              IH = g.idx_heads, K = ds32_top_k_;
    static const bool dense = getenv("STRATA_DS32_DENSE") != nullptr;
    if (ds32_buf_ == nullptr) { err = "xing4.1 verify: no scratch"; return false; }
    if (p0 + T > std::max<int64_t>(max_ctx_, 1)) { err = "xing4.1 verify: past the context"; return false; }
    const Ds32Scr S = ds32_scr();
    const double* freq = ds32_freq();
    for (int t = 0; t < T; ++t) V->md[(size_t) t].scratch = V->scr_set[std::min(t, V->n_scr)];
    V->q35_p0 = p0;
    for (int t = 0; t < T; ++t) V->q35_toks[t] = toks[(size_t) t];
    if (q35_mtp_on() && !q35_mtp_pend_commit(toks[0], err)) return false;   // (the drafter: the last position's row)
    if (F->prof_on) F->mark("vx_start");
    const bool pick = !dense && p0 + T > (int64_t) K;   // (some column has more positions than the indexer keeps)
    if (g.ds32_share && pick && !ds32_psel_rows(T, err)) return false;   // (a column's choice stays for the layers after)
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        const bool full = g.indexer_full[(size_t) il] != 0;
        gf::rms_q8_rows(V->R, 2 * E, il == l0_ ? nullptr : V->ffn, E, Ly.attn_norm, g.norm_eps, E, V->x, E, V->xq, E / 32, T, s);
        uint16_t* keys = ds32_keys(il);
        float* ikraw = V->q35_v;
        gf::MvJob j[4];
        j[0] = {Ly.rn_qa.q, V->xq, V->x, V->qr_raw, nullptr, 1.0f, Ly.rn_qa.type, E, QL};
        j[1] = {Ly.lg_kva.q, V->xq, V->x, V->q35_k, nullptr, 1.0f, Ly.lg_kva.type, E, gk::kRow};
        j[2] = {Ly.gi_ik.q, V->xq, V->x, ikraw, nullptr, 1.0f, Ly.gi_ik.type, E, gk::kIdxKey};
        j[3] = {Ly.gi_iproj.q, V->xq, V->x, V->iw, nullptr, 1.0f, Ly.gi_iproj.type, E, IH};
        if (!glm_mvn(j, !full ? 2 : pick ? 4 : 3, T, s)) { err = "xing4.1 verify: the MLA projections"; return false; }
        gf::rms_q8_rows(V->qr_raw, QL, nullptr, QL, Ly.rn_qan, g.ds32_lat_eps, QL, V->qr, QL, V->qr_q, QL / 32, T, s);
        gf::MvJob qb[2];
        qb[0] = {Ly.rn_qb.q, V->qr_q, V->qr, V->q35_qf, nullptr, 1.0f, Ly.rn_qb.type, QL, HQ};
        qb[1] = {Ly.gi_iqb.q, V->qr_q, V->qr, V->iq, nullptr, 1.0f, Ly.gi_iqb.type, QL, IH * gk::kIdxKey};
        if (!glm_mvn(qb, pick && full ? 2 : 1, T, s)) { err = "xing4.1 verify: the MLA q_b"; return false; }
        float* lat = V->q35_o;   // (rows of kLat, and their unread q8_1: the attention's output takes the buffers after)
        gf::rms_q8_rows(V->q35_k, gk::kRow, nullptr, gk::kRow, Ly.lg_kvn, g.ds32_lat_eps, gk::kLat, lat, gk::kLat, V->q35_aoq,
                        gk::kLat / 32, T, s);
        gk::mla_prep_rows(V->q35_qf, HQ, H, lat, V->q35_k, freq, p0, T, Ly.kc + (size_t) p0 * gk::kRow, s);
        if (full) dk::idx_keys_rows(ikraw, Ly.gi_ikn, Ly.gi_iknb, g.ds32_idx_eps, freq, p0, T, keys + (size_t) p0 * gk::kIdxKey, s);
        if (pick && full) gk::idx_q_rope_rows(V->iq, IH, freq, p0, T, s);
        if (F->prof_on) F->mark("vx_mla_mv");
        for (int t = 0; t < T; ++t) {
            const int64_t n = p0 + t + 1;
            const float* qf = V->q35_qf + (size_t) t * HQ;
            lk::mla_absorb(qf, Ly.lg_kb, H, V->q35_q, s);
            const uint16_t* cache = Ly.kc;
            int64_t rows = n;
            if (!dense && n > (int64_t) K) {
                int* sel = g.ds32_share ? ds32_psel_ + (size_t) t * (size_t) K : S.sel;
                if (full) {
                    gk::idx_score(V->iq + (size_t) t * IH * gk::kIdxKey, V->iw + (size_t) t * IH, keys, n, 1.0f, S.score, s);
                    gk::idx_topk(S.score, n, K, sel, s);
                }
                gk::gather_rows(Ly.kc, sel, K, S.comp, s);
                cache = S.comp;
                rows = K;
            }
            lk::mla_attend(V->q35_q, qf, cache, rows, S.scale, H, ds32_sc_, ds32_part_, V->q35_ao, s);
            dk::mla_out(V->q35_ao, Ly.lg_vb, H, V->q35_o + (size_t) t * HO, s);
        }
        gf::quantize_q8_1(V->q35_o, V->q35_aoq, T * HO, s);
        gf::MvJob o = {Ly.out.q, V->q35_aoq, V->q35_o, V->mixer, nullptr, 1.0f, Ly.out.type, HO, E};
        if (!glm_mvn(&o, 1, T, s)) { err = "xing4.1 verify: the MLA output"; return false; }
        if (F->prof_on) F->mark("vx_mla");
        gf::rms_q8_rows(V->R, 2 * E, V->mixer, E, Ly.post_norm, g.norm_eps, E, V->x, E, V->xq, E / 32, T, s);
        if (!Ly.moe) {
            gf::MvJob jd[2];
            jd[0] = {Ly.ffn_gate.q, V->xq, V->x, V->glm_dg, nullptr, 1.0f, Ly.ffn_gate.type, E, FD};
            jd[1] = {Ly.ffn_up.q, V->xq, V->x, V->glm_du, nullptr, 1.0f, Ly.ffn_up.type, E, FD};
            if (!glm_mvn(jd, 2, T, s)) { err = "xing4.1 verify: the dense FFN's gate / up"; return false; }
            const bool hf = Ly.ffn_down.type == gf::kTypeBF16 || Ly.ffn_down.type == gf::kTypeF32;
            if (hf) gf::swiglu_f32(V->glm_dg, V->glm_du, g.swiglu_shexp, T * FD, V->glm_dg, s);
            else gf::swiglu_q8(V->glm_dg, V->glm_du, g.swiglu_shexp, T * FD, V->glm_dhq, s);
            gf::MvJob dn = {Ly.ffn_down.q, V->glm_dhq, hf ? V->glm_dg : nullptr, V->ffn, nullptr, 1.0f, Ly.ffn_down.type, FD, E};
            if (!glm_mvn(&dn, 1, T, s)) { err = "xing4.1 verify: the dense FFN's down"; return false; }
        } else if (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err)) {
            return false;
        }
        if (F->prof_on) F->mark("vx_ffn");
    }
    gf::rms_q8_rows(V->R, 2 * E, V->ffn, E, w_.at("output_norm.weight"), g.norm_eps, E, V->head_x, E, V->head_xq, E / 32, T, s);
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!glm_mvn(&o, 1, T, s)) { err = "xing4.1 verify: output head"; return false; }
    gf::argmax_cols(V->logits, g.n_vocab, (size_t) g.n_vocab, T, F->zero_copy ? V->tok_hd : V->tok, nullptr, s);
    if (!F->zero_copy) cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    if (F->prof_on) F->mark("vx_head");
    if (gk::launch_errors() != 0 || lk::launch_errors() != 0 || dk::launch_errors() != 0) { err = "xing4.1 verify: a kernel launch failed"; return false; }
    cudaEventRecord(V->done, s);
    return true;
}

// ling's (one part, STRATA_LING_MTP): every column through the token path's kernels - the KDA layers' kda_prep /
// kda_rec, the MLA layers' rope / prep / absorb / attend / out, the norms, swiglu, the routes and experts - a column at
// a time where the token path's kernel reads or writes a state (the conv rows, the recurrence, the latent cache), and
// the GEMVs over the columns at once through glm_mvn (mv()'s sums a column, the weights read once).  The KDA states as
// before the window are kept (q35_snap / q35_csnap), and each column's projections (q | k | v, f, beta) so a rewind
// replays the kept columns from them (verify_rewind_ling): the same states as the token path's.
bool Glm5Model::verify_part_ling(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    namespace lk = strata::kernels::ling;
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T, TM = V->TM;
    const int E = g.n_embd, H = g.n_head, DI = g.d_inner(), C = 3 * DI, HQ = H * lk::kQHead, HV = H * lk::kV;
    const size_t q8e = (size_t) (E / 32) * kQ8, q8d = (size_t) (DI / 32) * kQ8, q8v = (size_t) (HV / 32) * kQ8;
    const size_t state_n = (size_t) g.ssm_state * g.ssm_v_heads * g.ssm_state, conv_n = (size_t) g.ssm_conv_dim() * (g.d_conv - 1);
    const auto Rt = [&](int t) { return V->R + (size_t) t * 2 * E; };
    const auto xq_t = [&](int t) { return (uint8_t*) V->xq + (size_t) t * q8e; };
    V->q35_p0 = p0;
    for (int t = 0; t < T; ++t) {
        V->q35_toks[t] = toks[(size_t) t];
        V->md[(size_t) t].scratch = V->scr_set[std::min(t, V->n_scr)];
    }
    if (q35_mtp_on() && !q35_mtp_pend_commit(toks[0], err)) return false;   // (the drafter: the last position's row)
    int li = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.recr) continue;
        cudaMemcpyAsync(V->q35_snap + (size_t) li * state_n, Ly.gdn_state, state_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(V->q35_csnap + (size_t) li * conv_n, Ly.gdn_conv, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        ++li;
    }
    float2* cs = (float2*) (ling_bias_ + g.n_expert);
    li = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        for (int t = 0; t < T; ++t)   // R (+ the last FFN), x = rms(R) * attn_norm - a column as the token path
            gf::rms_q8(Rt(t), il == l0_ ? nullptr : V->ffn + (size_t) t * E, Ly.attn_norm, g.norm_eps, E,
                       V->x + (size_t) t * E, xq_t(t), s);
        if (Ly.recr) {
            float* proj = V->q35_qkv + (size_t) li * TM * C;     // a column's q | k | v (C floats)
            float* fr = V->q35_rows + (size_t) li * TM * C;      // ... its f (DI floats a column)
            float* beta = V->q35_beta + (size_t) li * TM * H;    // ... its beta logits
            gf::MvJob j[6];
            j[0] = {Ly.q.q, V->xq, V->x, proj, nullptr, 1.0f, Ly.q.type, E, DI};
            j[1] = {Ly.k.q, V->xq, V->x, proj + DI, nullptr, 1.0f, Ly.k.type, E, DI};
            j[2] = {Ly.v.q, V->xq, V->x, proj + 2 * DI, nullptr, 1.0f, Ly.v.type, E, DI};
            for (int i = 0; i < 3; ++i) j[i].ys = C;
            j[3] = {Ly.lg_f.q, V->xq, V->x, fr, nullptr, 1.0f, Ly.lg_f.type, E, DI};
            j[4] = {Ly.lg_g.q, V->xq, V->x, V->q35_z, nullptr, 1.0f, Ly.lg_g.type, E, DI};
            j[5] = {Ly.lg_beta.q, V->xq, V->x, beta, nullptr, 1.0f, Ly.lg_beta.type, E, H};
            if (!glm_mvn(j, 6, T, s)) { err = "ling verify: the KDA projections"; return false; }
            const float* cw[3] = {Ly.conv[0], Ly.conv[1], Ly.conv[2]};
            for (int t = 0; t < T; ++t) {
                lk::kda_prep(proj + (size_t) t * C, cw, Ly.gdn_conv, V->lg_scr, fr + (size_t) t * DI, Ly.dt_bias, Ly.ssm_a,
                             g.kda_lb, V->lg_scr + C, H, g.kda_head_dim, g.d_conv, s);
                gf::kda_rec(V->lg_scr, V->lg_scr + DI, V->lg_scr + 2 * DI, V->lg_scr + C, beta + (size_t) t * H,
                            Ly.gdn_state, V->q35_z + (size_t) t * DI, Ly.ssm_norm, g.norm_eps, H, g.kda_head_dim,
                            (uint8_t*) V->q35_yq + (size_t) t * q8d, s, nullptr, V->q35_o + (size_t) t * DI);
            }
            gf::MvJob o = {Ly.out.q, V->q35_yq, V->q35_o, V->mixer, nullptr, 1.0f, Ly.out.type, DI, E};
            if (!glm_mvn(&o, 1, T, s)) { err = "ling verify: the KDA output"; return false; }
            ++li;
        } else if (g.ling_csa) {
            // (the token path a column: the prompt mixer's tensor-core GEMMs and prompt attention part from it)
            for (int t = 0; t < T; ++t) {
                cudaMemcpyAsync(F->x, V->x + (size_t) t * E, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, s);
                cudaMemcpyAsync(F->xq, xq_t(t), q8e, cudaMemcpyDeviceToDevice, s);
                if (!fast_ling_csa(il, p0 + t, err)) return false;
                cudaMemcpyAsync(V->mixer + (size_t) t * E, F->mixer, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, s);
            }
        } else {
            gf::MvJob j[3];
            j[0] = {Ly.lg_wq.q, V->xq, V->x, V->q35_qf, nullptr, 1.0f, Ly.lg_wq.type, E, HQ};
            j[1] = {Ly.lg_kva.q, V->xq, V->x, V->q35_k, nullptr, 1.0f, Ly.lg_kva.type, E, lk::kRow};
            j[2] = {Ly.lg_gate.q, V->xq, V->x, V->q35_v, nullptr, 1.0f, Ly.lg_gate.type, E, H};
            if (!glm_mvn(j, 3, T, s)) { err = "ling verify: the MLA projections"; return false; }
            for (int t = 0; t < T; ++t) {
                const int64_t p = p0 + t;
                float* qf = V->q35_qf + (size_t) t * HQ;
                lk::rope_table(p, (double) g.rope_base, cs, s);
                lk::mla_prep(qf, H, V->q35_k + (size_t) t * lk::kRow, Ly.lg_kvn, g.norm_eps, cs, Ly.kc + (size_t) p * lk::kRow, s);
                lk::mla_absorb(qf, Ly.lg_kb, H, V->q35_q, s);
                lk::mla_attend(V->q35_q, qf, Ly.kc, p + 1, 1.0f / std::sqrt((float) lk::kQHead), H, ling_sc_, ling_part_,
                               V->q35_ao, s);
                lk::mla_out(V->q35_ao, Ly.lg_vb, V->q35_v + (size_t) t * H, H, V->q35_o + (size_t) t * HV, s);
                gf::quantize_q8_1(V->q35_o + (size_t) t * HV, (uint8_t*) V->q35_aoq + (size_t) t * q8v, HV, s);
            }
            gf::MvJob o = {Ly.out.q, V->q35_aoq, V->q35_o, V->mixer, nullptr, 1.0f, Ly.out.type, HV, E};
            if (!glm_mvn(&o, 1, T, s)) { err = "ling verify: the MLA output"; return false; }
        }
        for (int t = 0; t < T; ++t)
            gf::rms_q8(Rt(t), V->mixer + (size_t) t * E, Ly.post_norm, g.norm_eps, E, V->x + (size_t) t * E, xq_t(t), s);
        if (!Ly.moe) {   // the dense lead layers (fast_dense_ffn's: g.swiglu_shexp, a BF16 / F32 down on floats)
            const int FF = g.n_ff_dense;
            const size_t hqb = (size_t) FF / 32 * kQ8;
            gf::MvJob jd[2];
            jd[0] = {Ly.ffn_gate.q, V->xq, V->x, V->glm_dg, nullptr, 1.0f, Ly.ffn_gate.type, E, FF};
            jd[1] = {Ly.ffn_up.q, V->xq, V->x, V->glm_du, nullptr, 1.0f, Ly.ffn_up.type, E, FF};
            if (!glm_mvn(jd, 2, T, s)) { err = "ling verify: the dense FFN's gate / up"; return false; }
            const bool hf = Ly.ffn_down.type == gf::kTypeBF16 || Ly.ffn_down.type == gf::kTypeF32 ||
                            Ly.ffn_down.type == strata::kernels::fitq::kTypeFITQ;
            for (int t = 0; t < T; ++t) {
                if (hf)
                    gf::swiglu_f32(V->glm_dg + (size_t) t * FF, V->glm_du + (size_t) t * FF, g.swiglu_shexp, FF,
                                   V->glm_dg + (size_t) t * FF, s);
                else
                    gf::swiglu_q8(V->glm_dg + (size_t) t * FF, V->glm_du + (size_t) t * FF, g.swiglu_shexp, FF,
                                  (uint8_t*) V->glm_dhq + (size_t) t * hqb, s);
            }
            gf::MvJob dn = {Ly.ffn_down.q, V->glm_dhq, hf ? V->glm_dg : nullptr, V->ffn, nullptr, 1.0f, Ly.ffn_down.type, FF, E};
            if (!glm_mvn(&dn, 1, T, s)) { err = "ling verify: the dense FFN's down"; return false; }
        } else if (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err)) {
            return false;
        }
    }
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "ling verify: output_norm.weight"; return false; }
    for (int t = 0; t < T; ++t)
        gf::rms_q8(Rt(t), V->ffn + (size_t) t * E, nw->second, g.norm_eps, E, V->head_x + (size_t) t * E,
                   (uint8_t*) V->head_xq + (size_t) t * q8e, s);
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!glm_mvn(&o, 1, T, s)) { err = "ling verify: output head"; return false; }
    if (F->zero_copy) {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok_hd + t, s);
    } else {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok + t, s);
        cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    }
    if (lk::launch_errors() != 0) { err = "ling verify: a kernel launch failed"; return false; }
    cudaEventRecord(V->done, s);
    return true;
}

// hy4 (Tencent Hy4-flash; one part): hy4_fast_path.cu's hy4_win_* around the shared expert stage, which works on the
// experts' latent (n_embd wide: V->x / V->xq / V->ffn) - the router's logits come from the residual, the shared expert
// is hy4_win_*'s own
bool Glm5Model::verify_part_hy4(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T;
    if (F->prof_on) F->mark("start");
    for (int il = l0_; il < l1_; ++il) {
        bool moe = false;
        if (!hy4_win_layer(il, p0, T, V->rlog, V->x, V->xq, moe, err)) return false;
        if (moe && (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err, /*router_done=*/true) ||
                    !hy4_win_ffn_out(il, T, V->ffn, err)))
            return false;
    }
    const float* hx = nullptr;
    const void* hxq = nullptr;
    if (!hy4_win_head(p0, T, hx, hxq, err)) return false;
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, hxq, hx, V->logits, nullptr, 1.0f, ow.type, g.hy_dim, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!glm_mvn(&o, 1, T, s)) { err = "hy4 verify: output head"; return false; }
    if (F->zero_copy) {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok_hd + t, s);
    } else {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok + t, s);
        cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    }
    if (F->prof_on) F->mark("vh_head");
    cudaEventRecord(V->done, s);
    return true;
}

// ling: the KDA states back to as before the window, then the kept columns replayed from their projections (the
// token path's kda_prep / kda_rec in order) - the MLA layers' latent rows past the kept columns are written over later
void Glm5Model::verify_rewind_ling(int kept) {
    namespace lk = strata::kernels::ling;
    auto* V = (VerifyBuf*) vb_;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int TM = V->TM, H = g.n_head, DI = g.d_inner(), C = 3 * DI;
    const size_t state_n = (size_t) g.ssm_state * g.ssm_v_heads * g.ssm_state, conv_n = (size_t) g.ssm_conv_dim() * (g.d_conv - 1);
    int li = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.recr) continue;
        cudaMemcpyAsync(Ly.gdn_state, V->q35_snap + (size_t) li * state_n, state_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(Ly.gdn_conv, V->q35_csnap + (size_t) li * conv_n, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        const float* proj = V->q35_qkv + (size_t) li * TM * C;
        const float* fr = V->q35_rows + (size_t) li * TM * C;
        const float* beta = V->q35_beta + (size_t) li * TM * H;
        const float* cw[3] = {Ly.conv[0], Ly.conv[1], Ly.conv[2]};
        for (int t = 0; t < kept; ++t) {   // (the output gate: any - only the state is kept)
            lk::kda_prep(proj + (size_t) t * C, cw, Ly.gdn_conv, V->lg_scr, fr + (size_t) t * DI, Ly.dt_bias, Ly.ssm_a,
                         g.kda_lb, V->lg_scr + C, H, g.kda_head_dim, g.d_conv, s);
            gf::kda_rec(V->lg_scr, V->lg_scr + DI, V->lg_scr + 2 * DI, V->lg_scr + C, beta + (size_t) t * H, Ly.gdn_state,
                        V->q35_z, Ly.ssm_norm, g.norm_eps, H, g.kda_head_dim, V->q35_yq, s);
        }
        ++li;
    }
}

// nemochonk's (one part, with its MTP drafter): every column through the token path's kernels (fast_nc_layers) - the
// streams' reads and writes a row a block (hc_read_rows / hc_write_rows: the token kernels' sums), the GEMVs over the
// columns at once through glm_mvn (mv()'s sums a column, the weights read once), and a column at a time where the
// token path's kernel reads or writes a state: the GDP's conv rows and recurrence, the MQA layers' K / V rows, the
// indexer's keys and choice, the routes and experts (the token path's own route state: a column's experts are done
// before the next column routes).  The GDP states as before the window are kept (q35_snap / q35_csnap) with each
// column's projections (q | k | v in q35_qkv, beta | alpha in q35_rows): verify_rewind_nc replays the kept columns.
bool Glm5Model::verify_part_nc(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    namespace nk = strata::kernels::nc;
    using namespace nccarve;
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T, TM = V->TM;
    const int E = g.n_embd, hc = g.hc, H = g.nc_gdp_heads, R = g.nc_gdp_steps, D = g.ssm_state, DI = H * g.nc_gdp_v;
    const int C = g.nc_conv_ch(), NH = g.n_head, HD = NH * g.head_dim, KV = g.attn_head_kv * g.head_dim;
    const int IK = g.idx_key, K = g.idx_top_k, X = g.exp_dim(), FS = g.n_ff_shexp, NE = g.n_expert, FD = g.n_ff_dense;
    const int ldr = 2 * hc * E;   // (verify()'s column stride of R; a column's streams [hc][n_embd] first)
    const size_t q8e = (size_t) (E / 32) * kQ8;
    const size_t state_n = (size_t) g.ssm_state * g.ssm_v_heads * g.ssm_state, conv_n = (size_t) g.ssm_conv_dim() * (g.d_conv - 1);
    const auto quant = [](int type) { return type != gf::kTypeBF16 && type != gf::kTypeF32; };
    if (nc_mt_ == nullptr || (int) g.ssm_conv_dim() != C || TM > kVerifyMax) { err = "nemochonk verify: no window scratch"; return false; }
    const NcMtCarve mc = nc_mt_carve(g, (size_t) kVerifyMax);
    float* sc = nc_mt_ + mc.sc;
    void* scq = (void*) (nc_mt_ + mc.scq);
    float* lat = nc_mt_ + mc.lat;
    float* latq = nc_mt_ + mc.latq;
    float* yl = nc_mt_ + mc.yl;
    const size_t q8x = q8f((size_t) X);   // (a latent's q8_1 row, in floats)
    float* sh = nc_mt_ + mc.sh;
    void* shq = (void*) (nc_mt_ + mc.shq);
    float* dg = nc_mt_ + mc.dg;
    // a scratch set a column (a RAM-tier fetch lands in its column's set): the routes go first, and - STRATA_NC_WIN_COLS,
    // default 1 - the columns' experts in one gate/up and one down launch
    static const bool cols_env = [] { const char* v = getenv("STRATA_NC_WIN_COLS"); return v == nullptr || std::atoi(v) != 0; }();
    static const bool own_env = [] { const char* v = getenv("STRATA_NC_WIN_ROUTES"); return v == nullptr || std::atoi(v) != 0; }();
    for (int t = 0; t < T; ++t) V->md[(size_t) t].scratch = V->scr_set[std::min(t, V->n_scr)];
    const bool own = own_env && T > 1 && T <= 1 + V->n_scr;
    const bool cols = own && cols_env && V->cols_d != nullptr;   // (STRATA_GLM_PROF: the window's phases as vn_*)
    void* dgq = (void*) (nc_mt_ + mc.dgq);
    float* kraw = nc_mt_ + mc.kraw;
    static const bool dsa = [] { const char* v = getenv("STRATA_NC_DSA"); return v == nullptr || std::atoi(v) != 0; }();
    V->q35_p0 = p0;
    for (int t = 0; t < T; ++t) V->q35_toks[t] = toks[(size_t) t];
    if (q35_mtp_on() && !q35_mtp_pend_commit(toks[0], err)) return false;   // (the drafter: the last position's row)
    // the embedding row into every stream (verify() wrote each column's first)
    for (int t = 0; t < T; ++t)
        for (int k = 1; k < hc; ++k)
            gf::copy_floats(V->R + (size_t) t * ldr + (size_t) k * E, V->emb + (size_t) t * E, E, s);
    static const bool merge_env = [] { const char* v = getenv("STRATA_NC_WIN_MERGE"); return v == nullptr || std::atoi(v) != 0; }();
    const bool merge = cols && merge_env && V->md_d != nullptr && T <= 8;
    const bool fork = merge && nc_fork_on();   // (nc_moe_fork's order: the routes, then the experts beside the mixer)
    // STRATA_NC_WIN_ROWS (default 1): the columns' conv, GDP, route and norm launches as one each - the same sums; the
    // rewind's snapshots are the states after the first column (always kept), written by the same launches
    static const bool rows_env = [] { const char* v = getenv("STRATA_NC_WIN_ROWS"); return v == nullptr || std::atoi(v) != 0; }();
    const bool wrows = rows_env && merge && T > 1 && nc_win_h_ != nullptr && g.d_conv >= 2 && g.d_conv <= 9;
    nc_win_rows_ = wrows;
    int li = 0;
    for (int il = l0_; il < l1_ && !wrows; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.recr) continue;
        cudaMemcpyAsync(V->q35_snap + (size_t) li * state_n, Ly.gdn_state, state_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(V->q35_csnap + (size_t) li * conv_n, Ly.gdn_conv, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        ++li;
    }
    if (F->prof_on) F->mark("vn_start");
    // (STRATA_NC_FUSE, as fast_nc_layers: an update waits in `pend` for the next read's launch)
    static const bool fuse_env = [] { const char* v = getenv("STRATA_NC_FUSE"); return v == nullptr || std::atoi(v) != 0; }();
    const bool fuse = fuse_env && E <= 8192 && E % 32 == 0;
    struct { const float *M = nullptr, *w = nullptr, *u = nullptr; } pend;
    const auto step = [&](const nk::HcRead& a, const nk::HcRead& b) {
        if (!nk::hc_step(V->R, ldr, pend.M, pend.w, pend.u, E, a, b, g.norm_eps, hc, E, T, s)) return false;
        pend = {};
        return true;
    };
    li = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        const bool mq = Ly.recr ? quant(Ly.q.type) || quant(Ly.k.type) || quant(Ly.v.type) || quant(Ly.nc_gate.type) ||
                                      quant(Ly.nc_beta.type) || quant(Ly.nc_alpha.type)
                                : quant(Ly.aq.type) || quant(Ly.ak.type) || quant(Ly.av.type) || quant(Ly.nc_ik.type) ||
                                      quant(Ly.nc_iproj.type);
        const bool sq = Ly.nc_ffn == 2 && (quant(Ly.nc_lat_down.type) || quant(Ly.router_type));
        if (fuse) {
            nk::HcRead b;
            if (Ly.nc_ffn == 2) b = {Ly.nc_rd[2], Ly.nc_pre_norm, sc, sq ? scq : nullptr};
            if (!step({Ly.nc_rd[0], Ly.attn_norm, V->x, mq ? V->xq : nullptr}, b)) { err = "nemochonk verify: the residual"; return false; }
        } else {
            nk::hc_read_rows(V->R, ldr, Ly.nc_rd[0], Ly.attn_norm, g.norm_eps, hc, E, T, V->x, E, nullptr, s);
            if (mq) gf::quantize_q8_1(V->x, V->xq, T * E, s);
        }
        // the MoE's shortcut reads, before the mixer's write
        if (!fuse && Ly.nc_ffn == 2) nk::hc_read_rows(V->R, ldr, Ly.nc_rd[2], Ly.nc_pre_norm, g.norm_eps, hc, E, T, sc, E, nullptr, s);
        if (F->prof_on) F->mark("vn_read");
        // the columns' experts to the down product, on cs or the fork's stream
        const auto experts = [&](cudaStream_t q) {
            {
                strata::kernels::PdlOff first(q != s);
                gf::moe_wait_fetch_cols(V->md_d, T, X, g.n_exp_used, Ly.blob, q);
            }
            if (F->prof_on) F->mark("vn_fetch");
        };
        const auto products = [&](cudaStream_t q) {
            gf::moe_gate_up_cols(Ly.gu_type, V->cols_d, T, g.n_exp_used, X, g.n_ff_exp, g.lim_exp(il), latq,
                                 q8x * sizeof(float), V->hq, V->hq_n, nullptr, 0, V->sh_hq, 0, 0, V->sh_out, (size_t) E,
                                 q, Ly.nv_scale, Ly.up_type);
            if (F->prof_on) F->mark("vn_gate_up");
            if (Ly.dn_col) {
                strata::kernels::fp4s::Args a;
                a.cols = V->cols_d;
                a.k = g.n_exp_used; a.n_embd = X; a.n_ff = g.n_ff_exp;
                a.down_off = Ly.down_off;
                a.hq = V->hq; a.hq_cs = V->hq_n;
                a.out = yl; a.out_cs = (size_t) X;
                a.part = nc_sp_part_; a.cnt = nc_sp_cnt_;
                strata::kernels::fp4s::down(a, T, q);
            } else
            gf::moe_down_cols(Ly.d_type, V->cols_d, T, g.n_exp_used, X, g.n_ff_exp, Ly.down_off, V->hq, V->hq_n,
                              nullptr, yl, (size_t) X, q, Ly.nv_scale);
            if (F->prof_on) F->mark("vn_down");
        };
        // the columns' routes in one launch (nc_moe_route's arguments)
        bool routed = false;
        const auto routes = [&] {
            if (!wrows || V->route_sync == nullptr || Ly.nv_scale != nullptr) return;
            const bool lane = nc_lane(il, true);
            static const int promote_min = [] { const char* v = getenv("STRATA_GLM_PROMOTE_MIN"); return v ? std::max(0, std::atoi(v)) : 0; }();
            gf::quantize_q8_1(lat, (void*) latq, X * T, F->cs);
            routed = gf::moe_route_cols(V->rlog, (size_t) NE, Ly.router_bias, NE, g.n_exp_used, g.w_scale, g.norm_w != 0, il, lat,
                                        (size_t) X, V->md.data(), T, V->route_sync, F->cs, fast_skip_from(il),
                                        lane ? F->cpu_plan : 0ull, promote_min, 0, g.gating, nullptr, fast_skip_w(il),
                                        F->tail_skip_disk ? 1 : 0, false);
            if (routed) F->expected += T;
            if (F->prof_on) F->mark("vn_route");
        };
        const bool forked = fork && Ly.nc_ffn == 2;
        if (forked) {
            if (sq && !fuse) gf::quantize_q8_1(sc, scq, T * E, s);
            gf::MvJob j[2];
            j[0] = {Ly.router, sq ? scq : nullptr, sc, V->rlog, nullptr, 1.0f, Ly.router_type, E, NE};
            j[1] = {Ly.nc_lat_down.q, sq ? scq : nullptr, sc, lat, nullptr, 1.0f, Ly.nc_lat_down.type, E, X};
            const bool early = nc_fork_early(il);
            if (early) nc_fork_begin();
            bool mok;
            {
                strata::kernels::PdlOff first(early);   // (behind the fork's event)
                mok = glm_mvn(j, 2, T, F->cs);
            }
            if (!mok) {
                if (early) nc_fork_end();
                err = "nemochonk verify: the router / latent projections";
                return false;
            }
            routes();
            for (int t = 0; t < T && !routed; ++t)
                nc_moe_route(il, V->rlog + (size_t) t * NE, lat + (size_t) t * X, latq + (size_t) t * q8x, &V->md[(size_t) t],
                             T - 1 - t);
            if (!early) nc_fork_begin();
            experts(F->cs);
            products(F->cs);
            nc_fork_end();
        }
        if (Ly.recr) {
            float* proj = V->q35_qkv + (size_t) li * TM * C;   // a column's q | k x steps | v x steps
            float* ba = V->q35_rows + (size_t) li * TM * C;    // ... its beta logits (heads x steps) | alpha logits (heads)
            gf::MvJob j[6];
            j[0] = {Ly.q.q, V->xq, V->x, proj, nullptr, 1.0f, Ly.q.type, E, H * D};
            j[1] = {Ly.k.q, V->xq, V->x, proj + (size_t) H * D, nullptr, 1.0f, Ly.k.type, E, H * D * R};
            j[2] = {Ly.v.q, V->xq, V->x, proj + (size_t) H * D * (1 + R), nullptr, 1.0f, Ly.v.type, E, DI * R};
            j[3] = {Ly.nc_gate.q, V->xq, V->x, V->q35_z, nullptr, 1.0f, Ly.nc_gate.type, E, DI};
            j[4] = {Ly.nc_beta.q, V->xq, V->x, ba, nullptr, 1.0f, Ly.nc_beta.type, E, H * R};
            j[5] = {Ly.nc_alpha.q, V->xq, V->x, ba + (size_t) H * R, nullptr, 1.0f, Ly.nc_alpha.type, E, H};
            for (int i = 0; i < 6; ++i)
                if (i != 3) j[i].ys = C;
            if (!glm_mvn(j, 6, T, s)) { err = "nemochonk verify: the GDP projections"; return false; }
            if (F->prof_on) F->mark("vn_gdp_mv");
            if (wrows) {
                nk::conv_silu_steps(Ly.gdn_conv, proj, Ly.conv[0], C, g.d_conv, T, nc_win_h_, V->q35_csnap + (size_t) li * conv_n, s);
                nk::gdp_scan(nc_win_h_, C, ba, ba + (size_t) H * R, Ly.dt_bias, Ly.ssm_a, g.nc_decay_min, V->q35_z, Ly.ssm_norm,
                             g.norm_eps, H, R, T, Ly.gdn_state, V->q35_y, s, C, V->q35_snap + (size_t) li * state_n);
            }
            for (int t = 0; t < T && !wrows; ++t) {
                q35::conv_silu_step(Ly.gdn_conv, proj + (size_t) t * C, Ly.conv[0], C, g.d_conv, F->q35_h, s);
                nk::gdp_step(F->q35_h, ba + (size_t) t * C, ba + (size_t) t * C + (size_t) H * R, Ly.dt_bias, Ly.ssm_a,
                             g.nc_decay_min, V->q35_z + (size_t) t * DI, Ly.ssm_norm, g.norm_eps, H, R, Ly.gdn_state,
                             V->q35_y + (size_t) t * DI, s);
            }
            if (F->prof_on) F->mark("vn_gdp_rec");
            const bool oq = quant(Ly.out.type);
            if (oq) gf::quantize_q8_1(V->q35_y, V->q35_yq, T * DI, s);
            gf::MvJob o = {Ly.out.q, oq ? V->q35_yq : nullptr, V->q35_y, V->mixer, nullptr, 1.0f, Ly.out.type, DI, E};
            if (!glm_mvn(&o, 1, T, s)) { err = "nemochonk verify: the GDP output"; return false; }
            if (F->prof_on) F->mark("vn_gdp_out");
            ++li;
        } else {
            gf::MvJob j[4];
            j[0] = {Ly.aq.q, V->xq, V->x, V->q35_q, nullptr, 1.0f, Ly.aq.type, E, HD};
            j[1] = {Ly.ak.q, V->xq, V->x, V->q35_k, nullptr, 1.0f, Ly.ak.type, E, KV};
            j[2] = {Ly.av.q, V->xq, V->x, V->q35_v, nullptr, 1.0f, Ly.av.type, E, KV};
            j[3] = {Ly.nc_ik.q, V->xq, V->x, kraw, nullptr, 1.0f, Ly.nc_ik.type, E, IK};
            if (!glm_mvn(j, 4, T, s)) { err = "nemochonk verify: the MQA projections"; return false; }
            if (F->prof_on) F->mark("vn_mqa_mv");
            for (int t = 0; t < T; ++t) {
                const int64_t p = p0 + t;
                nk::kv_store(V->q35_k + (size_t) t * KV, V->q35_v + (size_t) t * KV, KV, Ly.kc + (size_t) p * KV,
                             Ly.vc + (size_t) p * KV, s);
                nk::idx_key_rows(kraw + (size_t) t * IK, Ly.nc_ikn_w, Ly.nc_ikn_b, g.nc_ln_eps, IK, 1,
                                 Ly.nc_keys + (size_t) p * IK, s);
                if (p + 1 > K && dsa) {
                    if (!nc_dsa_select(il, p, err, V->x + (size_t) t * E, (const uint8_t*) V->xq + (size_t) t * q8e)) return false;
                    q35::attn_decode(V->q35_q + (size_t) t * HD, nc_ck_, nc_cv_, NH, g.attn_head_kv, g.head_dim, K,
                                     1.0f / std::sqrt((float) g.head_dim), F->q35_part, V->q35_ao + (size_t) t * HD, s);
                } else {
                    q35::attn_decode(V->q35_q + (size_t) t * HD, Ly.kc, Ly.vc, NH, g.attn_head_kv, g.head_dim, (int) p + 1,
                                     1.0f / std::sqrt((float) g.head_dim), F->q35_part, V->q35_ao + (size_t) t * HD, s);
                }
            }
            if (F->prof_on) F->mark("vn_mqa_attend");
            const bool oq = quant(Ly.out.type);
            if (oq) gf::quantize_q8_1(V->q35_ao, V->q35_aoq, T * HD, s);
            gf::MvJob o = {Ly.out.q, oq ? V->q35_aoq : nullptr, V->q35_ao, V->mixer, nullptr, 1.0f, Ly.out.type, HD, E};
            if (!glm_mvn(&o, 1, T, s)) { err = "nemochonk verify: the MQA output"; return false; }
            if (F->prof_on) F->mark("vn_mqa_out");
        }
        if (fuse) pend = {Ly.nc_mix[0], Ly.nc_wr[0], V->mixer};
        else nk::hc_write_rows(V->R, ldr, Ly.nc_mix[0], Ly.nc_wr[0], V->mixer, E, hc, E, T, s);
        if (F->prof_on) F->mark("vn_write");
        if (Ly.nc_ffn == 0) continue;
        const bool fq = Ly.nc_ffn == 1 ? quant(Ly.ffn_up.type) : quant(Ly.nc_sh_up.type);
        if (fuse) {
            if (!step({Ly.nc_rd[1], Ly.post_norm, V->x, fq ? V->xq : nullptr}, {})) { err = "nemochonk verify: the residual"; return false; }
        } else {
            nk::hc_read_rows(V->R, ldr, Ly.nc_rd[1], Ly.post_norm, g.norm_eps, hc, E, T, V->x, E, nullptr, s);
            if (fq) gf::quantize_q8_1(V->x, V->xq, T * E, s);
        }
        if (F->prof_on) F->mark("vn_read");
        if (Ly.nc_ffn == 1) {   // the dense ReLU^2 FFN
            gf::MvJob up = {Ly.ffn_up.q, V->xq, V->x, dg, nullptr, 1.0f, Ly.ffn_up.type, E, FD};
            if (!glm_mvn(&up, 1, T, s)) { err = "nemochonk verify: the dense FFN's up"; return false; }
            const bool hq = quant(Ly.ffn_down.type);
            if (hq && fuse) nk::relu2_q8(dg, dg, dgq, T * FD, s);
            else nk::relu2(dg, dg, T * FD, s);
            if (hq && !fuse) gf::quantize_q8_1(dg, dgq, T * FD, s);
            gf::MvJob dn = {Ly.ffn_down.q, hq ? dgq : nullptr, dg, V->ffn, nullptr, 1.0f, Ly.ffn_down.type, FD, E};
            if (!glm_mvn(&dn, 1, T, s)) { err = "nemochonk verify: the dense FFN's down"; return false; }
            if (F->prof_on) F->mark("vn_dense");
        } else {                // the latent MoE: the projections over the columns, the routes and experts a column
            if (sq && !fuse && !forked) gf::quantize_q8_1(sc, scq, T * E, s);
            gf::MvJob j[3];
            j[0] = {Ly.router, sq ? scq : nullptr, sc, V->rlog, nullptr, 1.0f, Ly.router_type, E, NE};
            j[1] = {Ly.nc_lat_down.q, sq ? scq : nullptr, sc, lat, nullptr, 1.0f, Ly.nc_lat_down.type, E, X};
            j[2] = {Ly.nc_sh_up.q, V->xq, V->x, sh, nullptr, 1.0f, Ly.nc_sh_up.type, E, FS};
            if (!(forked ? glm_mvn(j + 2, 1, T, s) : glm_mvn(j, 3, T, s))) { err = "nemochonk verify: the router / latent / shared expert projections"; return false; }
            if (F->prof_on) F->mark("vn_moe_mv");
            const bool dq = quant(Ly.nc_sh_down.type);
            if (dq && fuse) nk::relu2_q8(sh, sh, shq, T * FS, s);
            else nk::relu2(sh, sh, T * FS, s);
            if (dq && !fuse) gf::quantize_q8_1(sh, shq, T * FS, s);
            gf::MvJob sd = {Ly.nc_sh_down.q, dq ? shq : nullptr, sh, V->sh_out, nullptr, 1.0f, Ly.nc_sh_down.type, FS, E};
            // every column's route first (its own plan and request: the RAM tier's fetches of the whole window are
            // queued before any wait), the shared expert's down meanwhile, then the experts - a launch for all the
            // columns (moe_gate_up_cols / moe_down_cols: a column's blocks as its own launch's), or a column at a time
            // when the columns share a scratch set (a fetch would land on another column's experts)
            // (the CPU lane's share of the columns: queued by the routes - win_more - and answered together)
            if (own && !forked) routes();
            for (int t = 0; t < T && own && !forked && !routed; ++t)
                nc_moe_route(il, V->rlog + (size_t) t * NE, lat + (size_t) t * X, latq + (size_t) t * q8x, &V->md[(size_t) t],
                             T - 1 - t);
            if (!glm_mvn(&sd, 1, T, s)) { err = "nemochonk verify: the shared expert's down"; return false; }
            if (F->prof_on) F->mark("vn_shexp");
            // (STRATA_NC_WIN_MERGE, default 1: the columns' waits and fetches in one launch and the CPU lane's answers
            // in one - moe_wait_fetch_cols / moe_cpu_wait_cols, the same copies and adds; 0: a launch a column each)
            if (forked) nc_fork_join();
            else if (merge) experts(s);
            for (int t = 0; t < T && !merge; ++t) {
                const gf::MoeDev* md = &V->md[(size_t) t];
                void* hq = (uint8_t*) V->hq + (size_t) t * V->hq_n;
                if (!own) nc_moe_route(il, V->rlog + (size_t) t * NE, lat + (size_t) t * X, latq + (size_t) t * q8x, md);
                if (!nc_moe_experts(il, md, latq + (size_t) t * q8x, cols ? nullptr : hq, yl + (size_t) t * X,
                                    V->sh_out + (size_t) t * E, V->ffn + (size_t) t * E, err)) return false;
            }
            if (cols) {
                if (!forked) products(s);
                strata::kernels::PdlOff joined(forked);   // (behind the join's event)
                // ... and the CPU lane's answers, in request order: yl += its sum (as nc_moe_experts')
                if (nc_lane(il, true) && merge && V->md[0].cpu_seq != nullptr) {
                    gf::CpuWaitCols cw;
                    cw.n = T;
                    cw.k = g.n_exp_used;
                    for (int t = 0; t < T; ++t) {
                        cw.seq[t] = V->md[(size_t) t].cpu_seq;
                        cw.out[t] = yl + (size_t) t * X;
                        cw.xpart[t] = V->md[(size_t) t].xpart;
                    }
                    gf::moe_cpu_wait_cols(cw, V->md[0].cpu_ans, X, s);
                } else if (nc_lane(il, true)) {
                    for (int t = 0; t < T; ++t) gf::moe_cpu_wait(V->md[(size_t) t], X, yl + (size_t) t * X, s, 1, g.n_exp_used);
                }
                if (F->prof_on) F->mark("vn_cpu_wait");
                if (wrows && quant(Ly.nc_lat_up.type)) {   // (lat / latq: read last by the routes and the up product)
                    if (!nc_moe_up_rows(il, yl, lat, (void*) latq, V->sh_out, V->ffn, T, err)) return false;
                } else
                for (int t = 0; t < T; ++t)
                    if (!nc_moe_up(il, yl + (size_t) t * X, V->sh_out + (size_t) t * E, V->ffn + (size_t) t * E, err, true)) return false;
            }
        }
        if (fuse) pend = {Ly.nc_mix[1], Ly.nc_wr[1], V->ffn};
        else nk::hc_write_rows(V->R, ldr, Ly.nc_mix[1], Ly.nc_wr[1], V->ffn, E, hc, E, T, s);
        if (F->prof_on) F->mark("vn_write");
    }
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end() || nc_head_read_ == nullptr) { err = "nemochonk verify: output_norm.weight / hc_head_read.weight"; return false; }
    const WSlot& ow = ws_map_.at("output.weight");
    if (fuse) {
        if (!step({nc_head_read_, nw->second, V->head_x, quant(ow.type) ? V->head_xq : nullptr}, {})) { err = "nemochonk verify: the residual"; return false; }
    } else {
        nk::hc_read_rows(V->R, ldr, nc_head_read_, nw->second, g.norm_eps, hc, E, T, V->head_x, E, nullptr, s);
        if (quant(ow.type)) gf::quantize_q8_1(V->head_x, V->head_xq, T * E, s);
    }
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!nc_head2(V->head_xq, T, V->logits, s) && !glm_mvn(&o, 1, T, s)) { err = "nemochonk verify: output head"; return false; }
    if (F->zero_copy) {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok_hd + t, s);
    } else {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok + t, s);
        cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    }
    if (F->prof_on) F->mark("vn_head");
    if (nk::launch_errors() != 0) { err = "nemochonk verify: a kernel launch failed"; return false; }
    cudaEventRecord(V->done, s);
    return true;
}

// nemochonk: the GDP states and conv rows back to as before the window (STRATA_NC_WIN_ROWS: as after its first column,
// which is always kept), then the other kept columns replayed from their
// projections (the token path's conv_silu_step / gdp_step in order) - the MQA layers' K / V and key rows past the
// kept columns are written over before they are read
void Glm5Model::verify_rewind_nc(int kept) {
    namespace nk = strata::kernels::nc;
    auto* V = (VerifyBuf*) vb_;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int TM = V->TM, H = g.nc_gdp_heads, R = g.nc_gdp_steps, C = g.nc_conv_ch();
    const size_t state_n = (size_t) g.ssm_state * g.ssm_v_heads * g.ssm_state, conv_n = (size_t) g.ssm_conv_dim() * (g.d_conv - 1);
    int li = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.recr) continue;
        cudaMemcpyAsync(Ly.gdn_state, V->q35_snap + (size_t) li * state_n, state_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(Ly.gdn_conv, V->q35_csnap + (size_t) li * conv_n, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        const float* proj = V->q35_qkv + (size_t) li * TM * C;
        const float* ba = V->q35_rows + (size_t) li * TM * C;
        for (int t = nc_win_rows_ ? 1 : 0; t < kept; ++t) {   // (the output gate: any - only the state is kept)
            q35::conv_silu_step(Ly.gdn_conv, proj + (size_t) t * C, Ly.conv[0], C, g.d_conv, F->q35_h, s);
            nk::gdp_step(F->q35_h, ba + (size_t) t * C, ba + (size_t) t * C + (size_t) H * R, Ly.dt_bias, Ly.ssm_a,
                         g.nc_decay_min, V->q35_z, Ly.ssm_norm, g.norm_eps, H, R, Ly.gdn_state, V->q35_y, s);
        }
        ++li;
    }
}

// nemotron_h's (one part; Cascade-3): fast_nh_layers over the columns - the GEMVs through glm_mvn and the norms, the
// Mamba-2 mixers and the attention in rows launches, each column the token path's sums.  Kept for the rewind: the scan
// and conv states before the window and every column's ssm_in row
bool Glm5Model::verify_part_nh(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    namespace hk = strata::kernels::nh;
    namespace nk = strata::kernels::nc;
    namespace lk = strata::kernels::lag;
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T, TM = V->TM, E = g.n_embd, DI = g.nh_inner, C = g.nh_conv_ch(), DP = g.nh_in_proj();
    const int NH = g.n_head, HD = NH * g.head_dim, KV = g.attn_head_kv * g.head_dim, NE = g.n_expert, FS = g.n_ff_shexp,
              K = g.n_exp_used;
    const int64_t ldr = 2 * (int64_t) g.hc * E;   // (verify()'s column stride of R)
    const size_t q8e = (size_t) (E / 32) * kQ8, state_n = (size_t) g.ssm_state * DI, conv_n = (size_t) C * (g.d_conv - 1);
    if (V->nh_zx == nullptr || p0 + T > max_ctx_) { err = "nemotron_h verify: no window scratch, or past the context"; return false; }
    static const int q8f = [] { const char* v = getenv("STRATA_NH_Q8F"); return v ? std::atoi(v) : 63; }();   // (fast_nh_layers')
    const auto ty = [&](int type, int n_in, int bit) {
        return type == 8 && (q8f & bit) != 0 && n_in % 32 == 0 ? (int) gf::kTypeQ8F : type;
    };
    const auto quant = [](int type) { return type != gf::kTypeBF16 && type != gf::kTypeF32 && type != gf::kTypeQ8F; };
    static const int promote_min = [] { const char* v = getenv("STRATA_GLM_PROMOTE_MIN"); return v ? std::max(0, std::atoi(v)) : 0; }();
    for (int t = 0; t < T; ++t) V->md[(size_t) t].scratch = V->scr_set[std::min(t, V->n_scr)];
    const bool cols = T > 1 && T <= 8 && T <= 1 + V->n_scr && V->cols_d != nullptr && V->md_d != nullptr;
    V->q35_p0 = p0;
    for (int t = 0; t < T; ++t) V->q35_toks[t] = toks[(size_t) t];
    if (F->prof_on) F->mark("vh_start");
    const float* add = nullptr;
    int li = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        gf::rms_q8_rows(V->R, ldr, add, E, Ly.attn_norm, g.norm_eps, E, V->x, E, V->xq, E / 32, T, s);
        if (dfl_ != nullptr) dflash_capture(il, V->R, T, (size_t) ldr, false, s);   // (DFlash 2's features a column)
        if (F->prof_on) F->mark("vh_norm");
        if (Ly.nh_kind == 0) {
            float* zx = V->nh_zx + (size_t) li * TM * DP;
            gf::MvJob in = {Ly.q.q, V->xq, V->x, zx, nullptr, 1.0f, ty(Ly.q.type, E, 1), E, DP};
            if (!glm_mvn(&in, 1, T, s)) { err = "nemotron_h verify: ssm_in"; return false; }
            if (F->prof_on) F->mark("vh_ssm_in");
            const int ot = ty(Ly.out.type, DI, 2);
            void* yq = quant(ot) ? V->nh_yq : nullptr;
            if (!hk::mamba_rows(zx, DP, T, Ly.gdn_conv, Ly.gdn_conv, V->nh_csnap + (size_t) li * conv_n, Ly.conv[0], Ly.conv[1],
                                Ly.dt_bias, Ly.ssm_a, Ly.nh_d, Ly.ssm_norm, g.norm_eps, DI, g.nh_heads, g.nh_groups, g.d_conv,
                                Ly.gdn_state, Ly.gdn_state, V->nh_snap + (size_t) li * state_n, V->nh_y, yq, s)) {
                err = "nemotron_h verify: the Mamba-2 shape";
                return false;
            }
            if (F->prof_on) F->mark("vh_scan");
            gf::MvJob o = {Ly.out.q, yq, V->nh_y, V->mixer, nullptr, 1.0f, ot, DI, E};
            if (!glm_mvn(&o, 1, T, s)) { err = "nemotron_h verify: ssm_out"; return false; }
            if (F->prof_on) F->mark("vh_ssm_out");
            add = V->mixer;
            ++li;
        } else if (Ly.nh_kind == 1) {
            gf::MvJob j[3];
            j[0] = {Ly.aq.q, V->xq, V->x, V->q35_q, nullptr, 1.0f, ty(Ly.aq.type, E, 4), E, HD};
            j[1] = {Ly.ak.q, V->xq, V->x, V->q35_k, nullptr, 1.0f, ty(Ly.ak.type, E, 4), E, KV};
            j[2] = {Ly.av.q, V->xq, V->x, V->q35_v, nullptr, 1.0f, ty(Ly.av.type, E, 4), E, KV};
            if (!glm_mvn(j, 3, T, s)) { err = "nemotron_h verify: the attention projections"; return false; }
            nk::kv_store(V->q35_k, V->q35_v, T * KV, Ly.kc + (size_t) p0 * KV, Ly.vc + (size_t) p0 * KV, s);
            const float scale = 1.0f / std::sqrt((float) g.head_dim);
            if (!lk::attn_rows(V->q35_q, Ly.kc, Ly.vc, (int) max_ctx_, NH, g.attn_head_kv, p0, T, 0, scale, V->nh_part,
                               lk::kMaxSplits, V->q35_ao, s))
                for (int t = 0; t < T; ++t)   // (the token path's launches, a column at a time)
                    if (!lk::attn_rows(V->q35_q + (size_t) t * HD, Ly.kc, Ly.vc, (int) max_ctx_, NH, g.attn_head_kv, p0 + t, 1, 0,
                                       scale, V->nh_part, lk::kMaxSplits, V->q35_ao + (size_t) t * HD, s))
                        lk::attn(V->q35_q + (size_t) t * HD, Ly.kc, Ly.vc, (int) max_ctx_, NH, g.attn_head_kv, p0 + t, 1, 0,
                                 scale, V->nh_part, lk::kMaxSplits, V->q35_ao + (size_t) t * HD, s);
            const int ot = ty(Ly.out.type, HD, 8);
            if (quant(ot)) gf::quantize_q8_1(V->q35_ao, V->q35_aoq, T * HD, s);
            gf::MvJob o = {Ly.out.q, quant(ot) ? V->q35_aoq : nullptr, V->q35_ao, V->mixer, nullptr, 1.0f, ot, HD, E};
            if (!glm_mvn(&o, 1, T, s)) { err = "nemotron_h verify: attn_output"; return false; }
            if (F->prof_on) F->mark("vh_attn");
            add = V->mixer;
        } else {
            gf::MvJob j[2];
            j[0] = {Ly.router, V->xq, V->x, V->rlog, nullptr, 1.0f, Ly.router_type, E, NE};
            j[1] = {Ly.nc_sh_up.q, V->xq, V->x, V->nh_sh, nullptr, 1.0f, ty(Ly.nc_sh_up.type, E, 16), E, FS};
            if (!glm_mvn(j, 2, T, s)) { err = "nemotron_h verify: the router / shared expert projections"; return false; }
            if (F->prof_on) F->mark("vh_moe_mv");
            const bool routed = cols && !F->prof_on && V->route_sync != nullptr &&
                gf::moe_route_cols(V->rlog, (size_t) NE, Ly.router_bias, NE, K, g.w_scale, g.norm_w != 0, il, V->x, (size_t) E,
                                   V->md.data(), T, V->route_sync, s, fast_skip_from(il), 0ull, promote_min, 0, g.gating, nullptr,
                                   fast_skip_w(il), F->tail_skip_disk ? 1 : 0, true);
            if (routed) F->expected += T;
            for (int t = 0; t < T && !routed; ++t) {
                gf::MoeDev md = V->md[(size_t) t];
                md.nv_scale = Ly.nv_scale;
                gf::moe_route(V->rlog + (size_t) t * NE, Ly.router_bias, NE, K, g.w_scale, g.norm_w != 0, il, V->x + (size_t) t * E, E,
                              md, nullptr, nullptr, g.lim_shexp(il), 0, F->sh_hq, s, nullptr, nullptr, 0, nullptr, nullptr, 0,
                              fast_skip_from(il), 0ull, promote_min, 0, g.gating, nullptr, fast_skip_w(il),
                              F->tail_skip_disk ? 1 : 0, nullptr, 0);
                ++F->expected;
            }
            if (F->prof_on) F->mark("vh_route");
            const int sd_type = ty(Ly.nc_sh_down.type, FS, 32);
            const bool sq = quant(sd_type);
            if (sq && FS % 32 == 0) hk::relu2_q8(V->nh_sh, V->nh_sh, V->nh_shq, T * FS, s);
            else hk::relu2(V->nh_sh, V->nh_sh, T * FS, s);
            gf::MvJob sd = {Ly.nc_sh_down.q, sq ? V->nh_shq : nullptr, V->nh_sh, V->sh_out, nullptr, 1.0f, sd_type, FS, E};
            if (!glm_mvn(&sd, 1, T, s)) { err = "nemotron_h verify: the shared expert's down"; return false; }
            if (F->prof_on) F->mark("vh_shexp");
            if (cols) {
                gf::moe_wait_fetch_cols(V->md_d, T, E, K, Ly.blob, s);
                if (F->prof_on) F->mark("vh_fetch");
                gf::moe_gate_up_cols(Ly.gu_type, V->cols_d, T, K, E, g.n_ff_exp, g.lim_exp(il), V->xq, q8e, V->hq, V->hq_n, nullptr,
                                     0, V->sh_hq, 0, 0, V->sh_out, (size_t) E, s, Ly.nv_scale, Ly.up_type);
                if (F->prof_on) F->mark("vh_up");
                gf::moe_down_cols(Ly.d_type, V->cols_d, T, K, E, g.n_ff_exp, Ly.down_off, V->hq, V->hq_n, V->sh_out, V->ffn,
                                  (size_t) E, s, Ly.nv_scale);
                if (F->prof_on) F->mark("vh_down");
            }
            for (int t = 0; t < T && !cols; ++t) {
                gf::MoeDev md = V->md[(size_t) t];
                md.nv_scale = Ly.nv_scale;
                void* hq = (uint8_t*) V->hq + (size_t) t * V->hq_n;
                gf::moe_wait(md, E, s);
                gf::moe_fetch(md, K, Ly.blob, s);
                gf::moe_gate_up(Ly.gu_type, md, K, E, g.n_ff_exp, g.lim_exp(il), (const uint8_t*) V->xq + (size_t) t * q8e, hq,
                                nullptr, 0, F->sh_hq, 0, V->sh_out + (size_t) t * E, s, Ly.up_type);
                gf::moe_down(Ly.d_type, md, K, E, g.n_ff_exp, Ly.down_off, hq, V->sh_out + (size_t) t * E, V->ffn + (size_t) t * E, s);
            }
            F->bg_drain(s, F->bg_pace);
            add = V->ffn;
        }
    }
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "nemotron_h verify: output_norm.weight"; return false; }
    gf::rms_q8_rows(V->R, ldr, add, E, nw->second, g.norm_eps, E, V->head_x, E, V->head_xq, E / 32, T, s);
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!glm_mvn(&o, 1, T, s)) { err = "nemotron_h verify: output head"; return false; }
    gf::argmax_cols(V->logits, g.n_vocab, (size_t) g.n_vocab, T, F->zero_copy ? V->tok_hd : V->tok, nullptr, s);
    if (!F->zero_copy) cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    if (F->prof_on) F->mark("vh_head");
    if (hk::launch_errors() != 0 || nk::launch_errors() != 0) { err = "nemotron_h verify: a kernel launch failed"; return false; }
    cudaEventRecord(V->done, s);
    return true;
}

// nemotron_h: the Mamba-2 states after the kept columns - the window's start (its snapshots) with those columns' ssm_in
// rows run again; the attention layers' rows past them are written over before they are read
void Glm5Model::verify_rewind_nh(int kept) {
    namespace hk = strata::kernels::nh;
    auto* V = (VerifyBuf*) vb_;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int DI = g.nh_inner, DP = g.nh_in_proj();
    const size_t state_n = (size_t) g.ssm_state * DI, conv_n = (size_t) g.nh_conv_ch() * (g.d_conv - 1);
    int li = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (Ly.nh_kind != 0) continue;
        const float *sn = V->nh_snap + (size_t) li * state_n, *cn = V->nh_csnap + (size_t) li * conv_n;
        if (kept > 0) {
            hk::mamba_rows(V->nh_zx + (size_t) li * V->TM * DP, DP, kept, cn, Ly.gdn_conv, nullptr, Ly.conv[0], Ly.conv[1],
                           Ly.dt_bias, Ly.ssm_a, Ly.nh_d, Ly.ssm_norm, g.norm_eps, DI, g.nh_heads, g.nh_groups, g.d_conv, sn,
                           Ly.gdn_state, nullptr, nullptr, nullptr, s);
        } else {
            cudaMemcpyAsync(Ly.gdn_state, sn, state_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
            cudaMemcpyAsync(Ly.gdn_conv, cn, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        }
        ++li;
    }
}

// inkling's (one part): ink_window's layers over the columns (inkling_fast_path.cu), then the head as the token path's
// (output rows, the softcap, the argmax) a column
bool Glm5Model::verify_part_ink(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T;
    InkWinIo io;
    io.emb = V->emb;
    io.x = V->x;
    io.xq = V->xq;
    io.ffn = V->ffn;
    io.head_x = V->head_x;
    io.head_xq = V->head_xq;
    if (F->prof_on) F->mark("v_start");
    io.tail = [&](std::string& e2) -> bool {   // (inside the window's graph when it has one)
        const WSlot& ow = ws_map_.at("output.weight");
        gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, (int) g.n_embd, g.n_vocab};
        if (ow.type == 0) o.w = ow.f32;
        if (!glm_mvn(&o, 1, T, s)) { e2 = "inkling verify: output head"; return false; }
        strata::kernels::ink::softcap(V->logits, (int64_t) T * g.n_vocab, g.ink_softcap, s);
        if (F->zero_copy) {
            for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok_hd + t, s);
        } else {
            for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok + t, s);
            cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
        }
        return true;
    };
    if (!ink_window(toks, p0, io, err)) return false;
    if (F->prof_on) F->mark("v_head");
    cudaEventRecord(V->done, s);
    return true;
}

// qwen4exp's hyper-connection over the window's T columns (R: [T][hc][n_embd], the columns contiguous) - the token
// path's q4x_mix a column at a time in one launch each: R += out . 2 sigmoid(inj_prev / hc) (out null: none), the
// streams normed, inject (inject non-null), lo = silu(down . xn / hc), gate = up . lo, x = mean_c xn sigmoid(gate)
// The one-launch hyper-connection reads and delta-net blocks of Qwen4's window and token steps (the same kernels at every
// width, so a token's bits do not depend on the step that ran it): checked and set up once, outside a graph capture
void Glm5Model::q4x_chain_init() {
    FastState* F = fast_;
    if (F->gdn_chain_st != 0) return;
    // STRATA_ROUNDING=compat: the separate launches, which round as v1.3.323 did; fast (default): these.  A switch of
    // their own (STRATA_Q4X_GDN_CHAIN, STRATA_Q4X_HC_CHAIN) goes before it
    const bool compat = [] {
        const char* v = getenv("STRATA_ROUNDING");
        if (v == nullptr || v[0] == 0 || std::strcmp(v, "fast") == 0) return false;
        if (std::strcmp(v, "compat") == 0) return true;
        std::fprintf(stderr, "STRATA_ROUNDING=%s: fast or compat - using fast\n", v);
        return false;
    }();
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int E = g.n_embd, HE = g.hc * E, Sd = g.ssm_state, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
    // STRATA_Q4X_HC_CHAIN: the hyper-connections' reads in one launch each (q35::hc_chain), from copies of their Q8_0 rows
    if (F->hcc_st == 0) {
        F->hcc_st = -1;
        const char* v = getenv("STRATA_Q4X_HC_CHAIN");   // (default on; unset: only with 1 GiB of VRAM left after the copies)
        const auto ok3 = [&](const auto& d, const auto& u, const auto* i) { return d.type == 8 && u.type == 8 && (i == nullptr || i->type == 8); };
        bool ok = (v == nullptr ? !compat : std::atoi(v) != 0) && E == 2048 && g.hc == 4 && g.hc_lr == 256 && l0_ == 0 && !split_next_ && q35::hc_chain_ready();
        for (int il = l0_; il < l1_ && ok; ++il)
            for (const auto& h : F->L[(size_t) il].hc4) ok = ok && ok3(h.down, h.up, &h.inject);
        ok = ok && ok3(F->q4_head_w[0], F->q4_head_w[1], (const std::decay_t<decltype(F->q4_head_w[0])>*) nullptr);
        const size_t one = q35::hc_chain_bytes(256, HE) + q35::hc_chain_bytes(HE, 256) + q35::hc_chain_bytes(4, HE);
        const size_t all = one * (size_t) (2 * (l1_ - l0_) + 1);
        char* at = nullptr;
        size_t fr = 0, tot = 0;
        cudaMemGetInfo(&fr, &tot);
        if (v == nullptr && fr < all + ((size_t) 1 << 30)) ok = false;
        if (E == 2048) std::fprintf(stderr, "qwen4exp: one-launch hyper-connections %s (%d %d %d, %.0f MB of copies, %.0f MB free)\n", ok ? "on" : "off",
                     F->L[(size_t) l0_].hc4[0].down.type, F->L[(size_t) l0_].hc4[0].up.type, F->q4_head_w[0].type, all / 1e6, fr / 1e6);
        if (ok && cudaMalloc(&at, all) == cudaSuccess) {
            const auto add = [&](const auto& d, const auto& u, const auto* i) {
                FastState::HcC c;
                c.slot = (int) F->hcc.size();
                c.down = q35::hc_chain_copy(d.q, 256, HE, at, s); at += q35::hc_chain_bytes(256, HE);
                c.up = q35::hc_chain_copy(u.q, HE, 256, at, s); at += q35::hc_chain_bytes(HE, 256);
                if (i != nullptr) c.inject = q35::hc_chain_copy(i->q, 4, HE, at, s);
                at += q35::hc_chain_bytes(4, HE);
                F->hcc[d.q] = c;
            };
            for (int il = l0_; il < l1_; ++il)
                for (const auto& h : F->L[(size_t) il].hc4) add(h.down, h.up, &h.inject);
            add(F->q4_head_w[0], F->q4_head_w[1], (const std::decay_t<decltype(F->q4_head_w[0])>*) nullptr);
            cudaStreamSynchronize(s);
            F->hcc_st = 1;
        }
        cudaGetLastError();
    }
    // STRATA_Q4X_GDN_CHAIN: the delta-net block of a window's rows in one launch (q35::gdn_chain)
    F->gdn_chain_st = [&] {
        const bool on = [&] { const char* v = getenv("STRATA_Q4X_GDN_CHAIN"); return v == nullptr ? !compat : std::atoi(v) != 0; }();   // (default on)
        if (!on || E != 2048 || Sd != 128 || HK != 16 || HV != 32 || g.d_conv != 4 || split_next_ || l0_ != 0) return -1;
        for (int il = l0_; il < l1_; ++il) {
            const auto& Ly = F->L[(size_t) il];
            if (!Ly.recr) continue;
            const int ab = Ly.alpha_w.type;
            const bool ok = ab == Ly.beta_w.type && (ab == 8 || ab == gf::kTypeBF16) && q35::gdn_chain_ready(Ly.qkv.type, Ly.zg.type, Ly.ssm_o.type);
            static bool said = false;
            if (!said) { said = true; std::fprintf(stderr, "qwen4exp: one-launch delta-net %s (types %d %d %d, gates %d)\n", ok ? "on" : "off", Ly.qkv.type, Ly.zg.type, Ly.ssm_o.type, ab); }
            if (!ok) return -1;
        }
        return 1;
    }();
}

bool Glm5Model::q4x_mix_cols(float* R, int T, const float* norm, const WSlot& down, const WSlot& up, const WSlot* inject,
                             const float* out, const float* inj_prev, float* inj_out, float* x, void* xq, std::string& err) {
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = fast_->cs;
    const int E = g.n_embd, HE = g.hc * E, LR = g.hc_lr;
    if (fast_->hcc_st > 0 && T <= 8) {
        if (const auto it = fast_->hcc.find(down.q); it != fast_->hcc.end()) {
            q35::HcChain a;
            a.T = T; a.slot = it->second.slot; a.R = R; a.add = out; a.inj_prev = inj_prev; a.norm = norm;
            a.down = it->second.down; a.up = it->second.up;
            if (inject != nullptr) a.inject = it->second.inject;
            a.eps = g.norm_eps; a.lo = V->q4_lo; a.rs = V->q4_sc; a.inj_out = inj_out; a.x = x; a.xn = V->q4_xn; a.xq = xq;
            a.next_early = true;
            // STRATA_Q4X_HC_CHAIN_CHECK=<n> (debug): the first n reads outside a graph against the launches they replace
            static const int chk = [] { const char* v = getenv("STRATA_Q4X_HC_CHAIN_CHECK"); return v ? std::atoi(v) : 0; }();
            static int chk_n = 0;
            cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
            if (chk_n < chk) cudaStreamIsCapturing(s, &cst);
            if (chk_n < chk && cst == cudaStreamCaptureStatusNone) {
                ++chk_n;
                const auto host = [&](const float* p, size_t n) { std::vector<float> v(n); cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost); return v; };
                const auto dev = [&](const std::vector<float>& v, float* p) { cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice); };
                cudaStreamSynchronize(s);
                const auto R0 = host(R, (size_t) T * HE);
                fast_->hcc_st = -2;
                q4x_mix_cols(R, T, norm, down, up, inject, out, inj_prev, inj_out, x, xq, err);
                fast_->hcc_st = 1;
                cudaStreamSynchronize(s);
                const auto R1 = host(R, (size_t) T * HE), x1 = host(x, (size_t) T * E), q1 = host((const float*) xq, (size_t) T * E / 32 * 9);
                const auto i1 = inj_out != nullptr ? host(inj_out, (size_t) T * g.hc) : std::vector<float>();
                dev(R0, R);
                cudaDeviceSynchronize();   // (a copy from pageable memory may return before it has landed)
                if (!q35::hc_chain(a, s)) { err = "qwen4exp verify: the hyper-connection's launch"; return false; }
                cudaStreamSynchronize(s);
                const auto rel = [](const std::vector<float>& a, const std::vector<float>& b) {
                    double d = 0.0, m = 0.0;
                    for (size_t k = 0; k < a.size(); ++k) { d = std::max(d, (double) std::fabs(a[k] - b[k])); m = std::max(m, (double) std::fabs(a[k])); }
                    return m > 0 ? d / m : d;
                };
                const auto q2 = host((const float*) xq, q1.size());
                int most = 0, off = 0;
                for (size_t k = 0; k < q1.size(); ++k)
                    if (k % 9 != 0)
                        for (int b = 0; b < 4; ++b) { const int e = std::abs((int) ((const int8_t*) &q1[k])[b] - (int) ((const int8_t*) &q2[k])[b]); most = std::max(most, e); off += e != 0; }
                std::fprintf(stderr, "hc_chain check slot %d T%d: R %.1e x %.1e inject %.1e q8 codes off %d of %d, by %d at most\n", a.slot, T,
                             rel(R1, host(R, R1.size())), rel(x1, host(x, x1.size())), inj_out != nullptr ? rel(i1, host(inj_out, i1.size())) : 0.0, off, T * E, most);
                return true;
            }
            if (!q35::hc_chain(a, s)) { err = "qwen4exp verify: the hyper-connection's launch"; return false; }
            return true;
        }
    }
    // the five launches below in two (q35::hc4_fused_cols: the same bits as CUDA's five - hc4_fused_parity, T 1..8),
    // as the token path's q4x_mix.  RTX 5090, Qwen3.8 ISTA IQ3_S: a window's 97 mixes 2.6 -> 1.8 ms (2 columns),
    // 5.5 -> 2.6 ms (5) - mvn's T columns of xn did not fit in L1.  STRATA_Q4X_HC_FUSE=0: the five; 2: the token
    // path's fused, the windows' five (A/B).  Off by default with HIP, as the token path's
    static const bool fuse = [] {
        const char* v = getenv("STRATA_Q4X_HC_FUSE");
#if defined(STRATA_USE_HIP)
        return v != nullptr && std::atoi(v) == 1;
#else
        return v == nullptr || (std::atoi(v) != 0 && std::atoi(v) != 2);
#endif
    }();
    if (fuse && q35::hc4_fused_cols_ok(E, g.hc, LR, T, down.type, up.type, inject != nullptr ? inject->type : -1)) {
        q35::hc4_fused_cols(R, out, inj_prev, g.hc, norm, g.norm_eps, E, g.hc, LR, T, down.q,
                            inject != nullptr ? inject->q : nullptr, up.q, V->q4_lo, inj_out, V->q4_sc, V->q4_xn,
                            V->q4_gate, x, xq, s, inject != nullptr && inject->type == gf::kTypeF32, down.type, V->q4_xnq);
        return true;
    }
    q35::hc4_combine_norm(R, out, inj_prev, g.hc, norm, g.norm_eps, E, g.hc, T, V->q4_xn, s, V->q4_xnq);
    gf::MvJob j[2];
    j[0] = {down.q, V->q4_xnq, V->q4_xn, V->q4_lo, nullptr, 1.0f, down.type, HE, LR};
    if (inject != nullptr) j[1] = {inject->q, V->q4_xnq, V->q4_xn, inj_out, nullptr, 1.0f, inject->type, HE, g.hc};
    if (!q4x_mvn(j, inject != nullptr ? 2 : 1, T, s)) { err = "qwen4exp verify: the hyper-connection's down / inject"; return false; }
#if defined(STRATA_USE_HIP)
    // the AMD path (STRATA_HIP_PATH bit 1): silu + up + mix a launch over the columns - each column the token path's
    // bits (mv's up, not mvn's), as with STRATA_Q4X_VERIFY_EXACT=1
    if ((q35::hip_path() & 1) && q35::hc4_upmix_hip(V->q4_lo, LR, up.type, up.q, V->q4_xn, E, g.hc, T, V->q4_gate, x, s, xq))
        return true;
#endif
    q35::silu_scale(V->q4_lo, T * LR, 1.0f / (float) g.hc, s, V->q4_loq);
    gf::MvJob u = {up.q, V->q4_loq, V->q4_lo, V->q4_gate, nullptr, 1.0f, up.type, LR, HE};
    if (!q4x_mvn(&u, 1, T, s)) { err = "qwen4exp verify: the hyper-connection's up"; return false; }
    q35::hc4_mix(V->q4_xn, V->q4_gate, E, g.hc, T, x, s, xq);
    return true;
}

// qwen4exp's window (one part, batched): fast_q4x_layers over the T columns - the hyper-connections a launch over the
// columns (q4x_mix_cols), layer 1's PLE for the window's rows in one table read (its conv history kept before the
// window and its rows for the rewind), the delta-net layers verify_part_q35's (their rows and states kept the same
// way), the attention layers' indexer keys a column, each column's attention dense up to 2,051 cells and over its own
// selection past them (fast_qwen35_attn's), the MoE verify_moe's, the output hyper-connection and the head.  Every
// dense GEMV is glm_mvn (gf::mvn_mv: mv()'s sums a column, the weights read once): gf::mvn ran the small Q8_0 matrices
// (hc down, the shared expert, attn k / v) one warp a row where the token path's mv() splits them four warps a row,
// so greedy answers with drafts parted from spec=0 at tokens 7-30 (2026-11-10; tools/spec_exact_check.py)
void q4x_trace(cudaStream_t s, int64_t p, int il, const char* name, const float* dev, int64_t n);   // (qwen35_fast_path.cu)
bool Glm5Model::verify_part_q4x(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    namespace k = strata::kernels;
    const int T = V->T, TM = V->TM;
    const int E = g.n_embd, HE = g.hc * E;
    const int C = g.ssm_conv_dim(), Vd = g.ssm_inner, Sd = g.ssm_state, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
    const int D = g.head_dim, HD = g.n_head * D, KV = g.attn_head_kv * D, ID = g.idx_key, IH = g.idx_heads;
    const size_t state_n = (size_t) Sd * HV * Sd, conv_n = (size_t) C * (g.d_conv - 1);
    const k::QsaShapes sh = k::qsa_real_shapes();
    V->q35_p0 = p0;
    for (int t = 0; t < T; ++t) V->q35_toks[t] = toks[(size_t) t];
    const bool prof = F->prof_on;   // STRATA_GLM_PROF: the window's phases as q4w_*
    // STRATA_GLM_GRAPH=0/1: the per-layer graphs below off / on (default on, HIP too since the token graphs - AI PRO R9700,
    // Qwen4-35B-A3B with the token graphs: MTP code 101.5 -> 105.8 tok/s, n-gram 99.3 -> 101.8, the same tokens)
    static const bool q4g_moe = [] {
        const char* v = getenv("STRATA_GLM_GRAPH_MOE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // STRATA_Q4X_GRAPH_PDL=0/1: the graphs below captured with PDL's programmatic edges (pdl.hpp's PdlCapture: the
    // launches that carry the attribute outside a capture carry it inside); default on where PDL is on, except an
    // integrated GPU (not measured there).  A refused capture is taken again without the edges
    static const bool q4g_pdl = [] {
        const char* v = getenv("STRATA_Q4X_GRAPH_PDL");
        if (v != nullptr) return std::atoi(v) != 0;
#if defined(STRATA_USE_HIP)
        return false;
#else
        int dev = 0, integ = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev);
        return integ == 0;
#endif
    }();
    static const bool q4g_on = [] {
        const char* v = getenv("STRATA_GLM_GRAPH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (prof) F->mark("q4w_start");
    if (q35_mtp_on() && !q35_mtp_pend_commit(toks[0], err)) return false;   // (the drafter: the last position's row)
    if (prof) F->mark("q4w_mtp_commit");
    int li = 0;
    // the recurrence, the output norm and y's q8_1 in one launch (q35::gdn_core after the prep - the rows, gates and
    // betas stay for the rewind's replay; the same bits, gdn_core_parity).  STRATA_Q4X_GDN_FUSE=0: the three launches.
    // Off by default with HIP, as the token path's
    static const bool gdn_fuse = [] {
        const char* v = getenv("STRATA_Q4X_GDN_FUSE");
#if defined(STRATA_USE_HIP)
        if (v == nullptr) return (q35::hip_path() & 2) != 0;   // (the AMD path, STRATA_HIP_PATH bit 2)
        return std::atoi(v) != 0;
#else
        return v == nullptr || std::atoi(v) != 0;
#endif
    }();
    // the states before the window, for the rewind: saved by the launches that read them (30 layers' copies ahead of the
    // window were ~170 us of its ~7 ms, RTX 5090); STRATA_Q4X_SNAP_COPY=1: the copies
    static const bool snap_copy = [] { const char* v = getenv("STRATA_Q4X_SNAP_COPY"); return v != nullptr && std::atoi(v) != 0; }();
    const bool snap_in = !snap_copy && gdn_fuse && Sd == 128;
    q4x_chain_init();
    const bool gdn_chain_on = F->gdn_chain_st > 0;
    for (int il = l0_; il < l1_ && !snap_in; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.recr) continue;
        cudaMemcpyAsync(V->q35_snap + (size_t) li * state_n, Ly.gdn_state, state_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(V->q35_csnap + (size_t) li * conv_n, Ly.gdn_conv, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        ++li;
    }
    // the window's PLE rows: hashed on the host (ple_toks carries the history), queued as one request (the reader's
    // worker reads them) while the device runs layer 0, collected before layer 1's launches (STRATA_Q4X_PLE_SYNC=1:
    // collected here).  The drafter's steps prefetched the rows of the window's tokens it knew (q35_mtp_draft): those
    // come from the row cache
    static const bool ple_sync = getenv("STRATA_Q4X_PLE_SYNC") != nullptr && std::atoi(getenv("STRATA_Q4X_PLE_SYNC")) != 0;
    bool ple_wait = false;
    struct Collect {   // (an early return still collects the batch: one batch in flight a table)
        k::PleTable* t;
        bool& on;
        float* dst;
        ~Collect() {
            std::string e;
            if (on) (void) t->collect_batch(dst, e);
            if (t != nullptr) t->reap_prefetches();
        }
    } ple_join{F->ple.get(), ple_wait, F->ple_pf_h};
    V->q4_ple_on = F->ple != nullptr && l0_ <= F->ple_il && F->ple_il < l1_;
    if (V->q4_ple_on) {
        if (F->ple_issued) {
            if (!F->ple->collect(F->ple_emb_h, err)) return false;
            F->ple_issued = false;
        }
        const size_t nt = F->ple_toks.size();
        if (p0 < 0 || (size_t) (p0 + T) > nt) { err = "qwen4exp verify: the PLE history is shorter than the context"; return false; }
        for (int t = 0; t < T; ++t) F->ple_toks[(size_t) (p0 + t)] = toks[(size_t) t];
        int32_t prev[2 * Glm5Model::kVerifyMax];
        for (int t = 0; t < T; ++t) {
            const int64_t p = p0 + t;
            prev[2 * t] = p >= 2 ? F->ple_toks[(size_t) (p - 2)] : -1;
            prev[2 * t + 1] = p >= 1 ? F->ple_toks[(size_t) (p - 1)] : -1;
        }
        const k::PleConsts& consts = F->ple_c;
        uint32_t rows[k::PLE_N_HEADS * Glm5Model::kVerifyMax];
        k::ngram_rows(toks.data(), prev, T, consts, rows);
        if (F->ple_pf_n < (size_t) TM * E) {
            if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "qwen4exp verify PLE buffer", err)) return false;
            if (!glmfast::host_rows_grow(F->ple_pf_h, F->ple_pf_n, F->ple_pf_pageable, (size_t) TM * E,
                                         "qwen4exp verify: the PLE rows", err))
                return false;
        }
        // (the buffer's last H2D copy, an earlier window's, finished: the previous window was waited for)
        ple_join.dst = F->ple_pf_h;
        if (!F->ple->issue_batch(rows, (size_t) T)) { err = "qwen4exp verify: the PLE rows could not be issued"; return false; }
        ple_wait = true;
        if (ple_sync) {
            ple_wait = false;
            if (!F->ple->collect_batch(F->ple_pf_h, err)) { err = "qwen4exp verify: PLE: " + err; return false; }
        }
        cudaMemcpyAsync(V->q4_ple_snap, F->ple_hist, (size_t) k::NG_HIST * HE * sizeof(float), cudaMemcpyDeviceToDevice, s);
    }
    // the columns' QSA step records and query positions
    for (int t = 0; t < T; ++t) {
        k::qsa_step_fill(V->q4_steps_h + (size_t) t * 4, p0 + t, sh);
        for (int h = 0; h < IH; ++h) V->q4_steps_h[(size_t) T * 4 + (size_t) t * IH + h] = (int32_t) (p0 + t);
    }
    cudaMemcpyAsync(V->q4_steps, V->q4_steps_h, (size_t) T * (4 + IH) * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const int32_t* ipos = V->q4_steps + (size_t) T * 4;
    const size_t tail_n = (size_t) (sh.idx_block - 1) * ID;
    {   // every QSA layer's raw-key tail as before the window (verify_rewind_q35)
        int la = 0;
        for (int il = l0_; il < l1_; ++il) {
            const auto& Ly = F->L[(size_t) il];
            if (Ly.q4_tail == nullptr) continue;
            cudaMemcpyAsync(V->q4_tsnap + (size_t) la * tail_n, Ly.q4_tail, tail_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
            ++la;
        }
    }
    if (prof) F->mark("q4w_ple_read");
    li = 0;
    int la = 0;   // (the QSA layers so far)
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        const float* prev_out = il == l0_ ? nullptr : V->ffn;
        if (V->q4_ple_on && il == F->ple_il) {
            if (prev_out != nullptr)
                q35::hc4_combine_norm(V->R, prev_out, V->q4_inj[1], g.hc, Ly.hc4[0].norm, g.norm_eps, E, g.hc, T, V->q4_xn, s);
            prev_out = nullptr;
            if (ple_wait) {
                ple_wait = false;
                if (!F->ple->collect_batch(F->ple_pf_h, err)) { err = "qwen4exp verify: PLE: " + err; return false; }
            }
            F->ple->reap_prefetches();
            cudaMemcpyAsync(V->q4_emb, F->ple_pf_h, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, s);
            gf::quantize_q8_1(V->q4_emb, V->q4_embq, T * E, s);
            gf::MvJob j[2];
            j[0] = {F->ple_key_w.q, V->q4_embq, V->q4_emb, V->q4_key, nullptr, 1.0f, F->ple_key_w.type, E, HE};
            j[1] = {F->ple_val_w.q, V->q4_embq, V->q4_emb, V->q4_val, nullptr, 1.0f, F->ple_val_w.type, E, E};
            if (!q4x_mvn(j, 2, T, s)) { err = "qwen4exp verify: the PLE key / value"; return false; }
            k::native_ple_postops_batch(V->q4_key, V->R, V->q4_val, F->ple_hist, F->ple_w, V->q4_qn, V->q4_gated, V->q4_g4,
                                        T, (void*) s, (int) E);
            abl_res(V->R, T * g.hc, (int) E, s);   // (the PLE's rows are a residual write too)
            if (prof) F->mark("q4w_ple");
        }
        // the layer's same-every-window part - the hyper-connections, the delta-net block and the MoE's router -
        // as a graph a (layer, window width) (STRATA_GLM_GRAPH, stage 1): captured at its second window, replayed
        // after; the attention layers (their positions are arguments), the PLE layer and the MoE's dispatch run as
        // launches.  The same kernels, the same arguments: the same bits
        const auto seg = [&](bool with_router) -> bool {
            if (!q4x_mix_cols(V->R, T, Ly.hc4[0].norm, Ly.hc4[0].down, Ly.hc4[0].up, &Ly.hc4[0].inject, prev_out,
                              V->q4_inj[1], V->q4_inj[0], V->x, V->xq, err))
                return false;
            if (dfl_ != nullptr) dflash_capture(il, V->R, T, (size_t) HE, false, s);   // (DFlash 2's features a column)
            if (dfl_ != nullptr) dflash_capture_x(il, V->x, T, false, s);   // (or the mixed inputs: Qwen4's)
            for (int t = 0; t < T; ++t) {
                q4x_trace(s, p0 + t, il, "a_R", V->R + (size_t) t * HE, HE);
                q4x_trace(s, p0 + t, il, "b_x", V->x + (size_t) t * E, E);
            }
            if (prof) F->mark("q4w_hc_attn");
            if (Ly.recr) {
                q4x_trace(s, p0, il, "a0_state", Ly.gdn_state, (int64_t) state_n);
                q4x_trace(s, p0, il, "a1_conv", Ly.gdn_conv, (int64_t) conv_n);
                float* qkv = V->q35_qkv + (size_t) li * TM * C;
                float* rws = V->q35_rows + (size_t) li * TM * C;
                float* alpha = V->q35_alpha + (size_t) li * TM * HV;
                float* beta = V->q35_beta + (size_t) li * TM * HV;
                if (gdn_chain_on && T <= 8) {
                    q35::GdnChain a;
                    a.T = T; a.type_q = Ly.qkv.type; a.type_z = Ly.zg.type; a.type_o = Ly.ssm_o.type; a.ab_type = Ly.alpha_w.type;
                    a.ord = li;
                    a.xq = V->xq; a.wq = Ly.qkv.q; a.wz = Ly.zg.q; a.wo = Ly.ssm_o.q;
                    a.w_alpha = Ly.alpha_w.q; a.w_beta = Ly.beta_w.q;
                    a.x = V->x; a.conv_w = Ly.conv1d; a.dt = Ly.dt_bias; a.ssm_a = Ly.ssm_a; a.ssm_norm = Ly.ssm_norm;
                    a.state = Ly.gdn_state; a.hist = Ly.gdn_conv;
                    if (snap_in) { a.save = V->q35_snap + (size_t) li * state_n; a.hsave = V->q35_csnap + (size_t) li * conv_n; }
                    a.qkv = qkv; a.z = V->q35_z; a.h = rws; a.gate = alpha; a.beta = beta; a.out = V->mixer; a.yq = V->q35_yq;
                    a.eps = g.norm_eps;
                    // STRATA_Q4X_GDN_CHAIN_CHECK=<n> (debug): the first n launches outside a graph also run the launches it
                    // replaces from the same state; the largest difference over the largest value, by output
                    static const int chk = [] { const char* v = getenv("STRATA_Q4X_GDN_CHAIN_CHECK"); return v ? std::atoi(v) : 0; }();
                    static int chk_n = 0;
                    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
                    cudaStreamIsCapturing(s, &cst);
                    const bool check = chk_n < chk && cst == cudaStreamCaptureStatusNone;
                    const auto host = [&](const float* p, size_t n) { std::vector<float> v(n); cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost); return v; };
                    std::vector<std::vector<float>> was;
                    const std::pair<const float*, size_t> outs[] = {{qkv, (size_t) T * C}, {V->q35_z, (size_t) T * Vd}, {alpha, (size_t) T * HV},
                        {beta, (size_t) T * HV}, {Ly.gdn_state, state_n}, {Ly.gdn_conv, conv_n}, {V->q35_snap + (size_t) li * state_n, state_n},
                        {V->q35_csnap + (size_t) li * conv_n, conv_n}, {V->mixer, (size_t) T * E}};
                    if (check) {
                        ++chk_n;
                        cudaStreamSynchronize(s);
                        const auto st0 = host(Ly.gdn_state, state_n), cs0 = host(Ly.gdn_conv, conv_n);
                        gf::MvJob j[4];
                        j[0] = {Ly.qkv.q, V->xq, V->x, qkv, nullptr, 1.0f, Ly.qkv.type, E, C};
                        j[1] = {Ly.zg.q, V->xq, V->x, V->q35_z, nullptr, 1.0f, Ly.zg.type, E, Vd};
                        j[2] = {Ly.alpha_w.q, V->xq, V->x, alpha, nullptr, 1.0f, Ly.alpha_w.type, E, HV};
                        j[3] = {Ly.beta_w.q, V->xq, V->x, beta, nullptr, 1.0f, Ly.beta_w.type, E, HV};
                        q4x_mvn(j, 4, T, s);
                        q35::conv_rows(qkv, T, C, Ly.conv1d, g.d_conv, Ly.gdn_conv, rws, s, V->q35_csnap + (size_t) li * conv_n);
                        q35::gdn_prep_gates(rws, T, C, HK, Sd, g.norm_eps, alpha, beta, Ly.dt_bias, Ly.ssm_a, HV, s);
                        q35::gdn_core(Ly.gdn_state, rws, T, C, alpha, beta, Sd, HK, HV, false, g.norm_eps, nullptr, nullptr, V->q35_z,
                                      Ly.ssm_norm, g.norm_eps, V->q35_y, V->q35_yq, s, V->q35_snap + (size_t) li * state_n);
                        gf::MvJob o = {Ly.ssm_o.q, V->q35_yq, V->q35_y, V->mixer, nullptr, 1.0f, Ly.ssm_o.type, Vd, E};
                        q4x_mvn(&o, 1, T, s);
                        cudaStreamSynchronize(s);
                        for (const auto& [p, n] : outs) was.push_back(host(p, n));
                        cudaMemcpy(Ly.gdn_state, st0.data(), state_n * 4, cudaMemcpyHostToDevice);
                        cudaMemcpy(Ly.gdn_conv, cs0.data(), conv_n * 4, cudaMemcpyHostToDevice);
                        cudaDeviceSynchronize();   // (a copy from pageable memory may return before it has landed)
                    }
                    if (!q35::gdn_chain(a, s)) { err = "qwen4exp verify: the delta-net block"; return false; }
                    if (check) {
                        cudaStreamSynchronize(s);
                        std::string line;
                        const char* nm[] = {"qkv", "z", "alpha", "beta", "state", "conv", "state0", "conv0", "out"};
                        for (size_t i = 0; i < was.size(); ++i) {
                            const auto now = host(outs[i].first, outs[i].second);
                            double d = 0.0, m = 0.0;
                            for (size_t k = 0; k < now.size(); ++k) { d = std::max(d, (double) std::fabs(now[k] - was[i][k])); m = std::max(m, (double) std::fabs(was[i][k])); if (now[k] != now[k]) d = 1e30; }
                            char b[64];
                            std::snprintf(b, sizeof b, " %s %.1e", nm[i], m > 0 ? d / m : d);
                            line += b;
                        }
                        std::fprintf(stderr, "gdn_chain check L%d T%d abort %llx:%s\n", il, T, q35::gdn_chain_abort(), line.c_str());
                    }
                    if (prof) F->mark("q4w_gdn");
                    ++li;
                } else {
                gf::MvJob j[4];
                j[0] = {Ly.qkv.q, V->xq, V->x, qkv, nullptr, 1.0f, Ly.qkv.type, E, C};
                j[1] = {Ly.zg.q, V->xq, V->x, V->q35_z, nullptr, 1.0f, Ly.zg.type, E, Vd};
                j[2] = {Ly.alpha_w.q, V->xq, V->x, alpha, nullptr, 1.0f, Ly.alpha_w.type, E, HV};
                j[3] = {Ly.beta_w.q, V->xq, V->x, beta, nullptr, 1.0f, Ly.beta_w.type, E, HV};
                if (!q4x_mvn(j, 4, T, s)) { err = "qwen4exp verify: the delta-net projections"; return false; }
                if (prof) F->mark("q4w_gdn_mv");
                q35::conv_rows(qkv, T, C, Ly.conv1d, g.d_conv, Ly.gdn_conv, rws, s,
                               snap_in ? V->q35_csnap + (size_t) li * conv_n : nullptr);
                q35::gdn_prep_gates(rws, T, C, HK, Sd, g.norm_eps, alpha, beta, Ly.dt_bias, Ly.ssm_a, HV, s);
                if (prof) F->mark("q4w_gdn_conv");
                if (gdn_fuse && Sd == 128) {
                    q35::gdn_core(Ly.gdn_state, rws, T, C, alpha, beta, Sd, HK, HV, false, g.norm_eps, nullptr, nullptr,
                                  V->q35_z, Ly.ssm_norm, g.norm_eps, V->q35_y, V->q35_yq, s,
                                  snap_in ? V->q35_snap + (size_t) li * state_n : nullptr);
                    if (prof) F->mark("q4w_gdn_scan");
                } else {
                    q35::gdn_scan(Ly.gdn_state, rws, T, C, alpha, beta, Sd, HK, HV, V->q35_o, s);
                    if (prof) F->mark("q4w_gdn_scan");
                    k::gdn_out_norm(V->q35_o, V->q35_z, Ly.ssm_norm, V->q35_y, (int64_t) T * HV, Sd, g.norm_eps, (void*) s);
                    gf::quantize_q8_1(V->q35_y, V->q35_yq, T * Vd, s);
                }
                gf::MvJob o = {Ly.ssm_o.q, V->q35_yq, V->q35_y, V->mixer, nullptr, 1.0f, Ly.ssm_o.type, Vd, E};
                if (!q4x_mvn(&o, 1, T, s)) { err = "qwen4exp verify: ssm_out"; return false; }
                if (prof) F->mark("q4w_gdn");
                ++li;
                }
            } else {
                gf::MvJob j[3];
                j[0] = {Ly.aq.q, V->xq, V->x, V->q35_qf, nullptr, 1.0f, Ly.aq.type, E, 2 * HD};
                j[1] = {Ly.ak.q, V->xq, V->x, V->q35_k, nullptr, 1.0f, Ly.ak.type, E, KV};
                j[2] = {Ly.av.q, V->xq, V->x, V->q35_v, nullptr, 1.0f, Ly.av.type, E, KV};
                if (!q4x_mvn(j, 3, T, s)) { err = "qwen4exp verify: the attention projections"; return false; }
                q35::attn_prep_rows(V->q35_qf, V->q35_k, V->q35_v, Ly.q_norm, Ly.k_norm, g.norm_eps, g.n_head, g.attn_head_kv, D,
                                    g.n_rot, g.rope_base, p0, T, Ly.kc, Ly.vc, V->q35_q, s, q35_kv_);
                const float scale = 1.0f / std::sqrt((float) D);
                // STRATA_Q4X_QSA_DECODE (on for CUDA, off on HIP): the QSA layer's keys and attention for the window's
                // columns at once (below); the same bits
    #if defined(STRATA_USE_HIP)
                static const bool rows_attn = [] { const char* v = getenv("STRATA_Q4X_QSA_DECODE"); return v != nullptr && std::atoi(v) != 0; }();
    #else
                static const bool rows_attn = [] { const char* v = getenv("STRATA_Q4X_QSA_DECODE"); return v == nullptr || std::atoi(v) != 0; }();
    #endif
                if (Ly.q4_pooled != nullptr) {
                    // the indexer's raw keys (kept a layer for the rewind) and queries (BF16 rows against the float
                    // columns), the block keys a column
                    float* rawk = Ly.q4_tail != nullptr ? V->q4_rawk + (size_t) la++ * TM * ID : V->q4_iraw;
                    gf::MvJob ij[2];
                    ij[0] = {Ly.q4_ik.q, nullptr, V->x, rawk, nullptr, 1.0f, Ly.q4_ik.type, E, ID};
                    ij[1] = {Ly.q4_iq.q, nullptr, V->x, V->q4_iq, nullptr, 1.0f, Ly.q4_iq.type, E, IH * ID};
                    if (!q4x_mvn(ij, 2, T, s)) { err = "qwen4exp verify: the indexer projections"; return false; }
                    const k::QsaIndexerBuffers ib{Ly.q4_tail, Ly.q4_dead, Ly.q4_pooled, Ly.q4_bpos};
                    if (rows_attn)   // (the window's keys in two launches, the same buffers)
                        k::indexer_key_append_rows(rawk, ID, p0, T, 0, Ly.q4_ikn, g.norm_eps, ib, sh, F->q4_cos, F->q4_sin,
                                                   (void*) s);
                    else
                        for (int t = 0; t < T; ++t)
                            k::indexer_key_append(rawk + (size_t) t * ID, V->q4_steps + (size_t) t * 4 + k::kStepPos, 0,
                                                  Ly.q4_ikn, g.norm_eps, ib, sh, F->q4_cos, F->q4_sin, (void*) s);
                    bool any = false;
                    for (int t = 0; t < T && !any; ++t) any = k::qsa_selection_width(p0 + t + 1, sh) < p0 + t + 1;
                    if (any) {
                        k::rms_norm_weighted(V->q4_iq, Ly.q4_iqn, (int64_t) T * IH, ID, g.norm_eps, (void*) s);
                        k::rope_neox_apply(V->q4_iq, V->q4_iq, (int64_t) T * IH, ID, g.n_rot, F->q4_cos, F->q4_sin, ipos, (void*) s);
                    }
                }
                // the window's columns in one launch when they are all past 2,051 cells (one selection call for them all,
                // then each column's cells read in place) or all below (every cell); a window across the bound: a column
                // at a time
                bool cols_done = false;
                if (rows_attn && Ly.q4_pooled != nullptr && F->q4_pf_part != nullptr && T <= FastState::kQ4Grp) {
                    const bool sel_all = k::qsa_selection_width(p0 + 1, sh) < p0 + 1;
                    const bool dense_all = k::qsa_selection_width(p0 + T, sh) == p0 + T;
                    const size_t pf_n = q35::attn_rows_part_floats(F->q4_grp, g.n_head, D, F->q4_cap);
                    int w_lo = F->q4_cap, w_hi = 0;   // (the columns' selected cells)
                    for (int t = 0; t < T; ++t) {
                        const int w = (int) k::qsa_selection_width(p0 + t + 1, sh);
                        w_lo = std::min(w_lo, w);
                        w_hi = std::max(w_hi, w);
                    }
                    if (sel_all) {
                        k::qsa_block_scores(Ly.q4_pooled, Ly.q4_dead, V->q4_iq, V->q4_steps, T, F->q4_max_blocks, sh,
                                            F->q4_pf_scores, (void*) s);
                        k::qsa_block_topk(F->q4_pf_scores, V->q4_steps, T, F->q4_max_blocks, F->q4_cap, sh, F->q4_pf_ids,
                                          (void*) s);
                        cols_done = q35::attn_decode_rows(V->q35_q, Ly.kc, Ly.vc, F->q4_pf_ids, F->q4_cap, V->q4_steps, T,
                                                          F->q4_cap, g.n_head, g.attn_head_kv, D, scale, F->q4_pf_part,
                                                          V->q35_ao, s, 0, q35_kv_);
                        if (!cols_done)
                            cols_done = q35::attn_split_rows(V->q35_q, Ly.kc, Ly.vc, F->q4_pf_ids, F->q4_cap, V->q4_steps, p0, T,
                                                             w_lo, w_hi, g.n_head, g.attn_head_kv, D, scale, F->q4_pf_part, pf_n,
                                                             V->q35_ao, s, q35_kv_);
                    } else if (dense_all) {
                        cols_done = q35::attn_decode_rows(V->q35_q, Ly.kc, Ly.vc, nullptr, 0, V->q4_steps, T, (int) (p0 + T),
                                                          g.n_head, g.attn_head_kv, D, scale, F->q4_pf_part, V->q35_ao, s, 0,
                                                          q35_kv_);
                        if (!cols_done)
                            cols_done = q35::attn_split_rows(V->q35_q, Ly.kc, Ly.vc, nullptr, 0, nullptr, p0, T, 0, 0, g.n_head,
                                                             g.attn_head_kv, D, scale, F->q4_pf_part, pf_n, V->q35_ao, s, q35_kv_);
                    }
                }
                for (int t = 0; t < T && !cols_done; ++t) {
                    const int64_t p = p0 + t;
                    const int w = Ly.q4_pooled != nullptr ? (int) k::qsa_selection_width(p + 1, sh) : (int) (p + 1);
                    float* ao = V->q35_ao + (size_t) t * HD;
                    const float* q = V->q35_q + (size_t) t * HD;
                    if (w < p + 1) {
                        const int32_t* st = V->q4_steps + (size_t) t * 4;
                        k::qsa_block_scores(Ly.q4_pooled, Ly.q4_dead, V->q4_iq + (size_t) t * IH * ID, st, 1, F->q4_max_blocks, sh,
                                            F->q4_scores, (void*) s);
                        k::qsa_block_topk(F->q4_scores, st, 1, F->q4_max_blocks, F->q4_cap, sh, F->q4_ids, (void*) s);
                        q35::gather_rows(Ly.kc, Ly.vc, F->q4_ids, w, KV, F->q4_ks, F->q4_vs, s, q35_kv_);
                        q35::attn_decode(q, F->q4_ks, F->q4_vs, g.n_head, g.attn_head_kv, D, w, scale, F->q35_part, ao, s);
                    } else {
                        q35::attn_decode(q, Ly.kc, Ly.vc, g.n_head, g.attn_head_kv, D, (int) (p + 1), scale, F->q35_part, ao, s,
                                         q35_kv_);
                    }
                }
                q35::attn_gate_rows(V->q35_ao, V->q35_qf, T, g.n_head, D, s, q35_kv_);
                gf::quantize_q8_1(V->q35_ao, V->q35_aoq, T * HD, s);
                gf::MvJob o = {Ly.out.q, V->q35_aoq, V->q35_ao, V->mixer, nullptr, 1.0f, Ly.out.type, HD, E};
                if (!q4x_mvn(&o, 1, T, s)) { err = "qwen4exp verify: attn_output"; return false; }
                if (prof) F->mark("q4w_attn");
            }
            abl_out(il, 0, V->mixer, T, E, s);
            for (int t = 0; t < T; ++t) q4x_trace(s, p0 + t, il, "c_mixer", V->mixer + (size_t) t * E, E);
            if (!q4x_mix_cols(V->R, T, Ly.hc4[1].norm, Ly.hc4[1].down, Ly.hc4[1].up, &Ly.hc4[1].inject, V->mixer,
                              V->q4_inj[0], V->q4_inj[1], V->x, V->xq, err))
                return false;
            if (prof) F->mark("q4w_hc_ffn");
            for (int t = 0; t < T; ++t) q4x_trace(s, p0 + t, il, "d_x2", V->x + (size_t) t * E, E);
            return !with_router || verify_moe_router(il, 0, T, s, err);
        };
        // stage 2 (STRATA_GLM_GRAPH_MOE, default on with the graphs): the MoE's dispatch in the same graph - the routes,
        // the waits and fetches, the experts and the CPU lane's wait all read their plans from device memory; what the
        // host decides per window stays outside (the request count, the paced background copies) and what the routes
        // take by value (the CPU lane's split, the helper, the tail skip) is the graph's key: another key re-captures
        const uint64_t sig = [&] {
            uint64_t h = F->cpu_plan * 0x9E3779B97F4A7C15ull;
            const auto mix = [&h](uint64_t v) { h = (h ^ v) * 0x100000001B3ull; };
            mix((uint64_t) (uintptr_t) (F->expert_helper && F->expert_helper->active && !F->expert_helper->failed
                                            ? F->expert_helper->owned_d : nullptr));
            mix((uint64_t) F->tail_skip);
            uint32_t w = 0;
            std::memcpy(&w, &F->tail_skip_w, sizeof w);
            mix(w);
            mix(F->tail_skip_disk ? 1u : 0u);
            return h;
        }();
        const auto seg_moe = [&]() -> bool {
            return seg(true) && verify_moe(il, 0, T, toks, s, nullptr, nullptr, err, true, true);
        };
        bool router_done = false;
        if (q4g_on && Ly.recr && il != l0_ && !(V->q4_ple_on && il == F->ple_il) && !prof) {
            const size_t gk = (size_t) il * (kVerifyMax + 1) + (size_t) T;
            if (V->q4g.empty()) {
                V->q4g.assign((size_t) g.n_layers * (kVerifyMax + 1), nullptr);
                V->q4g_n.assign(V->q4g.size(), 0);
                V->q4g_sig.assign(V->q4g.size(), 0);
            }
            cudaGraphExec_t& ex = V->q4g[gk];
            if (ex != nullptr && q4g_moe && V->q4g_sig[gk] != sig) {   // (a new key: captured again now)
                cudaGraphExecDestroy(ex);
                ex = nullptr;
                ++V->q4g_recap;
            }
            const uint64_t exp0 = F->expected;
            if (ex == nullptr && V->q4g_n[gk] < 255 && ++V->q4g_n[gk] >= 2) {
                const int li0 = li, la0 = la;
                // with PDL edges first (q4g_pdl), then once more without them if that capture or its instantiation
                // was refused
                for (int pass = q4g_pdl ? 0 : 1; pass < 2 && ex == nullptr; ++pass) {
                    li = li0;
                    la = la0;
                    F->expected = exp0;
                    err.clear();
                    cudaGraph_t gr = nullptr;
                    bool cok = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                    if (cok) {
                        const k::PdlCapture pc(pass == 0);
                        cok = q4g_moe ? seg_moe() : seg(true);
                        const cudaError_t e = cudaStreamEndCapture(s, &gr);
                        cok = cok && e == cudaSuccess && gr != nullptr;
                    }
                    if (cok && cudaGraphInstantiate(&ex, gr, 0) != cudaSuccess) ex = nullptr;
                    if (!cok) ex = nullptr;
                    if (gr != nullptr) cudaGraphDestroy(gr);
                    cudaGetLastError();
                    if (pass == 0) ++(ex != nullptr ? V->q4g_pdl_ok : V->q4g_pdl_no);
                }
                li = li0;
                la = la0;
                F->expected = exp0;   // (the capture ran no route: counted again below)
                V->q4g_sig[gk] = sig;
                if (ex == nullptr) {   // (this layer and width stay launches)
                    V->q4g_n[gk] = 255;
                    std::fprintf(stderr, "qwen4exp verify: layer %d's graph (%d columns) did not capture%s%s - launches\n",
                                 il, T, err.empty() ? "" : ": ", err.c_str());
                    err.clear();
                }
            }
            if (ex != nullptr) {
                if (!glmfast::cuda_ok(cudaGraphLaunch(ex, s), "qwen4exp verify graph", err)) return false;
                ++li;   // (the segment's delta-net layer)
                router_done = true;
                ++V->q4g_rep;
            }
        }
        if (!router_done) {
            if (!seg(false)) return false;
            ++V->q4g_eager;
        }
        if (router_done && q4g_moe) {   // (the graph ran the MoE too: its T routes, then the paced copies)
            F->expected += (uint64_t) T;
            F->bg_drain(s, F->bg_pace);
        } else if (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err, router_done)) {
            return false;
        }
        if (prof) F->mark("q4w_moe");
        for (int t = 0; t < T; ++t) q4x_trace(s, p0 + t, il, "e_ffn", V->ffn + (size_t) t * E, E);
    }
    if (split_next_) {
        // a part before the last: the last FFN combined into the columns' streams, which cross over to the next part
        // through the pinned hop buffer (as a token's hop; its first layer reads combined residuals)
        q35::hc4_combine_norm(V->R, V->ffn, V->q4_inj[1], g.hc, F->L[(size_t) (l1_ - 1)].hc4[0].norm, g.norm_eps, E,
                              g.hc, T, V->q4_xn, s);
        if (!hop_link_->send(HopLink::kWindow, V->R, (size_t) T * HE * sizeof(float), s, err)) return false;
        if (prof) F->mark("q4w_hop");
        return next_port_->window(toks, p0, pos_, err);
    }
    // the output hyper-connection (the last FFN combined first) and the head
    if (!q4x_mix_cols(V->R, T, F->q4_head[0], F->q4_head_w[0], F->q4_head_w[1], nullptr, V->ffn, V->q4_inj[1], nullptr,
                      V->head_x, V->head_xq, err))
        return false;
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    // STRATA_Q4X_HEAD2 (default 1): the window's logits through the drafter's 2-bit copy of the head too - the 64 best rows
    // exact (all the argmax and the sampler's list read), the others near.  Not while a token set is banned (it reaches
    // past the 64) nor for STRATA_GLM_SCORE (a softmax over every row)
    static const bool head2 = [] {
        const char* v = getenv("STRATA_Q4X_HEAD2");
        return (v == nullptr || std::atoi(v) != 0) && getenv("STRATA_GLM_SCORE") == nullptr;
    }();
    const void* h2 = head2 && strata::kernels::bias_active() == nullptr ? dfl_head2() : nullptr;
    if (h2 != nullptr && gf::head2(h2, ow.type, ow.q, V->head_xq, E, g.n_vocab, T, V->logits, g.n_vocab, s)) {
    } else if (gf::mvn_supported(ow.type)) {
        if (!q4x_mvn(&o, 1, T, s)) { err = "qwen4exp verify: output head"; return false; }
    } else {
        const size_t q8e = (size_t) (E / 32) * kQ8;
        for (int t = 0; t < T; ++t) {
            gf::MvJob ot = o;
            ot.xq = (const uint8_t*) V->head_xq + (size_t) t * q8e;
            ot.xf = V->head_x + (size_t) t * E;
            ot.y = V->logits + (size_t) t * g.n_vocab;
            if (!gf::mv(&ot, 1, s)) { err = "qwen4exp verify: output head (type " + std::to_string(ow.type) + ")"; return false; }
        }
    }
    // (the columns' argmax in one launch of argmax_mb's blocks a column - the same picks; STRATA_GLM_ARGMAX_COLS=0: a
    // one-block argmax a column, ~17 us each on an RTX 5090)
    if (F->zero_copy) {
        gf::argmax_cols(V->logits, g.n_vocab, (size_t) g.n_vocab, T, V->tok_hd, nullptr, s);
    } else {
        gf::argmax_cols(V->logits, g.n_vocab, (size_t) g.n_vocab, T, V->tok, nullptr, s);
        cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    }
    if (prof) F->mark("q4w_head");
    cudaEventRecord(V->done, s);
    return true;
}

// the window's tail dropped (positions >= pos): every delta-net layer's state and conv state back to before the
// window, then the kept rows replayed from the window's saved rows and gates (the attention caches need nothing: a
// row past pos is rewritten before it is read)
void Glm5Model::verify_rewind_q35(int64_t pos) {
    auto* V = (VerifyBuf*) vb_;
    FastState* F = fast_;
    if (V == nullptr || F == nullptr || V->q35_p0 < 0) return;
    const int64_t p0 = V->q35_p0;
    const int kept = (int) (pos - p0), T = V->T, TM = V->TM;
    V->q35_p0 = -1;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    // the drafter's cache rows of the kept columns whose next token is known (the window's own); the last kept
    // column's waits for the token after it
    if (q35_mtp_on() && kept >= 1) {
        // (qwen4exp: the columns' final residuals)
        const size_t E = g.q4x ? (size_t) g.hc * g.n_embd : (size_t) g.n_embd;
        const float* h = g.q4x ? V->R : V->head_x;
        std::string err;
        if (kept >= 2 && !q35_mtp_rows(p0, kept - 1, h, E, V->q35_toks + 1, err))
            std::fprintf(stderr, "qwen35 mtp: the window's rows: %s\n", err.c_str());
        q35_mtp_pend_set(p0 + kept - 1, h + (size_t) (kept - 1) * E);
    }
    if (kept >= T) return;   // (every column kept: the states are after the window already)
    if (g.ling) {
        verify_rewind_ling(kept);
        return;
    }
    if (g.nh) {
        verify_rewind_nh(kept);
        return;
    }
    if (g.nc) {
        verify_rewind_nc(kept);
        return;
    }
    if (g.giga) {
        verify_rewind_giga(kept);
        return;
    }
    if (g.ds32) return;   // (no state but the rows: the dropped columns' are written over later)
    if (g.gem4) {   // (the rows the dropped columns took the place of in the window layers' rings)
        const Gem4::Win& W = F->gem4->win;
        strata::kernels::gem4::ring_rows(W.rings, W.n_rings, p0, kept, T, W.save, W.row_w, kVerifyMax, true, s);
        return;
    }
    if (!g.q4x && F->q27 && V->q4_nattn > 0 && V->q4_tsnap != nullptr) {
        // Qwen3.8-27B QSA: the raw-key tail back to before the window, then the kept columns' keys again (a dropped
        // column in the next block wrote over tail slots of cells the kept block still pools; a block a dropped column
        // completed is pooled again when its last cell comes)
        const size_t ID = (size_t) g.idx_key, tail_n = (size_t) 3 * ID;
        int la = 0;
        for (int il = l0_; il < l1_; ++il) {
            const auto& Ly = F->L[(size_t) il];
            if (Ly.q4_tail == nullptr) continue;
            cudaMemcpyAsync(Ly.q4_tail, V->q4_tsnap + (size_t) la * tail_n, tail_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
            if (kept > 0)
                strata::kernels::qsa27::key_append_rows(V->q4_rawk + (size_t) la * TM * ID, (int64_t) ID, p0, kept, Ly.q4_ikn,
                                                        Ly.q27_kbn, g.norm_eps, Ly.q4_tail, Ly.q4_pooled, F->q4_cos,
                                                        F->q4_sin, s);
            ++la;
        }
    }
    if (g.q4x && V->q4_nattn > 0 && V->q4_tsnap != nullptr) {
        // qwen4exp's QSA layers: the raw-key tail back to before the window, then the kept columns' keys again (a
        // dropped column in the next block wrote over slots of cells the kept block still pools)
        namespace k = strata::kernels;
        const k::QsaShapes sh = k::qsa_real_shapes();
        const size_t ID = (size_t) g.idx_key, tail_n = (size_t) (sh.idx_block - 1) * ID;
        int la = 0;
        for (int il = l0_; il < l1_; ++il) {
            const auto& Ly = F->L[(size_t) il];
            if (Ly.q4_tail == nullptr) continue;
            cudaMemcpyAsync(Ly.q4_tail, V->q4_tsnap + (size_t) la * tail_n, tail_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
            if (Ly.q4_pooled != nullptr) {
                const k::QsaIndexerBuffers ib{Ly.q4_tail, Ly.q4_dead, Ly.q4_pooled, Ly.q4_bpos};
                for (int t = 0; t < kept; ++t)
                    k::indexer_key_append(V->q4_rawk + ((size_t) la * TM + t) * ID, V->q4_steps + (size_t) t * 4 + k::kStepPos,
                                          0, Ly.q4_ikn, g.norm_eps, ib, sh, F->q4_cos, F->q4_sin, (void*) s);
            }
            ++la;
        }
    }
    if (g.q4x && V->q4_ple_on && F->ple_hist != nullptr) {   // qwen4exp: the PLE conv history after the kept columns
        const size_t HE = (size_t) g.hc * g.n_embd;
        cudaMemcpyAsync(F->ple_hist, V->q4_ple_snap, (size_t) strata::kernels::NG_HIST * HE * sizeof(float),
                        cudaMemcpyDeviceToDevice, s);
        for (int t = 0; t < kept; ++t) strata::kernels::ple_history_advance(F->ple_hist, V->q4_qn + (size_t) t * HE, (void*) s, (int) HE);
    }
    const int C = g.ssm_conv_dim(), Sd = g.ssm_state, HK = g.ssm_k_heads, HV = g.ssm_v_heads;
    const size_t state_n = (size_t) Sd * HV * Sd, conv_n = (size_t) C * (g.d_conv - 1);
    int li = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.recr) continue;
        cudaMemcpyAsync(Ly.gdn_state, V->q35_snap + (size_t) li * state_n, state_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(Ly.gdn_conv, V->q35_csnap + (size_t) li * conv_n, conv_n * sizeof(float), cudaMemcpyDeviceToDevice, s);
        if (kept > 0) {
            q35::conv_state_rows(V->q35_qkv + (size_t) li * TM * C, kept, C, g.d_conv, Ly.gdn_conv, s);
            if (g.q4x && F->gdn_chain_st > 0 && T <= 8)
                q35::gdn_chain_replay(Ly.gdn_state, V->q35_snap + (size_t) li * state_n, V->q35_rows + (size_t) li * TM * C,
                                      V->q35_alpha + (size_t) li * TM * HV, V->q35_beta + (size_t) li * TM * HV, kept, s);
            else
                q35::gdn_scan(Ly.gdn_state, V->q35_rows + (size_t) li * TM * C, kept, C, V->q35_alpha + (size_t) li * TM * HV,
                          V->q35_beta + (size_t) li * TM * HV, Sd, HK, HV, V->q35_o, s);
        }
        ++li;
    }
}

// ---------------------------------------------------------------- glm5-next (GLM-5.3-Flash): the batched window
// STRATA_GLM_WINDOW: verify windows on one part - the speculative decode's NextN drafter (the model's own
// blk.<n_layers>) or the n-gram drafts.  =1: the window with the NextN drafter; =2: with the n-gram drafts only (the
// block not loaded); =0: off (the token path).  Default:
//  - 1 on a CUDA integrated GPU with unified memory (DGX Spark / GB10: +14-16% decode, the same tokens);
//  - 2 on a discrete NVIDIA card (Linux and Windows) whose VRAM budget - STRATA_GLM_VRAM_GB when set, else the card's
//    total memory - is 24 GB or more (v1.3.167, the window pipelined: STRATA_GLM_WINDOW_PIPE).  Measured on an RTX 5090
//    + RAM tier (GLM-5.3-Flash Maya-S-v2 IQ2_XXS, RAM 60 GB, 512 tokens, median of 3) against =0, edit / swe-bench text
//    / prose p4k / prose rail: 32 GB +28.5 / +11.9 / -0.2 / -2.2% (rail's runs overlap), 24 GB +15.7 / +3.8 / +0.7 /
//    +0.5%; at 16 GB swe-bench text -5.3% (the window's buffers take expert slots: VRAM hits 27 -> 23%, more disk
//    reads), so 0 below 24 GB;
//  - 0 on HIP (not measured there).
// On a discrete card the NextN drafter's windows (=1) were break-even or slower (the CPU lane's share).  Before
// v1.3.167 the discrete default was 0 and =2 (v1.3.145, then the batched window) opt-in.  Exactness: every kernel of a
// column is the token path's (hc, kda_prep /
// kda_rec, dsa_prep / score / select / mla, swiglu_q8, hc_post, head_prep, the routes and experts' kernels) except the
// dense GEMVs, which are mvn_mv - mv()'s sums a column, the weights read once (STRATA_GLM_MVN_CHECK shows it) - and the
// column-batched experts (STRATA_DS4_WIN_COLS_CHECK).
#if !defined(STRATA_USE_HIP)
// the discrete default: 2 when the VRAM budget is a 24 GB-class card or more (a "24 GB" card reports ~23.99 GiB, so
// the line is at 23 GiB), else 0
static int glm_window_discrete(int dev) {
    double gib = 0.0;
    const char* vg = getenv("STRATA_GLM_VRAM_GB");
    if (vg != nullptr && vg[0] != 0) gib = std::atof(vg);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        const double total = (double) prop.totalGlobalMem / 1073741824.0;
        gib = gib > 0.0 ? std::min(gib, total) : total;
    } else {
        cudaGetLastError();
    }
    const int mode = gib >= 23.0 ? 2 : 0;
    std::fprintf(stderr, "glm window: default %s (VRAM budget %.1f GB; on from 24 GB - STRATA_GLM_WINDOW=0/2 forces)\n",
                 mode != 0 ? "on, pipelined n-gram windows" : "off", gib);
    return mode;
}
#endif
static int glm_window_mode() {
    static const int mode = [] {
        const char* v = getenv("STRATA_GLM_WINDOW");
        if (v != nullptr) return std::atoi(v) == 2 ? 2 : std::atoi(v) != 0 ? 1 : 0;
#if defined(STRATA_USE_HIP)
        return 0;
#else
        int integrated = 0, dev = 0;   // (the model's device is current when the load asks)
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
#if !defined(_WIN32)
        const char* uv = getenv("STRATA_GLM_UMA");   // (the unified-memory policy off: the discrete defaults)
        if (integrated != 0 && !(uv != nullptr && std::atoi(uv) == 0)) return 1;
#endif
        return glm_window_discrete(dev);
#endif
    }();
    return mode;
}
bool Glm5Model::glm_window_env() { return glm_window_mode() != 0; }
bool Glm5Model::glm_window_nextn_env() { return glm_window_mode() == 1; }

namespace {
int glm_env_int(const char* name) {
    const char* v = getenv(name);
    return v != nullptr ? std::atoi(v) : 0;
}
}  // namespace

// STRATA_GLM_KDA_OOP (default 1): the window's column 0 writes its KDA state straight into kda_bak_ and column 1
// reads it from there (kda_rec out of place - the same sums), and a rewind replays from kda_bak_ the same way: no
// copy of S after column 0 nor back before a replay (2 x 146 MB of copies a window on GLM-5.3-Flash).  0: the copies
static bool glm_kda_oop() {
    static const bool on = [] {
        const char* v = getenv("STRATA_GLM_KDA_OOP");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

// one KDA layer's state (S then the conv rows, contiguous) <-> its slot li of kda_bak_ (or bak)
void Glm5Model::kda_copy_layer(int il, int li, bool restore, float* bak) {
    const Glm5Geometry& g = g_;
    const size_t run = (size_t) g.d_inner() * g.kda_head_dim + (size_t) 3 * g.d_inner() * (g.d_conv - 1);
    float* live = state_ + kda_S_[(size_t) il];
    float* b = (bak != nullptr ? bak : kda_bak_) + (size_t) li * run;
    cudaMemcpyAsync(restore ? live : b, restore ? b : live, run * sizeof(float), cudaMemcpyDeviceToDevice, fast_->cs);
}

// the window's GEMVs: mvn_mv; STRATA_GLM_MVN_CHECK=1: every 16th call also as a mv() a column into a scratch copy of
// the outputs, compared bit by bit (a count every 64 checks and at the first differences)
// qwen4exp's verify window (issue #42): glm_mvn gives each column mv()'s sums, so greedy answers with drafts equal the
// token path's (v1.3.125) - on CUDA in one launch that reads the weights once (gf::mvn_mv's typed kernels), on HIP as a
// mv() a column (HIP's mv fuses small calls of mixed types; mvn_mv does not reproduce that): every dense weight and the
// output head read once per column, an R9700 on Qwen3.8 + MTP 87 -> 67 tok/s.  STRATA_Q4X_VERIFY_EXACT=1 / 0 forces
// either (STRATA_DETERMINISTIC sets 1); default 1 on CUDA.  On HIP the default is 0 for Qwen3.8-Flash-Next (gf::mvn: the
// weights read once, as before v1.3.125 - drafts can then part from spec=0 late in an answer, as they did there) and 1
// for every other qwen4exp model (Qwen4: v1.3.254, an R9700 on Qwen4-35B-A3B kept the drafters' greedy answers equal to
// the ones without, at ~10% of MTP / DFlash 2's speed).  Qwen3.8-Flash-Next by its geometry: n_embd 2560, hc_lr 320
// (Qwen4-35B-A3B 2048 / 256)
bool Glm5Model::q4x_mvn(const void* jobs, int n, int T, cudaStream_t s) {
    static const int env = [] {
        const char* v = getenv("STRATA_Q4X_VERIFY_EXACT");
        return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0);
    }();
#if defined(STRATA_USE_HIP)
    const bool exact = env >= 0 ? env != 0 : !(g_.n_embd == 2560 && g_.hc_lr == 320);
#else
    const bool exact = env != 0;
#endif
    return exact ? glm_mvn(jobs, n, T, s) : gf::mvn((const gf::MvJob*) jobs, n, T, s);
}

bool Glm5Model::ds_mvn(const void* jobs, int n, int T, cudaStream_t s) {
    static const bool exact = [] {
        const char* v = getenv("STRATA_DS4_VERIFY_EXACT");
#if defined(STRATA_USE_HIP)
        return v != nullptr && std::atoi(v) != 0;
#else
        return v == nullptr || std::atoi(v) != 0;
#endif
    }();
    return exact ? glm_mvn(jobs, n, T, s) : gf::mvn((const gf::MvJob*) jobs, n, T, s);
}

// qwen35's verify window (Qwen3.8-27B with its NextN drafter or the n-gram windows): gf::mvn's one launch a
// type summed some columns in another order than the token path's mv() (UD-IQ2_XXS / UD-IQ3_XXS: greedy answers with
// drafts parted from the ones without at token 100-160 of a 4K prompt), so glm_mvn gives each column mv()'s sums -
// (the MoE ones since v1.3.329: Ornith-1.5-35B-A3B and MiniCPM-o 5.5 Q4_K_M parted at tokens 19-95 with copy drafts).
// STRATA_Q35_VERIFY_EXACT=0: gf::mvn (on HIP the default until v1.3.329: MiniCPM-o 5.5 and Muse-Glimmer parted there too, at no gain in speed)
static bool q35_exact(const Glm5Geometry& g) {
    static const bool on = [] {
        const char* v = getenv("STRATA_Q35_VERIFY_EXACT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on && g.qwen35() && (!g.laguna || g.lag_dense()) && !g.q4x;   // (muse: as the dense qwen35)
}

bool Glm5Model::q35_mvn(const void* jobs, int n, int T, cudaStream_t s) {
    return q35_exact(g_) ? glm_mvn(jobs, n, T, s) : gf::mvn((const gf::MvJob*) jobs, n, T, s);
}

bool Glm5Model::glm_mvn(const void* jobs, int n, int T, cudaStream_t s) {
    const auto* j = (const gf::MvJob*) jobs;
    if (!gf::mvn_mv(j, n, T, s)) return false;
    static const bool chk = glm_env_int("STRATA_GLM_MVN_CHECK") != 0;
    if (!chk || T < 2) return true;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;   // (a layer graph being captured: no host check)
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return true;
    static unsigned long long calls = 0, checked = 0, cols = 0, diff = 0;
    if ((calls++ % 16) != 0) return true;
    auto* V = (VerifyBuf*) vb_;
    size_t need = 0;
    for (int i = 0; i < n; ++i) need += (size_t) T * j[i].n_out;
    if (V->mvn_ref_n < need) {
        if (V->mvn_ref) cudaFree(V->mvn_ref);
        V->mvn_ref = nullptr;
        V->mvn_ref_n = 0;
        if (cudaMalloc((void**) &V->mvn_ref, need * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return true;
        }
        V->mvn_ref_n = need;
    }
    size_t off = 0;
    std::vector<size_t> offs((size_t) n);
    for (int c = 0; c < T; ++c) {
        gf::MvJob sub[gf::kMaxMvJobs];
        off = 0;
        for (int i = 0; i < n; ++i) {
            const gf::MvJob& J = j[i];
            sub[i] = J;
            const bool f = J.type == gf::kTypeBF16 || J.type == gf::kTypeF32;
            const size_t xs = J.xs ? (size_t) J.xs : (size_t) (f ? J.n_in : J.n_in / 32);
            if (f) {
                if (J.xf != nullptr) sub[i].xf = J.xf + (size_t) c * xs;
            } else {
                if (J.xq != nullptr) sub[i].xq = (const uint8_t*) J.xq + (size_t) c * xs * kQ8;
                if (J.xf != nullptr) sub[i].xf = J.xf + (size_t) c * J.n_in;
            }
            offs[(size_t) i] = off;
            sub[i].y = V->mvn_ref + off + (size_t) c * J.n_out;
            sub[i].xs = sub[i].ys = 0;
            off += (size_t) T * J.n_out;
        }
        if (!gf::mv(sub, n, s)) return false;
    }
    std::vector<float> a, b;
    cudaStreamSynchronize(s);
    for (int i = 0; i < n; ++i) {
        const gf::MvJob& J = j[i];
        const size_t ys = J.ys ? (size_t) J.ys : (size_t) J.n_out;
        a.resize((size_t) J.n_out);
        b.resize((size_t) J.n_out);
        for (int c = 0; c < T; ++c) {
            cudaMemcpy(a.data(), J.y + (size_t) c * ys, a.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), V->mvn_ref + offs[(size_t) i] + (size_t) c * J.n_out, b.size() * sizeof(float),
                       cudaMemcpyDeviceToHost);
            ++cols;
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                ++diff;
                if (diff <= 8)
                    std::fprintf(stderr, "glm mvn check: DIFFERENT - job %d of %d (type %d, %d x %d), column %d of %d\n", i,
                                 n, J.type, J.n_out, J.n_in, c, T);
            }
        }
    }
    if ((++checked & 63) == 1)
        std::fprintf(stderr, "glm mvn check: %llu calls checked, %llu columns, %llu differ\n", checked, cols, diff);
    return true;
}

bool Glm5Model::verify_part_glm(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    FastState* F = fast_;
    auto* V = (VerifyBuf*) vb_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int T = V->T, TM = V->TM;
    const size_t E = (size_t) g.n_embd, HCE = (size_t) g.hc * E, q8e = (E / 32) * kQ8;
    const int DI = g.d_inner(), HDk = g.kda_head_dim, KI = (int) V->glm_ki;
    std::vector<float*> Rc((size_t) T), Ro((size_t) T);
    for (int t = 0; t < T; ++t) {
        Rc[(size_t) t] = V->R + (size_t) t * 2 * HCE;
        Ro[(size_t) t] = Rc[(size_t) t] + HCE;
    }
    V->glm_p0 = p0;
    for (int t = 0; t < T; ++t) V->glm_toks[t] = toks[(size_t) t];
    if (q35_mtp_on() && !q35_mtp_pend_commit(toks[0], err)) return false;   // (the drafter: the last position's row)
    // the checks' copy of the KDA states before the window
    static const bool chk_pre = glm_env_int("STRATA_GLM_WINDOW_CHECK") != 0 || glm_env_int("STRATA_GLM_REWIND_CHECK") != 0;
    V->chk_pre_ok = false;
    if (chk_pre && V->glm_rec > 0) {
        if (V->chk_pre == nullptr &&
            cudaMalloc((void**) &V->chk_pre, (size_t) V->glm_rec * V->glm_run * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            V->chk_pre = nullptr;
        }
        if (V->chk_pre != nullptr) {
            for (int il = l0_; il < l1_; ++il)
                if (V->glm_li[(size_t) il] >= 0) kda_copy_layer(il, V->glm_li[(size_t) il], false, V->chk_pre);
            V->chk_pre_ok = true;
        }
    }
    const auto hc_read = [&](int il, int t, const float* block_out, bool attn, cudaStream_t hs) {
        const auto& Ly = F->L[(size_t) il];
        gf::HcArgs h;
        h.block_out = block_out;
        h.R_old = Rc[(size_t) t];
        h.R_new = Ro[(size_t) t];
        h.post_in = V->post + (size_t) t * 8;
        h.comb_in = V->comb + (size_t) t * 16;
        h.pre = V->pre + (size_t) t * 8;
        h.post = V->post + (size_t) t * 8;
        h.comb = V->comb + (size_t) t * 16;
        h.w_fn = attn ? Ly.hc_attn_fn : Ly.hc_ffn_fn;
        h.w_fn_q8 = attn ? Ly.hc_attn_fn8 : Ly.hc_ffn_fn8;
        h.w_scale = attn ? Ly.hc_attn_scale : Ly.hc_ffn_scale;
        h.w_base = attn ? Ly.hc_attn_base : Ly.hc_ffn_base;
        h.norm_w = attn ? Ly.attn_norm : Ly.ffn_norm;
        h.norm_eps = g.norm_eps;
        h.hc_eps = g.hc_eps;
        h.iters = g.sinkhorn_iters;
        h.n_embd = g.n_embd;
        h.x = V->x + (size_t) t * E;
        h.xq = (uint8_t*) V->xq + (size_t) t * q8e;
        h.part = V->hpart + (size_t) t * V->hpart_n;
        h.counter = V->hcnt + (size_t) t * 16;
        if (attn && block_out != nullptr && V->hc_cpu[t]) {   // the column's last MoE answer, added here
            h.cpu_seq = V->md[(size_t) t].cpu_seq;
            h.cpu_ans = V->md[(size_t) t].cpu_ans;
            V->hc_cpu[t] = false;
        }
        gf::hc(h, hs);
        if (block_out != nullptr) std::swap(Rc[(size_t) t], Ro[(size_t) t]);
        if (attn && V->bg_after[t]) {
            V->bg_after[t] = false;
            F->bg_drain(hs, F->bg_pace);
        }
    };
    // the pipelined window (verify's choice, V->pipe_now; not with PROF - its marks are one stream's), as verify_part_v41:
    // the columns in groups on their own streams.  A group's attention of a layer runs after the group before's (the KDA
    // recurrence carries its state column to column; the DSA rows, pools and the indexer cache are written in position
    // order), and group 0's after the last group's of the layer before (the attention's scratch - F->conv / g1 / g2,
    // mla()'s q_abs - is one buffer for all layers).  The routes go in column order: a group's after the group before's,
    // group 0's after the last group's of the layer before.  The host computes one group's RAM-tier experts while the
    // device runs the next group's attention.  Every column's sums are those of the batched window (the column-batched
    // GEMVs, mla_cols and the experts' launches sum a column as one column alone): the same tokens.
    // STRATA_GLM_WINDOW_PIPE=0 (verify): the batched window, one stream, as before
    const bool pipe = V->pipe_now && V->pipe && T > 1 && !F->prof_on;
    static const int grp_env = [] {
        const char* v = getenv("STRATA_GLM_WINDOW_GROUP");
        return v != nullptr ? std::max(1, std::atoi(v)) : 0;
    }();
    int grp = !pipe ? T : grp_env > 0 ? std::min(grp_env, T) : (T + 1) / 2;
    while ((T + grp - 1) / grp > 1 + V->n_scr) ++grp;
    const int n_grp = (T + grp - 1) / grp;
    const bool set_col = !pipe || T <= 1 + V->n_scr;   // (a scratch set a column: the column-batched experts)
    for (int t = 0; t < T; ++t) V->md[(size_t) t].scratch = V->scr_set[set_col ? std::min(t, V->n_scr) : t / grp];
    const auto st_of = [&](int t) { return pipe ? V->st[t / grp] : s; };
    const bool prof = F->prof_on;
    static std::vector<std::string> names;
    if (prof && names.empty())
        for (int n = 1; n <= kVerifyMax; ++n)
            for (const char* ph : {"hc_attn", "attn", "hc_ffn", "moe", "head"}) names.push_back("v" + std::to_string(n) + "_" + ph);
    const auto mark = [&](int ph) { if (prof) F->mark(names[(size_t) (T - 1) * 5 + ph].c_str()); };
    if (prof) F->mark("v_start");
    for (int t = 0; t < kVerifyMax; ++t) V->hc_cpu[t] = V->bg_after[t] = false;
    const float prescale = 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads));
    int n_sels[kVerifyMax];
    // layer il's attention (KDA or MLA + DSA) for columns c0 .. c0 + nc - 1 on stream cs, into V->mixer
    const auto attn = [&](int il, int c0, int nc, cudaStream_t cs) -> bool {
        const auto& Ly = F->L[(size_t) il];
        const uint8_t* xq0 = (const uint8_t*) V->xq + (size_t) c0 * q8e;
        const float* x0 = V->x + (size_t) c0 * E;
        if (Ly.recr) {
            // ---- KDA: the projections over the columns (into the replay inputs), then column after column the token
            //      path's conv + recurrence on the live state; the state after column 0 kept
            const int li = V->glm_li[(size_t) il];
            float* kin = V->glm_kin + (size_t) li * TM * V->glm_ki;
            float* kin0 = kin + (size_t) c0 * KI;
            const auto bq = [&](const uint16_t* w16, const void* w8, int off, int n_out) {
                return w8 != nullptr ? gf::MvJob{w8, xq0, x0, kin0 + off, nullptr, 1.0f, 8, (int) E, n_out, 0, KI}
                                     : gf::MvJob{w16, nullptr, x0, kin0 + off, nullptr, 1.0f, gf::kTypeBF16, (int) E, n_out, 0, KI};
            };
            gf::MvJob j[6];
            j[0] = {Ly.q.q, xq0, x0, kin0, nullptr, 1.0f, Ly.q.type, (int) E, DI, 0, KI};
            j[1] = {Ly.k.q, xq0, x0, kin0 + DI, nullptr, 1.0f, Ly.k.type, (int) E, DI, 0, KI};
            j[2] = {Ly.v.q, xq0, x0, kin0 + 2 * DI, nullptr, 1.0f, Ly.v.type, (int) E, DI, 0, KI};
            j[3] = bq(Ly.f_a, Ly.f_a8, 3 * DI, HDk);
            j[4] = bq(Ly.g_a, Ly.g_a8, 3 * DI + HDk, HDk);
            j[5] = bq(Ly.beta, Ly.beta8, 3 * DI + 2 * HDk, g.n_head);
            if (!glm_mvn(j, 6, nc, cs)) { err = "glm verify: kda projections"; return false; }
            for (int t = c0; t < c0 + nc; ++t) {
                float* in = kin + (size_t) t * KI;
                gf::KdaPrepArgs k;
                for (int i = 0; i < 3; ++i) {
                    k.proj[i] = in + (size_t) i * DI;
                    k.conv_w[i] = Ly.conv[i];
                    k.out[i] = F->conv[i];
                }
                k.conv_state = state_ + kda_conv_[(size_t) il];
                k.fa = in + 3 * DI;
                k.ga = in + 3 * DI + HDk;
                k.f_b = Ly.f_b;
                k.g_b = Ly.g_b;
                k.f_b_q8 = Ly.f_b8;
                k.g_b_q8 = Ly.g_b8;
                k.dt_bias = Ly.dt_bias;
                k.ssm_a = Ly.ssm_a;
                k.lower_bound = g.kda_lb;
                k.g1 = F->g1;
                k.g2 = F->g2;
                k.n_head = g.n_head;
                k.head_dim = HDk;
                k.d_conv = g.d_conv;
                gf::kda_prep(k, cs);
                float* const live = state_ + kda_S_[(size_t) il];
                float* const bak = kda_bak_ + (size_t) li * V->glm_run;   // (S, then the conv rows)
                // (out of place: column 0 live -> bak, column 1 bak -> live, the rest in place)
                const bool oop = glm_kda_oop() && T > 1 && t < 2;
                gf::kda_rec(F->conv[0], F->conv[1], F->conv[2], F->g1, in + 3 * DI + 2 * HDk, oop && t == 0 ? bak : live,
                            F->g2, Ly.ssm_norm, g.norm_eps, g.n_head, HDk, (uint8_t*) V->glm_gq + (size_t) t * V->glm_gq_b, cs,
                            oop ? (t == 0 ? live : bak) : nullptr);
                if (t == 0) {   // (column 0 is always kept: the rewind starts here)
                    if (oop) {
                        const size_t sn = (size_t) DI * HDk;
                        cudaMemcpyAsync(bak + sn, live + sn, (V->glm_run - sn) * sizeof(float), cudaMemcpyDeviceToDevice, cs);
                    } else {
                        kda_copy_layer(il, li, false);   // (column 0 runs on the window's own stream: group 0's is F->cs)
                    }
                }
            }
            gf::MvJob o = {Ly.out.q, (uint8_t*) V->glm_gq + (size_t) c0 * V->glm_gq_b, nullptr, V->mixer + (size_t) c0 * E,
                           nullptr, 1.0f, Ly.out.type, DI, (int) E};
            if (!glm_mvn(&o, 1, nc, cs)) { err = "glm verify: kda output"; return false; }
            return true;
        }
        // ---- MLA + DSA: the projections over the columns, the rows in position order (latent, indexer key / gate,
        //      a completed pool's key), q_b, then a column at a time the pool scores, the selection, the attention
        gf::MvJob j[5];
        j[0] = {Ly.q_a.q, xq0, x0, V->qr_raw + (size_t) c0 * g.q_lora, nullptr, 1.0f, Ly.q_a.type, (int) E, g.q_lora};
        j[1] = {Ly.kv_a.q, xq0, x0, V->glm_kv + (size_t) c0 * g.kv_lora, nullptr, 1.0f, Ly.kv_a.type, (int) E, g.kv_lora};
        float* ik0 = V->glm_ik + (size_t) c0 * g.idx_key;
        float* ig0 = V->glm_ig + (size_t) c0 * g.idx_key;
        j[2] = Ly.idx_k8 != nullptr ? gf::MvJob{Ly.idx_k8, xq0, x0, ik0, nullptr, 1.0f, 8, (int) E, g.idx_key}
                                    : gf::MvJob{Ly.idx_k, nullptr, x0, ik0, nullptr, 1.0f, gf::kTypeBF16, (int) E, g.idx_key};
        j[3] = Ly.idx_gate8 != nullptr ? gf::MvJob{Ly.idx_gate8, xq0, x0, ig0, nullptr, 1.0f, 8, (int) E, g.idx_key}
                                       : gf::MvJob{Ly.idx_gate, nullptr, x0, ig0, nullptr, 1.0f, gf::kTypeBF16, (int) E, g.idx_key};
        j[4] = {Ly.idx_proj, nullptr, x0, V->iw + (size_t) c0 * g.idx_heads, nullptr, prescale, gf::kTypeBF16, (int) E,
                g.idx_heads};
        if (!glm_mvn(j, 5, nc, cs)) { err = "glm verify: dsa projections"; return false; }
        for (int t = c0; t < c0 + nc; ++t) {
            gf::DsaPrepArgs d;
            d.qr_raw = V->qr_raw + (size_t) t * g.q_lora;
            d.q_a_norm = Ly.q_a_norm;
            d.qr = V->qr + (size_t) t * g.q_lora;
            d.qr_q = (uint8_t*) V->qr_q + (size_t) t * (g.q_lora / 32) * kQ8;
            d.q_lora = g.q_lora;
            d.kv_raw = V->glm_kv + (size_t) t * g.kv_lora;
            d.kv_norm = Ly.kv_a_norm;
            d.lat = (uint16_t*) (state_ + dsa_lat_[(size_t) il]);
            d.kv_lora = g.kv_lora;
            d.lat_q8 = lat_q8_;
            d.ik_raw = V->glm_ik + (size_t) t * g.idx_key;
            d.k_norm_w = Ly.k_norm_w;
            d.k_norm_b = Ly.k_norm_b;
            d.ik_cache = state_ + dsa_ik_[(size_t) il];
            d.ig_raw = V->glm_ig + (size_t) t * g.idx_key;
            d.ig_cache = state_ + dsa_ig_[(size_t) il];
            d.ape = Ly.ape;
            d.pooled = state_ + dsa_pool_[(size_t) il];
            d.idx_key = g.idx_key;
            d.kpool = g.idx_kpool;
            d.ring = ik_ring_;
            d.p = (int) (p0 + t);
            d.eps = g.norm_eps;
            gf::dsa_prep(d, cs);
        }
        const int IQ = g.idx_heads * g.idx_key;
        const uint8_t* qrq0 = (const uint8_t*) V->qr_q + (size_t) c0 * (g.q_lora / 32) * kQ8;
        const float* qr0 = V->qr + (size_t) c0 * g.q_lora;
        gf::MvJob j2[2];
        j2[0] = {Ly.q_b.q, qrq0, qr0, V->glm_q + (size_t) c0 * g.n_head * g.qk_nope, nullptr, 1.0f, Ly.q_b.type, g.q_lora,
                 g.n_head * g.qk_nope};
        j2[1] = Ly.idx_q_b8 != nullptr
                    ? gf::MvJob{Ly.idx_q_b8, qrq0, qr0, V->iq + (size_t) c0 * IQ, nullptr, 1.0f, 8, g.q_lora, IQ}
                    : gf::MvJob{Ly.idx_q_b, nullptr, qr0, V->iq + (size_t) c0 * IQ, nullptr, 1.0f, gf::kTypeBF16, g.q_lora, IQ};
        if (!glm_mvn(j2, 2, nc, cs)) { err = "glm verify: dsa q"; return false; }
        // STRATA_GLM_MLA_COLS (default 1): the absorbed k_b / v_b GEMVs of the columns in one launch each
        // (gf::mla_cols: each weight read once, every column's sums mla()'s); 0: mla() a column
        static const bool mla_cols_on = [] {
            const char* v = getenv("STRATA_GLM_MLA_COLS");
            return v == nullptr || std::atoi(v) != 0;
        }();
        for (int t = c0; t < c0 + nc; ++t) {
            const int64_t p = p0 + t;
            const int pool_done = (int) ((p + 1) / g.idx_kpool);
            float* sc = V->glm_score + (size_t) t * V->glm_score_n;
            int* cells = V->glm_cells + (size_t) t * V->glm_nsel;
            if (pool_done > 0)
                gf::dsa_score(V->iq + (size_t) t * IQ, state_ + dsa_pool_[(size_t) il], V->iw + (size_t) t * g.idx_heads,
                              g.idx_key, g.idx_heads, pool_done, sc, cs);
            const int top_pools = std::min(g.top_pools_max(), pool_done);
            const int n_sel = g.idx_kpool * top_pools + (g.idx_select_tail ? g.idx_kpool - 1 : 0);
            n_sels[t] = n_sel;
            gf::dsa_select(sc, pool_done, g.idx_kpool, top_pools, n_sel, (int) p, cells, cs);
        }
        // (mla_cols takes 2..8 columns; a group of one: mla())
        const bool batched = mla_cols_on && V->glm_aq_b % kQ8 == 0 &&
                             gf::mla_cols(nc, V->glm_q + (size_t) c0 * g.n_head * g.qk_nope, (size_t) g.n_head * g.qk_nope,
                                          Ly.k_b, Ly.v_b, (const uint16_t*) (state_ + dsa_lat_[(size_t) il]),
                                          V->glm_cells + (size_t) c0 * V->glm_nsel, (size_t) V->glm_nsel, n_sels + c0,
                                          g.n_head, g.qk_nope, g.kv_lora, g.v_head,
                                          (uint8_t*) V->glm_aq + (size_t) c0 * V->glm_aq_b, V->glm_aq_b / kQ8, cs, lat_q8_,
                                          Ly.k_b8, Ly.v_b8);
        for (int t = c0; t < c0 + nc && !batched; ++t)
            gf::mla(V->glm_q + (size_t) t * g.n_head * g.qk_nope, Ly.k_b, Ly.v_b,
                    (const uint16_t*) (state_ + dsa_lat_[(size_t) il]), V->glm_cells + (size_t) t * V->glm_nsel,
                    n_sels[t], g.n_head, g.qk_nope, g.kv_lora, g.v_head, (uint8_t*) V->glm_aq + (size_t) t * V->glm_aq_b,
                    cs, lat_q8_, Ly.k_b8, Ly.v_b8);
        gf::MvJob o = {Ly.out.q, (uint8_t*) V->glm_aq + (size_t) c0 * V->glm_aq_b, nullptr, V->mixer + (size_t) c0 * E,
                       nullptr, 1.0f, Ly.out.type, g.n_head * g.v_head, (int) E};
        if (!glm_mvn(&o, 1, nc, cs)) { err = "glm verify: dsa output"; return false; }
        return true;
    };
    // layer il's dense FFN (the layers before the MoE ones) for columns c0 .. c0 + nc - 1 on stream cs, into V->ffn
    const auto dense_ffn = [&](int il, int c0, int nc, cudaStream_t cs) -> bool {
        const auto& Ly = F->L[(size_t) il];
        const uint8_t* xq0 = (const uint8_t*) V->xq + (size_t) c0 * q8e;
        const float* x0 = V->x + (size_t) c0 * E;
        const size_t hqb = (size_t) (g.n_ff_dense / 32) * kQ8;
        gf::MvJob jd[2];
        jd[0] = {Ly.ffn_gate.q, xq0, x0, V->glm_dg + (size_t) c0 * g.n_ff_dense, nullptr, 1.0f, Ly.ffn_gate.type, (int) E,
                 g.n_ff_dense};
        jd[1] = {Ly.ffn_up.q, xq0, x0, V->glm_du + (size_t) c0 * g.n_ff_dense, nullptr, 1.0f, Ly.ffn_up.type, (int) E,
                 g.n_ff_dense};
        if (!glm_mvn(jd, 2, nc, cs)) { err = "glm verify: dense ffn"; return false; }
        for (int t = c0; t < c0 + nc; ++t)
            gf::swiglu_q8(V->glm_dg + (size_t) t * g.n_ff_dense, V->glm_du + (size_t) t * g.n_ff_dense, g.swiglu_shexp,
                          g.n_ff_dense, (uint8_t*) V->glm_dhq + (size_t) t * hqb, cs);
        gf::MvJob dn = {Ly.ffn_down.q, (uint8_t*) V->glm_dhq + (size_t) c0 * hqb, nullptr, V->ffn + (size_t) c0 * E, nullptr,
                        1.0f, Ly.ffn_down.type, g.n_ff_dense, (int) E};
        if (!glm_mvn(&dn, 1, nc, cs)) { err = "glm verify: dense ffn down"; return false; }
        return true;
    };
    if (pipe) {
        cudaEventRecord(V->ev_start, s);
        for (int gi = 1; gi < n_grp; ++gi) cudaStreamWaitEvent(V->st[gi], V->ev_start, 0);
        for (int il = l0_; il < l1_; ++il) {
            const bool moe = F->L[(size_t) il].moe;
            for (int gi = 0; gi < n_grp; ++gi) {
                const int c0 = gi * grp, nc = std::min(grp, T - c0);
                cudaStream_t st = V->st[gi];
                if (gi > 0) cudaStreamWaitEvent(st, V->ev_attn[gi - 1], 0);
                else if (il > l0_) cudaStreamWaitEvent(st, V->ev_attn[n_grp - 1], 0);
                for (int t = c0; t < c0 + nc; ++t) hc_read(il, t, il != l0_ ? V->ffn + (size_t) t * E : nullptr, true, st);
                if (!attn(il, c0, nc, st)) return false;
                cudaEventRecord(V->ev_attn[gi], st);
                for (int t = c0; t < c0 + nc; ++t) hc_read(il, t, V->mixer + (size_t) t * E, false, st);
                if (!moe) {
                    if (!dense_ffn(il, c0, nc, st)) return false;
                    continue;
                }
                cudaEvent_t after = gi > 0 ? V->ev_route[gi - 1] : il > l0_ ? V->ev_route[n_grp - 1] : nullptr;
                if (!verify_moe(il, c0, nc, toks, st, after, V->ev_route[gi], err)) return false;
            }
        }
    } else {
        for (int il = l0_; il < l1_; ++il) {
            const auto& Ly = F->L[(size_t) il];
            for (int t = 0; t < T; ++t) hc_read(il, t, il != l0_ ? V->ffn + (size_t) t * E : nullptr, true, s);
            mark(0);
            if (!attn(il, 0, T, s)) return false;
            mark(1);
            for (int t = 0; t < T; ++t) hc_read(il, t, V->mixer + (size_t) t * E, false, s);
            mark(2);
            if (!Ly.moe) {
                if (!dense_ffn(il, 0, T, s)) return false;
            } else if (!verify_moe(il, 0, T, toks, s, nullptr, nullptr, err)) {
                return false;
            }
            mark(3);
        }
    }
    for (int t = 0; t < T; ++t) {   // (verify_moe leaves no answer past the last layer; the check is for safety)
        if (V->hc_cpu[t]) {
            gf::moe_cpu_wait(V->md[(size_t) t], g.n_embd, V->ffn + (size_t) t * E, st_of(t));
            V->hc_cpu[t] = false;
        }
        if (V->bg_after[t]) {
            V->bg_after[t] = false;
            F->bg_drain(st_of(t), F->bg_pace);
        }
    }
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "glm verify: output_norm.weight"; return false; }
    for (int t = 0; t < T; ++t) {
        cudaStream_t st = st_of(t);
        gf::hc_post(V->ffn + (size_t) t * E, Rc[(size_t) t], V->post + (size_t) t * 8, V->comb + (size_t) t * 16, g.n_embd,
                    Ro[(size_t) t], st);
        gf::head_prep(Ro[(size_t) t], nw->second, g.norm_eps, g.n_embd, V->head_x + (size_t) t * E,
                      (uint8_t*) V->head_xq + (size_t) t * q8e, st);
        if (st != s && (t == T - 1 || st_of(t + 1) != st)) {   // (a group's last column: the head waits for it)
            cudaEventRecord(V->ev_fin[t / grp], st);
            cudaStreamWaitEvent(s, V->ev_fin[t / grp], 0);
        }
    }
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, V->head_xq, V->head_x, V->logits, nullptr, 1.0f, ow.type, g.n_embd, g.n_vocab};
    if (!glm_mvn(&o, 1, T, s)) { err = "glm verify: output head (type " + std::to_string(ow.type) + ")"; return false; }
    if (F->zero_copy) {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok_hd + t, s);
    } else {
        for (int t = 0; t < T; ++t) gf::argmax(V->logits + (size_t) t * g.n_vocab, g.n_vocab, V->tok + t, s);
        cudaMemcpyAsync(V->tok_h, V->tok, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost, s);
    }
    mark(4);
    cudaEventRecord(V->done, s);
    return true;
}

namespace {
// a KDA layer's columns c0 .. c1 - 1 replayed from the window's saved inputs onto the state at S (S, then the conv rows)
void glm_kda_replay(const Glm5Geometry& g, const float* kin, int KI, int c0, int c1, float* S,
                    const float* const conv_w[3], const uint16_t* f_b, const uint16_t* g_b, const void* f_b8,
                    const void* g_b8, const float* dt_bias, const float* ssm_a, const float* ssm_norm, float* const conv[3],
                    float* g1, float* g2, void* gq, cudaStream_t s, const float* S_in = nullptr) {
    // (S_in: column c0 reads its state from there - out of place, kda_rec's state_in - the conv rows are S's own)
    const int DI = g.d_inner(), HDk = g.kda_head_dim;
    for (int t = c0; t < c1; ++t) {
        const float* in = kin + (size_t) t * KI;
        gf::KdaPrepArgs k;
        for (int i = 0; i < 3; ++i) {
            k.proj[i] = in + (size_t) i * DI;
            k.conv_w[i] = conv_w[i];
            k.out[i] = conv[i];
        }
        k.conv_state = S + (size_t) DI * HDk;
        k.fa = in + 3 * DI;
        k.ga = in + 3 * DI + HDk;
        k.f_b = f_b;
        k.g_b = g_b;
        k.f_b_q8 = f_b8;
        k.g_b_q8 = g_b8;
        k.dt_bias = dt_bias;
        k.ssm_a = ssm_a;
        k.lower_bound = g.kda_lb;
        k.g1 = g1;
        k.g2 = g2;
        k.n_head = g.n_head;
        k.head_dim = HDk;
        k.d_conv = g.d_conv;
        gf::kda_prep(k, s);
        gf::kda_rec(conv[0], conv[1], conv[2], g1, in + 3 * DI + 2 * HDk, S, g2, ssm_norm, g.norm_eps, g.n_head, HDk, gq, s,
                    t == c0 ? S_in : nullptr);
    }
}
}  // namespace

// the window's tail dropped (positions >= pos): the drafter's rows of the kept columns; every KDA layer back to its
// state after column 0, then columns 1 .. kept - 1 replayed (the DSA caches need nothing: a row past pos is rewritten
// before anything reads it, and a pool a dropped column completed is recomputed when its last position runs again)
void Glm5Model::verify_rewind_glm(int64_t pos) {
    auto* V = (VerifyBuf*) vb_;
    FastState* F = fast_;
    if (V == nullptr || F == nullptr || V->glm_p0 < 0) return;
    const int64_t p0 = V->glm_p0;
    const int kept = (int) (pos - p0), T = V->T, TM = V->TM;
    V->glm_p0 = -1;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const size_t E = (size_t) g.n_embd;
    if (q35_mtp_on() && kept >= 1) {
        std::string err;
        if (kept >= 2 && !q35_mtp_rows(p0, kept - 1, V->head_x, E, V->glm_toks + 1, err))
            std::fprintf(stderr, "glm mtp: the window's rows: %s\n", err.c_str());
        q35_mtp_pend_set(p0 + kept - 1, V->head_x + (size_t) (kept - 1) * E);
    }
    if (kept >= T || kept < 1) return;   // (every column kept: the states are after the window already)
    const int KI = (int) V->glm_ki;
    for (int il = l0_; il < l1_; ++il) {
        const int li = V->glm_li[(size_t) il];
        if (li < 0) continue;
        const auto& Ly = F->L[(size_t) il];
        // (out of place: only the conv rows back, then the first replayed column reads S from kda_bak_)
        const bool oop = glm_kda_oop() && kept > 1;
        float* const live = state_ + kda_S_[(size_t) il];
        float* const bak = kda_bak_ + (size_t) li * V->glm_run;
        if (oop) {
            const size_t sn = (size_t) g.d_inner() * g.kda_head_dim;
            cudaMemcpyAsync(live + sn, bak + sn, (V->glm_run - sn) * sizeof(float), cudaMemcpyDeviceToDevice, s);
        } else {
            kda_copy_layer(il, li, true);
        }
        if (kept > 1)
            glm_kda_replay(g, V->glm_kin + (size_t) li * TM * V->glm_ki, KI, 1, kept, live, Ly.conv,
                           Ly.f_b, Ly.g_b, Ly.f_b8, Ly.g_b8, Ly.dt_bias, Ly.ssm_a, Ly.ssm_norm, F->conv, F->g1, F->g2,
                           V->glm_gq, s, oop ? bak : nullptr);
    }
    // STRATA_GLM_REWIND_CHECK=1: the state before the window replayed through columns 0 .. kept - 1 (scratch) against the
    // live state, bit by bit - the kept count, the rows and the layers the rewind used
    static const bool rchk = glm_env_int("STRATA_GLM_REWIND_CHECK") != 0;
    if (!rchk || !V->chk_pre_ok) return;
    const size_t run = V->glm_run;
    if (V->chk_ref == nullptr && cudaMalloc((void**) &V->chk_ref, run * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        V->chk_ref = nullptr;
        return;
    }
    static unsigned long long n_chk = 0, n_layers = 0, n_diff = 0, by_kept[Glm5Model::kVerifyMax + 1] = {};
    std::vector<float> a(run), b(run);
    int bad = 0;
    for (int il = l0_; il < l1_; ++il) {
        const int li = V->glm_li[(size_t) il];
        if (li < 0) continue;
        const auto& Ly = F->L[(size_t) il];
        cudaMemcpyAsync(V->chk_ref, V->chk_pre + (size_t) li * run, run * sizeof(float), cudaMemcpyDeviceToDevice, s);
        glm_kda_replay(g, V->glm_kin + (size_t) li * TM * V->glm_ki, KI, 0, kept, V->chk_ref, Ly.conv, Ly.f_b, Ly.g_b,
                       Ly.f_b8, Ly.g_b8, Ly.dt_bias, Ly.ssm_a, Ly.ssm_norm, F->conv, F->g1, F->g2, V->glm_gq, s);
        cudaMemcpyAsync(a.data(), V->chk_ref, run * sizeof(float), cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(b.data(), state_ + kda_S_[(size_t) il], run * sizeof(float), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        ++n_layers;
        if (std::memcmp(a.data(), b.data(), run * sizeof(float)) != 0) {
            ++n_diff;
            ++bad;
        }
    }
    ++n_chk;
    ++by_kept[kept];
    std::fprintf(stderr, "glm rewind check: %llu rewinds (kept 1..7: %llu %llu %llu %llu %llu %llu %llu), %llu layer "
                             "states compared, %llu differ%s\n", n_chk, by_kept[1], by_kept[2], by_kept[3], by_kept[4],
                     by_kept[5], by_kept[6], by_kept[7], n_layers, n_diff, bad > 0 ? " (this one)" : "");
}

// STRATA_GLM_WINDOW_CHECK=1: after each window, the token path from the state before it on column 0's token - its
// logits against the window's column 0 and its KDA states against the window's state after column 0, bit by bit; =2:
// every column's token (the logits of each column, and the states after the window).  Then the window's state again.
bool Glm5Model::glm_window_check(const std::vector<int32_t>& toks, int64_t p0, std::string& err) {
    static const int mode = glm_env_int("STRATA_GLM_WINDOW_CHECK");
    auto* V = (VerifyBuf*) vb_;
    if (mode <= 0 || V == nullptr || !V->chk_pre_ok) return true;
    const Glm5Geometry& g = g_;
    FastState* F = fast_;
    cudaStream_t s = F->cs;
    const int T = V->T, n = mode >= 2 ? T : 1;
    const size_t run = V->glm_run, NV = (size_t) g.n_vocab;
    if (V->chk_post == nullptr &&
        cudaMalloc((void**) &V->chk_post, (size_t) V->glm_rec * run * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        V->chk_post = nullptr;
        return true;
    }
    std::vector<float> wl((size_t) n * NV), tl(NV);
    cudaMemcpyAsync(wl.data(), V->logits, wl.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
    std::vector<int> wtok(V->tok_h, V->tok_h + T);
    for (int il = l0_; il < l1_; ++il)
        if (V->glm_li[(size_t) il] >= 0) kda_copy_layer(il, V->glm_li[(size_t) il], false, V->chk_post);
    for (int il = l0_; il < l1_; ++il)
        if (V->glm_li[(size_t) il] >= 0) kda_copy_layer(il, V->glm_li[(size_t) il], true, V->chk_pre);
    const int64_t pend = q35_pend_pos_, done = q35_row_done_, pos_after = pos_;
    const int last = last_tok_;
    q35_pend_pos_ = -1;
    pos_ = p0;
    static unsigned long long n_win = 0, n_cols = 0, n_ldiff = 0, n_tdiff = 0, n_sdiff = 0, n_states = 0;
    int bad = 0;
    const auto cmp_states = [&](float* ref) {
        std::vector<float> a(run), b(run);
        for (int il = l0_; il < l1_; ++il) {
            const int li = V->glm_li[(size_t) il];
            if (li < 0) continue;
            cudaMemcpyAsync(a.data(), state_ + kda_S_[(size_t) il], run * sizeof(float), cudaMemcpyDeviceToHost, s);
            cudaMemcpyAsync(b.data(), ref + (size_t) li * run, run * sizeof(float), cudaMemcpyDeviceToHost, s);
            cudaStreamSynchronize(s);
            ++n_states;
            if (std::memcmp(a.data(), b.data(), run * sizeof(float)) != 0) {
                ++n_sdiff;
                ++bad;
            }
        }
    };
    // the DSA rows the window wrote (latent, indexer key / gate, the pools it closed), to compare with the re-run's
    const auto dsa_rows = [&](std::vector<uint8_t>& out) {
        out.clear();
        cudaStreamSynchronize(s);
        const size_t lat_b = lat_q8_ ? (size_t) gf::lat8_rec_bytes(g.kv_lora) : (size_t) g.kv_lora * 2;
        const size_t kb = (size_t) g.idx_key * sizeof(float);
        for (int il = l0_; il < l1_; ++il) {
            if (V->glm_li[(size_t) il] >= 0) continue;
            for (int t = 0; t < n; ++t) {
                const int64_t p = p0 + t;
                const size_t o = out.size();
                out.resize(o + lat_b + 2 * kb + ((p + 1) % g.idx_kpool == 0 ? kb : 0));
                cudaMemcpy(out.data() + o, (const uint8_t*) (state_ + dsa_lat_[(size_t) il]) + (size_t) p * lat_b, lat_b,
                           cudaMemcpyDeviceToHost);
                cudaMemcpy(out.data() + o + lat_b, state_ + dsa_ik_[(size_t) il] + (size_t) g.idx_key * (p % ik_ring_), kb,
                           cudaMemcpyDeviceToHost);
                cudaMemcpy(out.data() + o + lat_b + kb, state_ + dsa_ig_[(size_t) il] + (size_t) g.idx_key * (p % ik_ring_), kb,
                           cudaMemcpyDeviceToHost);
                if ((p + 1) % g.idx_kpool == 0)
                    cudaMemcpy(out.data() + o + lat_b + 2 * kb,
                               state_ + dsa_pool_[(size_t) il] + (size_t) g.idx_key * ((p + 1) / g.idx_kpool - 1), kb,
                               cudaMemcpyDeviceToHost);
            }
        }
    };
    std::vector<uint8_t> rows_w, rows_t;
    dsa_rows(rows_w);
    static unsigned long long n_rdiff = 0;
    for (int t = 0; t < n; ++t) {
        if (!fast_token(toks[(size_t) t], err)) return false;
        cudaMemcpy(tl.data(), sc_ + sc_logits, NV * sizeof(float), cudaMemcpyDeviceToHost);
        ++n_cols;
        if (std::memcmp(tl.data(), wl.data() + (size_t) t * NV, NV * sizeof(float)) != 0) {
            ++n_ldiff;
            ++bad;
            if (n_ldiff <= 8) {
                double md = 0.0;
                for (size_t i = 0; i < NV; ++i) md = std::max(md, (double) std::fabs(tl[i] - wl[(size_t) t * NV + i]));
                std::fprintf(stderr, "glm window check: column %d of %d at position %lld: logits DIFFER (max |d| %.3g)%s\n",
                             t, T, (long long) (p0 + t), md, last_tok_ != wtok[(size_t) t] ? ", argmax too" : "");
            }
        }
        if (last_tok_ != wtok[(size_t) t]) ++n_tdiff;
        if (t == 0) cmp_states(kda_bak_);
    }
    if (n == T) cmp_states(V->chk_post);
    dsa_rows(rows_t);
    if (rows_t != rows_w) {
        ++n_rdiff;
        ++bad;
    }
    for (int il = l0_; il < l1_; ++il)
        if (V->glm_li[(size_t) il] >= 0) kda_copy_layer(il, V->glm_li[(size_t) il], true, V->chk_post);
    cudaStreamSynchronize(s);
    pos_ = pos_after;
    q35_pend_pos_ = pend;
    q35_row_done_ = done;
    last_tok_ = last;
    ++n_win;
    static unsigned long long by_mod[4] = {}, by_w[Glm5Model::kVerifyMax + 1] = {};
    ++by_mod[p0 & 3];
    ++by_w[T];
    std::fprintf(stderr, "glm window check: %llu windows (p0 %% 4 = 0..3: %llu %llu %llu %llu; widths 2..6: %llu %llu %llu %llu "
                         "%llu), %llu columns re-run on the token path - logits differ in %llu (argmax in %llu), KDA states "
                         "compared %llu, differ %llu; DSA rows differ in %llu windows%s\n", n_win, by_mod[0], by_mod[1], by_mod[2], by_mod[3], by_w[2], by_w[3],
                 by_w[4], by_w[5], by_w[6], n_cols, n_ldiff, n_tdiff, n_states, n_sdiff, n_rdiff, bad > 0 ? " (this one)" : "");
    return true;
}

int Glm5Model::verify_argmax(int i) const {
    if (next_port_ != nullptr) return i >= 0 && (size_t) i < win_tok_.size() ? win_tok_[(size_t) i] : -1;
    const auto* V = (const VerifyBuf*) verify_tail()->vb_;
    return V != nullptr && i >= 0 && i < V->T ? V->tok_h[i] : -1;
}

bool Glm5Model::verify_logits(int i, std::vector<float>& out, std::string& err) {
    if (next_port_ != nullptr) {
        const bool ok = next_port_->window_logits(i, out, err);
        cudaSetDevice(dev_);
        return ok;
    }
    const Glm5Model* tail = verify_tail();
    auto* V = (VerifyBuf*) tail->vb_;
    if (V == nullptr || i < 0 || i >= V->T) {
        err = "deepseek4 verify: no such column";
        return false;
    }
    cudaSetDevice(tail->dev_);
    out.resize((size_t) g_.n_vocab);
    const bool ok = cudaMemcpy(out.data(), V->logits + (size_t) i * g_.n_vocab, out.size() * sizeof(float),
                               cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaSetDevice(dev_);
    if (!ok) {
        err = "deepseek4 verify: logits copy";
        return false;
    }
    return true;
}

// the batched decode's row t after ink_batch_step (one part, no port): its argmax (re-picked when the bias set bans it), or
// a draw of its own sampler over its row alone - fast_sample's launch on that row (the token path's draw for it)
const float* Glm5Model::ink_batch_row(int t) const {
    const auto* V = (const VerifyBuf*) vb_;
    return V != nullptr && t >= 0 && t < V->T ? V->logits + (size_t) t * g_.n_vocab : nullptr;
}

int Glm5Model::ink_batch_pick(int t, strata::kernels::SamplerParams& sp, std::string& err) {
    auto* V = (VerifyBuf*) vb_;
    FastState* F = fast_;
    if (V == nullptr || F == nullptr || t < 0 || t >= V->T || t >= 32) {
        err = "inkling batch: no such row";
        return -1;
    }
    float* row = V->logits + (size_t) t * g_.n_vocab;
    if (sp.greedy) {
        const int tok = V->tok_h[t];
        return strata::kernels::bias_banned(tok) ? bias_repick(tok, row, sp, err) : tok;
    }
    int* pick = F->zero_copy ? V->tok_hd + 32 + t : V->tok + 32 + t;
    strata::kernels::sample_tokens(row, 1, (int) g_.n_vocab, nullptr, 0, sp, pick, F->cs);
    if (!F->zero_copy) cudaMemcpyAsync(V->tok_h + 32 + t, V->tok + 32 + t, sizeof(int), cudaMemcpyDeviceToHost, F->cs);
    if (!glmfast::cuda_ok(cudaStreamSynchronize(F->cs), "inkling batch sampler", err)) return -1;
    const int tok = V->tok_h[32 + t];
    if (!glmfast::token_ok(tok, g_.n_vocab, 0, err)) return -1;
    return tok;
}

int Glm5Model::verify_sample(int i, strata::kernels::SamplerParams& sp, std::string& err) {
    if (next_port_ != nullptr) {
        if (sp.greedy) return verify_argmax(i);
        const int tok = next_port_->window_sample(i, sp, err);
        cudaSetDevice(dev_);
        return tok;
    }
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    auto* V = (VerifyBuf*) tail->vb_;
    if (V == nullptr || i < 0 || i >= V->T) {
        err = "deepseek4 verify: no such column";
        return -1;
    }
    if (sp.greedy) {
        // the end-of-turn guard reads the sampler's row (end_guard_pick): the column's row there, as a sampled pick
        // leaves it - else the guard saw another position's logits and let the pick stand
        if (strata::kernels::bias_banned(V->tok_h[i]))   // (a window from before the bias set switched on)
            return bias_repick(V->tok_h[i], V->logits + (size_t) i * g_.n_vocab, sp, err);
        if (guard_ids_ != nullptr) {
            cudaSetDevice(tail->dev_);
            cudaMemcpyAsync(tail->sc_ + tail->sc_logits, V->logits + (size_t) i * g_.n_vocab,
                            (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToDevice, tail->fast_->cs);
            cudaStreamSynchronize(tail->fast_->cs);
            cudaSetDevice(dev_);
        }
        return V->tok_h[i];
    }
    // all columns at once (STRATA_GLM_SAMPLE_COLS=0: one column a call, the old way): one launch and one wait a window
    // instead of a copy, a launch and a wait per column
    static const bool cols = [] { const char* v = getenv("STRATA_GLM_SAMPLE_COLS"); return !(v && v[0] == '0'); }();
    if (cols && V->T <= 32) {
        if (i == 0) {
            V->samp_ok = false;
            cudaSetDevice(tail->dev_);
            FastState* TF = tail->fast_;
            // speculative sampling (spec_sampling_set, this part alone): the same draws, and each column's kept list (p)
            const bool dist = ss_on_ && ss_drafted_ && tail == this;
            ss_win_ok_ = false;
            int* picks = TF->zero_copy ? V->tok_hd + 32 : V->tok + 32;
            if (dist) {
                namespace kn = strata::kernels;
                kn::sample_tokens_dist(V->logits, V->T, (int) g_.n_vocab, sp, picks, ss_p_ids_d_, ss_p_p_d_, ss_p_n_d_, TF->cs);
                cudaMemcpyAsync(ss_p_n_h_, ss_p_n_d_, (size_t) V->T * sizeof(int), cudaMemcpyDeviceToHost, TF->cs);
                cudaMemcpyAsync(ss_p_ids_h_, ss_p_ids_d_, (size_t) V->T * kn::kDistMax * sizeof(int), cudaMemcpyDeviceToHost, TF->cs);
                cudaMemcpyAsync(ss_p_p_h_, ss_p_p_d_, (size_t) V->T * kn::kDistMax * sizeof(float), cudaMemcpyDeviceToHost, TF->cs);
            } else {
                strata::kernels::sample_tokens(V->logits, V->T, (int) g_.n_vocab, nullptr, 0, sp, picks, TF->cs);
            }
            if (!TF->zero_copy)
                cudaMemcpyAsync(V->tok_h + 32, V->tok + 32, (size_t) V->T * sizeof(int), cudaMemcpyDeviceToHost, TF->cs);
            const bool ok = glmfast::cuda_ok(cudaStreamSynchronize(TF->cs), "glm sampler (window)", err) &&
                            TF->route_ok(err) && (!g_.v41 || tail->dsv41_engram_ok(err));
            cudaSetDevice(dev_);
            if (!ok) return -1;
            V->samp_c0 = sp.counter;
            V->samp_gen = strata::kernels::bias_generation();
            V->samp_ok = true;
            ss_win_ok_ = dist;
            ss_win_c0_ = sp.counter;
            ss_win_gen_ = V->samp_gen;
        }
        if (V->samp_ok && sp.counter == V->samp_c0 + (uint64_t) i &&
            V->samp_gen == strata::kernels::bias_generation()) {   // (else: drawn before the bias set changed)
            // STRATA_GLM_SAMPLE_COLS_CHECK=1: each column drawn the old way as well (the same logits, the same counter)
            // and compared - a test, not for use (it is the old cost plus the new)
            static const bool chk = [] { const char* v = getenv("STRATA_GLM_SAMPLE_COLS_CHECK"); return v && v[0] == '1'; }();
            const int got = V->tok_h[32 + i];
            // the column's row where a sampled pick leaves it: the end-of-turn guard (end_guard_pick) reads it after
            // this pick (a copy on the stream, no wait)
            cudaSetDevice(tail->dev_);
            cudaMemcpyAsync(tail->sc_ + tail->sc_logits, V->logits + (size_t) i * g_.n_vocab,
                            (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToDevice, tail->fast_->cs);
            cudaSetDevice(dev_);
            if (chk) {
                cudaSetDevice(tail->dev_);
                const int ref = tail->fast_sample(sp, err);
                cudaSetDevice(dev_);
                static long long n_chk = 0, n_bad = 0;
                ++n_chk;
                if (ref != got) ++n_bad;
                if (ref != got || (n_chk & 255) == 0)
                    std::fprintf(stderr, "glm sample cols check: %lld columns, %lld differ%s\n", n_chk, n_bad,
                                 ref != got ? " (this one)" : "");
            }
            return got;
        }
    }
    cudaSetDevice(tail->dev_);
    cudaMemcpyAsync(tail->sc_ + tail->sc_logits, V->logits + (size_t) i * g_.n_vocab,
                    (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToDevice, tail->fast_->cs);
    const int tok = tail->fast_sample(sp, err);
    cudaSetDevice(dev_);
    return tok;
}


int Glm5Model::bias_repick(int tok, const float* row, strata::kernels::SamplerParams& sp, std::string& err) {
    if (!strata::kernels::bias_banned(tok)) return tok;
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    if (tail->fast_ == nullptr) return tok;   // (the reference path picks after the switch: never stale)
    cudaSetDevice(tail->dev_);
    if (row != nullptr && row != tail->sc_ + tail->sc_logits)
        cudaMemcpyAsync(tail->sc_ + tail->sc_logits, row, (size_t) g_.n_vocab * sizeof(float),
                        cudaMemcpyDeviceToDevice, tail->fast_->cs);
    const int t = tail->fast_sample(sp, err);   // sample_tokens applies the set (greedy: the masked argmax)
    cudaSetDevice(dev_);
    return t;
}

// ---------------------------------------------------------------- a later part's side of the window requests
// (qwen4exp's splits: part_port.hpp.)  The columns' rows from `in`, this part's layers (verify_part_q4x hands them on
// to the next part's port, the last part runs the head), then the last part's argmax per column.
bool Glm5Model::part_window(HopLink* in, const std::vector<int32_t>& toks, int64_t p0, int64_t pos, std::string& err) {
    auto* V = (VerifyBuf*) vb_;
    if (V == nullptr && !verify_alloc(err)) return false;
    V = (VerifyBuf*) vb_;
    const int T = (int) toks.size();
    if (!in->recv(HopLink::kWindow, V->R, (size_t) T * g_.hc * g_.n_embd * sizeof(float), fast_->cs, err)) return false;
    cudaSetDevice(dev_);
    pos_ = pos;
    V->T = T;
    return verify_part_q4x(toks, p0, err);
}

bool Glm5Model::part_window_wait(std::vector<int32_t>& argmax, std::string& err) {
    FastState* F = fast_;
    if (next_port_ != nullptr) return next_port_->window_wait(argmax, err) && F->route_ok(err);
    auto* V = (VerifyBuf*) vb_;
    cudaSetDevice(dev_);
    cudaError_t done;
    while ((done = cudaEventQuery(V->done)) == cudaErrorNotReady) {
        if (F->token_spin) glmfast::cpu_relax(); else std::this_thread::yield();
    }
    if (!glmfast::cuda_ok(done, "qwen4exp window completion", err) || !F->route_ok(err)) return false;
    argmax.assign(V->tok_h, V->tok_h + V->T);
    return true;
}

int Glm5Model::part_window_sample(int i, strata::kernels::SamplerParams& sp, std::string& err) {
    if (next_port_ != nullptr) return next_port_->window_sample(i, sp, err);
    auto* V = (VerifyBuf*) vb_;
    if (V == nullptr || i < 0 || i >= V->T) {
        err = "qwen4exp window: no such column";
        return -1;
    }
    if (sp.greedy) return V->tok_h[i];
    cudaSetDevice(dev_);
    cudaMemcpyAsync(sc_ + sc_logits, V->logits + (size_t) i * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float),
                    cudaMemcpyDeviceToDevice, fast_->cs);
    return fast_sample(sp, err);
}

bool Glm5Model::part_window_logits(int i, std::vector<float>& out, std::string& err) {
    if (next_port_ != nullptr) return next_port_->window_logits(i, out, err);
    auto* V = (VerifyBuf*) vb_;
    if (V == nullptr || i < 0 || i >= V->T) {
        err = "qwen4exp window: no such column";
        return false;
    }
    cudaSetDevice(dev_);
    out.resize((size_t) g_.n_vocab);
    if (cudaMemcpy(out.data(), V->logits + (size_t) i * g_.n_vocab, out.size() * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "qwen4exp window: logits copy";
        return false;
    }
    return true;
}

}  // namespace strata::core
