// src/core/ds32_mtp.cu - Xing4.1-Preview's own NextN block (blk.<n_layers> of its GGUF, deepseek32) as the drafter for the
// verify window (Glm5Model members), and that window (verify_part_ds32).  The block is one more DeepSeek V3.2 layer after
// the trunk - MLA + indexer, router, experts, shared expert - between the trunk's embedding table and head:
//   x = eh_proj [rms(embed(the next token)) * enorm | rms(h) * hnorm]     h: the trunk's normed output at the position, or
//                                                                        - chained - the block's own normed output
//   x += mla(rms(x) * attn_norm); x += moe(rms(x) * ffn_norm); o = rms(x) * shared_head_norm; logits = output . o
// Its latent cache and indexer keys are its own, a row a position (qwen35_fast_path.cu's q35_mtp_* hooks: the last
// position's row waits for the token after it).  Only the drafts' guesses come from here: the window checks every one.
// Its weights are read from the model's GGUF (the pack holds the trunk only).  The experts lie in pinned RAM; the ones used
// last are kept in VRAM (STRATA_DS32_MTP_SLOTS of them): the device's own route kernel picks the slot a missing one is
// copied into - the least recently used - and the engine's fetch kernel copies it (gf::moe_fetch).
// Opt-in, STRATA_DS32_MTP=1: the 32G96G file on an RTX 5090 is bound by the RAM's reads (1.2 GB of missing experts a token),
// and a window's columns share almost none of them - 2 columns take 1.8 x a token: +2-3% over six texts, for 1.1 GB of VRAM
// and 3.3 GB of RAM.  It pays where the experts fit in VRAM.
#include "strata/core/glm_model.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/knobs.hpp"
#include "strata/kernels/ds32_fast.hpp"
#include "strata/kernels/giga_fast.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/qtypes.hpp"
#include "gemma4_state.hpp"   // (pack_shard_names)
#include "glm_fast_state.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

namespace gf = strata::kernels::glmf;
namespace gk = strata::kernels::giga;
namespace dk = strata::kernels::ds32;

template <class FastState>   // (Glm5Model's own)
struct Ds32MtpT {
    static constexpr int kRows = 256;   // (the prompt's rows a pass)
    typename FastState::Layer Ly;       // (ds32_bind's names: the mixer runs as a trunk layer's, fast_ds32_mla)
    const float *enorm = nullptr, *hnorm = nullptr, *onorm = nullptr, *bias = nullptr;
    WSlot eh, router, sg, su, sd;
    std::vector<void*> owned;
    void *exp_h = nullptr, *exp_d = nullptr;   // the experts [gate | up | down], pinned
    uint8_t* slots = nullptr;
    int n_slots = 0, gu_t = 0, up_t = 0, d_t = 0;
    size_t stride = 0, down_off = 0;
    // the route's state: slot_of [ne] (-1: not in VRAM), owner [slots], stamp [slots], clock, misses
    int* st = nullptr;
    unsigned long long *plan_ptr = nullptr, *fetch_src = nullptr;
    float *plan_w = nullptr, *cpu_part = nullptr;
    int *plan_id = nullptr, *cpu_flag = nullptr;
    uint16_t* keys = nullptr;
    int* toks = nullptr;
    float *emb = nullptr, *cat = nullptr, *hid = nullptr, *x = nullptr, *kv = nullptr, *lat = nullptr, *ik = nullptr, *q = nullptr,
          *hr = nullptr, *h = nullptr, *pend = nullptr;   // (kRows rows of each)
    void *catq = nullptr, *xq = nullptr, *ehq = nullptr;
    int* st_h = nullptr;   // (the clock and the misses for the last line)
};

namespace {
bool quantized(int t) { return t != gf::kTypeBF16 && t != gf::kTypeF32; }

// the route of one token, a warp: scores sigmoid(logits), the choice by score + bias, the weights scores / their sum x scale
// (ties to the lower id); then each expert's slot - its own, or the least recently used one no expert of this token holds
__global__ void ds32m_route_kernel(const float* __restrict__ lg, const float* __restrict__ bias, int ne, int k, float scale, int norm,
                                   int* st, int n_slots, unsigned long long host, unsigned long long base,
                                   unsigned long long stride, unsigned long long* plan_ptr, unsigned long long* fetch_src,
                                   float* plan_w, int* plan_id) {
    __shared__ int ids[32];
    __shared__ float ws[32];
    const int lane = threadIdx.x;
    unsigned int taken = 0u;   // (bit b: this lane's value lane + 32 b; ne <= 1024)
    float wsum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = lane, b = 0; i < ne; i += 32, ++b) {
            if (taken & (1u << b)) continue;
            const float v = 1.0f / (1.0f + expf(-lg[i])) + bias[i];
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi == 0x7fffffff) bi = j;   // (NaN logits: some expert)
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        const float w = 1.0f / (1.0f + expf(-lg[bi]));
        wsum += w;
        if (lane == j) { ids[j] = bi; ws[j] = w; }
    }
    __syncthreads();
    int *slot_of = st, *owner = st + ne, *stamp = owner + n_slots, *clk = stamp + n_slots;
    const int now = clk[0] + 1;
    __syncthreads();
    if (lane < k) {   // (this token's residents first: none of them is a victim)
        const int s = slot_of[ids[lane]];
        if (s >= 0) stamp[s] = now;
    }
    __syncthreads();
    for (int j = 0; j < k; ++j) {
        const int e = ids[j];
        int s = slot_of[e];
        const bool miss = s < 0;
        if (miss) {
            int bs = 0x7fffffff, bi = 0x7fffffff;
            for (int i = lane; i < n_slots; i += 32)
                if (stamp[i] < bs) { bs = stamp[i]; bi = i; }
            for (int o = 16; o > 0; o >>= 1) {
                const int os = __shfl_xor_sync(0xffffffffu, bs, o), oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (os < bs || (os == bs && oi < bi)) { bs = os; bi = oi; }
            }
            s = bi;
        }
        __syncthreads();
        if (lane == 0) {
            if (miss) {
                if (owner[s] >= 0) slot_of[owner[s]] = -1;
                owner[s] = e;
                slot_of[e] = s;
                stamp[s] = now;
                ++clk[1];
            }
            plan_ptr[j] = base + (unsigned long long) s * stride;
            fetch_src[j] = miss ? host + (unsigned long long) e * stride : 0ull;
            plan_w[j] = ws[j] * scale / (norm ? wsum : 1.0f);
            plan_id[j] = e;
        }
        __syncthreads();
    }
    if (lane == 0) clk[0] = now;
}
}  // namespace

bool Glm5Model::ds32_mtp_on() const {
    return ds32d_ != nullptr && fast_ != nullptr && fast_->q35_pend_h != nullptr;
}

void Glm5Model::ds32_mtp_free() {
    using Mtp = Ds32MtpT<FastState>;
    auto* M = (Mtp*) ds32d_;
    if (M == nullptr) return;
    const int ne = g_.n_expert;
    std::vector<int> c(2, 0);
    if (cudaMemcpy(c.data(), M->st + ne + 2 * M->n_slots, 8, cudaMemcpyDeviceToHost) == cudaSuccess && c[0] > 0)
        std::fprintf(stderr, "xing4.1 mtp: %d drafts, %.1f%% of their experts in VRAM\n", c[0],
                     100.0 * (1.0 - (double) c[1] / ((double) c[0] * g_.n_exp_used)));
    for (void* p : M->owned) cudaFree(p);
    if (M->exp_h != nullptr) cudaFreeHost(M->exp_h);
    delete M;
    ds32d_ = nullptr;
    if (fast_ != nullptr) fast_->q35_pend_h = nullptr;
}

bool Glm5Model::ds32_mtp_load(std::string& err) {
    using Mtp = Ds32MtpT<FastState>;
    (void) err;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (!g.ds32 || g.ds32_wide || F == nullptr || ds32d_ != nullptr || split_next_ != nullptr) return true;
    const char* env = getenv("STRATA_DS32_MTP");
    if (env == nullptr || std::atoi(env) == 0 || strata::core::env_on("STRATA_GLM_NO_MTP") || abl_loaded()) return true;
    std::vector<std::string> names;
    std::string e2;
    if (!pack_shard_names(pack_dir_, names, e2) || names.empty()) return true;
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    try {
        for (const std::string& n : names)
            files.push_back(std::make_unique<strata::GgufFile>((std::filesystem::path(pack_dir_) / ".." / n).string()));
    } catch (const std::exception&) {
        return true;
    }
    const std::string P = "blk." + std::to_string(g.n_layers) + ".";
    const strata::GgufFile* from = nullptr;   // (the file of the tensor found last)
    const auto look = [&](const std::string& n) -> const strata::TensorInfo* {
        for (const auto& f : files)
            if (const strata::TensorInfo* t = f->find(P + n)) { from = f.get(); return t; }
        return nullptr;
    };
    if (look("nextn.eh_proj.weight") == nullptr) return true;   // (a file without the block)
    auto* M = new Mtp();
    size_t vram = 0;
    std::string why;
    const auto dev = [&](size_t b) -> void* {
        void* p = nullptr;
        if (!why.empty()) return nullptr;
        if (cudaMalloc(&p, b) != cudaSuccess) { why = "out of VRAM"; return nullptr; }
        M->owned.push_back(p);
        vram += b;
        return p;
    };
    const auto find = [&](const std::string& n, int64_t n_in, int64_t n_out) -> const strata::TensorInfo* {
        if (!why.empty()) return nullptr;
        const strata::TensorInfo* t = look(n);
        if (t == nullptr) { why = P + n + " missing"; return nullptr; }
        int64_t rows = 1;
        for (size_t i = 1; i < t->shape.size(); ++i) rows *= (int64_t) t->shape[i];
        if (t->shape.empty() || (int64_t) t->shape[0] != n_in || rows != n_out) { why = P + n + ": another shape"; return nullptr; }
        return t;
    };
    const auto f32 = [&](const std::string& n, int64_t n_in, int64_t n_out = 1) -> const float* {
        const strata::TensorInfo* t = find(n, n_in, n_out);
        if (t == nullptr) return nullptr;
        const size_t count = (size_t) (n_in * n_out);
        std::vector<float> host;
        const void* src = from->tensor_data(*t);
        if (t->type != 0) {
            const strata::qt::Traits* tt = strata::qt::traits((int) t->type);
            const size_t rb = strata::qt::row_size((int) t->type, n_in);
            if (tt == nullptr || tt->to_float == nullptr || rb == 0) { why = P + n + ": no host decoder"; return nullptr; }
            host.resize(count);
            for (int64_t r = 0; r < n_out; ++r) tt->to_float((const uint8_t*) src + (size_t) r * rb, host.data() + r * n_in, n_in);
            src = host.data();
        }
        void* d = dev(count * 4);
        if (d != nullptr && cudaMemcpy(d, src, count * 4, cudaMemcpyHostToDevice) != cudaSuccess) why = P + n + " did not upload";
        return (const float*) d;
    };
    const auto q = [&](const std::string& n, int64_t n_in, int64_t n_out) -> WSlot {
        const strata::TensorInfo* t = find(n, n_in, n_out);
        if (t == nullptr) return {};
        const int ty = (int) t->type;
        if (!gf::mv_supported(ty) && ty != gf::kTypeBF16 && ty != gf::kTypeF32) { why = P + n + ": type " + std::to_string(ty); return {}; }
        const size_t b = gf::row_bytes(ty, (int) n_in) * (size_t) n_out;
        void* d = dev(b);
        if (d != nullptr && cudaMemcpy(d, from->tensor_data(*t), b, cudaMemcpyHostToDevice) != cudaSuccess) why = P + n + " did not upload";
        return WSlot{nullptr, ty, d, n_in, n_out};
    };
    const int E = g.n_embd, H = g.n_head, R = Mtp::kRows, NE = g.n_expert, FF = g.n_ff_exp, K = g.n_exp_used;
    const int64_t ctx = std::max<int64_t>(max_ctx_, 1);
    auto& Ly = M->Ly;
    M->enorm = f32("nextn.enorm.weight", E);
    M->hnorm = f32("nextn.hnorm.weight", E);
    M->onorm = f32("nextn.shared_head_norm.weight", E);
    M->eh = q("nextn.eh_proj.weight", 2 * (int64_t) E, E);
    Ly.attn_norm = f32("attn_norm.weight", E);
    Ly.post_norm = f32("ffn_norm.weight", E);
    Ly.rn_qa = q("attn_q_a.weight", E, g.q_lora);
    Ly.rn_qan = f32("attn_q_a_norm.weight", g.q_lora);
    Ly.rn_qb = q("attn_q_b.weight", g.q_lora, (int64_t) H * gk::kQHead);
    Ly.lg_kva = q("attn_kv_a_mqa.weight", E, gk::kRow);
    Ly.lg_kvn = f32("attn_kv_a_norm.weight", gk::kLat);
    Ly.lg_kb = f32("attn_k_b.weight", gk::kNope, (int64_t) gk::kLat * H);
    Ly.lg_vb = f32("attn_v_b.weight", gk::kLat, (int64_t) g.ling_v * H);
    Ly.out = q("attn_output.weight", (int64_t) H * g.ling_v, E);
    Ly.gi_iqb = q("indexer.attn_q_b.weight", g.q_lora, (int64_t) g.idx_heads * g.idx_key);
    Ly.gi_ik = q("indexer.attn_k.weight", E, g.idx_key);
    Ly.gi_ikn = f32("indexer.k_norm.weight", g.idx_key);
    Ly.gi_iknb = f32("indexer.k_norm.bias", g.idx_key);
    Ly.gi_iproj = q("indexer.proj.weight", E, g.idx_heads);
    M->router = q("ffn_gate_inp.weight", E, NE);
    M->bias = f32("exp_probs_b.bias", NE);
    M->sg = q("ffn_gate_shexp.weight", E, FF);
    M->su = q("ffn_up_shexp.weight", E, FF);
    M->sd = q("ffn_down_shexp.weight", FF, E);
    if (why.empty() && (!quantized(M->sd.type) || !quantized(Ly.out.type) || !quantized(M->eh.type))) why = "a float shared expert / output";
    Ly.kc = (uint16_t*) dev((size_t) ctx * gk::kRow * 2);
    M->keys = (uint16_t*) dev((size_t) ctx * gk::kIdxKey * 2);
    const auto fl = [&](size_t n) { return (float*) dev(n * 4); };
    M->toks = (int*) dev((size_t) R * 4);
    M->emb = fl((size_t) R * E); M->cat = fl((size_t) R * 2 * E); M->catq = dev((size_t) R * 2 * E / 32 * 36);
    M->hid = fl((size_t) R * E); M->x = fl((size_t) R * E); M->xq = dev((size_t) R * E / 32 * 36);
    M->kv = fl((size_t) R * gk::kRow); M->lat = fl((size_t) R * gk::kLat); M->ik = fl((size_t) R * gk::kIdxKey);
    M->q = fl((size_t) R * gk::kQHead);   // (mla_prep_rows ropes a query too: one head of scratch a row)
    M->hr = fl((size_t) R * E); M->h = fl((size_t) R * E); M->pend = fl((size_t) E);
    M->ehq = dev((size_t) K * FF / 32 * 36);
    M->plan_ptr = (unsigned long long*) dev(16 * 8); M->fetch_src = (unsigned long long*) dev(16 * 8);
    M->plan_w = fl(16); M->plan_id = (int*) dev(64); M->cpu_part = fl((size_t) E); M->cpu_flag = (int*) dev(64);
    float* logits = fl((size_t) g.n_vocab);
    int* tok = (int*) dev(64);
    int* mt_tok = (int*) dev(64);
    // ---- the experts: pinned, and the slots
    const strata::GgufFile *fg = nullptr, *fu = nullptr, *fd = nullptr;
    const strata::TensorInfo* tg = find("ffn_gate_exps.weight", E, (int64_t) FF * NE); fg = from;
    const strata::TensorInfo* tu = find("ffn_up_exps.weight", E, (int64_t) FF * NE); fu = from;
    const strata::TensorInfo* td = find("ffn_down_exps.weight", FF, (int64_t) E * NE); fd = from;
    if (why.empty()) {
        M->gu_t = (int) tg->type; M->up_t = (int) tu->type; M->d_t = (int) td->type;
        const size_t gb = gf::row_bytes(M->gu_t, E) * (size_t) FF, ub = gf::row_bytes(M->up_t, E) * (size_t) FF,
                     db = gf::row_bytes(M->d_t, FF) * (size_t) E;
        M->down_off = gb + ub;
        M->stride = glmfast::expert_stride(gb + ub + db, M->gu_t, M->d_t, FF, M->up_t);
        const char* sv = getenv("STRATA_DS32_MTP_SLOTS");
        M->n_slots = std::max(2 * K, std::min(NE, sv != nullptr ? std::atoi(sv) : 64));
        if (!gf::moe_supported(M->gu_t) || !gf::moe_supported(M->d_t) || !gf::moe_gate_up_pair_supported(M->gu_t, M->up_t))
            why = "the experts' types";
        else if (cudaHostAlloc(&M->exp_h, (size_t) NE * M->stride, cudaHostAllocMapped) != cudaSuccess ||
                 cudaHostGetDevicePointer(&M->exp_d, M->exp_h, 0) != cudaSuccess)
            why = "its experts (" + std::to_string(((size_t) NE * M->stride) >> 20) + " MB of RAM) did not pin";
        else {
            const uint8_t *sg = fg->tensor_data(*tg), *su = fu->tensor_data(*tu), *sd = fd->tensor_data(*td);
            const int nt = 8;
            std::vector<std::thread> th;
            for (int t = 0; t < nt; ++t)
                th.emplace_back([&, t] {
                    for (int e = t; e < NE; e += nt) {
                        uint8_t* b = (uint8_t*) M->exp_h + (size_t) e * M->stride;
                        std::memcpy(b, sg + (size_t) e * gb, gb);
                        std::memcpy(b + gb, su + (size_t) e * ub, ub);
                        std::memcpy(b + gb + ub, sd + (size_t) e * db, db);
                    }
                });
            for (auto& t : th) t.join();
            M->slots = (uint8_t*) dev((size_t) M->n_slots * M->stride);
            std::vector<int> st((size_t) (NE + 2 * M->n_slots + 2), 0);
            std::fill(st.begin(), st.begin() + NE + M->n_slots, -1);
            M->st = (int*) dev(st.size() * 4);
            if (why.empty() && cudaMemcpy(M->st, st.data(), st.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) why = "the route's state";
        }
    }
    if (why.empty() && F->q35_mt_conf_h == nullptr &&
        (cudaHostAlloc((void**) &F->q35_mt_conf_h, 256, cudaHostAllocMapped) != cudaSuccess ||
         cudaHostGetDevicePointer((void**) &F->q35_mt_conf_d, F->q35_mt_conf_h, 0) != cudaSuccess))
        why = "the host-mapped word did not allocate";
    if (why.empty() && F->tok_in_d == nullptr) why = "no host-mapped token (STRATA_GLM_ZERO_COPY=0)";
    if (why.empty() && F->emb_tab_d == nullptr && F->emb_q8_d == nullptr) why = "no embedding table on the device";
    if (!why.empty()) {   // (no reason to refuse the model: said once, and the decode goes on without drafts from it)
        std::fprintf(stderr, "xing4.1 mtp: the NextN block is not loaded - %s\n", why.c_str());
        for (void* p : M->owned) cudaFree(p);
        if (M->exp_h != nullptr) cudaFreeHost(M->exp_h);
        delete M;
        cudaGetLastError();
        return true;
    }
    F->mtp_logits = logits;
    F->mtp_tok = tok;
    F->q35_mt_tok = mt_tok;
    cudaMemset(M->pend, 0, (size_t) E * 4);
    cudaMemset(M->cpu_flag, 0, 64);
    cudaMemset(M->cpu_part, 0, (size_t) E * 4);
    cudaMemset(Ly.kc, 0, (size_t) ctx * gk::kRow * 2);
    cudaMemset(M->keys, 0, (size_t) ctx * gk::kIdxKey * 2);
    ds32d_ = M;
    F->q35_pend_h = M->pend;
    std::fprintf(stderr, "xing4.1 mtp: CUDA%d the NextN block (blk.%d) drafts: %.0f MB of VRAM (%d of its %d experts, caches for %lld "
                         "tokens), %.0f MB of RAM\n", dev_, g.n_layers, (double) vram / 1048576.0, M->n_slots, NE, (long long) ctx,
                 (double) NE * M->stride / 1048576.0);
    return true;
}

// n <= kRows rows: M.hid = eh_proj [rms(emb(token)) * enorm | rms(h) * hnorm], M.x / xq = rms(hid) * attn_norm
bool Glm5Model::ds32_mtp_in(const int* tok_dev, int n, const float* h, size_t h_stride, std::string& err) {
    using Mtp = Ds32MtpT<FastState>;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    Mtp& M = *(Mtp*) ds32d_;
    cudaStream_t s = F->cs;
    const int E = g.n_embd;
    if (!gf::embed_rows_q(F->emb_tab_d ? pack_emb_type_ : 8 /* Q8_0 */, F->emb_tab_d ? F->emb_tab_d : F->emb_q8_d, tok_dev, n, E,
                          M.emb, s)) { err = "xing4.1 mtp: the embedding"; return false; }
    // (rms_q8_rows' q8_1 goes to xq's room: the rows' own comes with the concat's)
    gf::rms_q8_rows(M.emb, E, nullptr, E, M.enorm, g.norm_eps, E, M.cat, 2 * E, M.xq, E / 32, n, s);
    gf::rms_q8_rows(const_cast<float*>(h), (int64_t) h_stride, nullptr, E, M.hnorm, g.norm_eps, E, M.cat + E, 2 * E, M.xq, E / 32, n, s);
    gf::quantize_q8_1(M.cat, M.catq, n * 2 * E, s);
    const gf::MvJob eh = {M.eh.q, M.catq, M.cat, M.hid, nullptr, 1.0f, M.eh.type, 2 * E, E};
    if (!(n == 1 ? gf::mv(&eh, 1, s) : gf::mvn_mv(&eh, 1, n, s))) { err = "xing4.1 mtp: eh_proj"; return false; }
    gf::rms_q8_rows(M.hid, E, nullptr, E, M.Ly.attn_norm, g.norm_eps, E, M.x, E, M.xq, E / 32, n, s);
    return true;
}

// the cache rows (latent | roped key, indexer key) of positions p0 .. p0 + n - 1 from their normed hiddens and next tokens
bool Glm5Model::ds32_mtp_rows(int64_t p0, int n, const float* h_rows, size_t h_stride, const int32_t* next, std::string& err) {
    using Mtp = Ds32MtpT<FastState>;
    const Glm5Geometry& g = g_;
    Mtp& M = *(Mtp*) ds32d_;
    cudaStream_t s = fast_->cs;
    const int E = g.n_embd;
    auto& Ly = M.Ly;
    if (p0 + n > std::max<int64_t>(max_ctx_, 1)) { err = "xing4.1 mtp: past the context"; return false; }
    for (int r0 = 0; r0 < n; r0 += Mtp::kRows) {
        const int m = std::min(Mtp::kRows, n - r0);
        const int64_t p = p0 + r0;
        cudaMemcpyAsync(M.toks, next + r0, (size_t) m * 4, cudaMemcpyHostToDevice, s);   // (pageable: read before it returns)
        if (!ds32_mtp_in(M.toks, m, h_rows + (size_t) r0 * h_stride, h_stride != 0 ? h_stride : (size_t) E, err)) return false;
        gf::MvJob j[2];
        j[0] = {Ly.lg_kva.q, M.xq, M.x, M.kv, nullptr, 1.0f, Ly.lg_kva.type, E, gk::kRow};
        j[1] = {Ly.gi_ik.q, M.xq, M.x, M.ik, nullptr, 1.0f, Ly.gi_ik.type, E, gk::kIdxKey};
        if (!gf::mvn_mv(j, 2, m, s)) { err = "xing4.1 mtp: kv_a rows"; return false; }
        dk::lat_rows(M.kv, gk::kRow, Ly.lg_kvn, g.ds32_lat_eps, m, M.lat, s);
        gk::mla_prep_rows(M.q, gk::kQHead, 1, M.lat, M.kv, ds32_freq(), p, m, Ly.kc + (size_t) p * gk::kRow, s);
        dk::idx_keys_rows(M.ik, Ly.gi_ikn, Ly.gi_iknb, g.ds32_idx_eps, ds32_freq(), p, m, M.keys + (size_t) p * gk::kIdxKey, s);
    }
    q35_row_done_ = std::max(q35_row_done_, p0 + n - 1);
    if (gk::launch_errors() != 0 || dk::launch_errors() != 0) { err = "xing4.1 mtp: a kernel launch failed"; return false; }
    return true;
}

// a prompt chunk's rows: h = rms(R + the last FFN's output) * output_norm on a copy (R stays as it is)
bool Glm5Model::ds32_mtp_prompt(int64_t p0, int n, const float* R, size_t ldr, const float* ffn, const int32_t* next, std::string& err) {
    using Mtp = Ds32MtpT<FastState>;
    const Glm5Geometry& g = g_;
    Mtp& M = *(Mtp*) ds32d_;
    cudaStream_t s = fast_->cs;
    const int E = g.n_embd;
    for (int r0 = 0; r0 < n; r0 += Mtp::kRows) {
        const int m = std::min(Mtp::kRows, n - r0);
        cudaMemcpy2DAsync(M.hr, (size_t) E * 4, R + (size_t) r0 * ldr, ldr * 4, (size_t) E * 4, (size_t) m, cudaMemcpyDeviceToDevice, s);
        gf::rms_q8_rows(M.hr, E, ffn + (size_t) r0 * E, E, w_.at("output_norm.weight"), g.norm_eps, E, M.h, E, M.xq, E / 32, m, s);
        if (!ds32_mtp_rows(p0 + r0, m, M.h, (size_t) E, next + r0, err)) return false;
    }
    return true;
}

// one draft step at position p, the block whole (its row written on the way): F->mtp_logits, and F->head_x its normed output
bool Glm5Model::ds32_mtp_logits(int64_t p, const int* tok_dev, const float* h, std::string& err) {
    using Mtp = Ds32MtpT<FastState>;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    Mtp& M = *(Mtp*) ds32d_;
    cudaStream_t s = F->cs;
    const int E = g.n_embd, FF = g.n_ff_exp, K = g.n_exp_used;
    auto& Ly = M.Ly;
    if (!ds32_mtp_in(tok_dev, 1, h, (size_t) E, err)) return false;
    gf::rms_q8(M.hid, nullptr, Ly.attn_norm, g.norm_eps, E, F->x, F->xq, s);
    if (!fast_ds32_mla(g.n_layers - 1, p, err, 0, &Ly, M.keys)) return false;
    gf::rms_q8(M.hid, F->mixer, Ly.post_norm, g.norm_eps, E, F->x, F->xq, s);
    const gf::MvJob j[3] = {{M.router.q, F->xq, F->x, F->rlog, nullptr, 1.0f, M.router.type, E, g.n_expert},
                            {M.sg.q, F->xq, F->x, F->sh_g, nullptr, 1.0f, M.sg.type, E, FF},
                            {M.su.q, F->xq, F->x, F->sh_u, nullptr, 1.0f, M.su.type, E, FF}};
    if (!gf::mv(j, 3, s)) { err = "xing4.1 mtp: the router / shared expert"; return false; }
    ds32m_route_kernel<<<1, 32, 0, s>>>(F->rlog, M.bias, g.n_expert, K, g.w_scale, g.norm_w, M.st, M.n_slots,
                                        (unsigned long long) M.exp_d, (unsigned long long) M.slots, (unsigned long long) M.stride,
                                        M.plan_ptr, M.fetch_src, M.plan_w, M.plan_id);
    gf::MoeDev md{};
    md.plan_ptr = M.plan_ptr;
    md.fetch_src = M.fetch_src;
    md.plan_w = M.plan_w;
    md.plan_id = M.plan_id;
    md.cpu_flag = M.cpu_flag;
    md.cpu_part = M.cpu_part;
    gf::moe_fetch(md, K, M.stride, s);
    gf::sh_swiglu(F->sh_g, F->sh_u, g.swiglu_shexp, FF, F->sh_hq, s);
    gf::moe_gate_up(M.gu_t, md, K, E, FF, g.swiglu_exp, F->xq, M.ehq, M.sd.q, M.sd.type, F->sh_hq, FF, F->sh_out, s, M.up_t);
    gf::moe_down(M.d_t, md, K, E, FF, M.down_off, M.ehq, F->sh_out, F->ffn, s);
    gf::rms_q8(M.hid, F->ffn, M.onorm, g.norm_eps, E, F->head_x, F->head_xq, s);
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, F->head_xq, F->head_x, F->mtp_logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    if (!gf::mv(&o, 1, s)) { err = "xing4.1 mtp: the head"; return false; }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { err = std::string("xing4.1 mtp: ") + cudaGetErrorString(e); return false; }
    return true;
}

}  // namespace strata::core
