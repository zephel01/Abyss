// src/core/giga_mtp.cu - GigaChat4's own NextN block (blk.<n_layers> of its GGUF) as the drafter for the verify window
// (Glm5Model members).  The block is one layer after the trunk, an MLA + indexer mixer and a dense FFN, with its own
// embedding table and head; every norm is a GatedNorm GN (kernels/giga_fast.hpp):
//   x = eh_proj [GN_enorm(embed_tokens(the next token)) | GN_hnorm(h)]     h: the trunk's GN_output(R) at the position, or
//                                                                          - chained - the block's own normed output
//   a = mla(GN_attn(x)); x += GN_post_attention(a); f = ffn(GN_ffn(x)); x += GN_post_ffw(f)
//   o = GN_shared_head(x); logits = shared_head_head . o (the logit softcap as the trunk's)
// Its latent cache and indexer keys are its own, a row a position: a position's row needs its h and the token after it
// (qwen35_fast_path.cu's q35_mtp_* hooks: the last position's row waits for that token).
// Only the drafts' guesses come from here: the verify window checks every one against the trunk.
// The block's weights are read from the model's GGUF (the pack holds the trunk only), its embedding table host-mapped.
// STRATA_GIGA_MTP=0: off.
#include "strata/core/glm_model.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/knobs.hpp"
#include "strata/kernels/giga_fast.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/inkling_fast.hpp"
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
#include <vector>

namespace strata::core {

namespace gf = strata::kernels::glmf;
namespace gk = strata::kernels::giga;

template <class FastState>   // (Glm5Model's own)
struct GigaMtpT {
    static constexpr int kRows = 256;   // (the prompt's rows a pass)
    typename FastState::Layer Ly;                // (giga_bind's names: the mixer runs as a trunk layer's, giga_mla_at)
    typename FastState::Layer::GatedNorm enorm, hnorm, onorm;
    WSlot eh, head;
    void *emb_h = nullptr, *emb_d = nullptr;   // the embedding table, host-mapped
    int emb_type = 0;
    std::vector<void*> owned;
    uint16_t* keys = nullptr;
    int* toks = nullptr;
    float *emb = nullptr, *cat = nullptr, *hid = nullptr, *x = nullptr, *kv = nullptr, *lat = nullptr, *ik = nullptr, *q = nullptr,
          *hr = nullptr, *h = nullptr, *pend = nullptr;   // (kRows rows of each; q: one row of zeros' room for mla_prep_rows)
    void *catq = nullptr, *xq = nullptr;
};

bool Glm5Model::giga_mtp_on() const {
    return gigad_ != nullptr && fast_ != nullptr && fast_->q35_pend_h != nullptr;
}

void Glm5Model::giga_mtp_free() {
    using GigaMtp = GigaMtpT<FastState>;
    auto* M = (GigaMtp*) gigad_;
    if (M == nullptr) return;
    for (void* p : M->owned) cudaFree(p);
    if (M->emb_h != nullptr) cudaFreeHost(M->emb_h);
    delete M;
    gigad_ = nullptr;
    if (fast_ != nullptr) fast_->q35_pend_h = nullptr;
}

bool Glm5Model::giga_mtp_load(std::string& err) {
    using GigaMtp = GigaMtpT<FastState>;
    (void) err;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (!g.giga || F == nullptr || gigad_ != nullptr || split_next_ != nullptr) return true;
    const char* env = getenv("STRATA_GIGA_MTP");
    if ((env != nullptr && std::atoi(env) == 0) || strata::core::env_on("STRATA_GLM_NO_MTP") || abl_loaded()) return true;
    std::vector<std::string> names;
    std::string e2;
    if (!pack_shard_names(pack_dir_, names, e2) || names.empty()) return true;
    const std::string path = (std::filesystem::path(pack_dir_) / ".." / names[0]).string();
    std::unique_ptr<strata::GgufFile> gg;
    try {
        gg = std::make_unique<strata::GgufFile>(path);
    } catch (const std::exception&) {
        return true;
    }
    const strata::GgufFile& G = *gg;
    const std::string P = "blk." + std::to_string(g.n_layers) + ".";
    if (G.find(P + "nextn.eh_proj.weight") == nullptr) return true;   // (a file without the block)
    auto* M = new GigaMtp();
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
        const strata::TensorInfo* t = G.find(P + n);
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
        const void* src = G.tensor_data(*t);
        if (t->type != 0) {   // (k_b / v_b: decoded to F32 rows, as giga_bind's rows32)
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
        if (!gf::mv_supported(ty) && ty != gf::kTypeBF16 && ty != gf::kTypeF32) {
            why = P + n + ": type " + std::to_string(ty);
            return {};
        }
        const size_t b = gf::row_bytes(ty, (int) n_in) * (size_t) n_out;
        void* d = dev(b);
        if (d != nullptr && cudaMemcpy(d, G.tensor_data(*t), b, cudaMemcpyHostToDevice) != cudaSuccess) why = P + n + " did not upload";
        return WSlot{nullptr, ty, d, n_in, n_out};
    };
    const auto gnorm = [&](const std::string& b, int64_t n) {
        FastState::Layer::GatedNorm r;
        r.w = f32(b + ".weight", n);
        r.down = f32(b + "_gate_down.weight", g.giga_rank, n);
        r.up = f32(b + "_gate_up.weight", n, g.giga_rank);
        return r;
    };
    const int E = g.n_embd, H = g.n_head, R = GigaMtp::kRows;
    const int64_t ctx = std::max<int64_t>(max_ctx_, 1);
    auto& Ly = M->Ly;
    Ly.gn[0] = gnorm("attn_norm", E);
    Ly.gn[1] = gnorm("post_attention_norm", E);
    Ly.gn[2] = gnorm("ffn_norm", E);
    Ly.gn[3] = gnorm("post_ffw_norm", E);
    Ly.gn_qa = gnorm("attn_q_a_norm", g.q_lora);
    Ly.gn_kva = gnorm("attn_kv_a_norm", g.kv_lora);
    Ly.rn_qa = q("attn_q_a.weight", E, g.q_lora);
    Ly.rn_qb = q("attn_q_b.weight", g.q_lora, (int64_t) H * gk::kQHead);
    Ly.lg_kva = q("attn_kv_a_mqa.weight", E, gk::kRow);
    Ly.lg_gate = q("attn_gate.weight", E, (int64_t) H * g.ling_v);
    Ly.lg_kb = f32("attn_k_b.weight", gk::kNope, (int64_t) gk::kLat * H);
    Ly.lg_vb = f32("attn_v_b.weight", gk::kLat, (int64_t) g.ling_v * H);
    Ly.out = q("attn_output.weight", (int64_t) H * g.ling_v, E);
    Ly.gi_iqb = q("indexer.attn_q_b.weight", g.q_lora, (int64_t) g.idx_heads * g.idx_key);
    Ly.gi_ik = q("indexer.attn_k.weight", E, g.idx_key);
    Ly.gi_ikn = f32("indexer.k_norm.weight", g.idx_key);
    Ly.gi_iproj = q("indexer.proj.weight", E, g.idx_heads);
    Ly.ffn_gate = q("ffn_gate.weight", E, g.n_ff_dense);
    Ly.ffn_up = q("ffn_up.weight", E, g.n_ff_dense);
    Ly.ffn_down = q("ffn_down.weight", g.n_ff_dense, E);
    M->enorm = gnorm("nextn.enorm", E);
    M->hnorm = gnorm("nextn.hnorm", E);
    M->onorm = gnorm("nextn.shared_head_norm", E);
    M->eh = q("nextn.eh_proj.weight", 2 * (int64_t) E, E);
    M->head = q("nextn.shared_head_head.weight", E, g.n_vocab);
    Ly.kc = (uint16_t*) dev((size_t) ctx * gk::kRow * 2);
    M->keys = (uint16_t*) dev((size_t) ctx * gk::kIdxKey * 2);
    const auto fl = [&](size_t n) { return (float*) dev(n * 4); };
    M->toks = (int*) dev((size_t) R * 4);
    M->emb = fl((size_t) R * E); M->cat = fl((size_t) R * 2 * E); M->catq = dev((size_t) R * 2 * E / 32 * 36);
    M->hid = fl((size_t) R * E); M->x = fl((size_t) R * E); M->xq = dev((size_t) R * E / 32 * 36);
    M->kv = fl((size_t) R * gk::kRow); M->lat = fl((size_t) R * gk::kLat); M->ik = fl((size_t) R * gk::kIdxKey);
    M->q = fl((size_t) R * gk::kQHead);   // (mla_prep_rows ropes a query too: one head of scratch a row)
    M->hr = fl((size_t) R * E); M->h = fl((size_t) R * E); M->pend = fl((size_t) E);
    if (const strata::TensorInfo* t = find("nextn.embed_tokens.weight", E, g.n_vocab)) {
        M->emb_type = (int) t->type;
        const size_t b = gf::row_bytes(M->emb_type, E) * (size_t) g.n_vocab;
        if (!gf::embed_rows_q_supported(M->emb_type, E)) why = P + "nextn.embed_tokens.weight: type " + std::to_string(M->emb_type);
        else if (cudaHostAlloc(&M->emb_h, b, cudaHostAllocMapped) != cudaSuccess ||
                 cudaHostGetDevicePointer(&M->emb_d, M->emb_h, 0) != cudaSuccess) why = "its embedding table did not pin";
        else std::memcpy(M->emb_h, G.tensor_data(*t), b);
    }
    float* logits = fl((size_t) g.n_vocab);
    int* tok = (int*) dev(64);
    int* mt_tok = (int*) dev(64);
    if (why.empty() && F->q35_mt_conf_h == nullptr &&
        (cudaHostAlloc((void**) &F->q35_mt_conf_h, 256, cudaHostAllocMapped) != cudaSuccess ||
         cudaHostGetDevicePointer((void**) &F->q35_mt_conf_d, F->q35_mt_conf_h, 0) != cudaSuccess))
        why = "the host-mapped word did not allocate";
    if (why.empty() && F->tok_in_d == nullptr) why = "no host-mapped token (STRATA_GLM_ZERO_COPY=0)";
    if (!why.empty()) {   // (no reason to refuse the model: said once, and the decode goes on without drafts from it)
        std::fprintf(stderr, "gigachat4 mtp: the NextN block is not loaded - %s\n", why.c_str());
        for (void* p : M->owned) cudaFree(p);
        if (M->emb_h != nullptr) cudaFreeHost(M->emb_h);
        delete M;
        cudaGetLastError();
        return true;
    }
    F->mtp_logits = logits;
    F->mtp_tok = tok;
    F->q35_mt_tok = mt_tok;
    cudaMemset(M->pend, 0, (size_t) E * 4);
    cudaMemset(Ly.kc, 0, (size_t) ctx * gk::kRow * 2);
    cudaMemset(M->keys, 0, (size_t) ctx * gk::kIdxKey * 2);
    gigad_ = M;
    F->q35_pend_h = M->pend;
    std::fprintf(stderr, "gigachat4 mtp: CUDA%d the NextN block (blk.%d) drafts: %.0f MB of VRAM with its caches for %lld tokens\n",
                 dev_, g.n_layers, (double) vram / 1048576.0, (long long) ctx);
    return true;
}

namespace {
bool quantized(int t) { return t != gf::kTypeBF16 && t != gf::kTypeF32; }
}  // namespace

// n <= kRows rows: M.hid = eh_proj [GN(emb(token)) | GN(h)], M.x / xq = GN_attn(hid)
bool Glm5Model::giga_mtp_in(const int* tok_dev, int n, const float* h, size_t h_stride, std::string& err) {
    using GigaMtp = GigaMtpT<FastState>;
    const Glm5Geometry& g = g_;
    GigaMtp& M = *(GigaMtp*) gigad_;
    cudaStream_t s = fast_->cs;
    const int E = g.n_embd;
    const auto gn = [&](const FastState::Layer::GatedNorm& w, const float* x, int ldx, float* y, int ldy) {   // (no add: x stays)
        gk::gated_norm_ld(const_cast<float*>(x), ldx, nullptr, 0, w.w, w.up, w.down, g.giga_gate_w, g.norm_eps, E, g.giga_rank, 6,
                          y, ldy, s, n);
    };
    if (!gf::embed_rows_q(M.emb_type, M.emb_d, tok_dev, n, E, M.emb, s)) { err = "gigachat4 mtp: the embedding"; return false; }
    gn(M.enorm, M.emb, E, M.cat, 2 * E);
    gn(M.hnorm, h, (int) h_stride, M.cat + E, 2 * E);
    if (quantized(M.eh.type)) gf::quantize_q8_1(M.cat, M.catq, n * 2 * E, s);
    const gf::MvJob eh = {M.eh.q, quantized(M.eh.type) ? M.catq : nullptr, M.cat, M.hid, nullptr, 1.0f, M.eh.type, 2 * E, E};
    if (!(n == 1 ? gf::mv(&eh, 1, s) : gf::mvn_mv(&eh, 1, n, s))) { err = "gigachat4 mtp: eh_proj"; return false; }
    gn(M.Ly.gn[0], M.hid, E, M.x, E);
    gf::quantize_q8_1(M.x, M.xq, n * E, s);
    return true;
}

// the cache rows (latent | roped key, indexer key) of positions p0 .. p0 + n - 1 from their normed hiddens and next tokens
bool Glm5Model::giga_mtp_rows(int64_t p0, int n, const float* h_rows, size_t h_stride, const int32_t* next, std::string& err) {
    using GigaMtp = GigaMtpT<FastState>;
    const Glm5Geometry& g = g_;
    GigaMtp& M = *(GigaMtp*) gigad_;
    cudaStream_t s = fast_->cs;
    const int E = g.n_embd;
    auto& Ly = M.Ly;
    if (p0 + n > std::max<int64_t>(max_ctx_, 1)) { err = "gigachat4 mtp: past the context"; return false; }
    for (int r0 = 0; r0 < n; r0 += GigaMtp::kRows) {
        const int m = std::min(GigaMtp::kRows, n - r0);
        const int64_t p = p0 + r0;
        cudaMemcpyAsync(M.toks, next + r0, (size_t) m * 4, cudaMemcpyHostToDevice, s);   // (pageable: read before it returns)
        if (!giga_mtp_in(M.toks, m, h_rows + (size_t) r0 * h_stride, h_stride, err)) return false;
        gf::MvJob j[2];
        j[0] = {Ly.lg_kva.q, M.xq, M.x, M.kv, nullptr, 1.0f, Ly.lg_kva.type, E, gk::kRow};
        j[1] = {Ly.gi_ik.q, M.xq, M.x, M.ik, nullptr, 1.0f, Ly.gi_ik.type, E, gk::kIdxKey};
        if (!gf::mvn_mv(j, 2, m, s)) { err = "gigachat4 mtp: kv_a rows"; return false; }
        gk::gated_norm_ld(M.kv, gk::kRow, nullptr, 0, Ly.gn_kva.w, Ly.gn_kva.up, Ly.gn_kva.down, g.giga_gate_w, g.norm_eps,
                          gk::kLat, g.giga_rank, 6, M.lat, gk::kLat, s, m);
        gk::scale(M.lat, std::sqrt((float) E / (float) gk::kLat), m * gk::kLat, s);
        gk::mla_prep_rows(M.q, gk::kQHead, 1, M.lat, M.kv, giga_freq(), p, m, Ly.kc + (size_t) p * gk::kRow, s);
        gk::idx_keys_rows(M.ik, Ly.gi_ikn, g.norm_eps, giga_freq(), p, m, M.keys + (size_t) p * gk::kIdxKey, s);
    }
    q35_row_done_ = std::max(q35_row_done_, p0 + n - 1);
    if (gk::launch_errors() != 0) { err = "gigachat4 mtp: a kernel launch failed"; return false; }
    return true;
}

// a prompt chunk's rows: h = GN_output(R + the last FFN's post-normed output) on a copy (R stays as it is)
bool Glm5Model::giga_mtp_prompt(int64_t p0, int n, const float* R, size_t ldr, const float* ffn, const int32_t* next, std::string& err) {
    using GigaMtp = GigaMtpT<FastState>;
    const Glm5Geometry& g = g_;
    GigaMtp& M = *(GigaMtp*) gigad_;
    cudaStream_t s = fast_->cs;
    const int E = g.n_embd;
    for (int r0 = 0; r0 < n; r0 += GigaMtp::kRows) {
        const int m = std::min(GigaMtp::kRows, n - r0);
        cudaMemcpy2DAsync(M.hr, (size_t) E * 4, R + (size_t) r0 * ldr, ldr * 4, (size_t) E * 4, (size_t) m, cudaMemcpyDeviceToDevice, s);
        gk::gated_norm_ld(M.hr, E, ffn + (size_t) r0 * E, E, giga_out_w_, giga_out_up_, giga_out_down_, g.giga_gate_w, g.norm_eps, E,
                          g.giga_rank, 6, M.h, E, s, m);
        if (!giga_mtp_rows(p0 + r0, m, M.h, (size_t) E, next + r0, err)) return false;
    }
    return true;
}

// one draft step at position p, the block whole (its row written on the way): F->mtp_logits, and F->head_x its normed output
bool Glm5Model::giga_mtp_logits(int64_t p, const int* tok_dev, const float* h, std::string& err) {
    using GigaMtp = GigaMtpT<FastState>;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    GigaMtp& M = *(GigaMtp*) gigad_;
    cudaStream_t s = F->cs;
    const int E = g.n_embd, FF = g.n_ff_dense;
    auto& Ly = M.Ly;
    const auto gn = [&](const FastState::Layer::GatedNorm& w, float* x, const float* add, float* y) {
        gk::gated_norm(x, add, w.w, w.up, w.down, g.giga_gate_w, g.norm_eps, E, g.giga_rank, 6, y, s);
    };
    if (!giga_mtp_in(tok_dev, 1, h, (size_t) E, err)) return false;
    cudaMemcpyAsync(F->x, M.x, (size_t) E * 4, cudaMemcpyDeviceToDevice, s);
    gf::quantize_q8_1(F->x, F->xq, E, s);
    if (!giga_mla_at(&Ly, M.keys, p, err)) return false;
    gn(Ly.gn[1], F->mixer, nullptr, F->mixer);
    gn(Ly.gn[2], M.hid, F->mixer, F->x);
    gf::quantize_q8_1(F->x, F->xq, E, s);
    const gf::MvJob j[2] = {{Ly.ffn_gate.q, F->xq, F->x, F->dg, nullptr, 1.0f, Ly.ffn_gate.type, E, FF},
                            {Ly.ffn_up.q, F->xq, F->x, F->du, nullptr, 1.0f, Ly.ffn_up.type, E, FF}};
    if (!gf::mv(j, 2, s)) { err = "gigachat4 mtp: the FFN's gate / up"; return false; }
    const bool hq = quantized(Ly.ffn_down.type);
    if (hq) gf::swiglu_q8(F->dg, F->du, g.swiglu_shexp, FF, F->dhq, s);
    else gf::swiglu_f32(F->dg, F->du, g.swiglu_shexp, FF, F->dg, s);
    const gf::MvJob dn = {Ly.ffn_down.q, hq ? F->dhq : nullptr, hq ? nullptr : F->dg, F->ffn, nullptr, 1.0f, Ly.ffn_down.type, FF, E};
    if (!gf::mv(&dn, 1, s)) { err = "gigachat4 mtp: the FFN's down"; return false; }
    gn(Ly.gn[3], F->ffn, nullptr, F->ffn);
    gn(M.onorm, M.hid, F->ffn, F->head_x);
    gf::quantize_q8_1(F->head_x, F->head_xq, E, s);
    const gf::MvJob o = {M.head.q, F->head_xq, F->head_x, F->mtp_logits, nullptr, 1.0f, M.head.type, E, g.n_vocab};
    if (!gf::mv(&o, 1, s)) { err = "gigachat4 mtp: the head"; return false; }
    if (g.softcapped()) strata::kernels::ink::softcap(F->mtp_logits, g.n_vocab, g.ink_softcap, s, g.logit_scale());
    if (gk::launch_errors() != 0) { err = "gigachat4 mtp: a kernel launch failed"; return false; }
    return true;
}

}  // namespace strata::core
