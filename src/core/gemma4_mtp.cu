// src/core/gemma4_mtp.cu - Gemma 4 26B-A4B's MTP drafter (Google's gemma4-assistant GGUF: 4 layers of n_embd 1024,
// 0.46 GB in Q8_0) for the verify window (Glm5Model members).  The math is llama.cpp's
// src/models/gemma4-assistant.cpp (written again for this engine):
//   x = pre_projection [token_embd(y) * sqrt(E) | h]     (the TRUNK's embedding row; h: the trunk's rms(R) * output_norm
//                                                         at the position before y, or - chained - the drafter's own)
//   a layer   a = rms(x) * attn_norm; q = rope(rms(attn_q a) * q_norm); x += rms(attn_output softmax(q . K) V) * post_attn
//             K / V: the TRUNK's caches - its last window layer's (the window layers) or its last layer's (the full one)
//             x = (x + rms(down(gelu_tanh(gate b) * up b)) * post_ffw) * layer_output_scale, b = rms(x) * ffn_norm
//   head      o = rms(x) * output_norm; logits = token_embd . o (its own table); h' = post_projection o
// It writes no cache row, and every step of a chain asks at the same position, y's (as the reference).
// STRATA_GEM4_MTP: 0 off; <file>; unset or 1: mtp-*.gguf beside the model's GGUF.
#include "strata/core/glm_model.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/knobs.hpp"
#include "strata/kernels/gemma4_fast.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "gemma4_state.hpp"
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
namespace gk = strata::kernels::gem4;

struct Gem4Mtp {
    struct W { const void* q = nullptr; int type = 0; };
    struct L {
        bool swa = false;
        int hd = 0;
        const float *attn_norm = nullptr, *q_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr,
                    *scale = nullptr;
        W q, o, gate, up, down;
    };
    std::vector<L> l;
    int E = 0, FF = 0, H = 0, swa_il = -1, full_il = -1;   // (the trunk's layers whose K / V it reads)
    float eps = 1e-6f;
    const float* out_norm = nullptr;
    W pre, post, head;
    std::vector<void*> owned;
    float *emb = nullptr, *cat = nullptr, *x = nullptr, *a = nullptr, *q = nullptr, *qr = nullptr, *ao = nullptr,
          *y = nullptr, *dg = nullptr, *du = nullptr, *o = nullptr, *pend = nullptr;
    void *catq = nullptr, *aq = nullptr, *aoq = nullptr, *dhq = nullptr, *oq = nullptr;
    float2 *cs = nullptr, *cs_swa = nullptr;
};

bool Glm5Model::gem4_mtp_on() const {
    return fast_ != nullptr && fast_->gem4 != nullptr && fast_->gem4->mtp != nullptr && fast_->q35_pend_h != nullptr;
}

void Glm5Model::gem4_mtp_free() {
    if (fast_ == nullptr || fast_->gem4 == nullptr || fast_->gem4->mtp == nullptr) return;
    for (void* p : fast_->gem4->mtp->owned) cudaFree(p);
    delete fast_->gem4->mtp;
    fast_->gem4->mtp = nullptr;
    fast_->q35_pend_h = nullptr;
}

bool Glm5Model::gem4_mtp_load(std::string& err) {
    (void) err;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (!g.gem4 || F == nullptr || F->gem4 == nullptr || F->gem4->mtp != nullptr) return true;
    const char* env = getenv("STRATA_GEM4_MTP");
    if ((env != nullptr && std::strcmp(env, "0") == 0) || strata::core::env_on("STRATA_GLM_NO_MTP")) return true;
    const bool named = env != nullptr && env[0] != '\0' && std::strcmp(env, "1") != 0;
    std::string path = named ? env : "";
    if (!named) {
        namespace fs = std::filesystem;
        std::vector<std::string> names;
        std::string e2;
        std::error_code ec;
        if (!pack_shard_names(pack_dir_, names, e2) || names.empty()) return true;
        const fs::path f = fs::path(pack_dir_) / ".." / names[0], real = fs::weakly_canonical(f, ec);
        std::vector<fs::path> cand;
        for (const fs::path& d : {f.parent_path(), real.parent_path(), f.parent_path() / "MTP", real.parent_path() / "MTP"}) {
            if (!fs::is_directory(d, ec)) continue;
            for (const auto& e : fs::directory_iterator(d, ec))
                if (e.path().extension() == ".gguf" && e.path().filename().string().rfind("mtp-", 0) == 0) cand.push_back(e.path());
            if (!cand.empty()) break;
        }
        if (cand.empty()) {
            if (env != nullptr) std::fprintf(stderr, "gemma4 mtp: no mtp-*.gguf beside the model - no drafter\n");
            return true;
        }
        std::sort(cand.begin(), cand.end());
        path = cand[0].string();
    }
    auto* M = new Gem4Mtp();
    // (a drafter that does not fit is no reason to refuse the model: said once, and the decode goes on without it)
    const auto refuse = [&](const std::string& why) {
        std::fprintf(stderr, "gemma4 mtp: %s not loaded - %s\n", path.c_str(), why.c_str());
        for (void* p : M->owned) cudaFree(p);
        delete M;
        cudaGetLastError();
        return true;
    };
    std::unique_ptr<strata::GgufFile> gg;
    try {
        gg = std::make_unique<strata::GgufFile>(path);
    } catch (const std::exception& e) {
        return refuse(e.what());
    }
    const strata::GgufFile& G = *gg;
    const strata::MetaValue* arch = G.get("general.architecture");
    if (arch == nullptr || arch->s != "gemma4-assistant") return refuse("not a gemma4-assistant GGUF");
    const std::string A = "gemma4-assistant.";
    const auto num = [&](const char* k, double def) {
        const strata::MetaValue* v = G.get(A + k);
        return v != nullptr && v->is_num() ? v->num() : def;
    };
    const int NL = (int) num("block_count", 0);
    M->E = (int) num("embedding_length", 0);
    M->FF = (int) num("feed_forward_length", 0);
    M->H = (int) num("attention.head_count", 0);
    M->eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    const strata::MetaValue* pat = G.get(A + "attention.sliding_window_pattern");
    if (NL < 1 || NL > 16 || M->E < 32 || M->E % 32 != 0 || M->E > 4096 || M->FF < 32 || M->FF % 32 != 0 || M->H != g.n_head ||
        (int) num("embedding_length_out", 0) != g.n_embd || (int) num("attention.key_length", 0) != g.head_dim ||
        (int) num("attention.key_length_swa", 0) != g.gem_hd_swa || pat == nullptr || pat->items.size() < (size_t) NL)
        return refuse("its shapes are not this model's drafter's");
    for (int il = 0; il < g.n_layers; ++il) (g.gem_is_swa(il) ? M->swa_il : M->full_il) = il;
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
    const auto shape_is = [](const strata::TensorInfo& t, int64_t a, int64_t b) {
        size_t n = 1;
        for (size_t i = 1; i < t.shape.size(); ++i) n *= (size_t) t.shape[i];
        return !t.shape.empty() && (int64_t) t.shape[0] == a && (int64_t) n == b;
    };
    const auto up = [&](const std::string& n, int64_t n_in, int64_t n_out, bool f32) -> Gem4Mtp::W {
        const strata::TensorInfo* t = G.find(n);
        if (!why.empty()) return {};
        if (t == nullptr) { why = n + " missing"; return {}; }
        const int ty = (int) t->type;
        if (!shape_is(*t, n_in, n_out) || (f32 ? ty != gf::kTypeF32 : !gf::mv_supported(ty) && ty != gf::kTypeBF16 && ty != gf::kTypeF32)) {
            why = n + ": another type or shape (type " + std::to_string(ty) + ")";
            return {};
        }
        const size_t b = gf::row_bytes(ty, n_in) * (size_t) n_out;
        void* p = dev(b);
        if (p != nullptr && cudaMemcpy(p, G.tensor_data(*t), b, cudaMemcpyHostToDevice) != cudaSuccess) why = n + " did not upload";
        return {p, ty};
    };
    const int E = M->E, FF = M->FF, TE = g.n_embd, HDm = M->H * std::max(g.head_dim, g.gem_hd_swa);
    M->l.resize((size_t) NL);
    for (int i = 0; i < NL; ++i) {
        Gem4Mtp::L& L = M->l[(size_t) i];
        const std::string P = "blk." + std::to_string(i) + ".";
        const auto norm = [&](const char* n, int w) { return (const float*) up(P + n, w, 1, true).q; };
        L.swa = pat->items[(size_t) i].u != 0;
        L.hd = L.swa ? g.gem_hd_swa : g.head_dim;
        L.attn_norm = norm("attn_norm.weight", E);
        L.q_norm = norm("attn_q_norm.weight", L.hd);
        L.post_attn = norm("post_attention_norm.weight", E);
        L.ffn_norm = norm("ffn_norm.weight", E);
        L.post_ffw = norm("post_ffw_norm.weight", E);
        L.scale = norm("layer_output_scale.weight", 1);
        L.q = up(P + "attn_q.weight", E, (int64_t) M->H * L.hd, false);
        L.o = up(P + "attn_output.weight", (int64_t) M->H * L.hd, E, false);
        L.gate = up(P + "ffn_gate.weight", E, FF, false);
        L.up = up(P + "ffn_up.weight", E, FF, false);
        L.down = up(P + "ffn_down.weight", FF, E, false);
        if ((L.swa ? M->swa_il : M->full_il) < 0) return refuse("the model has no layer of a kind it reads");
    }
    M->out_norm = (const float*) up("output_norm.weight", E, 1, true).q;
    M->pre = up("nextn.pre_projection.weight", 2 * (int64_t) TE, E, false);
    M->post = up("nextn.post_projection.weight", E, TE, false);
    M->head = up("token_embd.weight", E, g.n_vocab, false);
    const auto fl = [&](size_t n) { return (float*) dev(n * 4); };
    M->emb = fl((size_t) TE); M->pend = fl((size_t) TE);
    M->cat = fl((size_t) 2 * TE); M->catq = dev((size_t) 2 * TE / 32 * 36);
    M->x = fl((size_t) E); M->a = fl((size_t) E); M->aq = dev((size_t) E / 32 * 36);
    M->q = fl((size_t) HDm); M->qr = fl((size_t) HDm); M->ao = fl((size_t) HDm); M->aoq = dev((size_t) HDm / 32 * 36);
    M->y = fl((size_t) E); M->dg = fl((size_t) FF); M->du = fl((size_t) FF); M->dhq = dev((size_t) FF / 32 * 36);
    M->o = fl((size_t) E); M->oq = dev((size_t) E / 32 * 36);
    M->cs = (float2*) dev((size_t) g.head_dim / 2 * 8);
    M->cs_swa = (float2*) dev((size_t) g.gem_hd_swa / 2 * 8);
    if (F->mtp_logits == nullptr) F->mtp_logits = fl((size_t) g.n_vocab);
    if (F->mtp_tok == nullptr) F->mtp_tok = (int*) dev(64);
    if (F->q35_mt_tok == nullptr) F->q35_mt_tok = (int*) dev(64);
    if (why.empty() && F->q35_mt_conf_h == nullptr &&
        (cudaHostAlloc((void**) &F->q35_mt_conf_h, 256, cudaHostAllocMapped) != cudaSuccess ||
         cudaHostGetDevicePointer((void**) &F->q35_mt_conf_d, F->q35_mt_conf_h, 0) != cudaSuccess))
        why = "the host-mapped word did not allocate";
    if (!why.empty()) {
        F->mtp_logits = nullptr;
        F->mtp_tok = nullptr;
        F->q35_mt_tok = nullptr;
        return refuse(why);
    }
    cudaMemset(M->pend, 0, (size_t) TE * 4);
    F->gem4->mtp = M;
    F->q35_pend_h = M->pend;
    std::fprintf(stderr, "gemma4 mtp: CUDA%d the drafter from %s (%d layers, %.0f MB; it reads the K / V of layers %d and %d)\n",
                 dev_, path.c_str(), NL, (double) vram / 1048576.0, M->swa_il, M->full_il);
    return true;
}

bool Glm5Model::gem4_mtp_logits(const int* tok_dev, const float* h, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    Gem4& G = *F->gem4;
    Gem4Mtp& M = *G.mtp;
    cudaStream_t s = F->cs;
    const int E = M.E, FF = M.FF, H = M.H, TE = g.n_embd;
    const auto quant = [](int t) { return t != gf::kTypeBF16 && t != gf::kTypeF32; };
    const auto mul = [&](const Gem4Mtp::W& w, const void* xq, const float* xf, float* y, int n_in, int n_out, const char* what) {
        const gf::MvJob j = {w.q, quant(w.type) ? xq : nullptr, xf, y, nullptr, 1.0f, w.type, n_in, n_out};
        if (gf::mv(&j, 1, s)) return true;
        err = std::string("gemma4 mtp: ") + what;
        return false;
    };
    const int64_t p = pos_;   // (y's position: rows 0 .. p - 1 are in the caches)
    if (p < 1) { err = "gemma4 mtp: no context"; return false; }
    if (!gf::embed_rows_q(F->emb_tab_d ? pack_emb_type_ : 8 /* Q8_0 */, F->emb_tab_d ? F->emb_tab_d : F->emb_q8_d, tok_dev, 1, TE,
                          M.emb, s)) { err = "gemma4 mtp: the embedding"; return false; }
    gk::concat(M.emb, g.gem_emb_scale, h, TE, M.cat, s);
    if (quant(M.pre.type)) gf::quantize_q8_1(M.cat, M.catq, 2 * TE, s);
    if (!mul(M.pre, M.catq, M.cat, M.x, 2 * TE, E, "pre_projection")) return false;
    gk::rope_table(p, G.freq_swa, g.gem_hd_swa / 2, M.cs_swa, s);
    gk::rope_table(p, G.freq, g.head_dim / 2, M.cs, s);
    for (const Gem4Mtp::L& L : M.l) {
        const auto& T = F->L[(size_t) (L.swa ? M.swa_il : M.full_il)];
        const int kv = L.swa ? g.gem_kv_swa : g.attn_head_kv, HD = H * L.hd;
        gf::rms_q8(M.x, nullptr, L.attn_norm, M.eps, E, M.a, M.aq, s);
        if (!mul(L.q, M.aq, M.a, M.q, E, HD, "attn_q")) return false;
        gk::q_prep(M.q, L.q_norm, M.eps, H, L.hd, L.swa ? M.cs_swa : M.cs, M.qr, s);
        gk::attend(M.qr, T.kc, T.vc, std::min<int64_t>(p, T.lag_ring), H, kv, L.hd, 1.0f, G.att, M.ao, s);
        if (quant(L.o.type)) gf::quantize_q8_1(M.ao, M.aoq, HD, s);
        if (!mul(L.o, M.aoq, M.ao, M.y, HD, E, "attn_output")) return false;
        gk::add_norm(M.x, M.y, nullptr, L.post_attn, M.eps, E, nullptr, s);
        gf::rms_q8(M.x, nullptr, L.ffn_norm, M.eps, E, M.a, M.aq, s);
        if (!mul(L.gate, M.aq, M.a, M.dg, E, FF, "ffn_gate") || !mul(L.up, M.aq, M.a, M.du, E, FF, "ffn_up")) return false;
        if (quant(L.down.type)) gf::swiglu_q8(M.dg, M.du, g.swiglu_shexp, FF, M.dhq, s);
        else gf::swiglu_f32(M.dg, M.du, g.swiglu_shexp, FF, M.dg, s);
        if (!mul(L.down, M.dhq, M.dg, M.y, FF, E, "ffn_down")) return false;
        gk::add_norm(M.x, M.y, nullptr, L.post_ffw, M.eps, E, L.scale, s);
    }
    gf::rms_q8(M.x, nullptr, M.out_norm, M.eps, E, M.o, M.oq, s);
    if (!mul(M.head, M.oq, M.o, F->mtp_logits, E, g.n_vocab, "the head")) return false;
    if (!mul(M.post, M.oq, M.o, F->head_x, E, TE, "post_projection")) return false;
    if (gk::launch_errors() != 0) { err = "gemma4 mtp: a kernel launch failed"; return false; }
    return true;
}

}  // namespace strata::core
