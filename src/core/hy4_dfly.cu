// src/core/hy4_dfly.cu - DFly2.1, Hy4.1-flash's block drafter (GGUF arch hy_v4_next_dfly, schema 2), for the verify
// window (Glm5Model members behind the dspark_* / dflash_* hooks).
//
// A block: the anchor y (the last pick, at position p, which the target has not run) and mask rows, up to 7 rows for 7
// drafts.  s = p - 1 is the source row, the target row whose output chose y (hy4_tap_source).
//   1. fused = eh [enorm(e(y)) | hnorm(h_s)]; x0 = e(y) + gate * fused, x1 = e(mask) + gate1 * fused,
//      x2 = e(mask) + gate2 * fused, the later rows e(mask)
//   2. five plain pre-norm layers: the target's gated MLA with the drafter's own weights (q, k_b, v_b, gate, sinks), then
//      a SwiGLU.  Layer i attends the target's cache of layer kv[i] (KV share) at the cells layer kv[i]'s indexer chose for
//      row s (index share), and the block's rows up to its own
//   3. per draft j, in order: c_j = down(silu(cgate(u)) * up(u)) * scale_j, u = [cnorm(z_j) | cenorm(e(the token before))];
//      logits_j = the target's head . z_j + out . c_j; the draft their argmax; its chance sigmoid(w . [z_j | c_j] + b)
// The block's own cache rows go into the target's cache at positions p .. p + 6: free rows, which the target's own pass
// over those positions writes before anything reads them.  The drafter keeps no state, so a dropped draft leaves
// nothing.  Only guesses come from here: the verify window checks every one against the target.
// The forward follows Basalt's (MIT, third_party/basalt: src/models/hy4flash/dfly.cpp), on this engine's kernels.
// STRATA_HY4_DFLY: 0 off; <file>; unset or 1: dfly-*.gguf beside the model's GGUF or a directory up.
// STRATA_HY4_DFLY_N: drafts a block (1 .. 7, default 7)
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/core/knobs.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/hy4_fast.hpp"
#include "strata/qtypes.hpp"
#include "glm_fast_state.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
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
namespace hk = strata::kernels::hy4;

namespace {
constexpr int kDN = 7, kHeads = 32, kRank = 128;
size_t q8f(int64_t n) { return (size_t) (n / 32) * 36; }

struct DflyLayer {
    WSlot q_a, q_b, kv_a, gate, out, fg, fu, fd;
    const float *norm = nullptr, *q_a_norm = nullptr, *kv_a_norm = nullptr, *post = nullptr, *ffn_norm = nullptr, *sinks = nullptr;
    const void *k_b = nullptr, *v_b = nullptr;
};
struct DflyState {
    std::vector<void*> owned, pinned;
    std::vector<DflyLayer> L;
    int n_max = kDN, FF = 0, QL = 0;
    float eps = 1e-5f, base = 1e7f;
    WSlot eh, cg, cu, cd, co;
    const float *enorm = nullptr, *hnorm = nullptr, *g0 = nullptr, *g1 = nullptr, *g2 = nullptr, *cn = nullptr, *ce = nullptr,
                *scale = nullptr, *cw = nullptr, *cb = nullptr, *onorm = nullptr;
    void* emb_d = nullptr;   // the target's token_embd in Q8_0, host-mapped
    float *mask = nullptr, *emb = nullptr, *cat = nullptr, *fused = nullptr, *X = nullptr, *x = nullptr, *qr = nullptr,
          *q = nullptr, *kv = nullptr, *gate = nullptr, *qabs = nullptr, *ctx = nullptr, *o = nullptr, *a = nullptr,
          *dg = nullptr, *du = nullptr, *z = nullptr, *logits = nullptr, *hg = nullptr, *hu = nullptr, *c = nullptr,
          *delta = nullptr;
    void *xq = nullptr, *qrq = nullptr, *oq = nullptr, *dq = nullptr, *catq = nullptr, *hq = nullptr, *cq = nullptr, *zq = nullptr;
    int* pick = nullptr;      // device
    hk::Pos3 *pos_h = nullptr, *pos_d = nullptr;   // host-mapped, as the words below
    int *own_h = nullptr, *own_d = nullptr, *y_h = nullptr, *y_d = nullptr, *pick_h = nullptr, *pick_hd = nullptr;
    float *conf_h = nullptr, *conf_d = nullptr;
    cudaEvent_t done = nullptr;
    uint64_t drafts = 0, none = 0;
    double ms = 0.0;
};
}  // namespace

int Glm5Model::dfly_max() const { return dfly_ != nullptr ? ((const DflyState*) dfly_)->n_max : 0; }

void Glm5Model::dfly_report() const {
    const auto* M = (const DflyState*) dfly_;
    if (M == nullptr || M->drafts + M->none == 0) return;
    std::fprintf(stderr, "hy4 dfly: %llu blocks, %.2f ms each; %llu steps without a source row\n", (unsigned long long) M->drafts,
                 M->ms / (double) std::max<uint64_t>(1, M->drafts), (unsigned long long) M->none);
}

void Glm5Model::dfly_destroy() {
    auto* M = (DflyState*) dfly_;
    if (M == nullptr) return;
    dfly_ = nullptr;
    hy4_tap_free();
    if (M->done) cudaEventDestroy(M->done);
    for (void* p : M->owned) cudaFree(p);
    for (void* p : M->pinned) cudaFreeHost(p);
    delete M;
}

bool Glm5Model::dfly_load(std::string& err) {
    (void) err;
    const Glm5Geometry& g = g_;
    if (!g.is_hy4() || fast_ == nullptr || dfly_ != nullptr || split_next_ != nullptr) return true;
    const char* env = getenv("STRATA_HY4_DFLY");
    if ((env != nullptr && (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0)) ||
        strata::core::env_on("STRATA_GLM_NO_MTP") || abl_loaded())
        return true;
    const char* wv = getenv("STRATA_HY4_WINDOW");
    if (wv != nullptr && std::atoi(wv) == 0) return true;   // (no window to check its drafts)
    std::string path;
    namespace fs = std::filesystem;
    if (env != nullptr && env[0] != '\0' && std::strcmp(env, "1") != 0) {
        path = env;
    } else {
        // (STRATA_DETERMINISTIC compares runs of one VRAM pool: the drafter only by name)
        if (env == nullptr && strata::core::env_on("STRATA_DETERMINISTIC")) return true;
        for (const char* up : {"..", "../.."}) {
            std::error_code ec;
            std::vector<std::string> hit;
            for (fs::directory_iterator it(fs::path(pack_dir_) / up, ec), end; !ec && it != end; it.increment(ec)) {
                const std::string n = it->path().filename().string();
                if (n.rfind("dfly-", 0) == 0 && n.size() > 10 && n.compare(n.size() - 5, 5, ".gguf") == 0) hit.push_back(it->path().string());
            }
            std::sort(hit.begin(), hit.end());
            if (!hit.empty()) { path = hit[0]; break; }
        }
        if (path.empty()) return true;
    }
    std::unique_ptr<strata::GgufFile> gg;
    try {
        gg = std::make_unique<strata::GgufFile>(path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "hy4 dfly: %s not loaded - %s\n", path.c_str(), e.what());
        return true;
    }
    const strata::GgufFile& G = *gg;
    auto* M = new DflyState();
    size_t vram = 0;
    std::string why;
    const auto dev = [&](size_t b) -> void* {
        void* p = nullptr;
        if (!why.empty()) return nullptr;
        if (cudaMalloc(&p, std::max<size_t>(b, 16)) != cudaSuccess) { why = "out of VRAM"; return nullptr; }
        M->owned.push_back(p);
        vram += b;
        return p;
    };
    const auto mapped = [&](size_t b, void** d) -> void* {
        void* h = nullptr;
        if (!why.empty()) return nullptr;
        if (cudaHostAlloc(&h, b, cudaHostAllocMapped) != cudaSuccess) { why = "host memory did not pin"; return nullptr; }
        M->pinned.push_back(h);
        if (cudaHostGetDevicePointer(d, h, 0) != cudaSuccess) why = "pinned memory has no device address";
        std::memset(h, 0, b);
        return h;
    };
    const auto find = [&](const std::string& n, int64_t n_in, int64_t n_out) -> const strata::TensorInfo* {
        if (!why.empty()) return nullptr;
        const strata::TensorInfo* t = G.find(n);
        // (another converter's names of the correction: dfly_logit_correction_*)
        if (t == nullptr && n.rfind("dfly_correction_", 0) == 0) {
            const std::string r = n.substr(16);
            t = G.find("dfly_logit_correction_" + (r == "scale.weight" ? std::string("slot_scale.weight") : r));
        }
        if (t == nullptr) { why = n + " missing (a DFly2.1 GGUF is needed)"; return nullptr; }
        int64_t rows = 1;
        for (size_t i = 1; i < t->shape.size(); ++i) rows *= (int64_t) t->shape[i];
        if (t->shape.empty() || (int64_t) t->shape[0] != n_in || rows != n_out) { why = n + ": another shape"; return nullptr; }
        return t;
    };
    const auto up = [&](const strata::TensorInfo* t, const std::string& n, size_t b) -> void* {
        void* d = dev(b);
        if (d != nullptr && cudaMemcpy(d, G.tensor_data(*t), b, cudaMemcpyHostToDevice) != cudaSuccess) why = n + " did not upload";
        return d;
    };
    const auto f32 = [&](const std::string& n, int64_t k) -> const float* {
        const strata::TensorInfo* t = find(n, k, 1);
        if (t != nullptr && t->type != 0) { why = n + ": not F32"; return nullptr; }
        return t == nullptr ? nullptr : (const float*) up(t, n, (size_t) k * 4);
    };
    const auto q = [&](const std::string& n, int64_t n_in, int64_t n_out) -> WSlot {
        const strata::TensorInfo* t = find(n, n_in, n_out);
        if (t == nullptr) return {};
        const int ty = (int) t->type;
        if (!gf::mv_supported(ty)) { why = n + ": type " + std::to_string(ty); return {}; }
        return WSlot{nullptr, ty, up(t, n, gf::row_bytes(ty, (int) n_in) * (size_t) n_out), n_in, n_out};
    };
    const int D = g.hy_dim, H = kHeads, R = kDN, VN = g.n_vocab;
    const std::string A = "hy_v4_next_dfly.";
    const auto num = [&](const char* k, double dflt) { const auto* v = G.get(A + k); return v != nullptr ? v->num() : dflt; };
    const int NL = (int) num("block_count", 0);
    M->FF = (int) num("feed_forward_length", 0);
    M->QL = (int) num("attention.q_lora_rank", 0);
    M->base = (float) num("rope.freq_base", 1e7);
    M->eps = (float) num("attention.layer_norm_rms_epsilon", 1e-5);
    const int mask_id = (int) (G.get("tokenizer.ggml.mask_token_id") != nullptr ? G.get("tokenizer.ggml.mask_token_id")->num() : 120009);
    std::vector<int> kvl, ixl;
    for (const auto& kv : {std::make_pair("target_kv_layers", &kvl), std::make_pair("target_index_layers", &ixl)})
        if (const auto* v = G.get(A + kv.first)) for (const auto& x : v->items) kv.second->push_back((int) x.u);
    if ((int) num("schema_version", 0) != 2 || (int) num("embedding_length", 0) != D || (int) num("attention.head_count", 0) != H ||
        NL < 1 || NL > 8 || (int) kvl.size() != NL || kvl != ixl || M->FF <= 0 || M->FF % 32 != 0 || M->QL <= 0 ||
        (int) num("target_index_top_k", 2048) != g.idx_top_k || (int) num("logit_correction_rank", 0) != kRank || mask_id >= VN)
        why = "not a DFly2.1 drafter of this model (its hparams differ)";
    M->L.resize((size_t) std::max(NL, 0));
    for (int i = 0; i < NL && why.empty(); ++i) {
        const std::string P = "blk." + std::to_string(i) + ".";
        DflyLayer& L = M->L[(size_t) i];
        L.norm = f32(P + "attn_norm.weight", D);
        L.q_a = q(P + "attn_q_a.weight", D, M->QL);
        L.q_a_norm = f32(P + "attn_q_a_norm.weight", M->QL);
        L.q_b = q(P + "attn_q_b.weight", M->QL, (int64_t) H * (hk::kNope + hk::kRot));
        L.kv_a = q(P + "attn_kv_a_mqa.weight", D, hk::kRow);
        L.kv_a_norm = f32(P + "attn_kv_a_norm.weight", hk::kLat);
        const WSlot kb = q(P + "attn_k_b.weight", hk::kNope, (int64_t) hk::kLat * H), vb = q(P + "attn_v_b.weight", hk::kLat, (int64_t) hk::kV * H);
        if (why.empty() && (kb.type != 8 || vb.type != 8)) why = P + "attn_k_b / attn_v_b: not Q8_0";
        L.k_b = kb.q;
        L.v_b = vb.q;
        L.sinks = f32(P + "attn_sinks.weight", H);
        L.gate = q(P + "attn_gate.weight", D, (int64_t) H * hk::kV);
        L.out = q(P + "attn_output.weight", (int64_t) H * hk::kV, D);
        L.post = f32(P + "post_attention_norm.weight", D);
        L.ffn_norm = f32(P + "ffn_norm.weight", D);
        L.fg = q(P + "ffn_gate.weight", D, M->FF);
        L.fu = q(P + "ffn_up.weight", D, M->FF);
        L.fd = q(P + "ffn_down.weight", M->FF, D);
    }
    M->eh = q("dfly_fusion_eh.weight", 2 * (int64_t) D, D);
    M->enorm = f32("dfly_fusion_enorm.weight", D);
    M->hnorm = f32("dfly_fusion_hnorm.weight", D);
    M->g0 = f32("dfly_fusion_gate.weight", D);
    M->g1 = f32("dfly_fusion_gate1.weight", D);
    M->g2 = f32("dfly_fusion_gate2.weight", D);
    const int CF = 3072;   // the correction's hidden width
    M->cn = f32("dfly_correction_hnorm.weight", D);
    M->ce = f32("dfly_correction_enorm.weight", D);
    M->cg = q("dfly_correction_gate.weight", 2 * (int64_t) D, CF);
    M->cu = q("dfly_correction_up.weight", 2 * (int64_t) D, CF);
    M->cd = q("dfly_correction_down.weight", CF, kRank);
    M->co = q("dfly_correction_out.weight", kRank, VN);
    M->scale = f32("dfly_correction_scale.weight", kDN);
    M->cw = f32("dfly_confidence.weight", D + kRank);
    M->cb = f32("dfly_confidence.bias", 1);
    M->onorm = f32("output_norm.weight", D);
    const auto fl = [&](size_t n) { return (float*) dev(n * R * 4); };
    M->mask = fl(D); M->emb = fl(D); M->cat = fl(2 * D); M->fused = fl(D); M->X = fl(D); M->x = fl(D);
    M->qr = fl(M->QL); M->q = fl(H * 256); M->kv = fl(hk::kRow); M->gate = fl(H * hk::kV); M->qabs = fl(H * hk::kLat);
    M->ctx = fl(H * hk::kLat); M->o = fl(H * hk::kV); M->a = fl(D); M->dg = fl(M->FF); M->du = fl(M->FF); M->z = fl(D);
    M->logits = fl(VN); M->hg = fl(CF); M->hu = fl(CF); M->c = fl(kRank); M->delta = (float*) dev((size_t) VN * 4);
    const auto qb = [&](int64_t n) { return dev(q8f(n) * R); };
    M->xq = qb(D); M->qrq = qb(M->QL); M->oq = qb(H * hk::kV); M->dq = qb(M->FF); M->catq = qb(2 * D); M->hq = qb(CF);
    M->cq = qb(kRank); M->zq = qb(D);
    M->pick = (int*) dev(64);
    M->pos_h = (hk::Pos3*) mapped(sizeof(hk::Pos3) * 8, (void**) &M->pos_d);
    M->own_h = (int*) mapped(64, (void**) &M->own_d);
    M->y_h = (int*) mapped(64, (void**) &M->y_d);
    M->pick_h = (int*) mapped(64, (void**) &M->pick_hd);
    M->conf_h = (float*) mapped(64, (void**) &M->conf_d);
    if (why.empty() && cudaEventCreateWithFlags(&M->done, cudaEventDisableTiming) != cudaSuccess) why = "no event";
    // the target's embedding rows as Q8_0, host-mapped: a draft's token is known on the device only
    const strata::qt::Traits* tt = strata::qt::traits((strata::qt::Type) pack_emb_type_);
    const strata::qt::Traits* tq = strata::qt::traits(strata::qt::Q8_0);
    if (why.empty() && (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr)) why = "token_embd has no row reader";
    if (why.empty()) {
        const size_t src = strata::qt::row_size((strata::qt::Type) pack_emb_type_, D), dst = strata::qt::row_size(strata::qt::Q8_0, D);
        uint8_t* tab = (uint8_t*) mapped((size_t) VN * dst, &M->emb_d);
        std::vector<std::thread> th;
        const int nt = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
        for (int k = 0; k < nt && why.empty(); ++k)
            th.emplace_back([&, k] {
                std::vector<float> row((size_t) D);
                for (int64_t r = (int64_t) VN * k / nt; r < (int64_t) VN * (k + 1) / nt; ++r) {
                    tt->to_float(pack_emb_src_ + (size_t) r * src, row.data(), D);
                    tq->from_float_ref(row.data(), tab + (size_t) r * dst, D);
                }
            });
        for (auto& t : th) t.join();
        std::vector<float> m((size_t) D * R);
        for (int r = 0; r < R; ++r) tt->to_float(pack_emb_src_ + (size_t) mask_id * src, m.data() + (size_t) r * D, D);
        if (why.empty() && cudaMemcpy(M->mask, m.data(), m.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) why = "the mask rows did not upload";
    }
    if (why.empty()) hy4_tap_init(kvl, why);
    if (const char* v = getenv("STRATA_HY4_DFLY_N")) M->n_max = std::max(1, std::min(kDN, std::atoi(v)));
    if (!why.empty()) {   // (said once; the decode goes on without a drafter)
        std::fprintf(stderr, "hy4 dfly: %s not loaded - %s\n", path.c_str(), why.c_str());
        dfly_ = M;
        dfly_destroy();
        cudaGetLastError();
        return true;
    }
    dfly_ = M;
    std::fprintf(stderr, "hy4 dfly: CUDA%d %s drafts up to %d tokens a step: %.0f MB of VRAM\n", dev_,
                 fs::path(path).filename().string().c_str(), M->n_max, (double) vram / 1048576.0);
    return true;
}

bool Glm5Model::dfly_draft(int32_t y, int32_t* drafts, float* conf, std::string& err) {
    DflyState& M = *(DflyState*) dfly_;
    const Glm5Geometry& g = g_;
    FastState* F = fast_;
    cudaStream_t s = F->cs;
    const int64_t p = pos_;
    const int D = g.hy_dim, H = kHeads, VN = g.n_vocab;
    const int R = (int) std::min<int64_t>(M.n_max, max_ctx_ - p - 1);
    for (int i = 0; i < M.n_max; ++i) { drafts[i] = -1; conf[i] = 0.0f; }
    Hy4Tap T;
    if (R < 1 || !hy4_tap_source(p, T)) { ++M.none; return true; }
    const auto t0 = std::chrono::steady_clock::now();
    if (!kv_ensure(p + R, err)) return false;
    const auto mvn = [&](const gf::MvJob* j, int n, int rows) { return gf::mvn_mv(j, n, rows, s); };
    const auto fail = [&](const char* w) { err = std::string("hy4 dfly: ") + w; return false; };
    for (int r = 0; r < R; ++r) {
        M.pos_h[r] = hk::Pos3(T.pos[r][0], T.pos[r][1], T.pos[r][2]);
        M.own_h[r] = (int) (p + r);
    }
    M.y_h[0] = y;
    // the fused rows
    if (!gf::embed_rows_q(8, M.emb_d, M.y_d, 1, D, M.emb, s)) return fail("the embedding");
    hk::rms(M.emb, M.enorm, M.eps, D, M.cat, s);
    hk::rms(T.h, M.hnorm, M.eps, D, M.cat + D, s);
    gf::quantize_q8_1(M.cat, M.catq, 2 * D, s);
    const gf::MvJob je = {M.eh.q, M.catq, M.cat, M.fused, nullptr, 1.0f, M.eh.type, 2 * D, D};
    if (!gf::mv(&je, 1, s)) return fail("the fusion");
    if (R > 3) cudaMemcpyAsync(M.X + 3 * (size_t) D, M.mask, (size_t) (R - 3) * D * 4, cudaMemcpyDeviceToDevice, s);
    hk::add_scaled_rows(M.X, M.emb, M.fused, M.g0, D, s);
    if (R > 1) hk::add_scaled_rows(M.X + D, M.mask, M.fused, M.g1, D, s);
    if (R > 2) hk::add_scaled_rows(M.X + 2 * (size_t) D, M.mask, M.fused, M.g2, D, s);
    const float scale = 1.0f / std::sqrt((float) (hk::kNope + hk::kRot));
    for (size_t i = 0; i < M.L.size(); ++i) {
        const DflyLayer& L = M.L[i];
        hk::rms_rows(M.X, L.norm, M.eps, D, M.x, R, s);
        gf::quantize_q8_1(M.x, M.xq, R * D, s);
        const gf::MvJob j[3] = {{L.q_a.q, M.xq, M.x, M.qr, nullptr, 1.0f, L.q_a.type, D, M.QL},
                                {L.kv_a.q, M.xq, M.x, M.kv, nullptr, 1.0f, L.kv_a.type, D, hk::kRow},
                                {L.gate.q, M.xq, M.x, M.gate, nullptr, 1.0f, L.gate.type, D, H * hk::kV}};
        if (!mvn(j, 3, R)) return fail("q_a / kv_a / gate");
        hk::rms_rows(M.qr, L.q_a_norm, M.eps, M.QL, M.qr, R, s);
        gf::quantize_q8_1(M.qr, M.qrq, R * M.QL, s);
        const gf::MvJob jq = {L.q_b.q, M.qrq, M.qr, M.q, nullptr, 1.0f, L.q_b.type, M.QL, H * (hk::kNope + hk::kRot)};
        if (!mvn(&jq, 1, R)) return fail("q_b");
        hk::mla_prep_rows(M.q, H, M.kv, L.kv_a_norm, M.eps, M.pos_d, p, M.base, T.cache[i], 0, T.ring, R, s);
        hk::mla_absorb(M.q, L.k_b, H, M.qabs, s, false, R);
        // the keys: the source row's cells, then the block's rows (one list, each row its own length)
        hk::AttKeys keys{};
        for (int r = 0; r < R; ++r) {
            keys.lo[r] = T.n[i] < 0 ? 0 : -1;
            keys.n[r] = T.n[i] < 0 ? (int) p + r + 1 : T.n[i] + r + 1;
        }
        if (T.n[i] >= 0) cudaMemcpyAsync(T.cells[i] + T.n[i], M.own_d, (size_t) R * 4, cudaMemcpyDeviceToDevice, s);
        hk::mla_attend_cols(M.qabs, M.q, T.cache[i], T.ring, T.cells[i], 0, keys, L.sinks, scale, H, R, M.ctx, s);
        hk::mla_out(M.ctx, L.v_b, M.gate, H, M.o, s, false, 8, R);
        gf::quantize_q8_1(M.o, M.oq, R * H * hk::kV, s);
        const gf::MvJob jo = {L.out.q, M.oq, M.o, M.a, nullptr, 1.0f, L.out.type, H * hk::kV, D};
        if (!mvn(&jo, 1, R)) return fail("attn_output");
        hk::rms_rows(M.a, L.post, M.eps, D, M.a, R, s);
        hk::add_scaled_rows(M.X, M.X, M.a, nullptr, (int64_t) R * D, s);
        hk::rms_rows(M.X, L.ffn_norm, M.eps, D, M.x, R, s);
        gf::quantize_q8_1(M.x, M.xq, R * D, s);
        const gf::MvJob jf[2] = {{L.fg.q, M.xq, M.x, M.dg, nullptr, 1.0f, L.fg.type, D, M.FF},
                                 {L.fu.q, M.xq, M.x, M.du, nullptr, 1.0f, L.fu.type, D, M.FF}};
        if (!mvn(jf, 2, R)) return fail("the FFN");
        hk::swiglu(M.dg, M.du, R * M.FF, M.dg, s);
        gf::quantize_q8_1(M.dg, M.dq, R * M.FF, s);
        const gf::MvJob jd = {L.fd.q, M.dq, M.dg, M.a, nullptr, 1.0f, L.fd.type, M.FF, D};
        if (!mvn(&jd, 1, R)) return fail("the FFN down");
        hk::add_scaled_rows(M.X, M.X, M.a, nullptr, (int64_t) R * D, s);
    }
    hk::rms_rows(M.X, M.onorm, M.eps, D, M.z, R, s);
    gf::quantize_q8_1(M.z, M.zq, R * D, s);
    const WSlot& ow = ws_map_.at("output.weight");
    const gf::MvJob jh = {ow.q, M.zq, M.z, M.logits, nullptr, 1.0f, ow.type, D, VN};
    if (!mvn(&jh, 1, R)) return fail("the head");
    // the drafts in order: each one's correction reads the token before it
    for (int j = 0; j < R; ++j) {
        const float* zj = M.z + (size_t) j * D;
        float* lj = M.logits + (size_t) j * VN;
        if (j > 0 && !gf::embed_rows_q(8, M.emb_d, M.pick + j - 1, 1, D, M.emb, s)) return fail("the embedding");
        hk::rms(zj, M.cn, M.eps, D, M.cat, s);
        hk::rms(M.emb, M.ce, M.eps, D, M.cat + D, s);
        gf::quantize_q8_1(M.cat, M.catq, 2 * D, s);
        const gf::MvJob jc[2] = {{M.cg.q, M.catq, M.cat, M.hg, nullptr, 1.0f, M.cg.type, 2 * D, (int) M.cg.n_out},
                                 {M.cu.q, M.catq, M.cat, M.hu, nullptr, 1.0f, M.cu.type, 2 * D, (int) M.cu.n_out}};
        if (!gf::mv(jc, 2, s)) return fail("the correction");
        hk::swiglu(M.hg, M.hu, (int) M.cg.n_out, M.hg, s);
        gf::quantize_q8_1(M.hg, M.hq, (int) M.cg.n_out, s);
        const gf::MvJob jd = {M.cd.q, M.hq, M.hg, M.c, nullptr, 1.0f, M.cd.type, (int) M.cd.n_in, kRank};
        if (!gf::mv(&jd, 1, s)) return fail("the correction's down");
        hk::scale_by(M.c, M.scale + j, kRank, s);
        hk::dfly_chance(zj, M.c, M.cw, M.cb, D, kRank, M.conf_d + j, s);
        gf::quantize_q8_1(M.c, M.cq, kRank, s);
        const gf::MvJob jo = {M.co.q, M.cq, M.c, M.delta, nullptr, 1.0f, M.co.type, kRank, VN};
        if (!gf::mv(&jo, 1, s)) return fail("the correction's logits");
        hk::add_scaled_rows(lj, lj, M.delta, nullptr, VN, s);
        gf::argmax(lj, VN, M.pick + j, s);
    }
    cudaMemcpyAsync(M.pick_hd, M.pick, (size_t) R * 4, cudaMemcpyDeviceToDevice, s);
    cudaEventRecord(M.done, s);
    cudaError_t e;
    while ((e = cudaEventQuery(M.done)) == cudaErrorNotReady) {
        if (F->token_spin) glmfast::cpu_relax(); else std::this_thread::yield();
    }
    if (!glmfast::cuda_ok(e, "hy4 dfly completion", err)) return false;
    if (hk::launch_errors() != 0 || gf::launch_errors() != 0) return fail("a kernel launch failed");
    for (int r = 0; r < R; ++r) {
        if (M.pick_h[r] < 0 || M.pick_h[r] >= VN) break;   // (no pick: the drafts end)
        drafts[r] = M.pick_h[r];
        conf[r] = M.conf_h[r];
    }
    ++M.drafts;
    M.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

}  // namespace strata::core
