// src/core/gemma4_fast_path.cu - Google Gemma 4 26B-A4B (GGUF arch gemma4) on the qwen35moe fast path (Glm5Model
// members): the weights (gem4_bind, from qwen35_bind), the caches and scratch (gem4_alloc, from qwen35_alloc) and the
// one-token decode (fast_gem4_layers, from fast_qwen35_layers).  The math is the model's own (transformers'
// modeling_gemma4.py; the float64 reference bench/gemma4/ref_gemma4.py checks it on the GGUF's weights):
//   embedding   R = token_embd[t] * gem_emb_scale (sqrt(n_embd))
//   a layer     x = rms(R) * attn_norm; m = attention(x); R += rms(m) * post_attention_norm
//               dense: f1 = rms(down(gelu_tanh(gate x1) * up x1)) * post_ffw_norm_1, x1 = rms(R) * ffn_norm
//               MoE:   f2 = rms(sum_e w_e expert_e(x2)) * post_ffw_norm_2, x2 = rms(R) * pre_ffw_norm_2, the router a
//                      softmax over W . (rms(R) * ffn_gate_inp.scale / sqrt(n_embd)), the top-k renormalised, times
//                      ffn_down_exps.scale[e] (the shared MoE path: gating 2, nv_scale's down half)
//               R = (R + rms(f1 + f2) * post_ffw_norm) * layer_output_scale
//   attention   q = rope(rms(q_proj x) * q_norm), k = rope(rms(k_proj x) * k_norm), v = rms(v_proj x) (no weight; a full
//               layer without attn_v: v = rms(k_proj x)), NEOX pairs (j, j + hd / 2), GQA, scale 1.  A window layer
//               (gem_swa) sees its last n_swa positions (itself too) from a ring of n_swa rows (position j in row
//               j % n_swa), head_dim gem_hd_swa, RoPE base rope_base_swa over every pair; a full layer every position,
//               head_dim head_dim, rope_base with the GGUF's rope_freqs factors (a pair's frequency / factor: the
//               proportional RoPE turns only the first pairs)
//   head        rms(R) * output_norm -> head_x / head_xq (fast_token's output rows on the tied output.weight, then the
//               final logit softcap ink_softcap)
// The caches: FP16 rows [row][n_kv][hd] a layer (K and V); the window layers' rings ride the qwen35 snapshot
// (q35_snap_copy).  One GPU holds every layer (no split yet); prompts run token by token (no batched prompt path yet).
// Images (set_image_rows: the gemma4v encoder's rows in place of the <|image|> embeddings, between <|image> and
// <image|>): a row is NOT scaled by sqrt(n_embd), takes its own 1-D position, and - 26B-A4B's
// use_bidirectional_attention "vision", llama.cpp's LLAMA_NON_CAUSAL_TYPE_SWA_ONLY - in a window layer an image's
// token at p sees every row of [p - n_swa + 1, the image's last position]: the later tokens of its own image too.  The
// full layers stay causal.  So an image's run of positions is read at its first one, a layer at a time over the whole
// run (gem4_span below: the one-token kernels, a window layer's rows in a scratch in position order); the token
// path's calls at the run's positions then only take the final residual for the head.  STRATA_GEM4_IMAGE_CAUSAL=1 (a
// yardstick): the rows through the token path instead, causal everywhere.
// Dumps (GLM_CB_DIR): <name>-<il>.bin a position's floats appended a call - inp_embd-0, attn_norm / attn_out /
// attn_post / ffn_dense / ffn_moe / l_out per layer, result_norm-0 (GLM_CB_FROM=<position>: from there on).
#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "gemma4_state.hpp"
#include "strata/kernels/gemma4_fast.hpp"
#include "strata/kernels/glm_fast.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

namespace gf = strata::kernels::glmf;
namespace gk = strata::kernels::gem4;

namespace {
int64_t gem_dump_pos = 0;
void gem_dump(cudaStream_t s, const char* name, int il, const float* dev, int64_t n) {
    static const char* dir = getenv("GLM_CB_DIR");
    static const int64_t from = getenv("GLM_CB_FROM") != nullptr ? std::atoll(getenv("GLM_CB_FROM")) : 0;
    if (dir == nullptr || !dir[0] || gem_dump_pos < from) return;
    cudaStreamSynchronize(s);
    std::vector<float> h((size_t) n);
    cudaMemcpy(h.data(), dev, (size_t) n * 4, cudaMemcpyDeviceToHost);
    const std::string p = std::string(dir) + "/" + name + "-" + std::to_string(il) + ".bin";
    if (FILE* f = std::fopen(p.c_str(), "ab")) {
        std::fwrite(h.data(), 4, h.size(), f);
        std::fclose(f);
    }
}
size_t al(size_t b) { return (b + 255u) & ~(size_t) 255u; }
}  // namespace

void Glm5Model::gem4_bind(int il, std::string& missing) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (F->gem4 == nullptr) {
        F->gem4 = new Gem4();
        F->gem4->l.assign((size_t) g.n_layers, Gem4::L{});
    }
    Gem4::L& G = F->gem4->l[(size_t) il];
    auto& Ly = F->L[(size_t) il];
    const std::string P = "blk." + std::to_string(il) + ".";
    const auto f32 = [&](const char* n) -> const float* {
        auto it = w_.find(P + n);
        if (it == w_.end()) { missing += P + n + " (f32) "; return nullptr; }
        return it->second;
    };
    const auto q = [&](const char* n, int64_t n_in, int64_t n_out) -> WSlot {
        const auto it = ws_map_.find(P + n);
        if (it == ws_map_.end() || it->second.type == 0) {
            if (const auto b = w16_.find(P + n); b != w16_.end()) return WSlot{nullptr, gf::kTypeBF16, b->second, n_in, n_out};
            if (const auto f = w_.find(P + n); f != w_.end()) return WSlot{f->second, gf::kTypeF32, f->second, n_in, n_out};
            missing += P + n + " (quant) ";
            return WSlot{};
        }
        if (!gf::mv_supported(it->second.type)) {
            missing += P + n + " (type " + std::to_string(it->second.type) + ") ";
            return WSlot{};
        }
        if ((it->second.n_in != 0 && it->second.n_in != n_in) || (it->second.n_out != 0 && it->second.n_out != n_out))
            missing += P + n + " (shape " + std::to_string(it->second.n_in) + "x" + std::to_string(it->second.n_out) +
                       ", expected " + std::to_string(n_in) + "x" + std::to_string(n_out) + ") ";
        return it->second;
    };
    const bool swa = g.gem_is_swa(il);
    const int E = g.n_embd, H = g.n_head;
    G.hd = swa ? g.gem_hd_swa : g.head_dim;
    G.kv = swa ? g.gem_kv_swa : g.attn_head_kv;
    Ly.lag_swa = swa;
    Ly.attn_norm = f32("attn_norm.weight");
    Ly.post_norm = f32("post_attention_norm.weight");
    Ly.ffn_norm = f32("ffn_norm.weight");
    Ly.q_norm = f32("attn_q_norm.weight");
    Ly.k_norm = f32("attn_k_norm.weight");
    Ly.aq = q("attn_q.weight", E, (int64_t) H * G.hd);
    Ly.ak = q("attn_k.weight", E, (int64_t) G.kv * G.hd);
    G.v_is_k = ws_map_.find(P + "attn_v.weight") == ws_map_.end() && w_.find(P + "attn_v.weight") == w_.end() &&
               w16_.find(P + "attn_v.weight") == w16_.end();
    if (G.v_is_k && swa) missing += P + "attn_v.weight (a window layer's) ";
    if (!G.v_is_k) Ly.av = q("attn_v.weight", E, (int64_t) G.kv * G.hd);
    Ly.out = q("attn_output.weight", (int64_t) H * G.hd, E);
    Ly.ffn_gate = q("ffn_gate.weight", E, g.n_ff_dense);
    Ly.ffn_up = q("ffn_up.weight", E, g.n_ff_dense);
    Ly.ffn_down = q("ffn_down.weight", g.n_ff_dense, E);
    G.post1 = f32("post_ffw_norm_1.weight");
    G.pre2 = f32("pre_ffw_norm_2.weight");
    G.post2 = f32("post_ffw_norm_2.weight");
    G.postf = f32("post_ffw_norm.weight");
    G.rsc = f32("ffn_gate_inp.scale");
    G.lsc = f32("layer_output_scale.weight");
}

bool Glm5Model::gem4_alloc(std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (l0_ != 0 || l1_ != g.n_layers) {
        err = "gemma4: a layer split is not supported yet (one GPU holds every layer)";
        return false;
    }
    if (F->gem4 == nullptr) {
        err = "gemma4: the layers are not bound";
        return false;
    }
    Gem4& G = *F->gem4;
    const int64_t ctx = std::max<int64_t>(max_ctx_, 1);
    const int H = g.n_head, HDm = std::max(g.head_dim, g.gem_hd_swa);
    const int KVm = std::max(g.attn_head_kv * g.head_dim, g.gem_kv_swa * g.gem_hd_swa);
    G.att_floats = std::max(gk::attend_floats(H, g.head_dim, ctx), gk::attend_floats(H, g.gem_hd_swa, std::min<int64_t>(ctx, g.n_swa)));
    size_t cache = 0;
    for (int il = 0; il < g.n_layers; ++il) {
        const auto& L = G.l[(size_t) il];
        const size_t rows = (size_t) (g.gem_is_swa(il) ? std::min<int64_t>(ctx, g.n_swa) : ctx);
        cache += 2 * al(rows * (size_t) L.kv * L.hd * 2);
    }
    const size_t E = (size_t) g.n_embd;
    size_t bytes = cache + al((size_t) H * HDm * 4) * 3 + al((size_t) KVm * 4) * 2 + al((size_t) H * HDm / 32 * 36) +
                   al(E * 4) * 3 + al(G.att_floats * 4) + al((size_t) g.head_dim / 2 * 8) + al((size_t) g.gem_hd_swa / 2 * 8) +
                   al((size_t) g.head_dim / 2 * 8) + al((size_t) g.gem_hd_swa / 2 * 8) + 256;
    void* base = nullptr;
    if (cudaMalloc(&base, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "gemma4: the KV caches and scratch (" + std::to_string(bytes >> 20) + " MB for " + std::to_string(ctx) +
              " tokens) did not allocate";
        return false;
    }
    G.owned.push_back(base);
    cudaMemset(base, 0, bytes);
    qwen35_state_ = base;   // (qwen35_reset / the snapshot see a fast-path state)
    uint8_t* at = (uint8_t*) base;
    const auto take = [&](size_t b) {
        uint8_t* p = at;
        at += al(b);
        return p;
    };
    for (int il = 0; il < g.n_layers; ++il) {
        auto& Ly = F->L[(size_t) il];
        const auto& L = G.l[(size_t) il];
        Ly.lag_ring = (int) (g.gem_is_swa(il) ? std::min<int64_t>(ctx, g.n_swa) : ctx);
        Ly.kc = (uint16_t*) take((size_t) Ly.lag_ring * L.kv * L.hd * 2);
        Ly.vc = (uint16_t*) take((size_t) Ly.lag_ring * L.kv * L.hd * 2);
    }
    G.qraw = (float*) take((size_t) H * HDm * 4);
    G.qr = (float*) take((size_t) H * HDm * 4);
    G.ao = (float*) take((size_t) H * HDm * 4);
    G.kraw = (float*) take((size_t) KVm * 4);
    G.vraw = (float*) take((size_t) KVm * 4);
    G.aoq = take((size_t) H * HDm / 32 * 36);
    G.d1 = (float*) take(E * 4);
    G.d2 = (float*) take(E * 4);
    G.rx = (float*) take(E * 4);
    G.att = (float*) take(G.att_floats * 4);
    G.freq = (double*) take((size_t) g.head_dim / 2 * 8);
    G.freq_swa = (double*) take((size_t) g.gem_hd_swa / 2 * 8);
    G.cs = (float2*) take((size_t) g.head_dim / 2 * 8);
    G.cs_swa = (float2*) take((size_t) g.gem_hd_swa / 2 * 8);
    for (int il = g.n_layers - 1; il >= 0; --il) (g.gem_is_swa(il) ? G.first_swa : G.first) = il;
    // the pairs' frequencies: a window layer base_swa^(-2j / hd_swa); a full layer base^(-2j / hd) / rope_freqs[j]
    {
        const int np = g.head_dim / 2, nps = g.gem_hd_swa / 2;
        std::vector<float> ff((size_t) np, 1.0f);
        if (const auto it = w_.find("rope_freqs.weight"); it != w_.end())
            cudaMemcpy(ff.data(), it->second, (size_t) np * 4, cudaMemcpyDeviceToHost);
        std::vector<double> fr((size_t) np), fs((size_t) nps);
        int turning = 0;
        for (int j = 0; j < np; ++j) {
            fr[(size_t) j] = std::pow((double) g.rope_base, -2.0 * j / (double) g.head_dim) / (double) ff[(size_t) j];
            turning += fr[(size_t) j] * (double) ctx > 1e-6;
        }
        for (int j = 0; j < nps; ++j) fs[(size_t) j] = std::pow((double) g.rope_base_swa, -2.0 * j / (double) g.gem_hd_swa);
        if (cudaMemcpy(G.freq, fr.data(), (size_t) np * 8, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(G.freq_swa, fs.data(), (size_t) nps * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            err = "gemma4: the RoPE frequencies did not upload";
            return false;
        }
        int n_swa_l = 0;
        for (int il = 0; il < g.n_layers; ++il) n_swa_l += g.gem_is_swa(il);
        std::fprintf(stderr, "gemma4: CUDA%d %d window layers (%d KV heads x %d, rings of %lld rows), %d full layers (%d KV "
                             "heads x %d, %d of %d RoPE pairs turning) - KV caches %.2f GB for %lld tokens\n",
                     dev_, n_swa_l, g.gem_kv_swa, g.gem_hd_swa, (long long) std::min<int64_t>(ctx, g.n_swa),
                     g.n_layers - n_swa_l, g.attn_head_kv, g.head_dim, turning, np, (double) cache / 1073741824.0,
                     (long long) ctx);
    }
    q35_kv_b_ = cache;
    q35_kv8_b_ = 0;
    return true;
}

// the verify window's scratch (verify_alloc, once): T = kVerifyMax columns
bool Glm5Model::gem4_win_alloc(std::string& err) {
    FastState* F = fast_;
    if (F == nullptr || F->gem4 == nullptr) { err = "gemma4 verify: no state"; return false; }
    Gem4& G = *F->gem4;
    Gem4::Win& W = G.win;
    if (W.base != nullptr) return true;
    const Glm5Geometry& g = g_;
    const size_t T = (size_t) kVerifyMax, E = (size_t) g.n_embd, H = (size_t) g.n_head,
                 HD = H * (size_t) std::max(g.head_dim, g.gem_hd_swa), FD = (size_t) g.n_ff_dense,
                 KV = (size_t) std::max(g.attn_head_kv * g.head_dim, g.gem_kv_swa * g.gem_hd_swa);
    const int64_t ctx = std::max<int64_t>(max_ctx_, 1);
    W.row_w = g.gem_kv_swa * g.gem_hd_swa;
    std::vector<gk::RingRef> rings;
    W.ri.assign((size_t) g.n_layers, -1);
    for (int il = 0; il < g.n_layers; ++il) {
        if (!g.gem_is_swa(il)) continue;
        W.ri[(size_t) il] = (int) rings.size();
        rings.push_back({F->L[(size_t) il].kc, F->L[(size_t) il].vc, F->L[(size_t) il].lag_ring});
    }
    W.n_rings = (int) rings.size();
    const size_t att = std::max(gk::attend_cols_floats((int) H, g.head_dim, ctx, (int) T),
                                gk::attend_cols_floats((int) H, g.gem_hd_swa, std::min<int64_t>(ctx, g.n_swa), (int) T));
    const size_t save = rings.size() * 2 * T * (size_t) W.row_w * 2;
    const size_t bytes = al(T * HD * 4) * 3 + al(T * KV * 4) * 2 + al(T * HD / 32 * 36) + al(T * E * 4) * 3 + al(att * 4) +
                         al(T * FD * 4) * 2 + al(T * FD / 32 * 36) + al(T * (size_t) g.head_dim / 2 * 8) +
                         al(T * (size_t) g.gem_hd_swa / 2 * 8) + al(save) + al(rings.size() * sizeof(gk::RingRef)) + 256;
    if (cudaMalloc(&W.base, bytes) != cudaSuccess) {
        cudaGetLastError();
        W.base = nullptr;
        err = "gemma4 verify: the window's scratch (" + std::to_string(bytes >> 20) + " MB) did not allocate";
        return false;
    }
    uint8_t* at = (uint8_t*) W.base;
    const auto take = [&](size_t b) {
        uint8_t* p = at;
        at += al(b);
        return p;
    };
    W.qraw = (float*) take(T * HD * 4);
    W.qr = (float*) take(T * HD * 4);
    W.ao = (float*) take(T * HD * 4);
    W.kraw = (float*) take(T * KV * 4);
    W.vraw = (float*) take(T * KV * 4);
    W.aoq = take(T * HD / 32 * 36);
    W.d1 = (float*) take(T * E * 4);
    W.d2 = (float*) take(T * E * 4);
    W.rx = (float*) take(T * E * 4);
    W.att = (float*) take(att * 4);
    W.dg = (float*) take(T * FD * 4);
    W.du = (float*) take(T * FD * 4);
    W.dhq = take(T * FD / 32 * 36);
    W.cs = (float2*) take(T * (size_t) g.head_dim / 2 * 8);
    W.cs_swa = (float2*) take(T * (size_t) g.gem_hd_swa / 2 * 8);
    W.save = (uint16_t*) take(save);
    W.rings = (gk::RingRef*) take(rings.size() * sizeof(gk::RingRef));
    if (!rings.empty() &&
        cudaMemcpy(W.rings, rings.data(), rings.size() * sizeof(gk::RingRef), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        err = "gemma4 verify: the rings' table did not upload";
        return false;
    }
    return true;
}

void Glm5Model::gem4_free() {
    if (fast_ == nullptr || fast_->gem4 == nullptr) return;
    for (void* p : fast_->gem4->owned) cudaFree(p);
    if (fast_->gem4->span.base != nullptr) cudaFree(fast_->gem4->span.base);
    if (fast_->gem4->win.base != nullptr) cudaFree(fast_->gem4->win.base);
    gem4_mtp_free();
    if (qwen35_state_ != nullptr && !fast_->gem4->owned.empty() && qwen35_state_ == fast_->gem4->owned[0]) qwen35_state_ = nullptr;
    delete fast_->gem4;
    fast_->gem4 = nullptr;
}

// the window layers' rings, the runs the qwen35 snapshot keeps (a full layer's rows past the snapshot are written again)
size_t Glm5Model::gem4_ring_bytes(int il) const {
    const FastState* F = fast_;
    if (F == nullptr || F->gem4 == nullptr || !g_.gem_is_swa(il)) return 0;
    const auto& L = F->gem4->l[(size_t) il];
    return (size_t) F->L[(size_t) il].lag_ring * L.kv * L.hd * 2;
}

bool Glm5Model::fast_gem4_layers(int64_t p, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    bool pf_pending = false;
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    if (F->gem4 == nullptr || F->gem4->att == nullptr) { err = "gemma4: the scratch is not allocated"; return false; }
    Gem4& G = *F->gem4;
    const int E = g.n_embd, H = g.n_head;
    if (p >= std::max<int64_t>(max_ctx_, 1)) { err = "gemma4: position " + std::to_string(p) + " is past the context"; return false; }
    gem_dump_pos = p;
    if (F->prof_on) F->mark("start");
    const float inv_sqrt_e = 1.0f / std::sqrt((float) E);
    // ---- an image's run of positions, read whole at its first one (the window layers' bidirectional attention)
    const auto gem4_span = [&](int64_t p0) -> bool {
        Gem4::Span& S = G.span;
        S.p0 = S.p1 = S.next = -1;
        int64_t p1 = p0;
        while (image_row(p1 + 1) != nullptr) ++p1;
        const int64_t N = p1 - p0 + 1, ctx = std::max<int64_t>(max_ctx_, 1);
        if (p1 >= ctx) { err = "gemma4: the image runs past the context"; return false; }
        const int HDs = g.gem_hd_swa, KVs = g.gem_kv_swa, HDm = std::max(g.head_dim, g.gem_hd_swa);
        const int64_t win = std::max<int64_t>(g.n_swa, 1);
        const size_t rowb = (size_t) KVs * HDs * 2;                 // a window layer's K (or V) row, bytes
        if (S.cap < N) {
            if (S.base != nullptr) cudaFree(S.base);
            S = Gem4::Span{};
            const int64_t cap = std::max<int64_t>(N, 280);
            const size_t rows = (size_t) (win - 1 + cap);
            const size_t bytes = al((size_t) cap * E * 4) + al((size_t) cap * H * HDm * 4) + 2 * al(rows * rowb) +
                                 al(gk::attend_floats(H, HDs, (int64_t) rows) * 4) + 256;
            if (cudaMalloc(&S.base, bytes) != cudaSuccess) {
                cudaGetLastError();
                S.base = nullptr;
                err = "gemma4: the image scratch (" + std::to_string(bytes >> 20) + " MB for " + std::to_string(cap) +
                      " image tokens) did not allocate";
                return false;
            }
            uint8_t* at = (uint8_t*) S.base;
            const auto take = [&](size_t b) {
                uint8_t* q = at;
                at += al(b);
                return q;
            };
            S.R = (float*) take((size_t) cap * E * 4);
            S.Q = (float*) take((size_t) cap * H * HDm * 4);
            S.sk = (uint16_t*) take(rows * rowb);
            S.sv = (uint16_t*) take(rows * rowb);
            S.att = (float*) take(gk::attend_floats(H, HDs, (int64_t) rows) * 4);
            S.cap = cap;
        }
        // the rows as the encoder wrote them (no sqrt(n_embd): llama.cpp scales token rows only)
        if (cudaStreamSynchronize(s) != cudaSuccess ||
            cudaMemcpy(S.R, image_row(p0), (size_t) N * E * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            err = "gemma4: the image rows did not upload";
            return false;
        }
        // (no prefetch / lookahead inside the span: they pair a layer with the next one of the same token)
        const int max_pf0 = F->max_pf, n_ahead0 = F->n_ahead;
        F->max_pf = 0;
        F->n_ahead = 0;
        bool ok = true;
        for (int il = l0_; ok && il < l1_; ++il) {
            const auto& Ly = F->L[(size_t) il];
            const auto& L = G.l[(size_t) il];
            const bool swa = Ly.lag_swa;
            const int HD = L.hd, KV = L.kv;
            const size_t rb = (size_t) KV * HD * 2;
            const int64_t ring = Ly.lag_ring;
            // a window layer: the rows of positions [a, p0) from the ring into the scratch, in position order
            const int64_t a = swa ? std::max<int64_t>(0, p0 - (win - 1)) : 0, pre = p0 - a;
            if (swa)
                for (int64_t j = a; j < p0;) {
                    const int64_t r = j % ring, len = std::min(p0 - j, ring - r);
                    cudaMemcpyAsync(S.sk + (size_t) (j - a) * (rb / 2), Ly.kc + (size_t) r * (rb / 2), (size_t) len * rb, cudaMemcpyDeviceToDevice, s);
                    cudaMemcpyAsync(S.sv + (size_t) (j - a) * (rb / 2), Ly.vc + (size_t) r * (rb / 2), (size_t) len * rb, cudaMemcpyDeviceToDevice, s);
                    j += len;
                }
            uint16_t* kb = swa ? S.sk + (size_t) pre * (rb / 2) : Ly.kc + (size_t) p0 * (rb / 2);
            uint16_t* vb = swa ? S.sv + (size_t) pre * (rb / 2) : Ly.vc + (size_t) p0 * (rb / 2);
            float2* cs = swa ? G.cs_swa : G.cs;
            // every token's q / k / v first: a window layer's token reads the run's later rows too
            for (int64_t i = 0; ok && i < N; ++i) {
                gf::rms_q8(S.R + (size_t) i * E, nullptr, Ly.attn_norm, g.norm_eps, E, F->x, F->xq, s);
                gf::MvJob j[3];
                int nj = 0;
                j[nj++] = {Ly.aq.q, F->xq, F->x, G.qraw, nullptr, 1.0f, Ly.aq.type, E, H * HD};
                j[nj++] = {Ly.ak.q, F->xq, F->x, G.kraw, nullptr, 1.0f, Ly.ak.type, E, KV * HD};
                if (!L.v_is_k) j[nj++] = {Ly.av.q, F->xq, F->x, G.vraw, nullptr, 1.0f, Ly.av.type, E, KV * HD};
                if (!gf::mv(j, nj, s)) { err = "gemma4: the attention projections (image)"; ok = false; break; }
                gk::rope_table(p0 + i, swa ? G.freq_swa : G.freq, HD / 2, cs, s);
                gk::head_prep(G.qraw, G.kraw, L.v_is_k ? G.kraw : G.vraw, Ly.q_norm, Ly.k_norm, g.norm_eps, H, KV, HD, cs,
                              S.Q + (size_t) i * H * HD, kb + (size_t) i * (rb / 2), vb + (size_t) i * (rb / 2), s);
            }
            for (int64_t i = 0; ok && i < N; ++i) {
                float* R = S.R + (size_t) i * E;
                if (swa) {   // [p - n_swa + 1, p1]
                    const int64_t lo = std::max<int64_t>(0, p0 + i - (win - 1));
                    gk::attend(S.Q + (size_t) i * H * HD, S.sk + (size_t) (lo - a) * (rb / 2), S.sv + (size_t) (lo - a) * (rb / 2),
                               p1 - lo + 1, H, KV, HD, 1.0f, S.att, G.ao, s);
                } else {     // causal: [0, p]
                    gk::attend(S.Q + (size_t) i * H * HD, Ly.kc, Ly.vc, p0 + i + 1, H, KV, HD, 1.0f, G.att, G.ao, s);
                }
                gf::quantize_q8_1(G.ao, G.aoq, H * HD, s);
                gf::MvJob o = {Ly.out.q, G.aoq, G.ao, F->mixer, nullptr, 1.0f, Ly.out.type, H * HD, E};
                if (!gf::mv(&o, 1, s)) { err = "gemma4: the attention output (image)"; ok = false; break; }
                gk::add_norm(R, F->mixer, nullptr, Ly.post_norm, g.norm_eps, E, nullptr, s);
                gf::rms_q8(R, nullptr, Ly.ffn_norm, g.norm_eps, E, F->x, F->xq, s);
                if (!fast_dense_ffn(il, err)) { ok = false; break; }
                gk::norm(F->ffn, L.post1, 1.0f, g.norm_eps, E, G.d1, s);
                gk::norm(R, L.rsc, inv_sqrt_e, g.norm_eps, E, G.rx, s);
                gf::rms_q8(R, nullptr, L.pre2, g.norm_eps, E, F->x, F->xq, s);
                F->moe_rx = G.rx;
                bool pfp = false;
                ok = fast_moe(il, pfp, err);
                F->moe_rx = nullptr;
                if (!ok) break;
                gk::norm(F->ffn, L.post2, 1.0f, g.norm_eps, E, G.d2, s);
                gk::add_norm(R, G.d1, G.d2, L.postf, g.norm_eps, E, L.lsc, s);
                // the tiers' bookkeeping between two routes of one layer, as between two tokens
                if (!fast_boundary(err)) { ok = false; break; }
            }
            // the run's rows into the ring (its last `ring` positions), as the token path leaves them
            if (ok && swa)
                for (int64_t j = std::max(p0, p1 - ring + 1); j <= p1;) {
                    const int64_t r = j % ring, len = std::min(p1 + 1 - j, ring - r);
                    cudaMemcpyAsync(Ly.kc + (size_t) r * (rb / 2), kb + (size_t) (j - p0) * (rb / 2), (size_t) len * rb, cudaMemcpyDeviceToDevice, s);
                    cudaMemcpyAsync(Ly.vc + (size_t) r * (rb / 2), vb + (size_t) (j - p0) * (rb / 2), (size_t) len * rb, cudaMemcpyDeviceToDevice, s);
                    j += len;
                }
            if (F->prof_on) F->mark("gem4_image");
        }
        F->max_pf = max_pf0;
        F->n_ahead = n_ahead0;
        if (!ok) return false;
        S.p0 = S.next = p0;
        S.p1 = p1;
        return true;
    };
    // STRATA_GEM4_IMAGE_CAUSAL=1 (a yardstick only): an image's rows through the token path, causal in every layer
    static const bool img_causal = [] { const char* v = getenv("STRATA_GEM4_IMAGE_CAUSAL"); return v != nullptr && std::atoi(v) != 0; }();
    const bool image_any = has_image_rows() && image_row(p) != nullptr;
    const bool image = image_any && !img_causal;
    if (image_any && img_causal) {
        // (unscaled, as the span reads them)
    } else if (image) {
        Gem4::Span& S = G.span;
        if (p == 0 || image_row(p - 1) == nullptr) {
            if (!gem4_span(p)) return false;
        } else if (S.next != p || p < S.p0 || p > S.p1) {
            err = "gemma4: position " + std::to_string(p) + " is inside an image whose first rows this state did not read";
            return false;
        }
        S.next = p + 1;
        cudaMemcpyAsync(state_, S.R + (size_t) (p - S.p0) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, s);
    } else {
        G.span.next = -1;
        gk::scale(state_, g.gem_emb_scale, E, s);
    }
    if (dumps) gem_dump(s, "inp_embd", 0, state_, E);
    for (int il = l0_; !image && il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        const auto& L = G.l[(size_t) il];
        const bool swa = Ly.lag_swa;
        const int HD = L.hd, KV = L.kv;
        // ---- attention
        gf::rms_q8(state_, nullptr, Ly.attn_norm, g.norm_eps, E, F->x, F->xq, s);
        if (dumps) gem_dump(s, "attn_norm", il, F->x, E);
        gf::MvJob j[3];
        int nj = 0;
        j[nj++] = {Ly.aq.q, F->xq, F->x, G.qraw, nullptr, 1.0f, Ly.aq.type, E, H * HD};
        j[nj++] = {Ly.ak.q, F->xq, F->x, G.kraw, nullptr, 1.0f, Ly.ak.type, E, KV * HD};
        if (!L.v_is_k) j[nj++] = {Ly.av.q, F->xq, F->x, G.vraw, nullptr, 1.0f, Ly.av.type, E, KV * HD};
        if (!gf::mv(j, nj, s)) { err = "gemma4: the attention projections"; return false; }
        if (F->prof_on) F->mark("gem4_qkv");
        float2* cs = swa ? G.cs_swa : G.cs;
        if (il == (swa ? G.first_swa : G.first)) gk::rope_table(p, swa ? G.freq_swa : G.freq, HD / 2, cs, s);
        const int64_t row = swa ? p % Ly.lag_ring : p;
        const size_t ro = (size_t) row * KV * HD;
        gk::head_prep(G.qraw, G.kraw, L.v_is_k ? G.kraw : G.vraw, Ly.q_norm, Ly.k_norm, g.norm_eps, H, KV, HD, cs, G.qr,
                      Ly.kc + ro, Ly.vc + ro, s);
        const int64_t n = swa ? std::min<int64_t>(p + 1, Ly.lag_ring) : p + 1;
        gk::attend(G.qr, Ly.kc, Ly.vc, n, H, KV, HD, 1.0f, G.att, G.ao, s);
        if (F->prof_on) F->mark("gem4_attend");
        gf::quantize_q8_1(G.ao, G.aoq, H * HD, s);
        gf::MvJob o = {Ly.out.q, G.aoq, G.ao, F->mixer, nullptr, 1.0f, Ly.out.type, H * HD, E};
        if (!gf::mv(&o, 1, s)) { err = "gemma4: the attention output"; return false; }
        if (dumps) gem_dump(s, "attn_out", il, F->mixer, E);
        gk::add_norm(state_, F->mixer, nullptr, Ly.post_norm, g.norm_eps, E, nullptr, s);
        if (dumps) gem_dump(s, "attn_post", il, state_, E);
        if (F->prof_on) F->mark("gem4_attn_out");
        // ---- the dense FFN
        gf::rms_q8(state_, nullptr, Ly.ffn_norm, g.norm_eps, E, F->x, F->xq, s);
        if (!fast_dense_ffn(il, err)) return false;
        gk::norm(F->ffn, L.post1, 1.0f, g.norm_eps, E, G.d1, s);
        if (dumps) gem_dump(s, "ffn_dense", il, G.d1, E);
        // ---- the MoE: the router's input, the experts' input
        gk::norm(state_, L.rsc, inv_sqrt_e, g.norm_eps, E, G.rx, s);
        gf::rms_q8(state_, nullptr, L.pre2, g.norm_eps, E, F->x, F->xq, s);
        if (F->prof_on) F->mark("gem4_norm");
        F->moe_rx = G.rx;
        const bool ok = fast_moe(il, pf_pending, err);
        F->moe_rx = nullptr;
        if (!ok) return false;
        gk::norm(F->ffn, L.post2, 1.0f, g.norm_eps, E, G.d2, s);
        if (dumps) gem_dump(s, "ffn_moe", il, G.d2, E);
        gk::add_norm(state_, G.d1, G.d2, L.postf, g.norm_eps, E, L.lsc, s);
        if (F->prof_on) F->mark("gem4_norm");
        if (dumps) gem_dump(s, "l_out", il, state_, E);
    }
    // the head: x = rms(R) * output_norm -> head_x / head_xq (fast_token runs the output rows and the softcap)
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "gemma4: output_norm.weight"; return false; }
    gf::rms_q8(state_, nullptr, nw->second, g.norm_eps, E, F->head_x, F->head_xq, s);
    if (F->prof_on) F->mark("gem4_head");
    if (dumps) gem_dump(s, "result_norm", 0, F->head_x, E);
    if (gk::launch_errors() != 0) {
        err = "gemma4: a kernel launch failed";
        return false;
    }
    { cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) { err = std::string("gemma4: ") + cudaGetErrorString(e); return false; } }
    return true;
}

}  // namespace strata::core
