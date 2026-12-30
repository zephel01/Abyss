// src/core/nemochonk_fast_path.cu - Mistral NemoChonk-Nano (Mistral 5 Nano, GGUF arch nemochonk) on the qwen35moe fast
// path (Glm5Model members).  The model's math (llama.cpp's src/models/nemochonk.cpp; recipes/nemochonk/nc_ref.py is
// the same in torch), a token:
//   the residual   hc (3) streams, the embedding row copied into each; state_ = [stream][n_embd]
//   read(w, norm)  rms(sum_s w[s] R[s]) * norm              write(M, w, u)  R'[i] = sum_k M[i][k] R[k] + w[i] u
//   a layer        x = read(hc_attn_read, attn_norm); sc = read(hc_moe_read, ffn_pre_exp_norm) on a MoE layer (BEFORE
//                  the mixer's write); mixer = GDP or MQA of x; write(hc_attn_mix, hc_attn_write, mixer); with an FFN:
//                  f = read(hc_ffn_read, ffn_norm); out = the dense ReLU^2 FFN of f, or moe(f, sc);
//                  write(hc_ffn_mix, hc_ffn_write, out)
//   GDP            proj = [attn_q x | attn_k x | attn_v x]; conv of d_conv taps + SiLU; nemochonk_fast's gdp_step (q / k
//                  L2-normed, 3 Householder updates, the decay on the first, the read on the last, x SiLU(attn_gate x),
//                  a per-head RMS norm x ssm_norm); attn_output
//   MQA            q = attn_q x (16 heads of 256), k / v = attn_k x / attn_v x (ONE KV head) into the FP16 caches, no
//                  RoPE, no norm; softmax(q . K / 16) V over every position; attn_output.  Past idx_top_k
//                  positions the DSA lightning indexer picks the idx_top_k the query attends (nc_dsa_select)
//   MoE            logits = ffn_gate_inp sc; latent = ffn_latent_down sc; sigmoid probabilities, the top k by probs +
//                  exp_probs_b, their probs normalised x w_scale (glm_fast's moe_route); the experts in the latent,
//                  ReLU^2(up) -> down (moe_gate_up / moe_down under kRelu2Limit, the blob [up | down]); an RMS norm
//                  (ffn_routed_norm); ffn_latent_up; + the shared expert ffn_down_shexp ReLU^2(ffn_up_shexp f)
//   head           read(hc_head_read, output_norm) -> output.weight
// ReLU^2(x) = relu(16 tanh(x / 16))^2.  The state rides qwen35_alloc: the GDP state / conv rows, an MQA layer's K and V
// cache rows of head_dim FP16.  The batched prompt path is nemochonk_prefill.cu.
// The MTP block (blk.<n_layers>, llama.cpp's build_mtp; load_mtp reads it from the GGUF) drafts for the verify window:
//   x = eh_proj [rms(e) enorm | rms(h) hnorm]   (e: the NEXT token's embedding, h: the trunk's head input at the
//                  position - read(hc_head_read, output_norm) - or, chained, the block's own output)
//   r = x + MQA(rms(x) attn_norm)               (the block's own K / V cache and indexer keys, a row a position)
//   o = r + moe(rms(r) ffn_norm, rms(x) ffn_pre_exp_norm)      (the router and the latent read x, not r)
//   out = rms(o) shared_head_norm -> output.weight: the logits of the token after the next
// nc_mtp_rows / nc_mtp_step behind qwen35_fast_path.cu's q35_mtp_* hooks; verify_part_nc / verify_rewind_nc are the
// window (dsv4_verify.cu's verify): the token path's kernels a column, the GEMVs over the columns in one launch.
#include "glm_fast_state.hpp"
#include "nemochonk_carve.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/giga_fast.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/nemochonk_fast.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/fp4_sparse_down.hpp"
#include "strata/kernels/token_ban.hpp"
#include "strata/kernels/qwen35_fast.hpp"
#include "strata/qtypes.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

namespace gf = strata::kernels::glmf;
namespace q35 = strata::kernels::q35;
namespace nk = strata::kernels::nc;
namespace gk = strata::kernels::giga;

namespace {
using namespace nccarve;
// STRATA_NC_FUSE (default 1): the residual's write, the next reads and their q8_1 rows in one launch (nk::hc_step), ReLU^2
// and the norms with their q8_1 - the same bits as the launches apart (0)
bool nc_fuse() {
    static const bool on = [] { const char* v = getenv("STRATA_NC_FUSE"); return v == nullptr || std::atoi(v) != 0; }();
    return on;
}
bool quantized(int type) { return type != gf::kTypeBF16 && type != gf::kTypeF32; }

void nc_dump(cudaStream_t s, const char* name, int il, const float* dev, int64_t n) {
    static const char* dir = getenv("GLM_CB_DIR");
    if (dir == nullptr) return;
    cudaStreamSynchronize(s);
    std::vector<float> h((size_t) n);
    cudaMemcpy(h.data(), dev, (size_t) n * 4, cudaMemcpyDeviceToHost);
    const std::string p = std::string(dir) + "/" + name + "-" + std::to_string(il) + ".bin";
    if (FILE* f = std::fopen(p.c_str(), "ab")) {
        std::fwrite(h.data(), 4, h.size(), f);
        std::fclose(f);
    }
}
void nc_force(cudaStream_t s, const char* dir, int il, int64_t p, float* state, int hc, int E) {
    const std::string path = std::string(dir) + "/l_out-" + std::to_string(il) + ".f32";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return;
    std::vector<float> r((size_t) hc * E), h((size_t) hc * E);
#ifdef _WIN32
    const bool seek = _fseeki64(f, (long long) p * hc * E * 4, SEEK_SET) == 0;
#else
    const bool seek = fseeko(f, (off_t) p * hc * E * 4, SEEK_SET) == 0;
#endif
    const bool ok = seek && std::fread(r.data(), 4, r.size(), f) == r.size();
    std::fclose(f);
    if (!ok) return;   // (past the reference's positions: the engine's own state)
    for (int i = 0; i < E; ++i)
        for (int k = 0; k < hc; ++k) h[(size_t) k * E + i] = r[(size_t) i * hc + k];
    cudaStreamSynchronize(s);
    cudaMemcpy(state, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
}
}  // namespace

void Glm5Model::nc_bind(int il, std::string& missing) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    auto& Ly = F->L[(size_t) il];
    const std::string P = "blk." + std::to_string(il) + ".";
    const auto f32n = [&](const char* n, size_t count) -> const float* {
        auto it = w_.find(P + n);
        if (it == w_.end()) { missing += P + n + " (f32) "; return nullptr; }
        (void) count;
        return it->second;
    };
    // a projection as the file stores it: a ggml type the GEMVs take (third-party quants: Q8_0, Q4_K, Q5_K, Q6_K ..),
    // BF16 rows (ours), or F32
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
        WSlot w = it->second;
        w.n_in = n_in;
        w.n_out = n_out;
        return w;
    };
    const int E = g.n_embd, H = g.nc_gdp_heads, R = g.nc_gdp_steps, D = g.ssm_state, V = g.nc_gdp_v, DI = H * V;
    const int hc = g.hc;
    Ly.nc_ffn = Ly.mtp ? 2 : g.nc_ffn[(size_t) il];
    Ly.attn_norm = f32n("attn_norm.weight", E);
    if (Ly.mtp) {   // (the MTP block: no streams - eh_proj in, plain residuals, shared_head_norm out)
        Ly.eh = q("nextn.eh_proj.weight", 2 * E, E);
        Ly.enorm = f32n("nextn.enorm.weight", E);
        Ly.hnorm = f32n("nextn.hnorm.weight", E);
        Ly.shnorm = f32n("nextn.shared_head_norm.weight", E);
    } else {
        Ly.nc_rd[0] = f32n("hc_attn_read.weight", hc);
        Ly.nc_mix[0] = f32n("hc_attn_mix.weight", hc * hc);
        Ly.nc_wr[0] = f32n("hc_attn_write.weight", hc);
    }
    if (Ly.recr) {
        Ly.q = q("attn_q.weight", E, (int64_t) H * D);
        Ly.k = q("attn_k.weight", E, (int64_t) H * D * R);
        Ly.v = q("attn_v.weight", E, (int64_t) H * V * R);
        Ly.nc_gate = q("attn_gate.weight", E, DI);
        Ly.nc_beta = q("ssm_beta.weight", E, (int64_t) H * R);
        Ly.nc_alpha = q("ssm_alpha.weight", E, H);
        Ly.out = q("attn_output.weight", DI, E);
        Ly.conv[0] = f32n("ssm_conv1d.weight", (size_t) g.nc_conv_ch() * g.d_conv);
        Ly.dt_bias = f32n("ssm_dt.bias", H);
        Ly.ssm_a = f32n("ssm_a.weight", H);
        Ly.ssm_norm = f32n("ssm_norm.weight", DI);
    } else {
        const int HD = g.n_head * g.head_dim, KV = g.attn_head_kv * g.head_dim;
        Ly.aq = q("attn_q.weight", E, HD);
        Ly.ak = q("attn_k.weight", E, KV);
        Ly.av = q("attn_v.weight", E, KV);
        Ly.out = q("attn_output.weight", HD, E);
        Ly.nc_ik = q("indexer.attn_k.weight", E, g.idx_key);
        Ly.nc_iqb = q("indexer.attn_q_b.weight", E, (int64_t) g.idx_heads * g.idx_key);
        Ly.nc_iproj = q("indexer.proj.weight", E, g.idx_heads);
        Ly.nc_ikn_w = f32n("indexer.k_norm.weight", g.idx_key);
        Ly.nc_ikn_b = f32n("indexer.k_norm.bias", g.idx_key);
        Ly.nc_iqn_w = f32n("indexer.q_norm.weight", E);
        Ly.nc_iqn_b = f32n("indexer.q_norm.bias", E);
    }
    if (Ly.nc_ffn == 0) return;
    Ly.post_norm = f32n("ffn_norm.weight", E);
    if (!Ly.mtp) {
        Ly.nc_rd[1] = f32n("hc_ffn_read.weight", hc);
        Ly.nc_mix[1] = f32n("hc_ffn_mix.weight", hc * hc);
        Ly.nc_wr[1] = f32n("hc_ffn_write.weight", hc);
    }
    if (Ly.nc_ffn == 1) {
        Ly.ffn_up = q("ffn_up.weight", E, g.n_ff_dense);
        Ly.ffn_down = q("ffn_down.weight", g.n_ff_dense, E);
        return;
    }
    // the MoE (fast_setup bound the router, exp_probs_b and the experts' layout)
    const int X = g.exp_dim(), FS = g.n_ff_shexp;
    if (!Ly.mtp) Ly.nc_rd[2] = f32n("hc_moe_read.weight", hc);
    // (NemoChonk-Flash's MTP block has no such norm: its router and latent read what the shared expert reads)
    if (!Ly.mtp || w_.count(P + "ffn_pre_exp_norm.weight") != 0) Ly.nc_pre_norm = f32n("ffn_pre_exp_norm.weight", E);
    Ly.nc_routed_norm = f32n("ffn_routed_norm.weight", X);
    Ly.nc_lat_down = q("ffn_latent_down.weight", E, X);
    Ly.nc_lat_up = q("ffn_latent_up.weight", X, E);
    Ly.nc_sh_up = q("ffn_up_shexp.weight", E, FS);
    Ly.nc_sh_down = q("ffn_down_shexp.weight", FS, E);
}

bool Glm5Model::nc_head2(const void* xq, int T, float* y, cudaStream_t s) {
    const auto* bs = strata::kernels::bias_active();
    static int said = 0;
    if (said++ == 0)
        std::fprintf(stderr, "nemochonk: output head: %s; a token set of %zu ids active\n",
                     nc_head2_ != nullptr ? "a 2-bit copy, the best rows exact" : "whole", bs ? bs->ids.size() : (size_t) 0);
    if (nc_head2_ == nullptr || bs != nullptr) return false;   // (a ban reaches past the 64 best)
    const WSlot& ow = ws_map_.at("output.weight");
    if (!nc_head2_made_) {
        nc_head2_made_ = true;
        gf::head2_pack(ow.type, ow.q, g_.n_embd, g_.n_vocab, nc_head2_, s);
    }
    return gf::head2(nc_head2_, ow.type, ow.q, xq, g_.n_embd, g_.n_vocab, T, y, g_.n_vocab, s);
}

bool Glm5Model::nc_alloc(std::string& err) {
    const Glm5Geometry& g = g_;
    if (l0_ != 0 || l1_ != g.n_layers) {
        err = "nemochonk: a layer split is not supported yet (one GPU holds every layer)";
        return false;
    }
    if (g.idx_key != nk::kGdpD || g.idx_heads < 1 || g.idx_heads > 8 || g.idx_top_k < 1) {
        err = "nemochonk: the DSA indexer's shape (" + std::to_string(g.idx_heads) + " heads of " +
              std::to_string(g.idx_key) + ", top " + std::to_string(g.idx_top_k) + ") is not covered";
        return false;
    }
    const auto hr = w_.find("hc_head_read.weight");
    if (hr == w_.end() || w_.find("output_norm.weight") == w_.end()) {
        err = "nemochonk: hc_head_read.weight / output_norm.weight are missing";
        return false;
    }
    nc_head_read_ = hr->second;
    const NcCarve c = nc_carve(g);
    if (cudaMalloc((void**) &nc_buf_, c.total * 4) != cudaSuccess) {
        cudaGetLastError();
        nc_buf_ = nullptr;
        err = "nemochonk: the scratch (" + std::to_string(c.total * 4 >> 10) + " KB) did not allocate";
        return false;
    }
    cudaMemset(nc_buf_, 0, c.total * 4);
    if (nc_sp_part_ == nullptr) {   // (STRATA_NC_SPARSE's partial rows and counters, a window of 8 columns)
        const size_t pb = (size_t) 8 * g.n_exp_used * g.exp_dim() * 4, cb = ((size_t) 8 * (g.exp_dim() / 64 + 1) * 4 + 255) & ~(size_t) 255,
                     hb = (size_t) 8 * g.nc_conv_ch() * 4;
        if (cudaMalloc((void**) &nc_sp_part_, pb + cb + hb) != cudaSuccess) { err = "nemochonk: the experts' partial rows"; return false; }
        cudaMemset(nc_sp_part_, 0, pb + cb);
        nc_sp_cnt_ = (unsigned*) ((char*) nc_sp_part_ + pb);
        nc_win_h_ = (float*) ((char*) nc_sp_part_ + pb + cb);
    }
    // STRATA_NC_HEAD2 (default 1): 2 bits a weight beside a Q8_0 head (251 MB for 819), read instead of it each token
    static const bool head2 = [] { const char* v = getenv("STRATA_NC_HEAD2"); return v == nullptr || std::atoi(v) != 0; }();
    const auto ow = ws_map_.find("output.weight");
    if (head2 && nc_head2_ == nullptr && ow != ws_map_.end() && gf::head2_supported(ow->second.type, g.n_embd, g.n_vocab) &&
        cudaMalloc(&nc_head2_, gf::head2_bytes(g.n_embd, g.n_vocab)) != cudaSuccess) {
        cudaGetLastError();
        nc_head2_ = nullptr;
    }
    int n_mqa = 0, n_moe = 0, n_dense = 0;
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = fast_->L[(size_t) il];
        n_mqa += !Ly.recr;
        n_moe += Ly.nc_ffn == 2;
        n_dense += Ly.nc_ffn == 1;
    }
    const int n_keys = n_mqa + (lt_ > l1_ ? 1 : 0);   // (the MTP block's attention keeps its own indexer keys)
    if (mtp_il_ >= 0) {
        const NcMtCarve mc = nc_mt_carve(g, (size_t) kVerifyMax);
        if (cudaMalloc((void**) &nc_mt_, mc.total * 4) != cudaSuccess) {
            cudaGetLastError();
            nc_mt_ = nullptr;
            err = "nemochonk: the drafter's scratch (" + std::to_string(mc.total * 4 >> 10) + " KB) did not allocate";
            return false;
        }
        cudaMemset(nc_mt_, 0, mc.total * 4);
    }
    // the DSA indexer: a key row (idx_key FP16) a position for every MQA layer - written at every position, read once
    // the cache holds more than idx_top_k - and the token path's selection scratch: a position's scores, the chosen
    // positions, their K / V rows side by side (the attention kernel then reads idx_top_k rows as a short cache)
    {
        const size_t ctx = (size_t) std::max<int64_t>(max_ctx_, 1), IK = (size_t) g.idx_key, K = (size_t) g.idx_top_k;
        const size_t KVh = (size_t) g.attn_head_kv * g.head_dim;
        const auto al = [](size_t b) { return (b + 255u) & ~(size_t) 255u; };
        const bool sel = ctx > K;   // (a context within the dense range never selects)
        const size_t keys_b = al(ctx * IK * 2), score_b = sel ? al(ctx * 4) : 0, sel_b = sel ? al(K * 4) : 0,
                     ck_b = sel ? al(K * KVh * 2) : 0;
        const size_t bytes = (size_t) n_keys * keys_b + score_b + sel_b + 2 * ck_b;
        if (cudaMalloc(&nc_idx_, bytes) != cudaSuccess) {
            cudaGetLastError();
            nc_idx_ = nullptr;
            err = "nemochonk: the indexer's key caches (" + std::to_string(bytes >> 20) + " MB) did not allocate";
            return false;
        }
        cudaMemset(nc_idx_, 0, bytes);
        uint8_t* at = (uint8_t*) nc_idx_;
        for (int il = l0_; il < lt_; ++il) {
            auto& Ly = fast_->L[(size_t) il];
            if (Ly.recr) continue;
            Ly.nc_keys = (uint16_t*) at;
            at += keys_b;
        }
        nc_score_ = sel ? (float*) at : nullptr;
        at += score_b;
        nc_sel_ = sel ? (int*) at : nullptr;
        at += sel_b;
        nc_ck_ = sel ? (uint16_t*) at : nullptr;
        at += ck_b;
        nc_cv_ = sel ? (uint16_t*) at : nullptr;
    }
    std::fprintf(stderr, "nemochonk: CUDA%d %d GDP layers (%d heads, %d updates a token), %d MQA layers (%d q heads of %d, "
                         "1 KV head), %d streams; FFN: %d MoE (latent %d, %d of %d experts, ReLU^2), %d dense, %d none; "
                         "DSA indexer %d heads of %d, top %d\n",
                 dev_, (l1_ - l0_) - n_mqa, g.nc_gdp_heads, g.nc_gdp_steps, n_mqa, g.n_head, g.head_dim, g.hc, n_moe,
                 g.exp_dim(), g.n_exp_used, g.n_expert, n_dense, (l1_ - l0_) - n_moe - n_dense, g.idx_heads, g.idx_key,
                 g.idx_top_k);
    return true;
}

void Glm5Model::nc_free() {
    if (nc_head2_ != nullptr) cudaFree(nc_head2_);
    if (nc_sp_part_ != nullptr) cudaFree(nc_sp_part_);
    nc_sp_part_ = nullptr;
    nc_head2_ = nullptr;
    nc_head2_made_ = false;
    if (nc_buf_ != nullptr) cudaFree(nc_buf_);
    nc_buf_ = nullptr;
    if (nc_idx_ != nullptr) cudaFree(nc_idx_);
    nc_idx_ = nullptr;
    if (nc_mt_ != nullptr) cudaFree(nc_mt_);
    nc_mt_ = nullptr;
    if (nc_psc_ != nullptr) cudaFree(nc_psc_);
    nc_psc_ = nullptr;
    nc_psc_floats_ = 0;
    if (nc_psteps_ != nullptr) cudaFree(nc_psteps_);
    nc_psteps_ = nullptr;
    nc_score_ = nullptr;
    nc_sel_ = nullptr;
    nc_ck_ = nc_cv_ = nullptr;
    nc_head_read_ = nullptr;
}

bool Glm5Model::fast_nc_gdp(int il, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, H = g.nc_gdp_heads, R = g.nc_gdp_steps, D = g.ssm_state, V = g.nc_gdp_v, DI = H * V;
    const int C = g.nc_conv_ch();
    const NcCarve c = nc_carve(g);
    float* proj = F->q35_qkv;   // q | k x steps | v x steps
    float* beta = nc_buf_ + c.beta;
    float* alpha = nc_buf_ + c.alpha;
    float* gate = F->q35_z;
    gf::MvJob j[6];
    j[0] = {Ly.q.q, F->xq, F->x, proj, nullptr, 1.0f, Ly.q.type, E, H * D};
    j[1] = {Ly.k.q, F->xq, F->x, proj + (size_t) H * D, nullptr, 1.0f, Ly.k.type, E, H * D * R};
    j[2] = {Ly.v.q, F->xq, F->x, proj + (size_t) H * D * (1 + R), nullptr, 1.0f, Ly.v.type, E, H * V * R};
    j[3] = {Ly.nc_gate.q, F->xq, F->x, gate, nullptr, 1.0f, Ly.nc_gate.type, E, DI};
    j[4] = {Ly.nc_beta.q, F->xq, F->x, beta, nullptr, 1.0f, Ly.nc_beta.type, E, H * R};
    j[5] = {Ly.nc_alpha.q, F->xq, F->x, alpha, nullptr, 1.0f, Ly.nc_alpha.type, E, H};
    if (!gf::mv(j, 6, s)) { err = "nemochonk: the GDP projections"; return false; }
    if (F->prof_on) F->mark("nc_gdp_mv");
    q35::conv_silu_step(Ly.gdn_conv, proj, Ly.conv[0], C, g.d_conv, F->q35_h, s);
    nk::gdp_step(F->q35_h, beta, alpha, Ly.dt_bias, Ly.ssm_a, g.nc_decay_min, gate, Ly.ssm_norm, g.norm_eps, H, R,
                 Ly.gdn_state, F->q35_y, s);
    if (F->prof_on) F->mark("nc_gdp_rec");
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    if (dumps) {
        nc_dump(s, "gdp_mixed", il, F->q35_h, C);
        nc_dump(s, "gdp_y", il, F->q35_y, DI);
    }
    const void* yq = nullptr;
    if (quantized(Ly.out.type)) {
        gf::quantize_q8_1(F->q35_y, F->q35_yq, DI, s);
        yq = F->q35_yq;
    }
    gf::MvJob o = {Ly.out.q, yq, F->q35_y, F->mixer, nullptr, 1.0f, Ly.out.type, DI, E};
    if (!gf::mv(&o, 1, s)) { err = "nemochonk: the GDP output"; return false; }
    if (F->prof_on) F->mark("nc_gdp_out");
    return true;
}

bool Glm5Model::fast_nc_mqa(int il, int64_t p, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, NH = g.n_head, HD = NH * g.head_dim, KV = g.attn_head_kv * g.head_dim;
    const int IK = g.idx_key, K = g.idx_top_k;
    const NcCarve c = nc_carve(g);
    float* kraw = nc_buf_ + c.kraw;
    gf::MvJob j[4];
    j[0] = {Ly.aq.q, F->xq, F->x, F->q35_q, nullptr, 1.0f, Ly.aq.type, E, HD};
    j[1] = {Ly.ak.q, F->xq, F->x, F->q35_k, nullptr, 1.0f, Ly.ak.type, E, KV};
    j[2] = {Ly.av.q, F->xq, F->x, F->q35_v, nullptr, 1.0f, Ly.av.type, E, KV};
    j[3] = {Ly.nc_ik.q, F->xq, F->x, kraw, nullptr, 1.0f, Ly.nc_ik.type, E, IK};
    if (!gf::mv(j, 4, s)) { err = "nemochonk: the MQA projections"; return false; }
    if (F->prof_on) F->mark("nc_mqa_mv");
    nk::kv_store(F->q35_k, F->q35_v, KV, Ly.kc + (size_t) p * KV, Ly.vc + (size_t) p * KV, s);
    // the indexer's key of this position (every token); past idx_top_k positions the attention reads the top
    // idx_top_k of them by the lightning indexer's score (its own position among the candidates)
    nk::idx_key_rows(kraw, Ly.nc_ikn_w, Ly.nc_ikn_b, g.nc_ln_eps, IK, 1, Ly.nc_keys + (size_t) p * IK, s);
    static const bool dsa = [] { const char* v = getenv("STRATA_NC_DSA"); return v == nullptr || std::atoi(v) != 0; }();
    if (p + 1 > K && dsa) {   // (STRATA_NC_DSA=0, a check: every position, no selection)
        if (!nc_dsa_select(il, p, err)) return false;
        if (F->prof_on) F->mark("nc_dsa");
        q35::attn_decode(F->q35_q, nc_ck_, nc_cv_, NH, g.attn_head_kv, g.head_dim, K,
                         1.0f / std::sqrt((float) g.head_dim), F->q35_part, F->q35_ao, s);
    } else
    q35::attn_decode(F->q35_q, Ly.kc, Ly.vc, NH, g.attn_head_kv, g.head_dim, (int) p + 1,
                     1.0f / std::sqrt((float) g.head_dim), F->q35_part, F->q35_ao, s);
    if (F->prof_on) F->mark("nc_mqa_attend");
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    if (dumps) nc_dump(s, "kqv_out", il, F->q35_ao, HD);
    const void* aq = nullptr;
    if (quantized(Ly.out.type)) {
        gf::quantize_q8_1(F->q35_ao, F->q35_aoq, HD, s);
        aq = F->q35_aoq;
    }
    gf::MvJob o = {Ly.out.q, aq, F->q35_ao, F->mixer, nullptr, 1.0f, Ly.out.type, HD, E};
    if (!gf::mv(&o, 1, s)) { err = "nemochonk: the MQA output"; return false; }
    if (F->prof_on) F->mark("nc_mqa_out");
    return true;
}

// the lightning indexer at position p (> idx_top_k positions in the cache): q = indexer.attn_q_b LayerNorm(x; q_norm),
// the head weights indexer.proj x / sqrt(heads x key), score(j) = sum_h w[h] relu(q[h] . key[j]) over j <= p, the top
// idx_top_k positions (ascending; ties to the lower) -> nc_sel_, their K / V rows side by side in nc_ck_ / nc_cv_
bool Glm5Model::nc_dsa_select(int il, int64_t p, std::string& err, const float* x, const void* xq) {
    FastState* F = fast_;
    if (x == nullptr) {
        x = F->x;
        xq = F->xq;
    }
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, IK = g.idx_key, IH = g.idx_heads, K = g.idx_top_k, KV = g.attn_head_kv * g.head_dim;
    const NcCarve c = nc_carve(g);
    if (nc_score_ == nullptr || p >= max_ctx_) { err = "nemochonk: the indexer's scratch"; return false; }
    float* qn = nc_buf_ + c.qn;
    void* qnq = (void*) (nc_buf_ + c.qnq);
    float* iq = nc_buf_ + c.iq;
    float* iw = nc_buf_ + c.iw;
    nk::layer_norm_rows(x, Ly.nc_iqn_w, Ly.nc_iqn_b, g.nc_ln_eps, E, 1, qn, nullptr, s);
    const void* qq = nullptr;
    if (quantized(Ly.nc_iqb.type)) {
        gf::quantize_q8_1(qn, qnq, E, s);
        qq = qnq;
    }
    gf::MvJob j[2];
    j[0] = {Ly.nc_iqb.q, qq, qn, iq, nullptr, 1.0f, Ly.nc_iqb.type, E, IH * IK};
    j[1] = {Ly.nc_iproj.q, xq, x, iw, nullptr, 1.0f, Ly.nc_iproj.type, E, IH};
    if (!gf::mv(j, 2, s)) { err = "nemochonk: the indexer's projections"; return false; }
    nk::idx_score_rows(iq, iw, 1.0f / std::sqrt((float) (IK * IH)), Ly.nc_keys, IH, IK, p, 1, nc_score_, max_ctx_, s);
    gk::idx_topk(nc_score_, p + 1, K, nc_sel_, s);
    nk::gather_kv(Ly.kc, Ly.vc, nc_sel_, K, KV, nc_ck_, nc_cv_, s);
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    if (dumps) {
        nc_dump(s, "dsa_score", il, nc_score_, p + 1);
        nc_dump(s, "dsa_sel", il, (const float*) nc_sel_, K);   // (int32 positions)
    }
    return true;
}

bool Glm5Model::fast_nc_dense(int il, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, FF = g.n_ff_dense;
    gf::MvJob up = {Ly.ffn_up.q, F->xq, F->x, F->dg, nullptr, 1.0f, Ly.ffn_up.type, E, FF};
    if (!gf::mv(&up, 1, s)) { err = "nemochonk: the dense FFN's up"; return false; }
    const void* hq = nullptr;
    if (quantized(Ly.ffn_down.type)) {
        if (nc_fuse()) {
            nk::relu2_q8(F->dg, F->dg, F->dhq, FF, s);
        } else {
            nk::relu2(F->dg, F->dg, FF, s);
            gf::quantize_q8_1(F->dg, F->dhq, FF, s);
        }
        hq = F->dhq;
    } else {
        nk::relu2(F->dg, F->dg, FF, s);
    }
    gf::MvJob dn = {Ly.ffn_down.q, hq, F->dg, F->ffn, nullptr, 1.0f, Ly.ffn_down.type, FF, E};
    if (!gf::mv(&dn, 1, s)) { err = "nemochonk: the dense FFN's down"; return false; }
    if (F->prof_on) F->mark("nc_dense");
    return true;
}

// the latent MoE of layer il: f = the FFN read in F->x / F->xq, sc = the shortcut read in the scratch (fast_nc_layers)
// STRATA_NC_FORK (default 1): the MoE's router, latent and experts read the shortcut `sc`, taken BEFORE the mixer's write
// - so they need nothing of the mixer.  The route goes first (its misses leave for the host at once), the wait, the
// fetches and the device's experts run on a second stream while cs runs the mixer and the shared expert; cs joins before
// the CPU lane's answer.  The same launches on the same inputs, but for one GEMV launch split in two: the shared expert's
// up alone (< 256 blocks) takes mv's four-warps-a-row kernel, whose sums round apart from the joint launch's (order of work after Basalt's mistral5
// session, MIT, third_party/basalt).  0: one stream
bool Glm5Model::nc_fork_on() {
    static const bool env = [] { const char* v = getenv("STRATA_NC_FORK"); return v == nullptr || std::atoi(v) != 0; }();
    FastState* F = fast_;
    if (!env || F->prof_on || F->disk_lane) return false;
    if (F->nc_side == nullptr) {
        if (cudaStreamCreateWithPriority(&F->nc_side, cudaStreamNonBlocking, -1) != cudaSuccess ||
            cudaEventCreateWithFlags(&F->nc_ev_fork, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&F->nc_ev_join, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            F->nc_side = nullptr;
            return false;
        }
    }
    return true;
}
// STRATA_NC_FORK_EARLY (default 1): the router, the latent projection and the route on the second stream as well, so the
// mixer starts right behind the residual's read.  (Q4_K projections: mvn's packing scratch is one stream's)
bool Glm5Model::nc_fork_early(int il) const {
    static const bool env = [] { const char* v = getenv("STRATA_NC_FORK_EARLY"); return v == nullptr || std::atoi(v) != 0; }();
    const auto& Ly = fast_->L[(size_t) il];
    return env && Ly.router_type != 12 && Ly.nc_lat_down.type != 12;
}
void Glm5Model::nc_fork_begin() {
    FastState* F = fast_;
    cudaEventRecord(F->nc_ev_fork, F->cs);
    cudaStreamWaitEvent(F->nc_side, F->nc_ev_fork, 0);
    std::swap(F->cs, F->nc_side);
}
void Glm5Model::nc_fork_end() {
    FastState* F = fast_;
    cudaEventRecord(F->nc_ev_join, F->cs);
    std::swap(F->cs, F->nc_side);
}
void Glm5Model::nc_fork_join() { cudaStreamWaitEvent(fast_->cs, fast_->nc_ev_join, 0); }

bool Glm5Model::nc_moe_fork(int il, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, X = g.exp_dim();
    const NcCarve c = nc_carve(g);
    float *sc = nc_buf_ + c.sc, *lat = nc_buf_ + c.lat;
    const void* scq_in = nullptr;
    if (quantized(Ly.nc_lat_down.type) || quantized(Ly.router_type)) {
        if (!nc_scq_done_) gf::quantize_q8_1(sc, (void*) (nc_buf_ + c.scq), E, s);
        scq_in = (void*) (nc_buf_ + c.scq);
    }
    gf::MvJob j[2];
    j[0] = {Ly.router, scq_in, sc, F->rlog, nullptr, 1.0f, Ly.router_type, E, g.n_expert};
    j[1] = {Ly.nc_lat_down.q, scq_in, sc, lat, nullptr, 1.0f, Ly.nc_lat_down.type, E, X};
    const bool early = nc_fork_early(il);
    if (early) nc_fork_begin();
    bool mok;
    {
        strata::kernels::PdlOff first(early);   // (behind the fork's event)
        mok = gf::mv(j, 2, F->cs);
    }
    if (!mok) {
        if (early) nc_fork_end();
        err = "nemochonk: the router / latent projections";
        return false;
    }
    nc_moe_route(il, F->rlog, lat, nc_buf_ + c.latq, nullptr);
    if (!early) nc_fork_begin();
    const bool ok = nc_moe_experts(il, nullptr, nc_buf_ + c.latq, F->hq, nc_buf_ + c.yl, F->sh_out, F->ffn, err, 1);
    nc_fork_end();
    return ok;
}

// forked: nc_moe_fork ran the route and the device's experts
bool Glm5Model::fast_nc_moe(int il, std::string& err, bool forked) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, X = g.exp_dim(), FS = g.n_ff_shexp, NE = g.n_expert;
    const NcCarve c = nc_carve(g);
    float* sc = nc_buf_ + c.sc;
    void* scq = (void*) (nc_buf_ + c.scq);
    float* lat = nc_buf_ + c.lat;
    float* sh = nc_buf_ + c.sh;
    void* shq = (void*) (nc_buf_ + c.shq);
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    // the router, the latent projection (both on sc) and the shared expert's up (on f)
    const void* scq_in = nullptr;
    if (!forked && (quantized(Ly.nc_lat_down.type) || quantized(Ly.router_type))) {
        if (!nc_scq_done_) gf::quantize_q8_1(sc, scq, E, s);   // (hc_step wrote it with the read)
        scq_in = scq;
    }
    gf::MvJob j[3];
    j[0] = {Ly.router, scq_in, sc, F->rlog, nullptr, 1.0f, Ly.router_type, E, NE};
    j[1] = {Ly.nc_lat_down.q, scq_in, sc, lat, nullptr, 1.0f, Ly.nc_lat_down.type, E, X};
    j[2] = {Ly.nc_sh_up.q, F->xq, F->x, sh, nullptr, 1.0f, Ly.nc_sh_up.type, E, FS};
    if (!(forked ? gf::mv(j + 2, 1, s) : gf::mv(j, 3, s))) { err = "nemochonk: the router / latent / shared expert projections"; return false; }
    if (F->prof_on) F->mark("nc_moe_mv");
    if (dumps) {
        nc_dump(s, "ffn_moe_logits", il, F->rlog, NE);
        nc_dump(s, "ffn_latent", il, lat, X);
    }
    if (!forked) nc_moe_route(il, F->rlog, lat, nc_buf_ + c.latq, nullptr);
    // the shared expert while the fetches run: ReLU^2, its down -> sh_out
    const void* shq_in = nullptr;
    if (quantized(Ly.nc_sh_down.type)) {
        if (nc_fuse()) {
            nk::relu2_q8(sh, sh, shq, FS, s);
        } else {
            nk::relu2(sh, sh, FS, s);
            gf::quantize_q8_1(sh, shq, FS, s);
        }
        shq_in = shq;
    } else {
        nk::relu2(sh, sh, FS, s);
    }
    gf::MvJob sd = {Ly.nc_sh_down.q, shq_in, sh, F->sh_out, nullptr, 1.0f, Ly.nc_sh_down.type, FS, E};
    if (!gf::mv(&sd, 1, s)) { err = "nemochonk: the shared expert's down"; return false; }
    if (F->prof_on) F->mark("nc_shexp");
    if (forked) nc_fork_join();
    if (!nc_moe_experts(il, nullptr, nc_buf_ + c.latq, F->hq, nc_buf_ + c.yl, F->sh_out, F->ffn, err, forked ? 2 : 3)) return false;
    if (dumps) {
        nc_dump(s, "ffn_moe_out", il, nc_buf_ + c.yl, X);
        nc_dump(s, "shared", il, F->sh_out, E);
    }
    return true;
}

// a route: the latent's q8_1 (latq), then glm_fast's moe_route on its router logits.  vmd: a verify window column's
// plan (dsv4_verify.cu's VerifyBuf::md - its own request, the shared tables); null: the token path's
bool Glm5Model::nc_lane(int il, bool window) const {
    static const bool win = [] { const char* v = getenv("STRATA_NC_WIN_LANE"); return v == nullptr || std::atoi(v) != 0; }();
    const FastState* F = fast_;
    return (!window || win) && !F->L[(size_t) il].mtp && F->cpu_plan != 0ull && F->cpu_fmt[(size_t) il].n_ff > 0;
}

// (win_more: a window's column - that many more routes of the layer follow before any answer is awaited, so the CPU
// lane takes the columns' experts in one call, fast_cpu_experts_multi)
void Glm5Model::nc_moe_route(int il, const float* rlog, const float* lat, float* latq, const void* vmd, int win_more) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int X = g.exp_dim(), NE = g.n_expert;
    gf::quantize_q8_1(lat, (void*) latq, X, s);
    gf::MoeDev md = vmd != nullptr ? *(const gf::MoeDev*) vmd : F->md;
    md.nv_scale = Ly.nv_scale;
    if (vmd == nullptr) {
        md.pf_src = F->pf_buf[il & 1];
        md.pf_dst = F->pf_buf[il & 1] + 8;
        md.pf_n = F->pf_n_buf[il & 1];
    }
    static const int promote_min = [] {
        const char* v = getenv("STRATA_GLM_PROMOTE_MIN");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    // the CPU lane (fast_cpu_lane_setup; fast_moe's rule): of a route's RAM-tier experts the plan's share is computed
    // by the host from the request's x - here the LATENT (lat, X wide: the route copies X floats, the lane's formats
    // are X wide) - and its answer, the experts' weighted sum in the latent, joins yl before the routed norm.  A verify
    // window's columns (vmd) too: left on the GPU, a window pulled its RAM-tier experts over PCIe and promoted them
    // (11-46 fetches a token against none on the token path) and cost 23-26 ms against a 6.3 ms token.  The MTP block
    // keeps its experts on the GPU
    const bool lane = nc_lane(il, vmd != nullptr);
    const bool dlane = lane && vmd == nullptr && F->disk_lane;   // (STRATA_GLM_DISK_LANE, as fast_moe: -1 tells the route)
    // (no shared expert in the route launch, no prediction / lookahead; the iGPU lane's q8_1 x: not for nemochonk)
    gf::moe_route(rlog, Ly.router_bias, NE, g.n_exp_used, g.w_scale, g.norm_w != 0, il, lat, X, md, nullptr, nullptr,
                  g.lim_shexp(il), 0, F->sh_hq, s, nullptr, nullptr, 0, nullptr, nullptr, 0, fast_skip_from(il),
                  lane ? F->cpu_plan : 0ull, dlane ? -1 : promote_min, 0, g.gating, nullptr, fast_skip_w(il),
                  F->tail_skip_disk ? 1 : 0, nullptr, lane ? win_more : 0);
    if (F->prof_on) F->mark(vmd != nullptr ? "vn_route" : "moe_route");   // (vn_*: a verify window's)
    ++F->expected;
    if (vmd == nullptr && F->bg_moe > 0 && !F->kda_graph_on) F->bg_drain(s, F->bg_moe, F->bg_moe_mask);
}

// ... and its experts: the wait, the fetch, ReLU^2(up) -> down in the latent (hq: the h rows' q8_1, yl: the routed
// sum), then nc_moe_up.  hq null: the wait and the fetch alone (the window's column-batched launches follow)
bool Glm5Model::nc_moe_experts(int il, const void* vmd, const float* latq, void* hq, float* yl, const float* sh_out,
                               float* ffn, std::string& err, int part) {
    // part: 1 to moe_down (the fork's stream), 2 from the CPU lane's answer on (after the join), 3 both
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int X = g.exp_dim();
    gf::MoeDev md = vmd != nullptr ? *(const gf::MoeDev*) vmd : F->md;
    md.nv_scale = Ly.nv_scale;
    if (vmd == nullptr) {
        md.pf_src = F->pf_buf[il & 1];
        md.pf_dst = F->pf_buf[il & 1] + 8;
        md.pf_n = F->pf_n_buf[il & 1];
    }
    if (part & 1) {
    {
        strata::kernels::PdlOff first(part == 1);   // (behind the fork's event)
        gf::moe_wait(md, X, s);
    }
    if (F->prof_on) F->mark(vmd != nullptr ? "vn_wait" : "moe_wait");
    gf::moe_fetch(md, g.n_exp_used, Ly.blob, s);
    if (F->prof_on) F->mark(vmd != nullptr ? "vn_fetch" : "moe_fetch");
    if (hq == nullptr) return true;
    gf::moe_gate_up(Ly.gu_type, md, g.n_exp_used, X, g.n_ff_exp, g.lim_exp(il), (const void*) latq, hq, nullptr, 0,
                    F->sh_hq, 0, F->sh_out, s, Ly.up_type);
    if (F->prof_on) F->mark(vmd != nullptr ? "vn_gate_up" : "moe_gate_up");
    if (Ly.dn_col) {
        strata::kernels::fp4s::Args a;
        a.plan_ptr = md.plan_ptr;
        a.plan_w = md.plan_w;
        a.k = g.n_exp_used; a.n_embd = X; a.n_ff = g.n_ff_exp;
        a.down_off = Ly.down_off;
        a.hq = hq;
        a.out = yl;
        a.part = nc_sp_part_;
        a.cnt = nc_sp_cnt_;
        if (!strata::kernels::fp4s::down(a, 1, s)) { err = "nemochonk: the experts' sparse down product"; return false; }
    } else
        gf::moe_down(Ly.d_type, md, g.n_exp_used, X, g.n_ff_exp, Ly.down_off, hq, nullptr, yl, s);
    if (F->prof_on) F->mark(vmd != nullptr ? "vn_down" : "moe_down");
    }
    if (part == 1) return true;
    strata::kernels::PdlOff joined(part == 2);   // (behind the join's event: this launch and the few after it)
    // the CPU lane's experts last (the device's own rows ran while the CPU worked): yl += its sum, X rows.  Always in
    // this layer - no expert deferral (STRATA_GLM_DEFER) here: the routed norm below needs the whole sum.  (nc_moe_route's
    // rule)
    if (nc_lane(il, vmd != nullptr)) {
        gf::moe_cpu_wait(md, X, yl, s, 1, g.n_exp_used);
        if (F->prof_on) F->mark(vmd != nullptr ? "vn_cpu_wait" : "moe_cpu_wait");
    }
    if (!nc_moe_up(il, yl, sh_out, ffn, err, vmd != nullptr)) return false;
    if (vmd == nullptr && !F->kda_graph_on) F->bg_drain(s, F->bg_pace, F->bg_attn_mask);
    return true;
}

// back to n_embd: latent_up of the normed routed sum, plus the shared expert's output (the GEMV's bias)
bool Glm5Model::nc_moe_up(int il, const float* yl, const float* sh_out, float* ffn, std::string& err, bool win) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, X = g.exp_dim();
    const NcCarve c = nc_carve(g);
    float* ylr = nc_buf_ + c.ylr;
    void* ylq = (void*) (nc_buf_ + c.ylq);
    const void* ylq_in = nullptr;
    if (quantized(Ly.nc_lat_up.type)) {
        if (nc_fuse()) {
            nk::rms_q8(yl, Ly.nc_routed_norm, g.norm_eps, X, 1, ylr, ylq, s);
        } else {
            nk::rms(yl, Ly.nc_routed_norm, g.norm_eps, X, ylr, s);
            gf::quantize_q8_1(ylr, ylq, X, s);
        }
        ylq_in = ylq;
    } else {
        nk::rms(yl, Ly.nc_routed_norm, g.norm_eps, X, ylr, s);
    }
    gf::MvJob up = {Ly.nc_lat_up.q, ylq_in, ylr, ffn, sh_out, 1.0f, Ly.nc_lat_up.type, X, E};
    if (!gf::mv(&up, 1, s)) { err = "nemochonk: the latent's up projection"; return false; }
    if (F->prof_on) F->mark(win ? "vn_moe_out" : "nc_moe_out");
    return true;
}

// nc_moe_up over a window's columns: the norm and the q8_1 in one launch (ylr [T][X], ylq [T] rows), a GEMV a column
bool Glm5Model::nc_moe_up_rows(int il, const float* yl, float* ylr, void* ylq, const float* sh_out, float* ffn, int T,
                               std::string& err) {
    const Glm5Geometry& g = g_;
    cudaStream_t s = fast_->cs;
    const auto& Ly = fast_->L[(size_t) il];
    const int E = g.n_embd, X = g.exp_dim();
    nk::rms_q8(yl, Ly.nc_routed_norm, g.norm_eps, X, T, ylr, ylq, s);
    for (int t = 0; t < T; ++t) {
        gf::MvJob up = {Ly.nc_lat_up.q, (const uint8_t*) ylq + (size_t) t * (X / 32) * 36, ylr + (size_t) t * X,
                        ffn + (size_t) t * E, sh_out + (size_t) t * E, 1.0f, Ly.nc_lat_up.type, X, E};
        if (!gf::mv(&up, 1, s)) { err = "nemochonk: the latent's up projection"; return false; }
    }
    if (fast_->prof_on) fast_->mark("vn_moe_out");
    return true;
}

bool Glm5Model::fast_nc_layers(int64_t p, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    const int E = g.n_embd, hc = g.hc;
    const NcCarve c = nc_carve(g);
    // a read's q8_1 only where a quantized projection takes it (our BF16 file: never)
    const auto read = [&](const float* w, const float* norm, float* x, void* xq, bool q8) {
        nk::hc_read(state_, w, norm, g.norm_eps, hc, E, x, s);
        if (q8) gf::quantize_q8_1(x, xq, E, s);
    };
    // a parity aid: STRATA_NC_FORCE=<nc_ref.py --dump dir> replaces every layer's input with the reference's streams
    // (l_out-<il - 1>.f32 [T][n_embd][hc]) at this position, so a layer's dump shows that layer's error alone
    static const char* force = getenv("STRATA_NC_FORCE");
    if (F->prof_on) F->mark("start");
    if (dumps) nc_dump(s, "inp_streams", 0, state_, (int64_t) hc * E);
    // (fused: a sublayer's update waits in `pend` for the next read's launch)
    const bool fuse = nc_fuse() && !dumps && force == nullptr && E <= 8192 && E % 32 == 0;
    const bool fork = fuse && nc_fork_on();
    struct { const float *M = nullptr, *w = nullptr, *u = nullptr; } pend;
    const auto step = [&](const nk::HcRead& a, const nk::HcRead& b) {
        if (!nk::hc_step(state_, hc * E, pend.M, pend.w, pend.u, E, a, b, g.norm_eps, hc, E, 1, s)) return false;
        pend = {};
        return true;
    };
    struct ScqReset { bool& f; ~ScqReset() { f = false; } } scq_reset{nc_scq_done_};   // (the MTP block's own MoE quantizes)
    const auto run = [&](int a0, int a1) {
    for (int il = a0; il < a1; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (force != nullptr && il > 0) nc_force(s, force, il - 1, p, state_, hc, E);
        const bool mq = Ly.recr ? quantized(Ly.q.type) || quantized(Ly.k.type) || quantized(Ly.v.type) ||
                                      quantized(Ly.nc_gate.type) || quantized(Ly.nc_beta.type) || quantized(Ly.nc_alpha.type)
                                : quantized(Ly.aq.type) || quantized(Ly.ak.type) || quantized(Ly.av.type) ||
                                      quantized(Ly.nc_ik.type) || quantized(Ly.nc_iproj.type);
        if (fuse) {
            nk::HcRead b;
            nc_scq_done_ = false;
            if (Ly.nc_ffn == 2) {
                nc_scq_done_ = quantized(Ly.nc_lat_down.type) || quantized(Ly.router_type);
                b = {Ly.nc_rd[2], Ly.nc_pre_norm, nc_buf_ + c.sc, nc_scq_done_ ? (void*) (nc_buf_ + c.scq) : nullptr};
            }
            if (!step({Ly.nc_rd[0], Ly.attn_norm, F->x, mq ? F->xq : nullptr}, b)) { err = "nemochonk: the residual"; return false; }
        } else
        read(Ly.nc_rd[0], Ly.attn_norm, F->x, F->xq, mq);
        // the MoE's shortcut read, before the mixer's write (its q8_1 in fast_nc_moe, where a weight takes it)
        if (!fuse && Ly.nc_ffn == 2) nk::hc_read(state_, Ly.nc_rd[2], Ly.nc_pre_norm, g.norm_eps, hc, E, nc_buf_ + c.sc, s);
        if (F->prof_on) F->mark("nc_read");
        if (dumps) nc_dump(s, "attn_norm", il, F->x, E);
        const bool forked = fork && Ly.nc_ffn == 2;
        if (forked && !nc_moe_fork(il, err)) return false;
        if (!(Ly.recr ? fast_nc_gdp(il, err) : fast_nc_mqa(il, p, err))) return false;
        if (dumps) nc_dump(s, "mixer", il, F->mixer, E);
        if (fuse) pend = {Ly.nc_mix[0], Ly.nc_wr[0], F->mixer};
        else nk::hc_write(state_, Ly.nc_mix[0], Ly.nc_wr[0], F->mixer, hc, E, s);
        if (Ly.nc_ffn != 0) {
            const bool fq = Ly.nc_ffn == 1 ? quantized(Ly.ffn_up.type) : quantized(Ly.nc_sh_up.type);
            if (fuse) {
                if (!step({Ly.nc_rd[1], Ly.post_norm, F->x, fq ? F->xq : nullptr}, {})) { err = "nemochonk: the residual"; return false; }
            } else
            read(Ly.nc_rd[1], Ly.post_norm, F->x, F->xq, fq);
            if (F->prof_on) F->mark("nc_read");
            if (dumps) nc_dump(s, "ffn_norm", il, F->x, E);
            if (!(Ly.nc_ffn == 1 ? fast_nc_dense(il, err) : fast_nc_moe(il, err, forked))) return false;
            if (dumps) nc_dump(s, "ffn_out", il, F->ffn, E);
            if (fuse) pend = {Ly.nc_mix[1], Ly.nc_wr[1], F->ffn};
            else nk::hc_write(state_, Ly.nc_mix[1], Ly.nc_wr[1], F->ffn, hc, E, s);
        }
        if (dumps) nc_dump(s, "l_out", il, state_, (int64_t) hc * E);
    }
    return true;
    };
    // STRATA_NC_GRAPH=1: each run of GDP layers (their launches' arguments never change: the state is updated in place) as
    // one CUDA graph; the MQA layers between them take the position and run as launches.  A capture that fails leaves the
    // run as launches
    static const bool graph_env = [] { const char* v = getenv("STRATA_NC_GRAPH"); return v != nullptr && std::atoi(v) != 0; }();
    const bool graph = graph_env && fuse && !F->prof_on && !F->disk_lane;
    if (graph) {   // (no paced tier copies from inside the layers: what is queued goes now, as inkling's token graph)
        F->kda_graph_on = true;
        F->bg_drain(s, SIZE_MAX);
        if (F->copy2 != nullptr) F->bg_drain(s, SIZE_MAX, 3, F->copy2);
    }
    for (int a0 = l0_; a0 < l1_;) {
        int a1 = a0 + 1;
        const bool rec = F->L[(size_t) a0].recr;
        while (a1 < l1_ && F->L[(size_t) a1].recr == rec) ++a1;
        if (!graph || !rec) {
            if (!run(a0, a1)) return false;
            a0 = a1;
            continue;
        }
        auto& gm = F->nc_graphs[a0];
        if (gm.plan != F->cpu_plan) {   // (the plan changes only at a token's end)
            gm = FastState::NcGraph();
            gm.plan = F->cpu_plan;
        }
        if (!gm.made) {
            gm.made = true;
            const uint64_t e0 = F->expected;
            const auto pend0 = pend;
            std::string ge;
            bool ok = gm.g.begin(s, ge);
            if (ok) {
                {
                    strata::kernels::PdlCapture pc(strata::kernels::pdl_enabled());
                    ok = run(a0, a1);
                }
                const cudaError_t ce = cudaGetLastError();
                if (!ok || ce != cudaSuccess) {
                    cudaGraph_t junk = nullptr;
                    cudaStreamEndCapture(s, &junk);
                    if (junk) cudaGraphDestroy(junk);
                    ok = false;
                } else {
                    ok = gm.g.end(s, ge);
                }
            }
            cudaGetLastError();
            gm.requests = F->expected - e0;
            F->expected = e0;
            gm.M = pend.M; gm.w = pend.w; gm.u = pend.u;
            pend = pend0;
            gm.bad = !ok;
            if (!ok) {
                std::fprintf(stderr, "nemochonk: layers %d-%d did not capture (%s%s) - launches\n", a0, a1 - 1, ge.c_str(), err.c_str());
                err.clear();
                gm.g = CapturedGraph();
            }
        }
        if (gm.bad) {
            if (!run(a0, a1)) return false;
        } else {
            if (!gm.g.launch(s, err)) return false;
            F->expected += gm.requests;
            pend = {gm.M, gm.w, gm.u};
        }
        a0 = a1;
    }
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end() || nc_head_read_ == nullptr) { err = "nemochonk: output_norm.weight / hc_head_read.weight"; return false; }
    const auto ow = ws_map_.find("output.weight");
    const bool hq8 = ow == ws_map_.end() || quantized(ow->second.type);
    if (fuse) {   // (the last update and the head's read)
        if (!step({nc_head_read_, nw->second, F->head_x, hq8 ? F->head_xq : nullptr}, {})) { err = "nemochonk: the residual"; return false; }
    } else
    read(nc_head_read_, nw->second, F->head_x, F->head_xq, hq8);
    if (F->prof_on) F->mark("nc_head");
    if (dumps) nc_dump(s, "result_norm", 0, F->head_x, E);
    if (nk::launch_errors() != 0) { err = "nemochonk: a kernel launch failed"; return false; }
    { cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) { err = std::string("nemochonk: ") + cudaGetErrorString(e); return false; } }
    return true;
}

// ---------------------------------------------------------------- the MTP block: the drafter
// the cache rows of positions p0 .. p0 + n - 1 from their head inputs (h_stride floats apart) and next tokens: eh_proj,
// the attention norm, k / v into the block's FP16 caches and the indexer's key (kVerifyMax rows at a time) - no query,
// no attention, no MoE.  STRATA_NC_MTP_TRACE=1 with GLM_CB_DIR (a parity aid): a single row runs the block whole
// (nc_mtp_step) so its dumps cover every position
bool Glm5Model::nc_mtp_rows(int64_t p0, int n, const float* h_rows, size_t h_stride, const int32_t* next,
                            std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int il = mtp_il_, E = g.n_embd, KV = g.attn_head_kv * g.head_dim, IK = g.idx_key;
    const auto& Ly = F->L[(size_t) il];
    if (nc_mt_ == nullptr || il < 0 || p0 < 0 || p0 + n > max_ctx_) { err = "nemochonk mtp: no draft block (or rows past the context)"; return false; }
    static const bool trace = getenv("GLM_CB_DIR") != nullptr && getenv("STRATA_NC_MTP_TRACE") != nullptr &&
                              std::atoi(getenv("STRATA_NC_MTP_TRACE")) != 0;
    if (trace && n == 1) {
        if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "nemochonk mtp trace", err)) return false;
        F->tok_in_h[0] = next[0];
        if (!nc_mtp_step(p0, F->tok_in_d, h_rows, F->q35_mt_conf_d, F->q35_mt_tok, err)) return false;
        if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "nemochonk mtp trace", err)) return false;
        q35_row_done_ = std::max(q35_row_done_, p0);
        return F->route_ok(err);
    }
    const NcMtCarve mc = nc_mt_carve(g, (size_t) kVerifyMax);
    float* cat = nc_mt_ + mc.cat;
    void* catq = (void*) (nc_mt_ + mc.catq);
    float* kraw = nc_mt_ + mc.kraw;
    const size_t q8e = (size_t) (E / 32) * 36, q8c = (size_t) (2 * E / 32) * 36;
    const bool ehq = quantized(Ly.eh.type);
    const bool xq = quantized(Ly.ak.type) || quantized(Ly.av.type) || quantized(Ly.nc_ik.type);
    for (int r0 = 0; r0 < n; r0 += kVerifyMax) {
        const int m = std::min((int) kVerifyMax, n - r0);
        if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "nemochonk mtp rows", err)) return false;   // (tok_in_h)
        for (int t = 0; t < m; ++t) F->tok_in_h[t] = next[r0 + t];
        if (!gf::embed_rows_q(F->emb_tab_d ? pack_emb_type_ : 8 /* Q8_0 */, F->emb_tab_d ? F->emb_tab_d : F->emb_q8_d,
                              F->tok_in_d, m, E, F->q35_mt_emb, s)) { err = "nemochonk mtp: the embedding rows"; return false; }
        for (int t = 0; t < m; ++t) {
            nk::rms(F->q35_mt_emb + (size_t) t * E, Ly.enorm, g.norm_eps, E, cat + (size_t) t * 2 * E, s);
            nk::rms(h_rows + (size_t) (r0 + t) * h_stride, Ly.hnorm, g.norm_eps, E, cat + (size_t) t * 2 * E + E, s);
            if (ehq) gf::quantize_q8_1(cat + (size_t) t * 2 * E, (uint8_t*) catq + (size_t) t * q8c, 2 * E, s);
        }
        gf::MvJob eh = {Ly.eh.q, ehq ? catq : nullptr, cat, F->q35_mt_hid, nullptr, 1.0f, Ly.eh.type, 2 * E, E};
        if (!gf::mvn_mv(&eh, 1, m, s)) { err = "nemochonk mtp: eh_proj rows"; return false; }
        for (int t = 0; t < m; ++t) {
            nk::rms(F->q35_mt_hid + (size_t) t * E, Ly.attn_norm, g.norm_eps, E, F->q35_mt_x + (size_t) t * E, s);
            if (xq) gf::quantize_q8_1(F->q35_mt_x + (size_t) t * E, (uint8_t*) F->q35_mt_xq + (size_t) t * q8e, E, s);
        }
        gf::MvJob j[3];
        j[0] = {Ly.ak.q, xq ? F->q35_mt_xq : nullptr, F->q35_mt_x, F->q35_mt_k, nullptr, 1.0f, Ly.ak.type, E, KV};
        j[1] = {Ly.av.q, xq ? F->q35_mt_xq : nullptr, F->q35_mt_x, F->q35_mt_v, nullptr, 1.0f, Ly.av.type, E, KV};
        j[2] = {Ly.nc_ik.q, xq ? F->q35_mt_xq : nullptr, F->q35_mt_x, kraw, nullptr, 1.0f, Ly.nc_ik.type, E, IK};
        if (!gf::mvn_mv(j, 3, m, s)) { err = "nemochonk mtp: k / v / indexer key rows"; return false; }
        const int64_t p = p0 + r0;
        for (int t = 0; t < m; ++t)
            nk::kv_store(F->q35_mt_k + (size_t) t * KV, F->q35_mt_v + (size_t) t * KV, KV, Ly.kc + (size_t) (p + t) * KV,
                         Ly.vc + (size_t) (p + t) * KV, s);
        nk::idx_key_rows(kraw, Ly.nc_ikn_w, Ly.nc_ikn_b, g.nc_ln_eps, IK, m, Ly.nc_keys + (size_t) p * IK, s);
    }
    q35_row_done_ = std::max(q35_row_done_, p0 + n - 1);
    if (nk::launch_errors() != 0) { err = "nemochonk mtp: a kernel launch failed"; return false; }
    return true;
}

// one draft step at position p: the block whole (its row written on the way), the head, the argmax (tok_out, on the
// device) and its probability (conf_out); F->head_x holds the block's normed output for a chained step
bool Glm5Model::nc_mtp_step(int64_t p, const int* tok_dev, const float* h, float* conf_out, int* tok_out,
                            std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int il = mtp_il_, E = g.n_embd;
    const auto& Ly = F->L[(size_t) il];
    if (nc_mt_ == nullptr || il < 0 || p < 0 || p >= max_ctx_) { err = "nemochonk mtp: no draft block (or a step past the context)"; return false; }
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    const NcCarve c = nc_carve(g);
    const NcMtCarve mc = nc_mt_carve(g, (size_t) kVerifyMax);
    float* cat = nc_mt_ + mc.cat;
    void* catq = (void*) (nc_mt_ + mc.catq);
    if (!gf::embed_rows_q(F->emb_tab_d ? pack_emb_type_ : 8 /* Q8_0 */, F->emb_tab_d ? F->emb_tab_d : F->emb_q8_d,
                          tok_dev, 1, E, F->emb, s)) { err = "nemochonk mtp: the embedding"; return false; }
    nk::rms(F->emb, Ly.enorm, g.norm_eps, E, cat, s);
    nk::rms(h, Ly.hnorm, g.norm_eps, E, cat + E, s);
    const void* cq = nullptr;
    if (quantized(Ly.eh.type)) {
        gf::quantize_q8_1(cat, catq, 2 * E, s);
        cq = catq;
    }
    gf::MvJob eh = {Ly.eh.q, cq, cat, F->mtp_h, nullptr, 1.0f, Ly.eh.type, 2 * E, E};
    if (!gf::mv(&eh, 1, s)) { err = "nemochonk mtp: eh_proj"; return false; }
    if (dumps) {
        nc_dump(s, "mtp_emb", il, F->emb, E);
        nc_dump(s, "mtp_h_in", il, h, E);
        nc_dump(s, "mtp_x", il, F->mtp_h, E);
    }
    // the router's and the latent's input: x itself under ffn_pre_exp_norm (before the attention's residual)
    if (Ly.nc_pre_norm != nullptr) nk::rms(F->mtp_h, Ly.nc_pre_norm, g.norm_eps, E, nc_buf_ + c.sc, s);
    gf::rms_q8(F->mtp_h, nullptr, Ly.attn_norm, g.norm_eps, E, F->x, F->xq, s);
    if (!fast_nc_mqa(il, p, err)) return false;
    if (dumps) nc_dump(s, "mtp_mixer", il, F->mixer, E);
    gf::rms_q8(F->mtp_h, F->mixer, Ly.post_norm, g.norm_eps, E, F->x, F->xq, s);   // (mtp_h: x + the attention)
    if (Ly.nc_pre_norm == nullptr)   // (NemoChonk-Flash: the residual under ffn_norm, after the attention)
        cudaMemcpyAsync(nc_buf_ + c.sc, F->x, (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, s);
    if (!fast_nc_moe(il, err)) return false;
    if (dumps) nc_dump(s, "mtp_ffn", il, F->ffn, E);
    gf::rms_q8(F->mtp_h, F->ffn, Ly.shnorm, g.norm_eps, E, F->head_x, F->head_xq, s);
    const WSlot& ow = ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, F->head_xq, F->head_x, F->mtp_logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    // (the 2-bit copy's logits outside the best rows are close, not exact: only the confidence's softmax reads them)
    if (!(ow.type != 0 && nc_head2(F->head_xq, 1, F->mtp_logits, s)) && !gf::mv(&o, 1, s)) { err = "nemochonk mtp: the head"; return false; }
    gf::argmax(F->mtp_logits, g.n_vocab, F->mtp_tok, s);
    q35::top_prob(F->mtp_logits, g.n_vocab, F->mtp_tok, conf_out, s);
    cudaMemcpyAsync(tok_out, F->mtp_tok, sizeof(int), cudaMemcpyDeviceToDevice, s);
    if (dumps) {
        nc_dump(s, "mtp_out", il, F->head_x, E);
        nc_dump(s, "mtp_logits", il, F->mtp_logits, g.n_vocab);
    }
    if (nk::launch_errors() != 0) { err = "nemochonk mtp: a kernel launch failed"; return false; }
    return true;
}

}  // namespace strata::core
