// src/core/nemotron_fast_path.cu - NVIDIA Nemotron-H MoE (Nemotron-Labs Cascade-3-30B-A3B, GGUF arch nemotron_h_moe)
// on the qwen35moe fast path (Glm5Model members).  The model's math (llama.cpp's src/models/nemotron-h.cpp and
// mamba-base.cpp), a token:
//   the residual   one stream R (state_); a layer is ONE sublayer: x = rms(R) * attn_norm, R += sublayer(x)
//   Mamba-2        zxBCdt = ssm_in x; the conv of d_conv taps + bias + SiLU over xBC; the selective scan (a scalar
//                  decay a head, the state [inner][128]); + D x; x SiLU(z); an RMS norm a group x ssm_norm; ssm_out
//                  (nemotron_fast's conv_silu_rows / scan_rows / group_norm_rows)
//   attention      q = attn_q x (n_head heads of 128), k / v = attn_k x / attn_v x (attn_head_kv KV heads) into the
//                  FP16 caches, no RoPE, no norm; softmax(q . K / sqrt(128)) V over every position; attn_output
//   MoE            logits = ffn_gate_inp x; sigmoid probabilities, the top k by probs + exp_probs_b, their probs
//                  normalised x w_scale (glm_fast's moe_route); the experts ReLU^2(up x) -> down (moe_gate_up /
//                  moe_down under kRelu2PlainLimit, the blob [up | down]) + the shared expert ffn_down_shexp
//                  ReLU^2(ffn_up_shexp x)
//   head           rms(R) * output_norm -> output.weight
// ReLU^2(x) = relu(x)^2 (no clamp).  The state rides qwen35_alloc: a Mamba layer's scan state / conv rows (gdn_state /
// gdn_conv), an attention layer's K and V cache rows of head_dim FP16.  The prompt is read token by token for now.
#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/laguna_fast.hpp"
#include "strata/kernels/nemochonk_fast.hpp"
#include "strata/kernels/nemotron_fast.hpp"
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
namespace nk = strata::kernels::nc;
namespace hk = strata::kernels::nh;
namespace lk = strata::kernels::lag;

namespace {
bool quantized(int type) { return type != gf::kTypeBF16 && type != gf::kTypeF32 && type != gf::kTypeQ8F; }
size_t al64(size_t f) { return (f + 63u) & ~(size_t) 63u; }

// the scratch (floats): the Mamba projection's row, the attention's partials, the shared expert's hidden and its q8_1
struct NhCarve {
    size_t zx = 0, part = 0, sh = 0, shq = 0, total = 0;
};
NhCarve nh_carve(const Glm5Geometry& g) {
    NhCarve c;
    size_t at = 0;
    const auto take = [&](size_t floats) {
        const size_t p = at;
        at += al64(floats);
        return p;
    };
    c.zx = take((size_t) g.nh_in_proj());
    c.part = take(lk::attn_part_floats(1, g.n_head, lk::kMaxSplits));
    c.sh = take((size_t) g.n_ff_shexp);
    c.shq = take((size_t) g.n_ff_shexp / 32 * 9);   // (q8_1: 36 bytes a block of 32)
    c.total = at;
    return c;
}

void nh_dump(cudaStream_t s, const char* name, int il, const float* dev, int64_t n) {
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
}  // namespace

void Glm5Model::nh_bind(int il, std::string& missing) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    auto& Ly = F->L[(size_t) il];
    const std::string P = "blk." + std::to_string(il) + ".";
    const auto f32n = [&](const char* n) -> const float* {
        auto it = w_.find(P + n);
        if (it == w_.end()) { missing += P + n + " (f32) "; return nullptr; }
        return it->second;
    };
    // a projection as the file stores it: a ggml type the GEMVs take, BF16 rows, or F32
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
    const int E = g.n_embd, DI = g.nh_inner;
    Ly.nh_kind = g.nh_kind[(size_t) il];
    Ly.nc_ffn = g.nc_ffn[(size_t) il];
    Ly.attn_norm = f32n("attn_norm.weight");
    if (Ly.nh_kind == 0) {
        Ly.q = q("ssm_in.weight", E, g.nh_in_proj());
        Ly.out = q("ssm_out.weight", DI, E);
        Ly.conv[0] = f32n("ssm_conv1d.weight");
        // (llama.cpp: the conv's bias is optional)
        if (const auto it = w_.find(P + "ssm_conv1d.bias"); it != w_.end()) Ly.conv[1] = it->second;
        Ly.dt_bias = f32n("ssm_dt.bias");
        Ly.ssm_a = f32n("ssm_a");
        Ly.nh_d = f32n("ssm_d");
        Ly.ssm_norm = f32n("ssm_norm.weight");
    } else if (Ly.nh_kind == 1) {
        const int HD = g.n_head * g.head_dim, KV = g.attn_head_kv * g.head_dim;
        Ly.aq = q("attn_q.weight", E, HD);
        Ly.ak = q("attn_k.weight", E, KV);
        Ly.av = q("attn_v.weight", E, KV);
        Ly.out = q("attn_output.weight", HD, E);
    } else {
        // the MoE (fast_setup bound the router, exp_probs_b and the experts' layout)
        Ly.nc_sh_up = q("ffn_up_shexp.weight", E, g.n_ff_shexp);
        Ly.nc_sh_down = q("ffn_down_shexp.weight", g.n_ff_shexp, E);
    }
}

bool Glm5Model::nh_alloc(std::string& err) {
    const Glm5Geometry& g = g_;
    if (l0_ != 0 || l1_ != g.n_layers) {
        err = "nemotron_h: a layer split is not supported yet (one GPU holds every layer)";
        return false;
    }
    if (w_.find("output_norm.weight") == w_.end()) {
        err = "nemotron_h: output_norm.weight is missing";
        return false;
    }
    const NhCarve c = nh_carve(g);
    if (cudaMalloc((void**) &nh_buf_, c.total * 4) != cudaSuccess) {
        cudaGetLastError();
        nh_buf_ = nullptr;
        err = "nemotron_h: the scratch (" + std::to_string(c.total * 4 >> 10) + " KB) did not allocate";
        return false;
    }
    cudaMemset(nh_buf_, 0, c.total * 4);
    int n_k[3] = {0, 0, 0};
    for (int il = l0_; il < l1_; ++il) n_k[fast_->L[(size_t) il].nh_kind] += 1;
    std::fprintf(stderr, "nemotron_h: CUDA%d %d Mamba-2 layers (inner %d, %d heads, %d groups, state %d, conv %d), %d "
                         "attention layers (%d q heads of %d, %d KV heads, no RoPE), %d MoE layers (%d of %d experts of "
                         "%d, a shared expert of %d, ReLU^2)\n",
                 dev_, n_k[0], g.nh_inner, g.nh_heads, g.nh_groups, g.ssm_state, g.d_conv, n_k[1], g.n_head, g.head_dim,
                 g.attn_head_kv, n_k[2], g.n_exp_used, g.n_expert, g.n_ff_exp, g.n_ff_shexp);
    return true;
}

void Glm5Model::nh_free() {
    if (nh_buf_ != nullptr) cudaFree(nh_buf_);
    nh_buf_ = nullptr;
}

bool Glm5Model::fast_nh_layers(int64_t p, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    const int E = g.n_embd, DI = g.nh_inner, C = g.nh_conv_ch(), DP = g.nh_in_proj(), H = g.nh_heads, G = g.nh_groups;
    const int NH = g.n_head, HD = NH * g.head_dim, KV = g.attn_head_kv * g.head_dim;
    const int NE = g.n_expert, FS = g.n_ff_shexp, K = g.n_exp_used;
    const NhCarve c = nh_carve(g);
    float* zx = nh_buf_ + c.zx;
    float* part = nh_buf_ + c.part;
    float* sh = nh_buf_ + c.sh;
    void* shq = (void*) (nh_buf_ + c.shq);
    if (p < 0 || p >= max_ctx_) { err = "nemotron_h: a position past the context"; return false; }
    if (F->prof_on) F->mark("start");
    // STRATA_NH_Q8F: which Q8_0 projections take their input as floats (gf::kTypeQ8F - the stored weights, no q8_1
    // rounding of the activations): 1 ssm_in, 2 ssm_out, 4 the attention's q / k / v, 8 attn_output, 16 the shared
    // expert's up, 32 its down.  Default 63, all of them: this model's attention scores amplify a rounding in the
    // layers before them, and against an exact (FP64) evaluation of the same file the token path with every product
    // on q8_1 - llama.cpp's arithmetic - is at KL 0.017 (Cascade-3 with IQ4_NL experts, 1,533 positions), 0.0083 with
    // the Mamba-2 projections' inputs exact (3), 0.0042 with the attention's too (15) and 0.0041 with all (63) - the
    // prompt path's level; the decode speed is the same.  0: every product against q8_1.  The routed experts' products
    // stay on q8_1
    static const int q8f = [] { const char* v = getenv("STRATA_NH_Q8F"); return v ? std::atoi(v) : 63; }();
    const auto ty = [&](int type, int n_in, int bit) {
        return type == 8 && (q8f & bit) != 0 && n_in % 32 == 0 ? (int) gf::kTypeQ8F : type;
    };
    const float* add = nullptr;   // the layer before's output: joins R in the next norm's launch
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        gf::rms_q8(state_, add, Ly.attn_norm, g.norm_eps, E, F->x, F->xq, s);
        if (dfl_ != nullptr) dflash_capture(il, state_, 1, 0, false, s);   // (DFlash 2's features)
        if (F->prof_on) F->mark("nh_norm");
        if (dumps) {
            if (il > l0_) nh_dump(s, "l_out", il - 1, state_, E);
            nh_dump(s, "attn_norm", il, F->x, E);
        }
        if (Ly.nh_kind == 0) {
            gf::MvJob in = {Ly.q.q, F->xq, F->x, zx, nullptr, 1.0f, ty(Ly.q.type, E, 1), E, DP};
            if (!gf::mv(&in, 1, s)) { err = "nemotron_h: ssm_in"; return false; }
            if (F->prof_on) F->mark("nh_ssm_in");
            // z = zx[0, DI), xBC = zx[DI, DI + C), dt = zx[DI + C, DP)
            const int out_type = ty(Ly.out.type, DI, 2);
            const bool qy = quantized(out_type);
            const void* yq = qy ? F->q35_yq : nullptr;
            if (!hk::mamba_token(zx, Ly.gdn_conv, Ly.conv[0], Ly.conv[1], Ly.dt_bias, Ly.ssm_a, Ly.nh_d, Ly.ssm_norm,
                                 g.norm_eps, DI, H, G, g.d_conv, Ly.gdn_state, F->q35_y, qy ? F->q35_yq : nullptr, s)) {
                hk::conv_silu_rows(zx + DI, DP, Ly.gdn_conv, Ly.conv[0], Ly.conv[1], C, g.d_conv, 1, F->q35_h, s);
                hk::conv_state_rows(zx + DI, DP, C, g.d_conv, 1, Ly.gdn_conv, s);
                hk::scan_rows(F->q35_h, C, zx, DP, Ly.dt_bias, Ly.ssm_a, Ly.nh_d, DI, H, G, 1, Ly.gdn_state, F->q35_y,
                              s);
                hk::group_norm_rows(F->q35_y, Ly.ssm_norm, g.norm_eps, DI, G, 1, F->q35_y, s);
                if (qy) gf::quantize_q8_1(F->q35_y, F->q35_yq, DI, s);
            }
            if (F->prof_on) F->mark("nh_scan");
            if (dumps) nh_dump(s, "mamba_y", il, F->q35_y, DI);
            gf::MvJob o = {Ly.out.q, yq, F->q35_y, F->mixer, nullptr, 1.0f, out_type, DI, E};
            if (!gf::mv(&o, 1, s)) { err = "nemotron_h: ssm_out"; return false; }
            if (F->prof_on) F->mark("nh_ssm_out");
            add = F->mixer;
        } else if (Ly.nh_kind == 1) {
            gf::MvJob j[3];
            j[0] = {Ly.aq.q, F->xq, F->x, F->q35_q, nullptr, 1.0f, ty(Ly.aq.type, E, 4), E, HD};
            j[1] = {Ly.ak.q, F->xq, F->x, F->q35_k, nullptr, 1.0f, ty(Ly.ak.type, E, 4), E, KV};
            j[2] = {Ly.av.q, F->xq, F->x, F->q35_v, nullptr, 1.0f, ty(Ly.av.type, E, 4), E, KV};
            if (!gf::mv(j, 3, s)) { err = "nemotron_h: the attention projections"; return false; }
            if (F->prof_on) F->mark("nh_attn_mv");
            nk::kv_store(F->q35_k, F->q35_v, KV, Ly.kc + (size_t) p * KV, Ly.vc + (size_t) p * KV, s);
            const float scale = 1.0f / std::sqrt((float) g.head_dim);
            if (!lk::attn_rows(F->q35_q, Ly.kc, Ly.vc, (int) max_ctx_, NH, g.attn_head_kv, p, 1, 0, scale, part,
                               lk::kMaxSplits, F->q35_ao, s))
                lk::attn(F->q35_q, Ly.kc, Ly.vc, (int) max_ctx_, NH, g.attn_head_kv, p, 1, 0, scale, part,
                         lk::kMaxSplits, F->q35_ao, s);
            if (F->prof_on) F->mark("nh_attend");
            if (dumps) nh_dump(s, "kqv_out", il, F->q35_ao, HD);
            const void* aq = nullptr;
            const int ao_type = ty(Ly.out.type, HD, 8);
            if (quantized(ao_type)) {
                gf::quantize_q8_1(F->q35_ao, F->q35_aoq, HD, s);
                aq = F->q35_aoq;
            }
            gf::MvJob o = {Ly.out.q, aq, F->q35_ao, F->mixer, nullptr, 1.0f, ao_type, HD, E};
            if (!gf::mv(&o, 1, s)) { err = "nemotron_h: attn_output"; return false; }
            if (F->prof_on) F->mark("nh_attn_out");
            add = F->mixer;
        } else {
            // the router and the shared expert's up, both on x
            gf::MvJob j[2];
            j[0] = {Ly.router, F->xq, F->x, F->rlog, nullptr, 1.0f, Ly.router_type, E, NE};
            j[1] = {Ly.nc_sh_up.q, F->xq, F->x, sh, nullptr, 1.0f, ty(Ly.nc_sh_up.type, E, 16), E, FS};
            if (!gf::mv(j, 2, s)) { err = "nemotron_h: the router / shared expert projections"; return false; }
            if (F->prof_on) F->mark("nh_moe_mv");
            if (dumps) nh_dump(s, "ffn_moe_logits", il, F->rlog, NE);
            gf::MoeDev md = F->md;
            md.nv_scale = Ly.nv_scale;
            md.pf_src = F->pf_buf[il & 1];
            md.pf_dst = F->pf_buf[il & 1] + 8;
            md.pf_n = F->pf_n_buf[il & 1];
            static const int promote_min = [] {
                const char* v = getenv("STRATA_GLM_PROMOTE_MIN");
                return v ? std::max(0, std::atoi(v)) : 0;
            }();
            // (no shared expert in the route launch, no prediction / lookahead, no CPU lane: a RAM-tier expert goes over
            // PCIe)
            gf::moe_route(F->rlog, Ly.router_bias, NE, K, g.w_scale, g.norm_w != 0, il, F->x, E, md, nullptr, nullptr,
                          g.lim_shexp(il), 0, F->sh_hq, s, nullptr, nullptr, 0, nullptr, nullptr, 0, fast_skip_from(il),
                          0ull, promote_min, 0, g.gating, nullptr, fast_skip_w(il), F->tail_skip_disk ? 1 : 0, nullptr, 0);
            if (F->prof_on) F->mark("moe_route");
            ++F->expected;
            if (F->bg_moe > 0 && !F->kda_graph_on) F->bg_drain(s, F->bg_moe, F->bg_moe_mask);
            // the shared expert while the fetches run: ReLU^2, its down -> sh_out
            const void* shq_in = nullptr;
            const int sd_type = ty(Ly.nc_sh_down.type, FS, 32);
            if (quantized(sd_type) && FS % 32 == 0) {
                hk::relu2_q8(sh, sh, shq, FS, s);
                shq_in = shq;
            } else {
                hk::relu2(sh, sh, FS, s);
            }
            gf::MvJob sd = {Ly.nc_sh_down.q, shq_in, sh, F->sh_out, nullptr, 1.0f, sd_type, FS, E};
            if (!gf::mv(&sd, 1, s)) { err = "nemotron_h: the shared expert's down"; return false; }
            if (F->prof_on) F->mark("nh_shexp");
            gf::moe_wait(md, E, s);
            if (F->prof_on) F->mark("moe_wait");
            gf::moe_fetch(md, K, Ly.blob, s);
            if (F->prof_on) F->mark("moe_fetch");
            gf::moe_gate_up(Ly.gu_type, md, K, E, g.n_ff_exp, g.lim_exp(il), F->xq, F->hq, nullptr, 0, F->sh_hq, 0,
                            F->sh_out, s, Ly.up_type);
            if (F->prof_on) F->mark("moe_gate_up");
            gf::moe_down(Ly.d_type, md, K, E, g.n_ff_exp, Ly.down_off, F->hq, F->sh_out, F->ffn, s);
            if (F->prof_on) F->mark("moe_down");
            if (!F->kda_graph_on) F->bg_drain(s, F->bg_pace, F->bg_attn_mask);
            if (dumps) {
                nh_dump(s, "shared", il, F->sh_out, E);
                nh_dump(s, "ffn_out", il, F->ffn, E);
            }
            add = F->ffn;
        }
        if (dumps && Ly.nh_kind != 2) nh_dump(s, "mixer", il, F->mixer, E);
    }
    const auto nw = w_.find("output_norm.weight");
    if (nw == w_.end()) { err = "nemotron_h: output_norm.weight"; return false; }
    gf::rms_q8(state_, add, nw->second, g.norm_eps, E, F->head_x, F->head_xq, s);
    if (F->prof_on) F->mark("nh_head");
    if (dumps) {
        nh_dump(s, "l_out", l1_ - 1, state_, E);
        nh_dump(s, "result_norm", 0, F->head_x, E);
    }
    if (hk::launch_errors() != 0 || nk::launch_errors() != 0) { err = "nemotron_h: a kernel launch failed"; return false; }
    { cudaError_t e = cudaGetLastError(); if (e != cudaSuccess) { err = std::string("nemotron_h: ") + cudaGetErrorString(e); return false; } }
    return true;
}

}  // namespace strata::core
