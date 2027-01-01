// src/core/ds32_fast_path.cu - XingChen-AGI Xing4.1-Preview (DeepseekV32ForCausalLM, GGUF arch deepseek32) on the
// qwen35moe fast path (Glm5Model members): a layer's weights, the attention's scratch and the one-token MLA attention.
// The math is HF transformers' modeling_deepseek_v32.py / the model's own modeling_deepseek.py, checked by the float64
// reference recipes/xing41/ref.py (Abyss-tools) on the same file:
//   a layer     fast_qwen35_layers' loop: x = rms(R) * attn_norm; R += the MLA(x); x = rms(R) * ffn_norm;
//               R += the dense FFN (the first dense_lead layers) or the MoE (fast_moe: the sigmoid router +
//               exp_probs_b, normalised, x w_scale; the ungated shared expert); the head rms(R) * output_norm
//   MLA         q = q_b(rms(q_a x) * q_a_norm) [heads][128 nope | 64 rope]; kv = kv_a x [512 latent | 64 rope], the
//               latent rms(.) * kv_a_norm; both latent norms at ds32_lat_eps (1e-6: HF's RMSNorm default, not
//               rms_norm_eps); the rope dims roped (interleaved pairs, rope_base with YaRN's blended frequencies, no
//               cos / sin factor); attention in the latent space (q_abs = k_b q_nope), scale 1/sqrt(192) x the YaRN
//               mscale^2; o[h][v] = v_b ctx_h (no gate); attn_output
//   DSA         the layer's indexer: a key rope(LayerNorm(idx_k x) * k_norm + k_norm.bias) [128] a position (eps
//               ds32_idx_eps), the query idx_q_b of the normed q latent [64][128] (its first 64 dims roped, half-split
//               pairs), the head weights idx_proj x; score(s) = sum_h w_h relu(iq_h . key_s) (the model's positive
//               factors left out: the order alone is read); up to top_k positions every one is attended, past that
//               the top_k best (top_k: idx_top_k; STRATA_DS32_TOPK=<k> a smaller k for a check against ref.py --topk)
// The state rides qwen35_alloc: an MLA layer's cache rows of 576 FP16 (kc); the indexer's keys (FP16 [128] a position
// and layer) live in ds32_buf_ - they are NOT in the qwen35 snapshots (slots stay off for deepseek32 until they are).
// STRATA_DS32_DENSE=1 (a check / timing): every position attended past top_k too (the indexer's keys still written).
// Dumps (GLM_CB_DIR, with the loop's inp_embd / l_out / attn_norm ...): mla_lat / mla_q (before the rope) / mla_out (the
// mixer) per layer; past top_k also dsa_score-<il> / dsa_sel-<il>.
#include "strata/clear_now.hpp"
#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/ds32_fast.hpp"
#include "strata/kernels/giga_fast.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/ling_fast.hpp"
#include "strata/qtypes.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

namespace gf = strata::kernels::glmf;
namespace lk = strata::kernels::ling;
namespace gk = strata::kernels::giga;
namespace dk = strata::kernels::ds32;

namespace {
size_t al4(size_t floats) { return (floats + 63u) & ~(size_t) 63u; }   // (256-byte steps)

// the scratch: q_a's output | its norm | the norm's q8_1 | the normed latent | its q8_1 (unread) | the rotary table |
// the pair frequencies (doubles) | the indexer's raw key, head weights, query, scores, chosen positions, their gathered
// cache rows | the indexer's keys (n_layers x ctx rows of 128 FP16)
struct Ds32Carve {
    size_t qa, qan, qanq, lat, latq, cs, freq, ikraw, iw, iq, score, sel, comp, keys, key_layer, qraw, qn, lsel, cnt, keep, beta, total;
};
Ds32Carve ds32_carve(const Glm5Geometry& g, int64_t ctx, int top_k, int n_layers) {
    Ds32Carve c{};
    size_t at = 0;
    const auto take = [&](size_t f) { const size_t o = at; at += al4(f); return o; };
    c.qa = take((size_t) g.q_lora);
    c.qan = take((size_t) g.q_lora);
    c.qanq = take((size_t) g.q_lora / 32 * 9);   // (36-byte blocks = 9 floats)
    c.lat = take((size_t) g.kv_lora);
    c.latq = take((size_t) g.kv_lora / 32 * 9);
    c.cs = take(64);
    c.freq = take(64);
    c.ikraw = take((size_t) g.idx_key);
    c.iw = take(dk::kIdxHeads);   // (the scores' kernels read 64 heads: glm-loop's 32, then zeros)
    c.iq = take((size_t) dk::kIdxHeads * (size_t) g.idx_key);
    c.score = take((size_t) ctx);
    // (glm-loop: a slot of chosen positions a full layer - the layers after it and the second pass read them -, q as the
    // projection writes it, its nope part, the second pass' list, the kept residual and gate)
    c.sel = take((size_t) top_k * (g.ds32_wide ? (size_t) g.n_layers : 1));
    c.comp = take((size_t) (top_k + g.gl_win) * gk::kRow / 2);
    if (g.ds32_wide) {
        c.qraw = take((size_t) g.n_head * (size_t) (g.ling_qk_nope + g.ling_rope));
        c.qn = take((size_t) g.n_head * (size_t) g.ling_qk_nope);
        c.lsel = take((size_t) (top_k + g.gl_win));
        c.cnt = take(64);
        c.keep = take((size_t) g.n_embd);
        c.beta = take(64);
    }
    c.key_layer = al4((size_t) ctx * (size_t) g.idx_key / 2);   // (a layer's keys, in floats)
    c.keys = take(c.key_layer * (size_t) n_layers);
    c.total = at;
    return c;
}

int64_t ds32_dump_pos = 0;
void ds32_dump(cudaStream_t s, const char* name, int il, const float* dev, int64_t n) {
    static const char* dir = getenv("GLM_CB_DIR");
    static const int64_t from = getenv("GLM_CB_FROM") != nullptr ? std::atoll(getenv("GLM_CB_FROM")) : 0;
    if (dir == nullptr || ds32_dump_pos < from) return;
    cudaStreamSynchronize(s);
    std::vector<float> h((size_t) n);
    cudaMemcpy(h.data(), dev, (size_t) n * 4, cudaMemcpyDeviceToHost);
    const std::string p = std::string(dir) + "/" + name + "-" + std::to_string(il) + ".bin";
    if (FILE* f = std::fopen(p.c_str(), "ab")) {
        std::fwrite(h.data(), 4, h.size(), f);
        std::fclose(f);
    }
}

// the YaRN factor on the attention's logits: yarn_log_mul * ln(factor) + 1
float ds32_mscale(const Glm5Geometry& g) {
    return g.yarn_factor > 1.0f ? g.yarn_log_mul * std::log(g.yarn_factor) + 1.0f : 1.0f;
}
}  // namespace

void Glm5Model::ds32_bind(int il, std::string& missing) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    auto& Ly = F->L[(size_t) il];
    const std::string P = "blk." + std::to_string(il) + ".";
    const auto f32 = [&](const char* n) -> const float* {
        auto it = w_.find(P + n);
        if (it == w_.end()) { missing += P + n + " (f32) "; return nullptr; }
        return it->second;
    };
    // a projection: as stored (a quantized type the GEMV serves), else its BF16 / F32 rows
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
    // a 3-D absorbed projection (k_b / v_b): decoded once to F32 rows on the device - rows of n_in, n_out rows, in the
    // GGUF's order (k_b [head][512 rows][128], v_b [head][128 rows][512])
    const auto rows32 = [&](const char* n, int64_t n_in, int64_t n_out) -> const float* {
        const size_t count = (size_t) n_in * (size_t) n_out;
        std::vector<float> host;
        if (const auto f = w_.find(P + n); f != w_.end()) {
            if (!g.ds32_wide) return f->second;
            host.resize(count);
            if (cudaMemcpy(host.data(), f->second, count * 4, cudaMemcpyDeviceToHost) != cudaSuccess) host.clear();
        } else if (const auto it = ws_map_.find(P + n); it != ws_map_.end() && it->second.type != 0) {
            const int t = it->second.type;
            const strata::qt::Traits* tt = strata::qt::traits(t);
            const size_t rb = strata::qt::row_size(t, n_in);
            if (tt != nullptr && tt->to_float != nullptr && rb > 0) {
                std::vector<uint8_t> bytes(rb * (size_t) n_out);
                if (cudaMemcpy(bytes.data(), it->second.q, bytes.size(), cudaMemcpyDeviceToHost) == cudaSuccess) {
                    host.resize(count);
                    for (int64_t r = 0; r < n_out; ++r)
                        tt->to_float(bytes.data() + (size_t) r * rb, host.data() + (size_t) r * n_in, n_in);
                }
            }
        } else if (const auto b = w16_.find(P + n); b != w16_.end()) {
            std::vector<uint16_t> h16(count);
            if (cudaMemcpy(h16.data(), b->second, count * 2, cudaMemcpyDeviceToHost) == cudaSuccess) {
                host.resize(count);
                for (size_t i = 0; i < count; ++i) host[i] = strata::qt::bf16_to_fp32(h16[i]);
            }
        }
        void* d = nullptr;
        if (g.ds32_wide && !host.empty()) {   // (glm-loop: 78 layers of 2 x 6-8 M values - FP16 rows, dk::head_mv's)
            std::vector<uint16_t> h16(count);
            for (size_t i = 0; i < count; ++i) h16[i] = strata::qt::fp32_to_fp16(host[i]);
            if (cudaMalloc(&d, count * 2) == cudaSuccess) ds32_owned_.push_back(d);
            if (d != nullptr && cudaMemcpy(d, h16.data(), count * 2, cudaMemcpyHostToDevice) == cudaSuccess) return (const float*) d;
            cudaGetLastError();
            missing += P + n + " (did not allocate) ";
            return nullptr;
        }
        if (!host.empty() && cudaMalloc(&d, count * sizeof(float)) == cudaSuccess) ds32_owned_.push_back(d);
        if (host.empty() || d == nullptr ||
            cudaMemcpy(d, host.data(), count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            missing += P + n + " (" + std::to_string(n_in) + "x" + std::to_string(n_out) + ", a type with a host decoder) ";
            return nullptr;
        }
        return (const float*) d;
    };
    const int E = g.n_embd, H = g.n_head, nope = g.ling_qk_nope, rope = g.ling_rope, vd = g.ling_v, lat = g.kv_lora;
    Ly.rn_qa = q("attn_q_a.weight", E, g.q_lora);
    Ly.rn_qan = f32("attn_q_a_norm.weight");
    Ly.rn_qb = q("attn_q_b.weight", g.q_lora, (int64_t) H * (nope + rope));
    Ly.lg_kva = q("attn_kv_a_mqa.weight", E, lat + rope);
    Ly.lg_kvn = f32("attn_kv_a_norm.weight");
    Ly.lg_kb = rows32("attn_k_b.weight", nope, (int64_t) lat * H);
    Ly.lg_vb = rows32("attn_v_b.weight", lat, (int64_t) vd * H);
    Ly.out = q("attn_output.weight", (int64_t) H * vd, E);
    if (g.indexer_full[(size_t) il] == 0) return;   // (the layer attends an earlier one's choice)
    Ly.gi_iqb = q("indexer.attn_q_b.weight", g.q_lora, (int64_t) g.idx_heads * g.idx_key);
    Ly.gi_ik = q("indexer.attn_k.weight", E, g.idx_key);
    Ly.gi_ikn = f32("indexer.k_norm.weight");
    Ly.gi_iknb = f32("indexer.k_norm.bias");
    Ly.gi_iproj = q("indexer.proj.weight", E, g.idx_heads);
}

// glm-loop's second pass: a ring of cache rows a looped layer, each one row longer for the shift that puts it a whole
// number of rows from its layer's cache
size_t Glm5Model::ds32_ring_need() const {
    if (!g_.ds32_wide || g_.gl_hi <= 0) return 0;
    const size_t rows = (size_t) std::min<int64_t>(std::max<int64_t>(max_ctx_, 1), kLoopRing) + 1;
    return ((rows * gk::kRow * 2 + 255) & ~(size_t) 255) * (size_t) g_.gl_n();
}

bool Glm5Model::ds32_alloc(std::string& err) {
    const Glm5Geometry& g = g_;
    if (l0_ != 0 || l1_ != g.n_layers) {
        err = "deepseek32: a layer split is not supported yet (one GPU holds every layer)";
        return false;
    }
    if (!g.ds32_wide && (g.kv_lora != gk::kLat || g.ling_rope != gk::kRot || g.ling_qk_nope != gk::kNope || g.ling_v != lk::kV ||
        g.ling_v != dk::kV || g.idx_key != gk::kIdxKey || g.idx_heads != 64 || g.q_lora % 32 != 0)) {
        err = "deepseek32: the kernels take kv_lora 512, rope 64, qk_nope 128, v 128, q_lora a multiple of 32, 64 indexer "
              "heads of 128";
        return false;
    }
    ds32_top_k_ = g.idx_top_k;
    if (const char* v = getenv("STRATA_DS32_TOPK"); v != nullptr && std::atoi(v) > 0) ds32_top_k_ = std::atoi(v);
    const int64_t ctx = std::max<int64_t>(max_ctx_, 1);
    const int64_t att = std::max<int64_t>(ctx, ds32_top_k_) + g.gl_win;   // (the most rows a token attends)
    const size_t sc = lk::mla_sc_floats(att, g.n_head), part = lk::mla_part_floats(att, g.n_head);
    const int key_layers = ds32_ekeys_.empty() ? ds32_key_slots() : 0;   // (elastic KV holds them)
    const Ds32Carve c = ds32_carve(g, ctx, ds32_top_k_, key_layers);
    void *b = nullptr, *d_sc = nullptr, *d_part = nullptr;
    const bool ok = cudaMalloc(&b, c.total * 4) == cudaSuccess && cudaMalloc(&d_sc, sc * 4) == cudaSuccess &&
                    cudaMalloc(&d_part, part * 4) == cudaSuccess;
    for (void* p : {b, d_sc, d_part})
        if (p != nullptr) ds32_owned_.push_back(p);   // (ds32_free's)
    if (!ok) {
        cudaGetLastError();
        err = "deepseek32: the attention scratch and the indexer's keys (" + std::to_string((sc + part + c.total) * 4 >> 20) +
              " MB) did not allocate";
        return false;
    }
    ds32_buf_ = (float*) b;
    ds32_sc_ = (float*) d_sc;
    ds32_part_ = (float*) d_part;
    cudaMemset(ds32_buf_, 0, c.total * 4);
    if (g.ds32_wide) {
        for (int i = 0; i < 2; ++i) {   // (the gates' rows: F32, or BF16 widened)
            const std::string nm = "loop_gate_" + std::to_string(i) + ".weight";
            if (const auto f = w_.find(nm); f != w_.end()) { ds32_gate_w_[i] = f->second; continue; }
            const auto b16 = w16_.find(nm);
            std::vector<uint16_t> h((size_t) g.n_embd);
            std::vector<float> f((size_t) g.n_embd);
            void* d = nullptr;
            if (b16 == w16_.end() || cudaMemcpy(h.data(), b16->second, h.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMalloc(&d, f.size() * 4) != cudaSuccess) {
                cudaGetLastError();
                err = "glm-loop: " + nm;
                return false;
            }
            ds32_owned_.push_back(d);
            for (size_t j = 0; j < h.size(); ++j) f[j] = strata::qt::bf16_to_fp32(h[j]);
            cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice);
            ds32_gate_w_[i] = (const float*) d;
        }
        ds32_keep_ = ds32_buf_ + c.keep;
        ds32_beta_ = ds32_buf_ + c.beta;
        // the second pass' rings, each a whole number of cache rows from its layer's kc (one row more for the shift):
        // the attention's kernels index both banks from kc
        ds32_ring_rows_ = std::min<int64_t>(ctx, kLoopRing);
        const size_t rb = (size_t) gk::kRow * 2, one = ((size_t) (ds32_ring_rows_ + 1) * rb + 255) & ~(size_t) 255;
        void* r = ekv_side();
        const bool own = r == nullptr;
        if (own && cudaMalloc(&r, one * (size_t) g.gl_n()) != cudaSuccess) {
            cudaGetLastError();
            err = "glm-loop: the second pass' rings (" + std::to_string(one * (size_t) g.gl_n() >> 20) + " MB) did not allocate";
            return false;
        }
        if (own) ds32_owned_.push_back(r);
        strata::clear_now(r, 0, one * (size_t) g.gl_n());
        ds32_ring_.assign((size_t) g.gl_n(), nullptr);
        for (int i = 0; i < g.gl_n(); ++i) {
            const uintptr_t b0 = (uintptr_t) r + one * (size_t) i, k0 = (uintptr_t) fast_->L[(size_t) (g.gl_lo + i)].kc;
            const int64_t d = (int64_t) b0 - (int64_t) k0, m = ((d % (int64_t) rb) + (int64_t) rb) % (int64_t) rb;
            ds32_ring_[(size_t) i] = (uint16_t*) (b0 + (uintptr_t) (m == 0 ? 0 : (int64_t) rb - m));
            // (loop_rows writes the rows as int32)
            const int64_t bank = ds32_bank(g.gl_lo + i);
            if (bank < INT32_MIN || bank + ds32_ring_rows_ > INT32_MAX) {
                err = "glm-loop: the second pass' ring is too far from its layer's cache to index";
                return false;
            }
        }
        std::fprintf(stderr, "glm-loop: layers %d-%d run twice (the second pass: a window of %d positions, rings of %lld rows, "
                             "%.0f MB)\n", g.gl_lo, g.gl_hi - 1, g.gl_win, (long long) ds32_ring_rows_,
                     (double) (one * (size_t) g.gl_n()) / 1048576.0);
    }
    // the rope pairs' frequencies (the model's YaRN rotary, HF's _compute_yarn_parameters: the interpolated and the
    // plain frequencies blended by a linear ramp between the correction dims of beta_fast and beta_slow, floor / ceil)
    {
        const int dim = gk::kRot, half = dim / 2;
        const double base = (double) g.rope_base, factor = (double) g.yarn_factor, kPi = 3.14159265358979323846;
        double f[gk::kRot / 2];
        const auto corr = [&](double n_rot) {
            return (double) dim * std::log((double) g.yarn_orig_ctx / (n_rot * 2.0 * kPi)) / (2.0 * std::log(base));
        };
        const double low = std::max(std::floor(corr((double) g.yarn_beta_fast)), 0.0);
        double high = std::min(std::ceil(corr((double) g.yarn_beta_slow)), (double) (dim - 1));
        if (low == high) high += 0.001;
        for (int j = 0; j < half; ++j) {
            const double extra = std::pow(base, -2.0 * (double) j / (double) dim);
            if (factor <= 1.0) {
                f[j] = extra;
                continue;
            }
            const double ramp = std::min(1.0, std::max(0.0, ((double) j - low) / (high - low)));
            const double mask = 1.0 - ramp;   // (1: the plain frequency)
            f[j] = extra / factor * (1.0 - mask) + extra * mask;
        }
        if (cudaMemcpy(ds32_buf_ + c.freq, f, sizeof f, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            err = "deepseek32: the rope frequencies did not upload";
            return false;
        }
    }
    const int n = l1_ - l0_;
    std::fprintf(stderr, "deepseek32: CUDA%d %d MLA layers of %d heads (latent caches %.2f GB, the indexer's keys %.2f GB, "
                         "attention scratch %.0f MB for %lld tokens; every position attended up to %d, then the "
                         "indexer's %d best%s)\n",
                 dev_, n, g.n_head, (double) n * (double) ctx * gk::kRow * 2 / 1073741824.0,
                 (double) c.key_layer * n * 4 / 1073741824.0, (double) (sc + part) * 4 / 1048576.0, (long long) ctx,
                 ds32_top_k_, ds32_top_k_, getenv("STRATA_DS32_DENSE") != nullptr ? " - STRATA_DS32_DENSE: dense" : "");
    return true;
}

void Glm5Model::ds32_free() {
    ds32_mtp_free();
    for (void* p : ds32_owned_) cudaFree(p);
    ds32_owned_.clear();
    ds32_buf_ = ds32_sc_ = ds32_part_ = ds32_psc_ = nullptr;
    ds32_psc_floats_ = 0;
    ds32_ring_.clear();
    ds32_keep_ = ds32_beta_ = nullptr;
    ds32_psel_ = nullptr;
    ds32_psel_rows_ = 0;
    for (int* p : ds32_psel_h_)
        if (p != nullptr) cudaFreeHost(p);
    ds32_psel_h_.clear();
}

int64_t Glm5Model::ds32_bank(int il) const {
    const auto a = (intptr_t) ds32_ring_[(size_t) (il - g_.gl_lo)], b = (intptr_t) fast_->L[(size_t) il].kc;
    return (int64_t) (a - b) / (int64_t) (gk::kRow * 2);
}

// Application ia's boundary work before its norm.  The residual takes the last FFN's output (y) here where a pass ends
// or starts, so the norm that follows adds nothing (entered = true)
bool Glm5Model::ds32_loop_gate(int ia, float* R, int ldr, const float* y, int rows, float* keep, int ldk, float* beta,
                               int ldb, bool& entered, std::string& err) {
    const Glm5Geometry& g = g_;
    entered = false;
    if (g.gl_hi <= 0) return true;
    const int n = g.gl_n(), E = g.n_embd;
    const cudaStream_t s = fast_->cs;
    const bool start = ia == g.gl_lo || ia == g.gl_hi, end = ia == g.gl_hi || ia == g.gl_hi + n;
    if (!start && !end) return true;
    if (end) dk::loop_leave(R, ldr, y, E, rows, keep, ldk, beta, ldb, s);
    if (start) {
        const std::string nm = ia == g.gl_lo ? "loop_gate_0" : "loop_gate_1";
        const auto b = w_.find(nm + ".bias");
        const float* w = ds32_gate_w_[ia == g.gl_lo ? 0 : 1];
        if (w == nullptr || b == w_.end()) { err = "glm-loop: " + nm; return false; }
        dk::loop_enter(R, ldr, end ? nullptr : y, w, b->second, 1.1920929e-07f, E, rows, keep, ldk, beta, ldb, s);
    }
    entered = true;
    return true;
}

int Glm5Model::ds32_key_slots() const {
    if (!g_.ds32_share) return g_.n_layers;
    int n = 0;
    for (const int f : g_.indexer_full) n += f != 0;
    return n;
}

uint16_t* Glm5Model::ds32_keys(int il) {
    if (!ds32_ekeys_.empty()) return ds32_ekeys_[(size_t) (il - l0_)];
    const Ds32Carve c = ds32_carve(g_, std::max<int64_t>(max_ctx_, 1), ds32_top_k_, ds32_key_slots());
    size_t slot = (size_t) (il - l0_);
    if (g_.ds32_share) {   // (keys on the full layers only; a shared layer's are not read)
        slot = 0;
        for (int i = l0_; i < g_.idx_source(il); ++i) slot += g_.indexer_full[(size_t) i] != 0;
    }
    return (uint16_t*) (ds32_buf_ + c.keys + slot * c.key_layer);
}

const double* Glm5Model::ds32_freq() {
    const Ds32Carve c = ds32_carve(g_, std::max<int64_t>(max_ctx_, 1), ds32_top_k_, ds32_ekeys_.empty() ? ds32_key_slots() : 0);
    return (const double*) (ds32_buf_ + c.freq);
}

// the MLA layer at position p: F->x / xq -> F->mixer
Glm5Model::Ds32Scr Glm5Model::ds32_scr() const {
    Ds32Scr r;
    if (ds32_buf_ == nullptr) return r;
    const Ds32Carve c = ds32_carve(g_, std::max<int64_t>(max_ctx_, 1), ds32_top_k_, ds32_ekeys_.empty() ? ds32_key_slots() : 0);
    r.score = ds32_buf_ + c.score;
    r.sel = (int*) (ds32_buf_ + c.sel);
    r.comp = (uint16_t*) (ds32_buf_ + c.comp);
    const float ms = ds32_mscale(g_);
    r.scale = ms * ms / std::sqrt((float) (g_.ling_qk_nope + g_.ling_rope));
    return r;
}

bool Glm5Model::fast_ds32_mla(int il, int64_t p, std::string& err, int pass, const void* layer, uint16_t* layer_keys) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = layer != nullptr ? *(const FastState::Layer*) layer : F->L[(size_t) il];
    const int E = g.n_embd, H = g.n_head, V = g.ling_v, HV = H * V, QL = g.q_lora, IH = g.idx_heads, K = ds32_top_k_;
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    static const bool dense = getenv("STRATA_DS32_DENSE") != nullptr;
    if (ds32_buf_ == nullptr) { err = "deepseek32: the scratch is not allocated"; return false; }
    if (p >= std::max<int64_t>(max_ctx_, 1)) { err = "deepseek32: position " + std::to_string(p) + " is past the context"; return false; }
    const Ds32Carve c = ds32_carve(g, std::max<int64_t>(max_ctx_, 1), K, ds32_ekeys_.empty() ? ds32_key_slots() : 0);
    float* buf = ds32_buf_;
    ds32_dump_pos = p;
    const bool pick = !dense && p + 1 > (int64_t) K;   // (more positions than the indexer keeps)
    const bool wide = g.ds32_wide, full = (layer != nullptr || g.indexer_full[(size_t) il] != 0) && pass == 0;   // (the NextN block: its own)
    const int src = g.idx_source(il);   // (whose choice this layer attends)
    int* sel = (int*) (buf + c.sel) + (wide ? (size_t) src * (size_t) K : 0);
    float* qa = buf + c.qa;
    float* qan = buf + c.qan;
    void* qanq = (void*) (buf + c.qanq);
    float* lat = buf + c.lat;
    float2* cs = (float2*) (buf + c.cs);
    float* ikraw = buf + c.ikraw;
    float* iw = buf + c.iw;
    float* iq = buf + c.iq;
    uint16_t* keys = layer_keys != nullptr ? layer_keys : ds32_keys(il);
    gf::MvJob j[4];
    j[0] = {Ly.rn_qa.q, F->xq, F->x, qa, nullptr, 1.0f, Ly.rn_qa.type, E, QL};
    j[1] = {Ly.lg_kva.q, F->xq, F->x, F->q35_k, nullptr, 1.0f, Ly.lg_kva.type, E, gk::kRow};
    j[2] = {Ly.gi_ik.q, F->xq, F->x, ikraw, nullptr, 1.0f, Ly.gi_ik.type, E, gk::kIdxKey};
    j[3] = {Ly.gi_iproj.q, F->xq, F->x, iw, nullptr, 1.0f, Ly.gi_iproj.type, E, IH};
    if (!gf::mv(j, !full ? 2 : pick ? 4 : 3, s)) { err = "deepseek32: the MLA projections"; return false; }
    gf::rms_q8(qa, nullptr, Ly.rn_qan, g.ds32_lat_eps, QL, qan, qanq, s);   // (the indexer reads this latent too)
    gf::MvJob qb[2];
    qb[0] = {Ly.rn_qb.q, qanq, qan, wide ? buf + c.qraw : F->q35_qf, nullptr, 1.0f, Ly.rn_qb.type, QL,
             H * (g.ling_qk_nope + g.ling_rope)};
    qb[1] = {Ly.gi_iqb.q, qanq, qan, iq, nullptr, 1.0f, Ly.gi_iqb.type, QL, IH * gk::kIdxKey};
    if (!gf::mv(qb, pick && full ? 2 : 1, s)) { err = "deepseek32: the MLA q_b"; return false; }
    if (wide) dk::split_q(buf + c.qraw, 1, H, g.ling_qk_nope, buf + c.qn, F->q35_qf, s);
    gf::rms_q8(F->q35_k, nullptr, Ly.lg_kvn, g.ds32_lat_eps, gk::kLat, lat, (void*) (buf + c.latq), s);
    if (F->prof_on) F->mark("ds32_mla_mv");
    if (dumps) {
        ds32_dump(s, "mla_q", il, F->q35_qf, (int64_t) H * gk::kQHead);
        ds32_dump(s, "mla_lat", il, lat, gk::kLat);
    }
    gk::rope_table(p, (const double*) (buf + c.freq), 1.0f, cs, s);
    uint16_t* row = pass == 1 ? ds32_ring_[(size_t) (il - g.gl_lo)] + (size_t) (p % ds32_ring_rows_) * gk::kRow
                              : Ly.kc + (size_t) p * gk::kRow;
    gk::mla_prep(F->q35_qf, H, lat, F->q35_k + gk::kLat, cs, row, true, s);
    if (full)
        dk::idx_prep(pick ? iq : nullptr, IH, ikraw, Ly.gi_ikn, Ly.gi_iknb, g.ds32_idx_eps, cs, keys + (size_t) p * gk::kIdxKey,
                     s, wide);
    if (F->prof_on) F->mark("ds32_mla_prep");
    if (wide) dk::head_mv(buf + c.qn, (const uint16_t*) Ly.lg_kb, H, g.ling_qk_nope, gk::kLat, F->q35_q, s);
    else lk::mla_absorb(F->q35_qf, Ly.lg_kb, H, F->q35_q, s);
    if (F->prof_on) F->mark("ds32_mla_absorb");
    const float ms = ds32_mscale(g);
    const float scale = ms * ms / std::sqrt((float) (g.ling_qk_nope + g.ling_rope));
    if (pick && full) {   // the indexer's K best of the p + 1 positions
        gk::idx_score(iq, iw, keys, p + 1, 1.0f, buf + c.score, s);
        if (F->prof_on) F->mark("ds32_dsa_score");
        gk::idx_topk(buf + c.score, p + 1, K, sel, s);
        if (F->prof_on) F->mark("ds32_dsa_topk");
        if (dumps) {
            ds32_dump(s, "dsa_score", il, buf + c.score, p + 1);
            ds32_dump(s, "dsa_sel", il, (const float*) sel, K);   // (int32 positions)
        }
    }
    uint16_t* comp = (uint16_t*) (buf + c.comp);
    if (pass == 1) {   // the first pass' rows and the window's, side by side
        int* ls = (int*) (buf + c.lsel);
        dk::loop_rows(pick ? sel : nullptr, K, p, 0, 1, g.gl_win, ds32_bank(il), ds32_ring_rows_, ls, (int*) (buf + c.cnt), s);
        const int n = (int) ((pick ? (int64_t) K : p + 1) + std::min<int64_t>(p + 1, g.gl_win));
        gk::gather_rows(Ly.kc, ls, n, comp, s);
        lk::mla_attend(F->q35_q, F->q35_qf, comp, n, scale, H, ds32_sc_, ds32_part_, F->q35_ao, s);
    } else if (pick) {   // the chosen cache rows side by side
        gk::gather_rows(Ly.kc, sel, K, comp, s);
        if (F->prof_on) F->mark("ds32_dsa_gather");
        lk::mla_attend(F->q35_q, F->q35_qf, comp, K, scale, H, ds32_sc_, ds32_part_, F->q35_ao, s);
    } else {
        lk::mla_attend(F->q35_q, F->q35_qf, Ly.kc, p + 1, scale, H, ds32_sc_, ds32_part_, F->q35_ao, s);
    }
    if (F->prof_on) F->mark("ds32_mla_attend");
    if (wide) dk::head_mv(F->q35_ao, (const uint16_t*) Ly.lg_vb, H, gk::kLat, V, F->q35_o, s);
    else dk::mla_out(F->q35_ao, Ly.lg_vb, H, F->q35_o, s);
    if (F->prof_on) F->mark("ds32_mla_vb");
    gf::quantize_q8_1(F->q35_o, F->q35_aoq, HV, s);
    gf::MvJob o = {Ly.out.q, F->q35_aoq, F->q35_o, F->mixer, nullptr, 1.0f, Ly.out.type, HV, E};
    if (!gf::mv(&o, 1, s)) { err = "deepseek32: the MLA output"; return false; }
    if (F->prof_on) F->mark("ds32_mla_out");
    if (dumps) ds32_dump(s, "mla_out", il, F->mixer, E);
    if (gk::launch_errors() != 0 || lk::launch_errors() != 0 || dk::launch_errors() != 0) {
        err = "deepseek32: a kernel launch failed";
        return false;
    }
    return true;
}

}  // namespace strata::core
