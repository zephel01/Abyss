// SPDX-License-Identifier: MIT
//
// qwen4exp's MTP draft layer on the fast path.  The model's GGUFs carry no draft block; its weights are the runtime
// files tools/mtp_rt.py writes (dense.bin / dense.txt: Q8_0 projections, BF16 hyper-connection and router rows, F32
// norms with the "+1" applied; experts.bin: the 512 routed experts in the Q2_0 planar blob; draft_vocab.bin: the
// head's token subset), the same ones the reference path's MtpDrafter (src/core/mtp.cpp) runs.  The layer
// (MtpDrafter::record_forward): e2 = fc_embedding(rms(the next token's embedding)), h2 = fc_hidden a stream of
// rms(the trunk's final residual, 4 x n_embd as one row), R = h2 + e2 a stream; the attention hyper-connection, k / v
// into its own cache, dense attention over its cells, the MLP hyper-connection, the router, the 512 experts resident
// (the reference path's grouped Q2_0 product), the shared expert, the combine; the final mixer and the main head.
// Here the projections and hyper-connections are the fast path's kernels (mvn / hc4_combine_norm / hc4_mix /
// attn_decode), the experts the reference path's.  A draft step's own residual feeds the next chained step.
// STRATA_Q4X_MTP=<rt dir> loads it (with the decode's speculative path it drafts like qwen35moe's NextN block).

#include "glm_fast_state.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/qwen35_fast.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include "strata/qtypes.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {

namespace gf = strata::kernels::glmf;
namespace q35 = strata::kernels::q35;

struct Q4xDrafter {
    struct W {
        int type = 0;   // 8 Q8_0, kTypeBF16, 0 F32
        const void* p = nullptr;
        int n_out = 0, n_in = 0;
    };
    std::map<std::string, W> w;
    void* dense = nullptr;
    void* dense4 = nullptr;   // STRATA_Q35_MTP_Q4: the 4-bit copies of the Q8_0 projections (and the head's)
    uint8_t* experts = nullptr;
    uint16_t *kc = nullptr, *vc = nullptr;
    void* arena = nullptr;
    int nb = 0;   // rows a call at most (the prompt's cache rows; a draft step is one)
    float *emb, *e2, *hn, *h2, *R, *xn, *lo, *gate, *inj, *inj2, *x, *k, *v, *qf, *q, *ao, *bo, *rl, *rw, *shg, *shu,
        *sh, *g1, *parts, *y, *hx, *logits, *part, *pend;
    void *xq, *hq;
    int32_t *ids, *grp_start, *counts, *hit_dst, *hit_slot, *tok;
    unsigned long long* grp_ptr;
    uint8_t* hit_xq;
    float* hit_xs;
    void* hit_scratch;
    int32_t* tok_h = nullptr;   // pinned: the rows' next tokens
    // the head: the draft vocabulary's rows of output.weight (or the whole head)
    void* head = nullptr;
    int head_type = 0;
    int64_t nv = 0;
    int32_t* dvocab = nullptr;
    int64_t nv_step = 0;   // the head's rows a step computes: nv, or the vocabulary's first ones (q4x_mtp_recent)
    uint64_t vram = 0;
    // ---- Qwen4's block from a GGUF (q4x_mtp_load_gguf): the file's own tensor types, the experts resident as
    // [gate | up | down] blobs, the route's plan for moe_gate_up / moe_down
    bool gguf = false;
    bool eh_swap = false;   // (STRATA_Q4X_MTP_EH=he: eh_proj's input as [hnorm(h) | enorm(e)])
    int ne = 0, nk = 0, ff = 0, ffs = 0, gu_t = 0, up_t = 0, d_t = 0;
    size_t stride = 0, down_off = 0;
    float *cat = nullptr, *cpu_part = nullptr;
    void *catq = nullptr, *xnq = nullptr, *loq = nullptr, *ehq = nullptr;
    unsigned long long* plan_ptr = nullptr;
    float* plan_w = nullptr;
    int *plan_id = nullptr, *cpu_flag = nullptr;
    FILE* dump_rows = nullptr;   // (STRATA_Q4X_MTP_DUMP=<prefix>: the rows' inputs and the steps' logits, debug)
    FILE* dump_steps = nullptr;
};

namespace {
bool read_all(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    out.resize((size_t) f.tellg());
    f.seekg(0);
    return (bool) f.read((char*) out.data(), (std::streamsize) out.size());
}
// rows x n_in values of type `from` (host) re-quantized to `to` (ggml's own quantizers, no importance matrix),
// row-parallel over the host's threads; false when either type has no row converter
bool requant_rows(const void* src, int from, int to, int64_t rows, int64_t n_in, std::vector<uint8_t>& out) {
    const strata::qt::Traits* tf = strata::qt::traits((strata::qt::Type) from);
    if (tf == nullptr || tf->to_float == nullptr || n_in % strata::qt::blck_size((strata::qt::Type) to) != 0) return false;
    const size_t rb_from = strata::qt::row_size((strata::qt::Type) from, n_in), rb_to = strata::qt::row_size((strata::qt::Type) to, n_in);
    out.assign((size_t) rows * rb_to, 0);
    const int nt = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    const int64_t per = (rows + nt - 1) / nt;
    for (int t = 0; t < nt; ++t) {
        const int64_t r0 = (int64_t) t * per, r1 = std::min(rows, r0 + per);
        if (r0 >= r1) break;
        th.emplace_back([&, r0, r1] {
            std::vector<float> f((size_t) n_in * 64);
            for (int64_t r = r0; r < r1; r += 64) {
                const int64_t m = std::min<int64_t>(64, r1 - r);
                for (int64_t i = 0; i < m; ++i)
                    tf->to_float((const uint8_t*) src + (size_t) (r + i) * rb_from, f.data() + (size_t) i * n_in, n_in);
                strata::qt::quantize_chunk(to, f.data(), out.data() + (size_t) r * rb_to, 0, m, n_in);
            }
        });
    }
    for (auto& t : th) t.join();
    return true;
}
}  // namespace

// the draft layer's KV caches ([ctx][n_head_kv][head_dim] FP16, a row a position): the conversation slots save and
// restore their rows
bool Glm5Model::q4x_mtp_cache(uint16_t** kc, uint16_t** vc, size_t* row_bytes) const {
    const auto* M = (const Q4xDrafter*) q4d_;
    if (M == nullptr || M->kc == nullptr || M->vc == nullptr) return false;
    *kc = M->kc;
    *vc = M->vc;
    *row_bytes = (size_t) g_.attn_head_kv * g_.head_dim * 2;
    return true;
}

bool Glm5Model::q4x_mtp_load(const std::string& dir, std::string& err) {
    {   // (a GGUF or the model's own block: Qwen4; a directory: Flash-Next's runtime files below)
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) return q4x_mtp_load_gguf(dir, err);
    }
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (!g.q4x || F == nullptr || l1_ != g.n_layers) {
        err = "q4x mtp: the last part of a qwen4exp model only (it reads the final residual and the head)";
        return false;
    }
    const int E = g.n_embd, HE = g.hc * E, LR = g.hc_lr, D = g.head_dim, NH = g.n_head, HD = NH * D,
              KV = g.attn_head_kv * D, K = g.n_exp_used, FF = g.n_ff_exp;
    // the drafter's own 512 experts and router (experts.bin): the main model may keep fewer (a pruned build - the
    // drafter only proposes tokens, the main model checks them)
    constexpr int NE = 512;
    if (g.n_expert > NE || K != 10 || FF != 640 || E != 2560 || g.hc != 4) {
        err = "q4x mtp: the runtime files are for 512 experts, top-10, n_ff 640, 4 x 2560 streams";
        return false;
    }
    auto* M = new Q4xDrafter();
    q4d_ = M;
    // ---- the dense weights
    std::vector<uint8_t> blob;
    {
        std::ifstream idx(dir + "/dense.txt");
        if (!idx || !read_all(dir + "/dense.bin", blob)) {
            err = "q4x mtp: cannot read " + dir + "/dense.txt / dense.bin (tools/mtp_rt.py writes them)";
            return false;
        }
        if (cudaMalloc(&M->dense, blob.size()) != cudaSuccess) {
            err = "q4x mtp: the dense weights do not fit";
            return false;
        }
        cudaMemcpy(M->dense, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        M->vram += blob.size();
        std::string line;
        while (std::getline(idx, line)) {
            std::istringstream ls(line);
            std::string name, kind;
            long long rows = 0, cols = 0, off = 0, bytes = 0;
            if (!(ls >> name >> kind >> rows >> cols >> off >> bytes)) continue;
            if ((size_t) (off + bytes) > blob.size()) {
                err = "q4x mtp: dense.txt points past dense.bin (" + name + ")";
                return false;
            }
            Q4xDrafter::W t;
            t.type = kind == "q8_0" ? 8 : kind == "bf16" ? gf::kTypeBF16 : 0;
            t.p = (const uint8_t*) M->dense + off;
            t.n_out = (int) rows;
            t.n_in = (int) cols;
            M->w[name] = t;
        }
    }
    const char* need[] = {"fc_embedding.weight", "fc_hidden.weight", "pre_fc_norm_embedding.weight",
                          "pre_fc_norm_hidden.weight", "attn_hyper_connection.hc_norm.weight",
                          "attn_hyper_connection.input_mix_weight_down.weight",
                          "attn_hyper_connection.input_mix_weight_up.weight",
                          "attn_hyper_connection.block_inject_weight.weight", "mlp_hyper_connection.hc_norm.weight",
                          "mlp_hyper_connection.input_mix_weight_down.weight",
                          "mlp_hyper_connection.input_mix_weight_up.weight",
                          "mlp_hyper_connection.block_inject_weight.weight", "hyper_connection_mixer.hc_norm.weight",
                          "hyper_connection_mixer.input_mix_weight_down.weight",
                          "hyper_connection_mixer.input_mix_weight_up.weight", "self_attn.q_proj.weight",
                          "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                          "self_attn.q_norm.weight", "self_attn.k_norm.weight", "mlp.gate.weight",
                          "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
                          "mlp.shared_expert.down_proj.weight", "mlp.shared_expert_gate.weight"};
    for (const char* n : need)
        if (M->w.find(n) == M->w.end()) {
            err = std::string("q4x mtp: dense.txt has no ") + n;
            return false;
        }
    // STRATA_Q35_MTP_Q4=1: the draft step reads 4-bit copies of its Q8_0 projections (IQ4_NL: 18 bytes a 32 values,
    // as Q4_0, with the mv kernels' own codebook) and of its head (below) - a draft step read ~325 MB, the Q8_0 rows
    // and the Q5_K head ~60% of it.  The drafter only proposes: the verify window decides every token, so this moves
    // the acceptance, never the output
    static const bool q4 = [] {
        const char* v = getenv("STRATA_Q35_MTP_Q4");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (q4) {
        std::vector<uint8_t> blob4;
        std::vector<std::pair<std::string, size_t>> at;
        for (auto& kv : M->w) {
            const Q4xDrafter::W& t = kv.second;
            if (t.type != 8) continue;
            std::vector<uint8_t> r;
            const size_t off = (size_t) ((const uint8_t*) t.p - (const uint8_t*) M->dense);
            if (!requant_rows(blob.data() + off, strata::qt::Q8_0, strata::qt::IQ4_NL, t.n_out, t.n_in, r)) continue;
            at.push_back({kv.first, blob4.size()});
            blob4.insert(blob4.end(), r.begin(), r.end());
            blob4.resize((blob4.size() + 255) & ~(size_t) 255, 0);
        }
        if (!blob4.empty() && cudaMalloc(&M->dense4, blob4.size()) == cudaSuccess) {
            cudaMemcpy(M->dense4, blob4.data(), blob4.size(), cudaMemcpyHostToDevice);
            M->vram += blob4.size();
            for (auto& a : at) {
                Q4xDrafter::W& t = M->w[a.first];
                t.type = strata::qt::IQ4_NL;
                t.p = (const uint8_t*) M->dense4 + a.second;
            }
            std::fprintf(stderr, "q4x mtp: CUDA%d %zu Q8_0 projections read as IQ4_NL copies (%.1f MB; STRATA_Q35_MTP_Q4)\n",
                         dev_, at.size(), (double) blob4.size() / 1048576.0);
        } else if (!blob4.empty()) {
            cudaGetLastError();
            std::fprintf(stderr, "q4x mtp: CUDA%d the IQ4_NL copies did not allocate: Q8_0 as before\n", dev_);
        }
    }
    // ---- the experts, resident
    {
        const size_t bytes = (size_t) NE * strata::kernels::cpu::BLOB;
        FILE* f = std::fopen((dir + "/experts.bin").c_str(), "rb");
        std::vector<uint8_t> eb(bytes);
        const bool rd = f != nullptr && std::fread(eb.data(), 1, bytes, f) == bytes;
        if (f) std::fclose(f);
        if (!rd) {
            err = "q4x mtp: experts.bin is missing or short";
            return false;
        }
        if (cudaMalloc((void**) &M->experts, bytes) != cudaSuccess) {
            err = "q4x mtp: the 512 experts do not fit";
            return false;
        }
        cudaMemcpy(M->experts, eb.data(), bytes, cudaMemcpyHostToDevice);
        M->vram += bytes;
    }
    // ---- the head: the draft vocabulary's rows (STRATA_Q4X_MTP_FULLHEAD=1: every token)
    const WSlot& ow = ws_map_.at("output.weight");
    M->head_type = ow.type;
    M->head = (void*) (ow.type == 0 ? (const void*) ow.f32 : ow.q);
    M->nv = g.n_vocab;
    {
        std::vector<uint8_t> raw;
        if (getenv("STRATA_Q4X_MTP_FULLHEAD") == nullptr && read_all(dir + "/draft_vocab.bin", raw) && raw.size() >= 4 &&
            raw.size() % 4 == 0) {
            const int64_t n = (int64_t) (raw.size() / 4);
            const size_t rb = ow.type == 0 ? (size_t) E * 4 : strata::qt::row_size((strata::qt::Type) ow.type, E);
            std::vector<uint8_t> full((size_t) g.n_vocab * rb), sub((size_t) n * rb);
            cudaMemcpy(full.data(), M->head, full.size(), cudaMemcpyDeviceToHost);
            const int32_t* id = (const int32_t*) raw.data();
            bool ok = true;
            for (int64_t i = 0; i < n && ok; ++i) {
                ok = id[i] >= 0 && id[i] < g.n_vocab;
                if (ok) std::memcpy(sub.data() + (size_t) i * rb, full.data() + (size_t) id[i] * rb, rb);
            }
            // STRATA_Q35_MTP_Q4: the head's rows as Q4_K (144 bytes a 256 values; the GGUF's Q5_K is 176)
            if (ok && q4 && ow.type != 0 && ow.type != strata::qt::Q4_K && E % 256 == 0) {
                std::vector<uint8_t> r4;
                if (requant_rows(sub.data(), ow.type, strata::qt::Q4_K, n, E, r4)) {
                    std::fprintf(stderr, "q4x mtp: CUDA%d the head's %lld rows read as Q4_K (%.0f -> %.0f MB; "
                                         "STRATA_Q35_MTP_Q4)\n", dev_, (long long) n, (double) sub.size() / 1048576.0,
                                 (double) r4.size() / 1048576.0);
                    sub.swap(r4);
                    M->head_type = strata::qt::Q4_K;
                }
            }
            if (ok && cudaMalloc(&M->head, sub.size()) == cudaSuccess &&
                cudaMalloc((void**) &M->dvocab, raw.size()) == cudaSuccess) {
                cudaMemcpy(M->head, sub.data(), sub.size(), cudaMemcpyHostToDevice);
                cudaMemcpy(M->dvocab, raw.data(), raw.size(), cudaMemcpyHostToDevice);
                M->nv = n;
                M->vram += sub.size() + raw.size();
            } else {
                M->head = (void*) (ow.type == 0 ? (const void*) ow.f32 : ow.q);
                M->head_type = ow.type;
                M->dvocab = nullptr;
            }
        }
    }
    // ---- its cache and scratch: nb rows a call (the prompt's cache rows in groups of nb)
    const int ctx = (int) std::max<int64_t>(max_ctx_, 1);
    const int nb = M->nb = 64;
    const size_t part = q35::attn_part_floats(NH, D, ctx);
    const auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const size_t q8 = 36;
    size_t bytes = 0;
    std::vector<std::pair<void**, size_t>> take;
    const auto T = [&](void** p, size_t b) { take.push_back({p, b}); bytes += al(b); };
    T((void**) &M->kc, (size_t) ctx * KV * 2);
    T((void**) &M->vc, (size_t) ctx * KV * 2);
    T((void**) &M->emb, (size_t) nb * E * 4);
    T((void**) &M->e2, (size_t) nb * E * 4);
    T((void**) &M->hn, (size_t) nb * HE * 4);
    T((void**) &M->h2, (size_t) nb * HE * 4);
    T((void**) &M->R, (size_t) nb * HE * 4);
    T((void**) &M->xn, (size_t) nb * HE * 4);
    T((void**) &M->lo, (size_t) nb * LR * 4);
    T((void**) &M->gate, (size_t) nb * HE * 4);
    T((void**) &M->inj, (size_t) nb * 4 * 4);
    T((void**) &M->inj2, (size_t) nb * 4 * 4);
    T((void**) &M->x, (size_t) nb * E * 4);
    T((void**) &M->k, (size_t) nb * KV * 4);
    T((void**) &M->v, (size_t) nb * KV * 4);
    T((void**) &M->qf, (size_t) 2 * HD * 4);
    T((void**) &M->q, (size_t) HD * 4);
    T((void**) &M->ao, (size_t) HD * 4);
    T((void**) &M->bo, (size_t) E * 4);
    T((void**) &M->rl, (size_t) NE * 4);
    T((void**) &M->rw, (size_t) K * 4);
    T((void**) &M->shg, (size_t) FF * 4);
    T((void**) &M->shu, (size_t) FF * 4);
    T((void**) &M->sh, (size_t) E * 4);
    T((void**) &M->g1, 64);
    T((void**) &M->parts, (size_t) K * E * 4);
    T((void**) &M->y, (size_t) E * 4);
    T((void**) &M->hx, (size_t) E * 4);
    T((void**) &M->logits, (size_t) g.n_vocab * 4);
    T((void**) &M->part, part * 4);
    T((void**) &M->pend, (size_t) HE * 4);
    T(&M->xq, (size_t) nb * HE / 32 * q8);
    T(&M->hq, (size_t) FF / 32 * q8);
    T((void**) &M->ids, (size_t) K * 4);
    T((void**) &M->grp_start, (size_t) (K + 1) * 4);
    T((void**) &M->counts, 16);
    T((void**) &M->hit_dst, (size_t) K * 4);
    T((void**) &M->hit_slot, (size_t) K * 4);
    T((void**) &M->tok, (size_t) (nb + 8) * 4);
    T((void**) &M->grp_ptr, (size_t) K * 8);
    T((void**) &M->hit_xq, (size_t) (E / 32) * 34);
    T((void**) &M->hit_xs, (size_t) (E / 32) * 4);
    T(&M->hit_scratch, (size_t) strata::kernels::moe_hit_grouped_scratch_bytes(K, E, FF));
    if (cudaMalloc(&M->arena, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "q4x mtp: its cache and buffers (" + std::to_string(bytes >> 20) + " MB) do not fit";
        return false;
    }
    cudaMemset(M->arena, 0, bytes);
    uint8_t* at = (uint8_t*) M->arena;
    for (auto& t : take) {
        *t.first = at;
        at += al(t.second);
    }
    M->vram += bytes;
    if (cudaHostAlloc((void**) &M->tok_h, (size_t) (nb + 8) * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "q4x mtp: the token staging did not allocate";
        return false;
    }
    // the trunk's pending row (q35_mtp_pend_set): the final residual, 4 streams
    F->q35_pend_h = M->pend;
    // the chain's tokens and confidences (q35_mtp_draft's)
    if (F->q35_mt_tok == nullptr) {
        if (cudaMalloc((void**) &F->q35_mt_tok, 64) != cudaSuccess ||
            cudaHostAlloc((void**) &F->q35_mt_conf_h, 256, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &F->q35_mt_conf_d, F->q35_mt_conf_h, 0) != cudaSuccess) {
            err = "q4x mtp: the chain's outputs did not allocate";
            return false;
        }
    }
    std::fprintf(stderr, "q4x mtp: CUDA%d the draft layer from %s (%.0f MB, head over %lld tokens, layers [%d, %d))\n",
                 dev_, dir.c_str(), (double) M->vram / 1048576.0, (long long) M->nv, l0_, l1_);
    return true;
}

// the draft layer over n rows at positions p0 .. p0 + n - 1 from the residual rows Rin (r_stride floats apart) and the
// rows' next tokens (tok, on the device): full = false writes the rows' K / V alone (n <= nb); full (n == 1) runs the
// whole layer, leaves its residual in M->R and its draft (and the draft's probability) in tok_out / conf_out
bool Glm5Model::q4x_mtp_forward(int64_t p0, int n, const float* Rin, size_t r_stride, const int* tok, bool full,
                                float* conf_out, int* tok_out, std::string& err) {
    auto* M = (Q4xDrafter*) q4d_;
    if (M->gguf) return q4x_mtp_forward_gguf(p0, n, Rin, r_stride, tok, full, conf_out, tok_out, err);
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int E = g.n_embd, HE = g.hc * E, LR = g.hc_lr, D = g.head_dim, NH = g.n_head, HD = NH * D,
              NKV = g.attn_head_kv, KV = NKV * D, K = g.n_exp_used, FF = g.n_ff_exp;
    const float eps = g.norm_eps;
    if (n < 1 || n > M->nb || (full && n != 1)) {
        err = "q4x mtp: " + std::to_string(n) + " rows";
        return false;
    }
    const auto& W = M->w;
    const auto job = [&](const char* name, const void* xq, const float* xf, float* y) {
        const Q4xDrafter::W& t = W.at(name);
        gf::MvJob j{};
        j.w = t.p;
        j.xq = t.type != 0 && t.type != gf::kTypeBF16 ? xq : nullptr;   // (Q8_0, or STRATA_Q35_MTP_Q4's IQ4_NL)
        j.xf = xf;
        j.y = y;
        j.type = t.type;
        j.n_in = t.n_in;
        j.n_out = t.n_out;
        return j;
    };
    const auto f32 = [&](const char* name) { return (const float*) W.at(name).p; };
    // a hyper-connection over n rows (q4x_mix's): R += out . 2 sigmoid(inj_prev / hc) when out, the streams normed,
    // inject (when inj_out), lo = silu(down . xn / hc), gate = up . lo, xo = mean_c xn sigmoid(gate)
    const auto mix = [&](const char* pfx, bool inject, const float* out, const float* inj_prev, float* inj_out,
                         float* xo) {
        const std::string P(pfx);
        q35::hc4_combine_norm(M->R, out, inj_prev, g.hc, f32((P + ".hc_norm.weight").c_str()), eps, E, g.hc, n, M->xn, s);
        gf::MvJob j[2];
        j[0] = job((P + ".input_mix_weight_down.weight").c_str(), nullptr, M->xn, M->lo);
        if (inject) j[1] = job((P + ".block_inject_weight.weight").c_str(), nullptr, M->xn, inj_out);
        if (!gf::mvn(j, inject ? 2 : 1, n, s)) return false;
        q35::silu_scale(M->lo, n * LR, 1.0f / (float) g.hc, s);
        gf::MvJob u = job((P + ".input_mix_weight_up.weight").c_str(), nullptr, M->lo, M->gate);
        if (!gf::mvn(&u, 1, n, s)) return false;
        q35::hc4_mix(M->xn, M->gate, E, g.hc, n, xo, s);
        return true;
    };
    // ---- the two input branches
    if (!gf::embed_rows_q(F->emb_tab_d ? pack_emb_type_ : 8 /* Q8_0 */, F->emb_tab_d ? F->emb_tab_d : F->emb_q8_d, tok, n,
                          E, M->emb, s)) {
        err = "q4x mtp: the embedding rows";
        return false;
    }
    strata::kernels::rms_norm_weighted(M->emb, f32("pre_fc_norm_embedding.weight"), n, E, eps, (void*) s);
    gf::quantize_q8_1(M->emb, M->xq, n * E, s);
    gf::MvJob fe = job("fc_embedding.weight", M->xq, M->emb, M->e2);
    if (!gf::mvn(&fe, 1, n, s)) { err = "q4x mtp: fc_embedding"; return false; }
    cudaMemcpy2DAsync(M->hn, (size_t) HE * 4, Rin, (r_stride ? r_stride : (size_t) HE) * 4, (size_t) HE * 4, (size_t) n,
                      cudaMemcpyDeviceToDevice, s);
    strata::kernels::rms_norm_weighted(M->hn, f32("pre_fc_norm_hidden.weight"), n, HE, eps, (void*) s);
    gf::quantize_q8_1(M->hn, M->xq, n * HE, s);
    gf::MvJob fh = job("fc_hidden.weight", M->xq, M->hn, M->h2);
    if (!gf::mvn(&fh, 1, n * g.hc, s)) { err = "q4x mtp: fc_hidden"; return false; }
    strata::kernels::add_streams_broadcast(M->h2, M->e2, M->R, E, g.hc, n, (void*) s);
    // ---- the attention: k / v into the cache (all rows), then for a draft step q and the cells up to its own
    if (!mix("attn_hyper_connection", true, nullptr, nullptr, M->inj, M->x)) { err = "q4x mtp: the attention mix"; return false; }
    gf::quantize_q8_1(M->x, M->xq, n * E, s);
    gf::MvJob kv[3];
    kv[0] = job("self_attn.k_proj.weight", M->xq, M->x, M->k);
    kv[1] = job("self_attn.v_proj.weight", M->xq, M->x, M->v);
    if (!full) {
        if (!gf::mvn(kv, 2, n, s)) { err = "q4x mtp: k / v"; return false; }
        q35::attn_kv_rows(M->k, M->v, f32("self_attn.k_norm.weight"), eps, NKV, D, g.n_rot, g.rope_base, p0, n, M->kc,
                          M->vc, s);
        return true;
    }
    kv[2] = job("self_attn.q_proj.weight", M->xq, M->x, M->qf);
    if (!gf::mv(kv, 3, s)) { err = "q4x mtp: q / k / v"; return false; }
    q35::attn_prep(M->qf, M->k, M->v, f32("self_attn.q_norm.weight"), f32("self_attn.k_norm.weight"), eps, NH, NKV, D,
                   g.n_rot, g.rope_base, (int) p0, M->kc, M->vc, M->q, s);
    q35::attn_decode(M->q, M->kc, M->vc, NH, NKV, D, (int) (p0 + 1), 1.0f / std::sqrt((float) D), M->part, M->ao, s);
    q35::attn_gate(M->ao, M->qf, NH, D, s);
    gf::quantize_q8_1(M->ao, M->xq, HD, s);
    gf::MvJob o = job("self_attn.o_proj.weight", M->xq, M->ao, M->bo);
    if (!gf::mv(&o, 1, s)) { err = "q4x mtp: o_proj"; return false; }
    // ---- the MoE: router, the resident experts, the shared expert, the combine
    if (!mix("mlp_hyper_connection", true, M->bo, M->inj, M->inj2, M->x)) { err = "q4x mtp: the MLP mix"; return false; }
    gf::MvJob rj[2];
    rj[0] = job("mlp.gate.weight", nullptr, M->x, M->rl);
    rj[1] = job("mlp.shared_expert_gate.weight", nullptr, M->x, M->g1);
    if (!gf::mv(rj, 2, s)) { err = "q4x mtp: the router"; return false; }
    strata::kernels::native_router_top10(M->rl, M->ids, M->rw, (void*) s);
    strata::kernels::moe_group_resident(M->ids, K, K, M->experts, (int64_t) strata::kernels::cpu::BLOB, M->grp_ptr,
                                        M->grp_start, M->counts, M->hit_dst, M->hit_slot, (void*) s);
    strata::kernels::quantize_q8_0_scaled(M->x, M->hit_xq, M->hit_xs, E, (void*) s);
    strata::kernels::moe_grouped_s2(M->grp_ptr, M->grp_start, M->counts, M->hit_dst, M->hit_slot, K, K, M->hit_xq,
                                    M->hit_xs, M->hit_scratch, M->parts, (void*) s);
    gf::quantize_q8_1(M->x, M->xq, E, s);
    gf::MvJob sj[2];
    sj[0] = job("mlp.shared_expert.gate_proj.weight", M->xq, M->x, M->shg);
    sj[1] = job("mlp.shared_expert.up_proj.weight", M->xq, M->x, M->shu);
    if (!gf::mv(sj, 2, s)) { err = "q4x mtp: the shared expert's gate / up"; return false; }
    gf::swiglu_q8(M->shg, M->shu, INFINITY, FF, M->hq, s);
    gf::MvJob sd = job("mlp.shared_expert.down_proj.weight", M->hq, nullptr, M->sh);
    if (!gf::mv(&sd, 1, s)) { err = "q4x mtp: the shared expert's down"; return false; }
    q35::scale_sigmoid(M->sh, E, M->g1, s);
    strata::kernels::moe_combine(M->parts, M->rw, M->sh, M->y, E, K, (void*) s);
    // ---- the final mixer (the MoE written first: M->R is then the chain's next residual) and the head
    if (!mix("hyper_connection_mixer", false, M->y, M->inj2, nullptr, M->hx)) { err = "q4x mtp: the final mixer"; return false; }
    gf::quantize_q8_1(M->hx, M->xq, E, s);
    gf::MvJob h{};
    h.w = M->head;
    h.xq = M->xq;
    h.xf = M->hx;
    h.y = M->logits;
    h.type = M->head_type;
    h.n_in = E;
    h.n_out = (int) M->nv;
    if (!gf::mv(&h, 1, s)) { err = "q4x mtp: the head"; return false; }
    q35::argmax_top_prob(M->logits, (int) M->nv, tok_out, conf_out, s);
    if (M->dvocab != nullptr) strata::kernels::map_ids(tok_out, M->dvocab, 1, (void*) s);
    return true;
}

// the cache rows of positions p0 .. p0 + n - 1 (any n: groups of nb) from the residual rows and the next tokens (host)
bool Glm5Model::q4x_mtp_rows(int64_t p0, int n, const float* Rin, size_t r_stride, const int32_t* next, std::string& err) {
    auto* M = (Q4xDrafter*) q4d_;
    cudaStream_t s = fast_->cs;
    const size_t rs = r_stride ? r_stride : (size_t) g_.hc * g_.n_embd;
    for (int c = 0; c < n; c += M->nb) {
        const int m = std::min(M->nb, n - c);
        if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "q4x mtp rows", err)) return false;   // (tok_h's last copy)
        std::memcpy(M->tok_h, next + c, (size_t) m * 4);
        cudaMemcpyAsync(M->tok, M->tok_h, (size_t) m * 4, cudaMemcpyHostToDevice, s);
        if (!q4x_mtp_forward(p0 + c, m, Rin + (size_t) c * rs, rs, M->tok, false, nullptr, nullptr, err)) return false;
    }
    q35_row_done_ = std::max(q35_row_done_, p0 + n - 1);
    return true;
}

bool Glm5Model::q4x_mtp_row_set(Q4xMtpRowSet& r) const {
    const auto* M = (const Q4xDrafter*) q4d_;
    if (M == nullptr || M->dump_rows != nullptr) return false;
    bool ok = true;
    const auto slot = [&](const char* name) {
        WSlot w;
        const auto it = M->w.find(name);
        if (it == M->w.end() || it->second.p == nullptr) { ok = false; return w; }
        const auto& t = it->second;
        if (t.type != 0 && t.type != gf::kTypeBF16 && !strata::kernels::dequant_bf16_supported(t.type)) ok = false;
        w.type = t.type == 0 ? gf::kTypeF32 : t.type;
        w.q = t.p;
        w.n_in = t.n_in;
        w.n_out = t.n_out;
        return w;
    };
    const auto f32 = [&](const char* name) { return (const float*) slot(name).q; };
    if (M->gguf) {
        r.eh = slot("nextn.eh_proj.weight");
        r.enorm = f32("nextn.enorm.weight");
        r.hnorm = f32("nextn.hnorm.weight");
        r.hc_norm = f32("hc_attn_norm.weight");
        r.down = slot("hc_attn_down.weight");
        r.up = slot("hc_attn_up.weight");
        r.k = slot("attn_k.weight");
        r.v = slot("attn_v.weight");
        r.k_norm = f32("attn_k_norm.weight");
    } else {
        r.fe = slot("fc_embedding.weight");
        r.fh = slot("fc_hidden.weight");
        r.enorm = f32("pre_fc_norm_embedding.weight");
        r.hnorm = f32("pre_fc_norm_hidden.weight");
        r.hc_norm = f32("attn_hyper_connection.hc_norm.weight");
        r.down = slot("attn_hyper_connection.input_mix_weight_down.weight");
        r.up = slot("attn_hyper_connection.input_mix_weight_up.weight");
        r.k = slot("self_attn.k_proj.weight");
        r.v = slot("self_attn.v_proj.weight");
        r.k_norm = f32("self_attn.k_norm.weight");
    }
    r.kc = M->kc;
    r.vc = M->vc;
    r.eh_swap = M->eh_swap;
    return ok;
}

// The head is a third of a draft step's time, and a BPE vocabulary has the common tokens first: a step computes only the
// first `prefix` rows while none of the last `back` tokens lies past them - a text that uses the later ones (many
// scripts' words are there) gets the whole head, token by token.  The verify window decides every token either way.
// STRATA_Q4X_MTP_PREFIX=<rows> (0: always the whole head), STRATA_Q4X_MTP_PREFIX_BACK=<tokens>.  By default on AMD with
// the 248,320-token vocabulary: 131,072 and 32 (R9700, UD IQ3_XXS: English and code +3..+5%, ja / zh / ko / ru / ar / th /
// de / fr / vi the same or faster; a fixed 163,840 rows cost Vietnamese 6%); not with a vocabulary of the draft's own (draft_vocab.bin, STRATA_Q4X_MTP_VOCAB)
void Glm5Model::q4x_mtp_recent(const int32_t* toks, int64_t n, int32_t y) {
    Q4xDrafter* M = (Q4xDrafter*) q4d_;
    if (M == nullptr) return;
    static const int64_t prefix_env = [] { const char* v = getenv("STRATA_Q4X_MTP_PREFIX"); return v != nullptr ? std::atoll(v) : -1ll; }();
    static const int64_t back = [] { const char* v = getenv("STRATA_Q4X_MTP_PREFIX_BACK"); return v != nullptr ? std::max(1ll, std::atoll(v)) : 32ll; }();
#if defined(STRATA_USE_HIP)
    const int64_t prefix = prefix_env >= 0 ? prefix_env : g_.n_vocab == 248320 ? 131072 : 0;
#else
    const int64_t prefix = prefix_env >= 0 ? prefix_env : 0;
#endif
    M->nv_step = M->nv;
    if (prefix <= 0 || prefix >= M->nv || M->dvocab != nullptr || y >= prefix) return;
    for (int64_t i = std::max<int64_t>(0, n - back + 1); i < n; ++i)
        if (toks[i] >= prefix) return;
    M->nv_step = prefix;
}

const float* Glm5Model::q4x_mtp_residual() const { return q4d_ != nullptr ? ((const Q4xDrafter*) q4d_)->R : nullptr; }


// ---------------------------------------------------------------- Qwen4's MTP block from a GGUF
// llama.cpp's qwen4exp conversion writes the checkpoint's mtp.* as blk.<n_layers>.*: nextn.eh_proj = [fc_embedding |
// fc_hidden] (one 2 n_embd -> n_embd matrix: its input [enorm(e) | hnorm(h)_c] for stream c gives e2 + h2_c), nextn.enorm
// / hnorm (pre_fc_norm_embedding / pre_fc_norm_hidden; hnorm over the 4 streams as ONE row of 4 n_embd), the layer's
// hc_attn_* / hc_ffn_* hyper-connections, its attention (q with the gate half, k, v, norms; an indexer this drafter does
// not run: it attends to every cell of its cache), its MoE (router, routed and shared experts), and nextn.hc_head_* (the
// final mixer, hyper_connection_mixer).  The head and the embedding are the trunk's.  unsloth's UD files keep the block
// in shard 1 (block_count 41, nextn_predict_layers 1), ggml-org's separately (mtp-<model>-Q8_0.gguf).
bool glm_pack_shard_names(const std::string& pack_dir, std::vector<std::string>& shard_names, std::string& err);

namespace {
// the route of one token (gating 2: softmax, top-k, the k weights renormalised - the softmax's sum cancels): one warp;
// ties to the lower expert id.  plan_ptr[i] = base + id * stride
__global__ void q4m_route_kernel(const float* lg, int ne, int k, unsigned long long base, unsigned long long stride,
                                 unsigned long long* plan_ptr, float* plan_w, int* plan_id) {
    const int lane = threadIdx.x;
    float mx = -INFINITY;
    for (int i = lane; i < ne; i += 32) mx = fmaxf(mx, lg[i]);
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    unsigned int taken = 0u;   // (bit j: this lane's j-th value, i = lane + 32 j; ne <= 1024)
    float wsum = 0.0f, wv = 0.0f;
    int my = -1;
    for (int j = 0; j < k; ++j) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = lane, b = 0; i < ne; i += 32, ++b)
            if (!(taken & (1u << b)) && (lg[i] > bv || (lg[i] == bv && i < bi))) {
                bv = lg[i];
                bi = i;
            }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (bi == 0x7fffffff) bi = 0;
        if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
        const float w = expf(bv - mx);
        wsum += w;
        if (lane == j) {
            my = bi;
            wv = w;
        }
    }
    if (lane < k) {
        plan_ptr[lane] = base + (unsigned long long) my * stride;
        plan_w[lane] = wv / wsum;
        plan_id[lane] = my;
    }
}
}  // namespace

bool Glm5Model::q4x_mtp_load_gguf(const std::string& src, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (!g.q4x || F == nullptr || l1_ != g.n_layers) {
        err = "q4x mtp: the last part of a qwen4exp model only (it reads the final residual and the head)";
        return false;
    }
    if (g.n_expert <= 0 || g.hc != 4 || g.n_exp_used > 16 || g.n_expert > 1024) {
        err = "q4x mtp: a GGUF block needs the MoE model (4 streams, top-k <= 16)";
        return false;
    }
    const int E = g.n_embd, HE = g.hc * E, LR = g.hc_lr, D = g.head_dim, NH = g.n_head, HD = NH * D,
              KV = g.attn_head_kv * D;
    // ---- the files: the model's own shards ("1" / "own") or the named GGUF
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::string where;
    try {
        if (src == "1" || src == "own" || src == "auto") {
            std::vector<std::string> names;
            if (!glm_pack_shard_names(pack_dir_, names, err)) return false;
            for (const auto& n : names) files.emplace_back(new strata::GgufFile(pack_dir_ + "/../" + n));
            where = "the model's own GGUF";
        } else {
            files.emplace_back(new strata::GgufFile(src));
            where = src;
            const auto* a = files[0]->get("general.architecture");
            const auto* w = files[0]->get("qwen4exp.embedding_length");
            if (a == nullptr || a->type != strata::MetaType::STRING || a->s != "qwen4exp" || w == nullptr ||
                !w->is_num() || (int) w->num() != E) {
                err = "q4x mtp: " + src + " is not a qwen4exp block of this model's width";
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = std::string("q4x mtp: ") + e.what();
        return false;
    }
    const std::string P = "blk." + std::to_string(g.n_layers) + ".";
    const auto find = [&](const std::string& n, const strata::GgufFile** f) -> const strata::TensorInfo* {
        for (const auto& u : files)
            if (const strata::TensorInfo* t = u->find(n)) {
                *f = u.get();
                return t;
            }
        return nullptr;
    };
    {
        const strata::GgufFile* f = nullptr;
        if (find(P + "nextn.eh_proj.weight", &f) == nullptr) {
            err = "q4x mtp: " + where + " has no MTP block (" + P + "nextn.eh_proj.weight)";
            return false;
        }
    }
    auto* M = new Q4xDrafter();
    M->gguf = true;
    {
        const char* v = getenv("STRATA_Q4X_MTP_EH");
        M->eh_swap = v != nullptr && std::strcmp(v, "he") == 0;
    }
    std::vector<void*> allocs;
    const auto fail = [&](const std::string& e) {
        err = e;
        cudaGetLastError();
        for (void* a : allocs) cudaFree(a);
        if (M->tok_h != nullptr) cudaFreeHost(M->tok_h);
        delete M;
        return false;
    };
    const auto dalloc = [&](void** p, size_t b) {
        if (cudaMalloc(p, b) != cudaSuccess) return false;
        allocs.push_back(*p);
        M->vram += b;
        return true;
    };
    // ---- the dense tensors: (name, n_in, n_out) as stored; F32 / BF16 / quantized rows the GEMVs serve
    struct Need { const char* name; int64_t n_in, n_out; };
    const Need need[] = {
        {"nextn.eh_proj.weight", 2 * E, E}, {"nextn.enorm.weight", E, 1}, {"nextn.hnorm.weight", HE, 1},
        {"nextn.hc_head_norm.weight", HE, 1}, {"nextn.hc_head_down.weight", HE, LR}, {"nextn.hc_head_up.weight", LR, HE},
        {"hc_attn_norm.weight", HE, 1}, {"hc_attn_up.weight", LR, HE}, {"hc_ffn_norm.weight", HE, 1},
        {"hc_ffn_up.weight", LR, HE}, {"attn_q.weight", E, 2 * HD}, {"attn_k.weight", E, KV}, {"attn_v.weight", E, KV},
        {"attn_output.weight", HD, E}, {"attn_q_norm.weight", D, 1}, {"attn_k_norm.weight", D, 1},
        {"ffn_gate_inp.weight", E, g.n_expert}, {"ffn_gate_inp_shexp.weight", E, 1},
        {"ffn_gate_shexp.weight", E, -1}, {"ffn_up_shexp.weight", E, -1}, {"ffn_down_shexp.weight", -1, E},
    };
    std::vector<std::pair<std::string, const strata::TensorInfo*>> up;
    std::vector<const strata::GgufFile*> upf;
    size_t dense_b = 0;
    const auto al = [](size_t b) { return (b + 255) & ~(size_t) 255; };
    const auto add = [&](const std::string& key, int64_t n_in, int64_t n_out) -> bool {
        const strata::GgufFile* f = nullptr;
        const strata::TensorInfo* t = find(P + key, &f);
        if (t == nullptr) { err = "q4x mtp: " + P + key + " is missing"; return false; }
        const int64_t in = (int64_t) t->shape[0], out = (int64_t) (t->elements() / t->shape[0]);
        if ((n_in > 0 && in != n_in) || (n_out > 0 && out != n_out)) {
            err = "q4x mtp: " + P + key + " is " + std::to_string(in) + " x " + std::to_string(out);
            return false;
        }
        const int ty = (int) t->type;
        // (a vector the file quantizes - genomechan's Agnes-3.1-Flash keeps the block's norms in Q8_0 - is read as F32)
        const bool wide = ty == 1 || (out == 1 && ty != 0 && ty != gf::kTypeBF16);
        const auto* tr = strata::qt::traits((strata::qt::Type) ty);
        if (wide && (tr == nullptr || tr->to_float == nullptr)) {
            err = "q4x mtp: " + P + key + " is " + t->type_name() + ", which cannot be read as F32";
            return false;
        }
        if (ty != 0 && ty != 1 && ty != gf::kTypeBF16 && !gf::mv_supported(ty)) {
            err = "q4x mtp: " + P + key + " is " + t->type_name() + ", which the GEMVs do not serve";
            return false;
        }
        up.push_back({key, t});
        upf.push_back(f);
        dense_b += al(wide ? (size_t) t->elements() * 4 : strata::qt::row_size((strata::qt::Type) ty, in) * (size_t) out);
        return true;
    };
    for (const Need& n : need)
        if (!add(n.name, n.n_in, n.n_out)) { delete M; return false; }
    // the hyper-connections' down + inject: llama.cpp's merged [down | inject] rows, or the two tensors
    for (const char* hcn : {"hc_attn_", "hc_ffn_"}) {
        const std::string b(hcn);
        const strata::GgufFile* f = nullptr;
        if (find(P + b + "down_inject.weight", &f) != nullptr) {
            if (!add(b + "down_inject.weight", HE, LR + g.hc)) { delete M; return false; }
        } else if (!add(b + "down.weight", HE, LR) || !add(b + "inject.weight", HE, g.hc)) {
            delete M;
            return false;
        }
    }
    // ---- the routed experts
    const strata::GgufFile *fg = nullptr, *fu = nullptr, *fd = nullptr;
    const strata::TensorInfo* tg = find(P + "ffn_gate_exps.weight", &fg);
    const strata::TensorInfo* tu = find(P + "ffn_up_exps.weight", &fu);
    const strata::TensorInfo* td = find(P + "ffn_down_exps.weight", &fd);
    if (tg == nullptr || tu == nullptr || td == nullptr || tg->shape.size() != 3 || td->shape.size() != 3) {
        delete M;
        err = "q4x mtp: the block's routed experts are missing";
        return false;
    }
    M->ne = (int) tg->shape[2];
    M->ff = (int) tg->shape[1];
    M->nk = g.n_exp_used;
    M->gu_t = (int) tg->type;
    M->up_t = (int) tu->type;
    M->d_t = (int) td->type;
    if ((int) tg->shape[0] != E || tu->shape != tg->shape || (int) td->shape[0] != M->ff || (int) td->shape[1] != E ||
        (int) td->shape[2] != M->ne || M->ne != g.n_expert) {
        delete M;
        err = "q4x mtp: the block's expert shapes disagree with the model";
        return false;
    }
    if (!gf::moe_supported(M->gu_t) || !gf::moe_supported(M->d_t) || !gf::moe_gate_up_pair_supported(M->gu_t, M->up_t)) {
        delete M;
        err = std::string("q4x mtp: the block's experts are ") + tg->type_name() + " / " + td->type_name() +
              ", which the expert kernels do not serve";
        return false;
    }
    {   // the shared expert's width
        const strata::GgufFile* f = nullptr;
        const strata::TensorInfo* ts = find(P + "ffn_gate_shexp.weight", &f);
        M->ffs = (int) (ts->elements() / ts->shape[0]);
    }
    const size_t gu_row = strata::qt::row_size((strata::qt::Type) M->gu_t, E),
                 up_row = strata::qt::row_size((strata::qt::Type) M->up_t, E),
                 d_row = strata::qt::row_size((strata::qt::Type) M->d_t, M->ff);
    const size_t gu_b = gu_row * (size_t) M->ff, up_b = up_row * (size_t) M->ff, dn_b = d_row * (size_t) E;
    M->down_off = gu_b + up_b;
    M->stride = glmfast::expert_stride(gu_b + up_b + dn_b, M->gu_t, M->d_t, M->ff, M->up_t);
    // ---- upload: the dense tensors in one arena
    if (!dalloc(&M->dense, dense_b)) return fail("q4x mtp: the block's dense weights do not fit");
    {
        size_t at = 0;
        std::vector<float> f32;
        for (size_t i = 0; i < up.size(); ++i) {
            const strata::TensorInfo* t = up[i].second;
            const int64_t in = (int64_t) t->shape[0], out = (int64_t) (t->elements() / t->shape[0]);
            const uint8_t* src = upf[i]->tensor_data(*t);
            uint8_t* dst = (uint8_t*) M->dense + at;
            Q4xDrafter::W w;
            size_t b;
            if ((int) t->type == 1 || (out == 1 && (int) t->type != 0 && (int) t->type != gf::kTypeBF16)) {   // widened
                f32.resize((size_t) t->elements());
                strata::qt::traits((strata::qt::Type) t->type)->to_float(src, f32.data(), (int64_t) t->elements());
                b = f32.size() * 4;
                cudaMemcpy(dst, f32.data(), b, cudaMemcpyHostToDevice);
                w.type = 0;
            } else {
                b = strata::qt::row_size((strata::qt::Type) t->type, in) * (size_t) out;
                cudaMemcpy(dst, src, b, cudaMemcpyHostToDevice);
                w.type = (int) t->type;
            }
            w.p = dst;
            w.n_in = (int) in;
            w.n_out = (int) out;
            const std::string& key = up[i].first;
            if (key.size() > 18 && key.compare(key.size() - 18, 18, "down_inject.weight") == 0) {   // [down | inject]
                const std::string b0 = key.substr(0, key.size() - 18);
                Q4xDrafter::W dn = w, ij = w;
                dn.n_out = LR;
                ij.n_out = g.hc;
                ij.p = dst + strata::qt::row_size((strata::qt::Type) w.type, in) * (size_t) LR;
                M->w[b0 + "down.weight"] = dn;
                M->w[b0 + "inject.weight"] = ij;
            } else {
                M->w[key] = w;
            }
            at += al(b);
        }
        if (cudaGetLastError() != cudaSuccess) return fail("q4x mtp: the dense upload failed");
    }
    // ---- the experts: [gate | up | down] a blob, resident
    {
        uint8_t* ex = nullptr;
        if (!dalloc((void**) &ex, (size_t) M->ne * M->stride))
            return fail("q4x mtp: the block's " + std::to_string(M->ne) + " experts (" +
                        std::to_string(((size_t) M->ne * M->stride) >> 20) + " MB) do not fit");
        M->experts = ex;
        std::vector<uint8_t> blob(M->stride, 0);
        const uint8_t *sg = fg->tensor_data(*tg), *su = fu->tensor_data(*tu), *sd = fd->tensor_data(*td);
        for (int e = 0; e < M->ne; ++e) {
            std::memcpy(blob.data(), sg + (size_t) e * gu_b, gu_b);
            std::memcpy(blob.data() + gu_b, su + (size_t) e * up_b, up_b);
            std::memcpy(blob.data() + M->down_off, sd + (size_t) e * dn_b, dn_b);
            if (cudaMemcpy(ex + (size_t) e * M->stride, blob.data(), M->stride, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("q4x mtp: the experts' upload failed");
        }
    }
    // ---- the head: the trunk's (every token), or STRATA_Q4X_MTP_VOCAB=<int32 ids>'s rows of it (a draft can only be
    // one of them; the verify window decides every token either way)
    const WSlot& ow = ws_map_.at("output.weight");
    M->head_type = ow.type;
    M->head = (void*) (ow.type == 0 ? (const void*) ow.f32 : ow.q);
    M->nv = g.n_vocab;
    if (const char* vp = getenv("STRATA_Q4X_MTP_VOCAB"); vp != nullptr && vp[0] != '\0') {
        std::vector<uint8_t> raw;
        if (!read_all(vp, raw) || raw.size() < 4 || raw.size() % 4 != 0)
            return fail(std::string("q4x mtp: STRATA_Q4X_MTP_VOCAB: cannot read ") + vp);
        const int64_t n = (int64_t) (raw.size() / 4);
        const size_t rb = ow.type == 0 ? (size_t) E * 4 : strata::qt::row_size((strata::qt::Type) ow.type, E);
        std::vector<uint8_t> full((size_t) g.n_vocab * rb), sub((size_t) n * rb);
        cudaMemcpy(full.data(), M->head, full.size(), cudaMemcpyDeviceToHost);
        const int32_t* id = (const int32_t*) raw.data();
        for (int64_t i = 0; i < n; ++i) {
            if (id[i] < 0 || id[i] >= g.n_vocab) return fail("q4x mtp: STRATA_Q4X_MTP_VOCAB: an id outside the vocabulary");
            std::memcpy(sub.data() + (size_t) i * rb, full.data() + (size_t) id[i] * rb, rb);
        }
        void* hd = nullptr;
        if (!dalloc(&hd, sub.size()) || !dalloc((void**) &M->dvocab, raw.size()))
            return fail("q4x mtp: the head subset (VRAM?)");
        cudaMemcpy(hd, sub.data(), sub.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(M->dvocab, raw.data(), raw.size(), cudaMemcpyHostToDevice);
        M->head = hd;
        M->nv = n;
    }
    // ---- the cache and the scratch: nb rows a call
    const int ctx = (int) std::max<int64_t>(max_ctx_, 1);
    const int nb = M->nb = 64, NE = M->ne, K = M->nk, FFS = std::max(M->ffs, M->ff);
    const size_t part = q35::attn_part_floats(NH, D, ctx), q8 = 36;
    size_t bytes = 0;
    std::vector<std::pair<void**, size_t>> take;
    const auto T = [&](void** p, size_t b) { take.push_back({p, b}); bytes += al(b); };
    T((void**) &M->kc, (size_t) ctx * KV * 2);
    T((void**) &M->vc, (size_t) ctx * KV * 2);
    T((void**) &M->emb, (size_t) nb * E * 4);
    T((void**) &M->hn, (size_t) nb * HE * 4);
    T((void**) &M->R, (size_t) nb * HE * 4);
    T((void**) &M->xn, (size_t) nb * HE * 4);
    T((void**) &M->lo, (size_t) nb * LR * 4);
    T((void**) &M->gate, (size_t) nb * HE * 4);
    T((void**) &M->inj, (size_t) nb * 4 * 4);
    T((void**) &M->inj2, (size_t) nb * 4 * 4);
    T((void**) &M->x, (size_t) nb * E * 4);
    T((void**) &M->k, (size_t) nb * KV * 4);
    T((void**) &M->v, (size_t) nb * KV * 4);
    T((void**) &M->qf, (size_t) 2 * HD * 4);
    T((void**) &M->q, (size_t) HD * 4);
    T((void**) &M->ao, (size_t) HD * 4);
    T((void**) &M->bo, (size_t) E * 4);
    T((void**) &M->rl, (size_t) NE * 4);
    T((void**) &M->shg, (size_t) FFS * 4);
    T((void**) &M->shu, (size_t) FFS * 4);
    T((void**) &M->sh, (size_t) E * 4);
    T((void**) &M->g1, 64);
    T((void**) &M->y, (size_t) E * 4);
    T((void**) &M->hx, (size_t) E * 4);
    T((void**) &M->logits, (size_t) g.n_vocab * 4);
    T((void**) &M->part, part * 4);
    T((void**) &M->pend, (size_t) HE * 4);
    T(&M->xq, (size_t) nb * std::max(E, HD) / 32 * q8);
    T(&M->hq, (size_t) FFS / 32 * q8);
    T(&M->ehq, (size_t) 16 * M->ff / 32 * q8);   // (the routed experts' h, k rows)
    T((void**) &M->tok, (size_t) (nb + 8) * 4);
    T((void**) &M->cat, (size_t) nb * g.hc * 2 * E * 4);
    T(&M->catq, (size_t) nb * g.hc * 2 * E / 32 * q8);
    T(&M->xnq, (size_t) nb * HE / 32 * q8);
    T(&M->loq, (size_t) nb * LR / 32 * q8);
    T((void**) &M->plan_ptr, 16 * 8);
    T((void**) &M->plan_w, 16 * 4);
    T((void**) &M->plan_id, 16 * 4);
    T((void**) &M->cpu_flag, 16);
    T((void**) &M->cpu_part, (size_t) E * 4);
    if (!dalloc(&M->arena, bytes)) return fail("q4x mtp: its cache and buffers (" + std::to_string(bytes >> 20) + " MB) do not fit");
    cudaMemset(M->arena, 0, bytes);
    {
        uint8_t* at = (uint8_t*) M->arena;
        for (auto& t : take) {
            *t.first = at;
            at += al(t.second);
        }
    }
    if (cudaHostAlloc((void**) &M->tok_h, (size_t) (nb + 8) * 4, cudaHostAllocDefault) != cudaSuccess) {
        M->tok_h = nullptr;
        return fail("q4x mtp: the token staging did not allocate");
    }
    if (F->q35_mt_tok == nullptr) {
        if (cudaMalloc((void**) &F->q35_mt_tok, 64) != cudaSuccess ||
            cudaHostAlloc((void**) &F->q35_mt_conf_h, 256, cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &F->q35_mt_conf_d, F->q35_mt_conf_h, 0) != cudaSuccess)
            return fail("q4x mtp: the chain's outputs did not allocate");
    }
    if (const char* dp = getenv("STRATA_Q4X_MTP_DUMP"); dp != nullptr && dp[0] != '\0') {
        M->dump_rows = std::fopen((std::string(dp) + ".rows").c_str(), "wb");
        M->dump_steps = std::fopen((std::string(dp) + ".steps").c_str(), "wb");
    }
    q4d_ = M;
    F->q35_pend_h = M->pend;
    std::fprintf(stderr, "q4x mtp: CUDA%d the MTP block %s from %s (%.0f MB: dense %.0f, %d experts %s/%s %.0f; head over "
                         "%lld tokens%s)\n", dev_, P.c_str(), where.c_str(), (double) M->vram / 1048576.0,
                 (double) dense_b / 1048576.0, M->ne, strata::qt::type_name((strata::qt::Type) M->gu_t),
                 strata::qt::type_name((strata::qt::Type) M->d_t), (double) ((size_t) M->ne * M->stride) / 1048576.0,
                 (long long) M->nv, M->eh_swap ? "; eh [h | e]" : "");
    return true;
}

// the block over n rows (Q4xDrafter::gguf): as q4x_mtp_forward, from the GGUF's tensors
bool Glm5Model::q4x_mtp_forward_gguf(int64_t p0, int n, const float* Rin, size_t r_stride, const int* tok, bool full,
                                     float* conf_out, int* tok_out, std::string& err) {
    auto* M = (Q4xDrafter*) q4d_;
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const int E = g.n_embd, HC = g.hc, HE = HC * E, LR = g.hc_lr, D = g.head_dim, NH = g.n_head, HD = NH * D,
              NKV = g.attn_head_kv, KV = NKV * D, K = M->nk, FF = M->ff;
    const float eps = g.norm_eps;
    if (n < 1 || n > M->nb || (full && n != 1)) {
        err = "q4x mtp: " + std::to_string(n) + " rows";
        return false;
    }
    const auto& W = M->w;
    const auto wt = [&](const char* name) -> const Q4xDrafter::W& { return W.at(name); };
    const auto f32 = [&](const char* name) { return (const float*) W.at(name).p; };
    const auto job = [&](const Q4xDrafter::W& t, const void* xq, const float* xf, float* y) {
        gf::MvJob j{};
        j.w = t.p;
        j.xq = t.type != 0 && t.type != gf::kTypeBF16 ? xq : nullptr;
        j.xf = xf;
        j.y = y;
        j.type = t.type;
        j.n_in = t.n_in;
        j.n_out = t.n_out;
        return j;
    };
    // nc columns of the jobs: one mvn launch when every type has the batched kernel, else a mv a column
    const auto mvx = [&](gf::MvJob* j, int nj, int nc) -> bool {
        if (nc == 1) return gf::mv(j, nj, s);
        bool all = true;
        for (int i = 0; i < nj; ++i) all = all && gf::mvn_supported(j[i].type);
        if (all) return gf::mvn(j, nj, nc, s);
        for (int c = 0; c < nc; ++c) {
            gf::MvJob jc[gf::kMaxMvJobs];
            for (int i = 0; i < nj; ++i) {
                jc[i] = j[i];
                if (jc[i].xq) jc[i].xq = (const uint8_t*) j[i].xq + (size_t) c * (j[i].n_in / 32) * 36;
                if (jc[i].xf) jc[i].xf = j[i].xf + (size_t) c * j[i].n_in;
                jc[i].y = j[i].y + (size_t) c * j[i].n_out;
            }
            if (!gf::mv(jc, nj, s)) return false;
        }
        return true;
    };
    // a hyper-connection over n rows: R += out . 2 sigmoid(inj_prev / hc) (out given), xn = the grouped norm, inj_out
    // = inject . xn (given), lo = silu(down . xn / hc), gate = up . lo, xo = mean_c xn sigmoid(gate) (and its q8_1)
    const auto mix = [&](const std::string& pfx, bool inject, const float* out, const float* inj_prev, float* inj_out,
                         float* xo, void* xoq) {
        q35::hc4_combine_norm(M->R, out, inj_prev, HC, f32((pfx + "norm.weight").c_str()), eps, E, HC, n, M->xn, s, M->xnq);
        gf::MvJob j[2];
        j[0] = job(wt((pfx + "down.weight").c_str()), M->xnq, M->xn, M->lo);
        if (inject) j[1] = job(wt((pfx + "inject.weight").c_str()), M->xnq, M->xn, inj_out);
        if (!mvx(j, inject ? 2 : 1, n)) return false;
        q35::silu_scale(M->lo, n * LR, 1.0f / (float) HC, s, M->loq);
        gf::MvJob u = job(wt((pfx + "up.weight").c_str()), M->loq, M->lo, M->gate);
        if (!mvx(&u, 1, n)) return false;
        q35::hc4_mix(M->xn, M->gate, E, HC, n, xo, s, xoq);
        return true;
    };
    // ---- R = eh_proj([enorm(e) | hnorm(h)_c]) a stream (the rows' next tokens' embeddings, the residual rows)
    if (!gf::embed_rows_q(F->emb_tab_d ? pack_emb_type_ : 8 /* Q8_0 */, F->emb_tab_d ? F->emb_tab_d : F->emb_q8_d, tok, n,
                          E, M->emb, s)) {
        err = "q4x mtp: the embedding rows";
        return false;
    }
    const size_t rs = r_stride ? r_stride : (size_t) HE;
    if (M->dump_rows != nullptr && !full) {   // (debug: p0, n, the rows' tokens and residuals)
        std::vector<int32_t> tk((size_t) n);
        std::vector<float> rr((size_t) n * HE);
        cudaMemcpyAsync(tk.data(), tok, (size_t) n * 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpy2DAsync(rr.data(), (size_t) HE * 4, Rin, rs * 4, (size_t) HE * 4, (size_t) n, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        const int64_t hdr[2] = {p0, n};
        std::fwrite(hdr, 8, 2, M->dump_rows);
        std::fwrite(tk.data(), 4, tk.size(), M->dump_rows);
        std::fwrite(rr.data(), 4, rr.size(), M->dump_rows);
        std::fflush(M->dump_rows);
    }
    if (M->dump_steps != nullptr && full) {
        int32_t tk = 0;
        std::vector<float> rr((size_t) HE);
        cudaMemcpyAsync(&tk, tok, 4, cudaMemcpyDeviceToHost, s);
        cudaMemcpyAsync(rr.data(), Rin, (size_t) HE * 4, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        const int64_t hdr[2] = {p0, (int64_t) tk};
        std::fwrite(hdr, 8, 2, M->dump_steps);
        std::fwrite(rr.data(), 4, rr.size(), M->dump_steps);
    }
    strata::kernels::rms_norm_weighted(M->emb, f32("nextn.enorm.weight"), n, E, eps, (void*) s);
    cudaMemcpy2DAsync(M->hn, (size_t) HE * 4, Rin, rs * 4, (size_t) HE * 4, (size_t) n, cudaMemcpyDeviceToDevice, s);
    strata::kernels::rms_norm_weighted(M->hn, f32("nextn.hnorm.weight"), n, HE, eps, (void*) s);
    {
        const size_t row = (size_t) 2 * E * 4, pitch = (size_t) HC * 2 * E * 4;
        const size_t eo = M->eh_swap ? (size_t) E : 0, ho = M->eh_swap ? 0 : (size_t) E;
        for (int c = 0; c < HC; ++c) {
            float* dst = M->cat + (size_t) c * 2 * E;
            cudaMemcpy2DAsync(dst + eo, pitch, M->emb, (size_t) E * 4, (size_t) E * 4, (size_t) n, cudaMemcpyDeviceToDevice, s);
            cudaMemcpy2DAsync(dst + ho, pitch, M->hn + (size_t) c * E, (size_t) HE * 4, (size_t) E * 4, (size_t) n,
                              cudaMemcpyDeviceToDevice, s);
        }
        (void) row;
    }
    gf::quantize_q8_1(M->cat, M->catq, n * HC * 2 * E, s);
    {
        gf::MvJob eh = job(wt("nextn.eh_proj.weight"), M->catq, M->cat, M->R);
        if (!mvx(&eh, 1, n * HC)) { err = "q4x mtp: eh_proj"; return false; }
    }
    // ---- the attention: k / v into the cache (all rows); a draft step: q and every cell up to its own
    if (!mix("hc_attn_", true, nullptr, nullptr, M->inj, M->x, M->xq)) { err = "q4x mtp: the attention mix"; return false; }
    gf::MvJob kv[3];
    kv[0] = job(wt("attn_k.weight"), M->xq, M->x, M->k);
    kv[1] = job(wt("attn_v.weight"), M->xq, M->x, M->v);
    if (!full) {
        if (!mvx(kv, 2, n)) { err = "q4x mtp: k / v"; return false; }
        q35::attn_kv_rows(M->k, M->v, f32("attn_k_norm.weight"), eps, NKV, D, g.n_rot, g.rope_base, p0, n, M->kc, M->vc, s);
        return true;
    }
    kv[2] = job(wt("attn_q.weight"), M->xq, M->x, M->qf);
    if (!gf::mv(kv, 3, s)) { err = "q4x mtp: q / k / v"; return false; }
    q35::attn_prep(M->qf, M->k, M->v, f32("attn_q_norm.weight"), f32("attn_k_norm.weight"), eps, NH, NKV, D, g.n_rot,
                   g.rope_base, (int) p0, M->kc, M->vc, M->q, s);
    q35::attn_decode(M->q, M->kc, M->vc, NH, NKV, D, (int) (p0 + 1), 1.0f / std::sqrt((float) D), M->part, M->ao, s);
    q35::attn_gate(M->ao, M->qf, NH, D, s);
    gf::quantize_q8_1(M->ao, M->xq, HD, s);
    {
        gf::MvJob o = job(wt("attn_output.weight"), M->xq, M->ao, M->bo);
        if (!gf::mv(&o, 1, s)) { err = "q4x mtp: attn_output"; return false; }
    }
    // ---- the MoE: the route, the resident experts, the shared expert (its sigmoid gate), the sum
    if (!mix("hc_ffn_", true, M->bo, M->inj, M->inj2, M->x, M->xq)) { err = "q4x mtp: the MLP mix"; return false; }
    {
        gf::MvJob rj[4];
        rj[0] = job(wt("ffn_gate_inp.weight"), nullptr, M->x, M->rl);
        rj[1] = job(wt("ffn_gate_inp_shexp.weight"), nullptr, M->x, M->g1);
        rj[2] = job(wt("ffn_gate_shexp.weight"), M->xq, M->x, M->shg);
        rj[3] = job(wt("ffn_up_shexp.weight"), M->xq, M->x, M->shu);
        if (!gf::mv(rj, 4, s)) { err = "q4x mtp: the router / shared expert"; return false; }
    }
    q4m_route_kernel<<<1, 32, 0, s>>>(M->rl, M->ne, K, (unsigned long long) M->experts, (unsigned long long) M->stride,
                                      M->plan_ptr, M->plan_w, M->plan_id);
    gf::MoeDev md{};
    md.plan_ptr = M->plan_ptr;
    md.plan_w = M->plan_w;
    md.plan_id = M->plan_id;
    md.cpu_flag = M->cpu_flag;
    md.cpu_part = M->cpu_part;
    gf::moe_gate_up(M->gu_t, md, K, E, FF, INFINITY, M->xq, M->ehq, nullptr, 0, nullptr, 0, nullptr, s, M->up_t);
    gf::swiglu_q8(M->shg, M->shu, INFINITY, M->ffs, M->hq, s);
    {
        gf::MvJob sd = job(wt("ffn_down_shexp.weight"), M->hq, nullptr, M->sh);
        if (sd.xq == nullptr) { err = "q4x mtp: a float shared down (not supported)"; return false; }
        if (!gf::mv(&sd, 1, s)) { err = "q4x mtp: the shared expert's down"; return false; }
    }
    q35::scale_sigmoid(M->sh, E, M->g1, s);
    gf::moe_down(M->d_t, md, K, E, FF, M->down_off, M->ehq, M->sh, M->y, s);
    // ---- the final mixer (the MoE combined first: M->R is then the chain's next residual) and the trunk's head
    if (!mix("nextn.hc_head_", false, M->y, M->inj2, nullptr, M->hx, M->xq)) { err = "q4x mtp: the final mixer"; return false; }
    gf::MvJob h{};
    h.w = M->head;
    h.xq = M->xq;
    h.xf = M->hx;
    h.y = M->logits;
    h.type = M->head_type;
    h.n_in = E;
    const int nv = (int) (M->nv_step > 0 ? M->nv_step : M->nv);
    h.n_out = nv;
    if (!gf::mv(&h, 1, s)) { err = "q4x mtp: the head"; return false; }
    q35::argmax_top_prob(M->logits, nv, tok_out, conf_out, s);
    if (M->dvocab != nullptr) strata::kernels::map_ids(tok_out, M->dvocab, 1, (void*) s);
    if (M->dump_steps != nullptr) {   // (debug: the step's logits after its header and residual)
        std::vector<float> lg((size_t) nv);
        cudaMemcpyAsync(lg.data(), M->logits, lg.size() * 4, cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        std::fwrite(lg.data(), 4, lg.size(), M->dump_steps);
        std::fflush(M->dump_steps);
    }
    return true;
}

}  // namespace strata::core
