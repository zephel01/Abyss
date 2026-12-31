// src/core/ling_csa.cu - inclusionAI Ling-3.3-flash's MLA layers (GGUF arch bailingmoe3 with attention.indexer.*): the
// layers ling_fast_path.cu runs for Ling-3.2, with q through a LoRA and the CSA indexer (the model's BailingCSAIndexer):
//   ql = rms(q_a x) * q_a_norm; q = q_b ql [heads][128 nope | 64 rope]; the kv latent, k_b / v_b and the head gates as
//               Ling-3.2's
//   indexer     k = ik x, g = gate x a position; a pool of 4 positions' key = LayerNorm(sum_m softmax_m(g_m + ape_m) k_m)
//               roped at the pool's first position; iq = iq_b ql [32][128], its first 64 dims roped; score(pool) =
//               sum_h relu(iq_h . key) * (iproj x)_h
//   attention   with more than top_k / 4 complete pools: the positions of the best top_k / 4 and of the unfinished pool;
//               else every position
// The pooled keys are the layer's V cache (128 FP16 a 4 positions: elastic with the KV rows, and in the conversation
// slots); the raw rows of the last positions a ring (csa_ring), in the snapshots.  The pools' scores, the top k and the
// tensor-core attention are giga_fast's.
#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/giga_fast.hpp"
#include "strata/kernels/glm_batch.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/ling_fast.hpp"
#include "strata/kernels/raon_fast.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

namespace gb = strata::kernels::glmb;
namespace gf = strata::kernels::glmf;
namespace gk = strata::kernels::giga;
namespace lk = strata::kernels::ling;
namespace rk = strata::kernels::raon;

namespace {
constexpr int kHeads = 64;                              // the heads giga's score kernels read (the model's 32, then zeros)
constexpr size_t kScoreFloats = (size_t) 16 << 20;      // the prompt's score rows: 64 MB, or one row of the longest context

size_t al4(size_t floats) { return (floats + 63u) & ~(size_t) 63u; }

// one token's scratch, in floats: q_a's output, its norm and the norm's q8_1, the raw key and gate, the head weights, the
// indexer's query, the pools' scores, the chosen pools and positions, their gathered cache rows
struct TokCarve {
    size_t qa, qan, qanq, kraw, graw, iw, iq, score, sel, cells, comp, rings, total;
};
TokCarve tok_carve(const Glm5Geometry& g, int64_t ctx, int n_layers) {
    TokCarve c{};
    size_t at = 0;
    const auto take = [&](size_t f) { const size_t o = at; at += al4(f); return o; };
    const size_t cells = (size_t) g.idx_top_k + (size_t) g.idx_kpool;
    c.qa = take((size_t) g.q_lora);
    c.qan = take((size_t) g.q_lora);
    c.qanq = take((size_t) g.q_lora / 32 * 9);   // (36-byte blocks = 9 floats)
    c.kraw = take(lk::kIdx);
    c.graw = take(lk::kIdx);
    c.iw = take(kHeads);
    c.iq = take((size_t) kHeads * lk::kIdx);
    c.score = take((size_t) (ctx / g.idx_kpool + 1));
    c.sel = take((size_t) (g.idx_top_k / g.idx_kpool));
    c.cells = take(cells);
    c.comp = take(cells * lk::kRow / 2);
    c.rings = take(lk::kCsaRingFloats * (size_t) n_layers);
    c.total = at;
    return c;
}

struct Carve {
    uint8_t* base = nullptr;
    size_t off = 0;
    template <class Tp>
    Tp* take(size_t n) {
        Tp* p = base ? (Tp*) (base + off) : nullptr;
        off += (n * sizeof(Tp) + 255u) & ~(size_t) 255u;
        return p;
    }
};
struct Bufs {
    float *qa, *kv, *q, *qabs, *ctx, *o, *gate, *kraw, *graw, *iw, *iq;
    uint16_t *qa16, *o16;
    int *sel, *cells, *cnt;
};
Bufs carve(Carve& c, size_t T, const Glm5Geometry& g) {
    Bufs b{};
    const size_t H = (size_t) g.n_head, QL = (size_t) g.q_lora;
    b.qa = c.take<float>(T * QL);
    b.qa16 = c.take<uint16_t>(T * QL);
    b.kv = c.take<float>(T * lk::kRow);
    b.q = c.take<float>(T * H * lk::kQHead);
    b.qabs = c.take<float>(T * H * lk::kLat);
    b.o = b.qabs;   // (q_abs is read by the attention alone; the v_b product writes the heads there)
    b.ctx = c.take<float>(T * H * lk::kLat);
    b.o16 = c.take<uint16_t>(T * H * lk::kV);
    b.gate = c.take<float>(T * H);
    b.kraw = c.take<float>(T * lk::kIdx);
    b.graw = c.take<float>(T * lk::kIdx);
    b.iw = c.take<float>(T * kHeads);
    b.iq = c.take<float>(T * kHeads * lk::kIdx);
    b.sel = c.take<int>(T * (size_t) (g.idx_top_k / g.idx_kpool));
    b.cells = c.take<int>(T * (size_t) (g.idx_top_k + g.idx_kpool));
    b.cnt = c.take<int>(T);
    return b;
}

void csa_dump(cudaStream_t s, const char* name, int il, const float* dev, int64_t n) {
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

size_t ling_csa_prompt_bytes(const Glm5Geometry& g, size_t T) {
    Carve c;
    carve(c, T, g);
    return c.off;
}

bool Glm5Model::ling_csa_alloc(std::string& err) {
    const Glm5Geometry& g = g_;
    const int64_t ctx = std::max<int64_t>(max_ctx_, 1);
    const TokCarve c = tok_carve(g, ctx, l1_ - l0_);
    void* d = nullptr;
    if (cudaMalloc(&d, c.total * 4) != cudaSuccess) {
        cudaGetLastError();
        err = "ling: the indexer's scratch (" + std::to_string(c.total * 4 >> 20) + " MB) did not allocate";
        return false;
    }
    ling_owned_.push_back(d);
    cudaMemset(d, 0, c.total * 4);
    ling_csa_buf_ = (float*) d;
    int n = 0;
    for (int il = l0_; il < l1_; ++il) {
        auto& Ly = fast_->L[(size_t) il];
        if (Ly.recr) continue;
        Ly.csa_ring = ling_csa_buf_ + c.rings + (size_t) (il - l0_) * lk::kCsaRingFloats;
        ++n;
    }
    std::fprintf(stderr, "ling: CUDA%d %d layers with an indexer: every position attended up to %d, then the %d best pools "
                         "of %d (scratch %.0f MB)\n", dev_, n, g.idx_top_k + g.idx_kpool - 1, g.idx_top_k / g.idx_kpool,
                 g.idx_kpool, (double) c.total * 4 / 1048576.0);
    return true;
}

// the layer at position p: F->x / xq -> F->mixer
bool Glm5Model::fast_ling_csa(int il, int64_t p, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, H = g.n_head, HV = H * lk::kV, QL = g.q_lora, IH = g.idx_heads, K = g.idx_top_k / g.idx_kpool;
    const int64_t ctx = std::max<int64_t>(max_ctx_, 1);
    if (ling_csa_buf_ == nullptr || Ly.csa_ring == nullptr || Ly.vc == nullptr) { err = "ling: the indexer's scratch is not allocated"; return false; }
    if (p >= ctx) { err = "ling: position " + std::to_string(p) + " is past the context"; return false; }
    const TokCarve c = tok_carve(g, ctx, l1_ - l0_);
    float* buf = ling_csa_buf_;
    float *qa = buf + c.qa, *qan = buf + c.qan, *iw = buf + c.iw, *iq = buf + c.iq;
    void* qanq = (void*) (buf + c.qanq);
    const int64_t pools = (p + 1) / lk::kPool;   // (the complete ones, this position's too)
    const bool pick = pools > K;
    gf::MvJob j[6];
    j[0] = {Ly.rn_qa.q, F->xq, F->x, qa, nullptr, 1.0f, Ly.rn_qa.type, E, QL};
    j[1] = {Ly.lg_kva.q, F->xq, F->x, F->q35_k, nullptr, 1.0f, Ly.lg_kva.type, E, lk::kRow};
    j[2] = {Ly.lg_gate.q, F->xq, F->x, F->q35_v, nullptr, 1.0f, Ly.lg_gate.type, E, H};
    j[3] = {Ly.gi_ik.q, F->xq, F->x, buf + c.kraw, nullptr, 1.0f, Ly.gi_ik.type, E, lk::kIdx};
    j[4] = {Ly.csa_gate.q, F->xq, F->x, buf + c.graw, nullptr, 1.0f, Ly.csa_gate.type, E, lk::kIdx};
    j[5] = {Ly.gi_iproj.q, F->xq, F->x, iw, nullptr, 1.0f, Ly.gi_iproj.type, E, IH};
    if (!gf::mv(j, pick ? 6 : 5, s)) { err = "ling: the MLA projections"; return false; }
    gf::rms_q8(qa, nullptr, Ly.rn_qan, g.norm_eps, QL, qan, qanq, s);
    gf::MvJob qb[2];
    qb[0] = {Ly.rn_qb.q, qanq, qan, F->q35_qf, nullptr, 1.0f, Ly.rn_qb.type, QL, H * lk::kQHead};
    qb[1] = {Ly.gi_iqb.q, qanq, qan, iq, nullptr, 1.0f, Ly.gi_iqb.type, QL, IH * lk::kIdx};
    if (!gf::mv(qb, pick ? 2 : 1, s)) { err = "ling: the MLA q_b"; return false; }
    if (F->prof_on) F->mark("ling_mla_mv");
    float2* cs = (float2*) (ling_bias_ + g.n_expert);
    lk::rope_table(p, (double) g.rope_base, cs, s);
    lk::mla_prep(F->q35_qf, H, F->q35_k, Ly.lg_kvn, g.norm_eps, cs, Ly.kc + (size_t) p * lk::kRow, s,
                 g.ling_halves);
    lk::csa_keys_rows(buf + c.kraw, buf + c.graw, p, 1, Ly.csa_ring, Ly.csa_ape, Ly.gi_ikn, Ly.gi_iknb, g.ling_idx_eps,
                      (double) g.rope_base, Ly.vc, s);
    lk::mla_absorb(F->q35_qf, Ly.lg_kb, H, F->q35_q, s);
    const uint16_t* rows = Ly.kc;
    int64_t n = p + 1;
    static const bool dumps = getenv("GLM_CB_DIR") != nullptr;
    if (pick) {
        int *sel = (int*) (buf + c.sel), *cells = (int*) (buf + c.cells);
        lk::csa_q_rope_rows(iq, IH, kHeads, p, 1, (double) g.rope_base, s);
        gk::idx_score(iq, iw, Ly.vc, pools, 1.0f, buf + c.score, s);
        gk::idx_topk(buf + c.score, pools, K, sel, s);
        lk::csa_cells_rows(sel, K, p, 1, cells, (K + 1) * lk::kPool, nullptr, s);
        n = (int64_t) K * lk::kPool + (p + 1) % lk::kPool;
        gk::gather_rows(Ly.kc, cells, (int) n, (uint16_t*) (buf + c.comp), s);
        rows = (const uint16_t*) (buf + c.comp);
        if (F->prof_on) F->mark("ling_csa_pick");
        if (dumps) {
            csa_dump(s, "csa_score", il, buf + c.score, pools);
            csa_dump(s, "csa_sel", il, (const float*) sel, K);   // (int32 pools)
        }
    }
    lk::mla_attend(F->q35_q, F->q35_qf, rows, n, 1.0f / std::sqrt((float) lk::kQHead), H, ling_sc_, ling_part_, F->q35_ao, s);
    lk::mla_out(F->q35_ao, Ly.lg_vb, F->q35_v, H, F->q35_o, s);
    if (F->prof_on) F->mark("ling_mla_attend");
    gf::quantize_q8_1(F->q35_o, F->q35_aoq, HV, s);
    gf::MvJob o = {Ly.out.q, F->q35_aoq, F->q35_o, F->mixer, nullptr, 1.0f, Ly.out.type, HV, E};
    if (!gf::mv(&o, 1, s)) { err = "ling: the MLA output"; return false; }
    if (F->prof_on) F->mark("ling_mla_out");
    if (dumps) csa_dump(s, "mla_out", il, F->mixer, E);
    if (lk::launch_errors() != 0 || gk::launch_errors() != 0) { err = "ling: a kernel launch failed"; return false; }
    return true;
}

bool Glm5Model::ling_csa_prompt_ok(std::string& why) {
    const FastState* F = fast_;
    if (!gk::prompt_attn_ok()) {
        why = "the tensor-core attention / indexer scores do not run here";
        return false;
    }
    if (ling_csa_buf_ == nullptr) {
        why = "the token path's scratch is not allocated";
        return false;
    }
    const auto ck = [&](const WSlot& w, const char* nm, int il) {
        if (w.q == nullptr || !(w.type == gf::kTypeBF16 || w.type == gf::kTypeF32 ||
                                w.type == strata::kernels::fitq::kTypeFITQ ||
                                strata::kernels::dequant_bf16_supported(w.type)))
            why += "blk." + std::to_string(il) + "." + nm + " (type " + std::to_string(w.type) + ") ";
    };
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (Ly.recr) continue;
        ck(Ly.rn_qa, "attn_q_a", il);
        ck(Ly.rn_qb, "attn_q_b", il);
        ck(Ly.lg_kva, "attn_kv_a_mqa", il);
        ck(Ly.lg_gate, "attn_gate", il);
        ck(Ly.out, "attn_output", il);
        ck(Ly.gi_iqb, "indexer.attn_q_b", il);
        ck(Ly.gi_ik, "indexer.attn_k", il);
        ck(Ly.gi_iproj, "indexer.proj", il);
        ck(Ly.csa_gate, "indexer_compressor_gate", il);
    }
    return why.empty();
}

// the layer over a sub-batch's rows (row t = position p0 + t): x16 (FP16 rows of n_embd) -> mixer
bool Glm5Model::ling_csa_prompt_mixer(int il, int64_t p0, int tn, const uint16_t* x16, float* mixer, bool skip_output,
                                      const Hy4PromptIo& io, std::string& err) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const cublasHandle_t blas = (cublasHandle_t) io.blas;
    const float one = 1.0f, zero = 0.0f;
    bool blas_ok = true;
    // Y[t][N] = X16[t][Kd] . deq(W)[N][Kd]^T (tensor cores, F32 sums), the weight decoded to FP16 in slices
    const auto hgemm = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, float* Y, int ldy, int Tn) {
        if (w.type == strata::kernels::fitq::kTypeFITQ) {
            const auto* fw = (const strata::kernels::fitq::DenseWeight*) w.q;
            if (fw == nullptr || !strata::kernels::fitq::dense_run(*fw, X16, Kd, Tn, Y, ldy, 1.0f, nullptr,
                                                                    strata::kernels::fitq::Input::F16, s)) {
                std::fprintf(stderr, "ling prompt: FITQ projection failed (n %d k %d rows %d)\n", N, Kd, Tn);
                blas_ok = false;
            }
            return;
        }
        const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, io.w16_elems / Kd));
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            if (w.type == gf::kTypeBF16)
                gb::bf16_to_f16((const uint16_t*) w.q + (size_t) r0 * Kd, io.w16, (int64_t) n * Kd, s);
            else if (w.type == gf::kTypeF32)
                gb::f32_to_f16((const float*) w.q + (size_t) r0 * Kd, io.w16, (int64_t) n * Kd, s);
            else
                strata::kernels::dequant_f16(w.type, w.q, r0, n, Kd, io.w16, s);
            blas_ok = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &one, io.w16, CUDA_R_16F, Kd, X16, CUDA_R_16F,
                                   Kd, &zero, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS && blas_ok;
        }
    };
    const auto mark = [&](const char* nm) {
        if (io.mark != nullptr) io.mark(io.mark_ctx, nm, (void*) s);
    };
    if (ling_csa_prompt_bytes(g, (size_t) tn) > io.uni_bytes) {
        err = "ling: the prompt's sub-batch does not fit its scratch";
        return false;
    }
    const int E = g.n_embd, H = g.n_head, QL = g.q_lora, QD = H * lk::kQHead, HV = H * lk::kV, IH = g.idx_heads,
              K = g.idx_top_k / g.idx_kpool, IQ = kHeads * lk::kIdx, LD = (K + 1) * lk::kPool;
    Carve c{io.uni};
    Bufs B = carve(c, (size_t) tn, g);
    // rows [r_sel, tn) have more than K complete pools (the token path's pick)
    const int r_sel = (int) std::clamp<int64_t>((int64_t) (K + 1) * lk::kPool - 1 - p0, 0, (int64_t) tn), n_sel = tn - r_sel;
    hgemm(Ly.rn_qa, QL, E, x16, B.qa, QL, tn);
    hgemm(Ly.lg_kva, lk::kRow, E, x16, B.kv, lk::kRow, tn);
    hgemm(Ly.lg_gate, H, E, x16, B.gate, H, tn);
    hgemm(Ly.gi_ik, lk::kIdx, E, x16, B.kraw, lk::kIdx, tn);
    hgemm(Ly.csa_gate, lk::kIdx, E, x16, B.graw, lk::kIdx, tn);
    rk::rms_rows_any(B.qa, Ly.rn_qan, g.norm_eps, tn, QL, B.qa, B.qa16, s);
    hgemm(Ly.rn_qb, QD, QL, B.qa16, B.q, QD, tn);
    if (n_sel > 0) {
        if (IH != kHeads) {
            cudaMemsetAsync(B.iw, 0, (size_t) n_sel * kHeads * 4, s);
            cudaMemsetAsync(B.iq, 0, (size_t) n_sel * (size_t) IQ * 4, s);
        }
        hgemm(Ly.gi_iproj, IH, E, x16 + (size_t) r_sel * E, B.iw, kHeads, n_sel);
        hgemm(Ly.gi_iqb, IH * lk::kIdx, QL, B.qa16 + (size_t) r_sel * QL, B.iq, IQ, n_sel);
    }
    lk::mla_prep_rows(B.q, QD, B.kv, Ly.lg_kvn, g.norm_eps, p0, tn, (double) g.rope_base, Ly.kc, H, s, g.ling_halves);
    lk::csa_keys_rows(B.kraw, B.graw, p0, tn, Ly.csa_ring, Ly.csa_ape, Ly.gi_ikn, Ly.gi_iknb, g.ling_idx_eps,
                      (double) g.rope_base, Ly.vc, s);
    mark("ling_mla_proj");
    if (n_sel > 0) {
        const int64_t ld = (p0 + tn) / lk::kPool;   // (the last row's pools)
        if (ling_csa_psc_ == nullptr) {
            const size_t want = std::max<size_t>((size_t) (std::max<int64_t>(max_ctx_, 1) / lk::kPool + 1), kScoreFloats);
            void* d = nullptr;
            if (cudaMalloc(&d, want * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                err = "ling: the prompt's indexer scores (" + std::to_string(want * 4 >> 20) + " MB) did not allocate";
                return false;
            }
            ling_owned_.push_back(d);
            ling_csa_psc_ = (float*) d;
            ling_csa_psc_floats_ = want;
        }
        lk::csa_q_rope_rows(B.iq, IH, kHeads, p0 + r_sel, n_sel, (double) g.rope_base, s);
        const int grp = (int) std::max<int64_t>(1, std::min<int64_t>(n_sel, (int64_t) ling_csa_psc_floats_ / ld));
        for (int a = 0; a < n_sel; a += grp) {
            const int gn = std::min(grp, n_sel - a);
            const int64_t pa = p0 + r_sel + a;
            gk::idx_score_rows(B.iq + (size_t) a * IQ, B.iw + (size_t) a * kHeads, Ly.vc, pa, gn, ling_csa_psc_, ld, s, lk::kPool);
            gk::idx_topk_rows(ling_csa_psc_, ld, pa, gn, K, B.sel + (size_t) a * K, s, lk::kPool);
        }
        lk::csa_cells_rows(B.sel, K, p0 + r_sel, n_sel, B.cells, LD, B.cnt, s);
        mark("ling_csa_pick");
    }
    // q_abs = k_b . q_nope per head (one batched product), the attention, o = (v_b . ctx) * sigmoid(gate) per head
    blas_ok = cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, lk::kLat, tn, lk::kNope, &one, Ly.lg_kb, lk::kNope,
                                        (long long) lk::kLat * lk::kNope, B.q, QD, lk::kQHead, &zero, B.qabs, H * lk::kLat,
                                        lk::kLat, H) == CUBLAS_STATUS_SUCCESS && blas_ok;
    const float scale = 1.0f / std::sqrt((float) lk::kQHead);
    if (r_sel > 0) gk::mla_prompt_attn(B.qabs, B.ctx, B.q, QD, Ly.kc, p0, r_sel, H, scale, nullptr, 0, 0, s);
    if (n_sel > 0) {
        const size_t r = (size_t) r_sel;
        gk::mla_prompt_attn(B.qabs + r * H * lk::kLat, B.ctx + r * H * lk::kLat, B.q + r * QD, QD, Ly.kc, p0 + r_sel, n_sel, H,
                            scale, B.cells, LD, 0, s, B.cnt);
    }
    blas_ok = cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, lk::kV, tn, lk::kLat, &one, Ly.lg_vb, lk::kLat,
                                        (long long) lk::kV * lk::kLat, B.ctx, H * lk::kLat, lk::kLat, &zero, B.o, HV, lk::kV,
                                        H) == CUBLAS_STATUS_SUCCESS && blas_ok;
    lk::gate_rows(B.o, B.gate, H, tn, s);
    mark("ling_mla_attend");
    if (!skip_output) {
        gb::f32_to_f16(B.o, B.o16, (int64_t) tn * HV, s);
        hgemm(Ly.out, E, HV, B.o16, mixer, E, tn);
        mark("ling_mla_out");
    }
    if (!blas_ok) {
        err = "ling: a prompt GEMM failed";
        return false;
    }
    if (gk::launch_errors() != 0 || rk::launch_errors() != 0 || lk::launch_errors() != 0) {
        err = "ling: a prompt kernel launch failed";
        return false;
    }
    return true;
}

}  // namespace strata::core
