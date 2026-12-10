// topk_score.h - the correctness yardstick against ~/abyss-bench/ref/*.top20, shared by the Metal engine's score
// mode and tools/llama_score.cpp (llama.cpp's own numbers, measured the same way).
//
// Reference file (Abyss STRATA_GLM_SCORE_TOPK): int32 k, then per scored position k int32 token ids (best first,
// ties to the smaller id) and their k float32 log-probs.  Per row:
//   top-1 hit  : the reference's first id == this engine's argmax (ties to the smaller id)
//   KL         : sum_j p_j (lr_j - lt[id_j]) + r_ref (log r_ref - log r_this), where r = 1 - sum of the k probs
//                (the vocabulary outside the reference's top k as one bucket) - the CUDA engine's formula
//                (src/program/generate.cpp, STRATA_GLM_SCORE_TOPK).
// The scorer also writes this engine's own top-k rows in the same format (for run-to-run md5 checks).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace abyss {

inline std::vector<int32_t> read_ids(const std::string& path) {
    std::vector<int32_t> v;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return v;
    std::string s;
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
    std::fclose(f);
    long cur = -1;
    for (char c : s) {
        if (c >= '0' && c <= '9') cur = (cur < 0 ? 0 : cur * 10) + (c - '0');
        else if (cur >= 0) { v.push_back((int32_t) cur); cur = -1; }
    }
    if (cur >= 0) v.push_back((int32_t) cur);
    return v;
}

struct TopkScore {
    std::FILE* ref = nullptr;   // the reference rows (may be null: only dump)
    std::FILE* out = nullptr;   // this engine's own rows (may be null)
    int32_t k = 20;
    size_t n = 0, hits = 0, nll_n = 0;
    double kl = 0.0, kl_max = 0.0, nll = 0.0;
    std::vector<double> kls;    // per row, for percentiles
    std::vector<char> hitv;     // per row: the top-1 hit
    std::vector<int32_t> rid;
    std::vector<float> rlp;
    std::vector<double> ls;

    bool open(const char* ref_path, const char* out_path, std::string& err) {
        if (ref_path && *ref_path) {
            ref = std::fopen(ref_path, "rb");
            if (!ref || std::fread(&k, 4, 1, ref) != 1 || k <= 0 || k > 1024) { err = "cannot read the reference"; return false; }
        }
        if (out_path && *out_path) {
            out = std::fopen(out_path, "wb");
            if (!out) { err = "cannot write the top-k output"; return false; }
            std::fwrite(&k, 4, 1, out);
        }
        rid.resize((size_t) k);
        rlp.resize((size_t) k);
        return true;
    }

    // one scored position: logits over the vocabulary, the token that actually follows (or -1)
    void row(const float* lg, size_t nv, int32_t next) {
        ls.resize(nv);
        size_t am = 0;
        for (size_t v = 1; v < nv; ++v)
            if (lg[v] > lg[am]) am = v;
        double se = 0.0;
        for (size_t v = 0; v < nv; ++v) se += std::exp((double) lg[v] - (double) lg[am]);
        const double lse = (double) lg[am] + std::log(se);
        for (size_t v = 0; v < nv; ++v) ls[v] = (double) lg[v] - lse;
        if (next >= 0 && (size_t) next < nv) { nll -= ls[(size_t) next]; ++nll_n; }
        if (out) {   // own top k: best first, ties to the smaller id
            std::vector<int32_t> idx((size_t) nv);
            for (size_t v = 0; v < nv; ++v) idx[v] = (int32_t) v;
            const auto cmp = [&](int32_t a, int32_t b) { return lg[a] != lg[b] ? lg[a] > lg[b] : a < b; };
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), cmp);
            std::vector<float> lp((size_t) k);
            for (int32_t j = 0; j < k; ++j) lp[(size_t) j] = (float) ls[(size_t) idx[(size_t) j]];
            std::fwrite(idx.data(), 4, (size_t) k, out);
            std::fwrite(lp.data(), 4, (size_t) k, out);
        }
        if (ref && std::fread(rid.data(), 4, (size_t) k, ref) == (size_t) k &&
            std::fread(rlp.data(), 4, (size_t) k, ref) == (size_t) k) {
            double kk = 0.0, pr = 0.0, pt = 0.0;
            for (int32_t j = 0; j < k; ++j) {
                const double p = std::exp((double) rlp[(size_t) j]);
                const double t = ls[(size_t) rid[(size_t) j]];
                kk += p * ((double) rlp[(size_t) j] - t);
                pr += p;
                pt += std::exp(t);
            }
            const double rr = std::max(1.0 - pr, 1e-12), rt = std::max(1.0 - pt, 1e-12);
            if (pr < 1.0) kk += rr * (std::log(rr) - std::log(rt));
            kl += kk;
            kl_max = std::max(kl_max, kk);
            kls.push_back(kk);
            hits += (size_t) rid[0] == am;
            hitv.push_back((size_t) rid[0] == am);
            ++n;
        }
    }

    std::string summary() const {
        char b[512];
        std::vector<double> s = kls;
        std::sort(s.begin(), s.end());
        const double p50 = s.empty() ? 0 : s[s.size() / 2], p99 = s.empty() ? 0 : s[std::min(s.size() - 1, s.size() * 99 / 100)];
        std::snprintf(b, sizeof b, "SCORE rows %zu top1 %zu/%zu (%.2f%%) KL mean %.6f p50 %.6f p99 %.5f max %.4f nll %.5f",
                      n, hits, n, 100.0 * (double) hits / (double) std::max<size_t>(1, n), kl / (double) std::max<size_t>(1, n),
                      p50, p99, kl_max, nll / (double) std::max<size_t>(1, nll_n));
        return b;
    }

    // per row "index kl hit" (the position-split KL, STAGE1 GDN rebuild)
    bool write_rows(const char* path) const {
        std::FILE* f = std::fopen(path, "w");
        if (!f) return false;
        for (size_t i = 0; i < kls.size(); ++i) std::fprintf(f, "%zu %.9g %d\n", i, kls[i], (int) hitv[i]);
        return std::fclose(f) == 0;
    }

    void close() {
        if (ref) std::fclose(ref);
        if (out) std::fclose(out);
        ref = out = nullptr;
    }
};

}  // namespace abyss
