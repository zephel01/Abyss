// metal/host/sampling.cpp - see sampling.hpp.  Every rule here is the CUDA sampler's (src/kernels/cuda/sampler.cu);
// the comments name the CUDA line of thought where the reason is not obvious.
#include "sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <vector>

namespace abyss::host {
namespace {

inline uint32_t umulhi(uint32_t a, uint32_t b) { return (uint32_t) (((uint64_t) a * (uint64_t) b) >> 32); }

// the penalised logit: the repeat penalty MULTIPLIES non-positive logits and DIVIDES positive ones; presence is
// a boolean of the count (llama_sampler_penalties_apply, as transcribed in sampler.cu)
inline float apply_penalties(float logit, int count, const SamplingParams& p) {
    if (count <= 0) return logit;
    if (logit <= 0.0f) logit *= p.penalty_repeat;
    else               logit /= p.penalty_repeat;
    logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
    return logit;
}

// a score's ordered bits: larger float -> larger unsigned; NaN below everything; -0 ties with +0
inline uint32_t ordered(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// occurrence counts of the history window (its tail, at most penalty_last_n and kPenaltyWindowCap): a membership
// bitmap over the vocabulary for the O(1) test (as the CUDA kernels do), and the count only for the hits
struct Counts {
    std::vector<uint64_t> bits;
    const int32_t* w = nullptr;
    int n = 0;
    int get(int32_t v) const {
        if (n == 0 || !((bits[(size_t) v >> 6] >> (v & 63)) & 1u)) return 0;
        int c = 0;
        for (int i = 0; i < n; ++i) c += w[i] == v;
        return c;
    }
};

Counts window_counts(const SamplingParams& p, const int32_t* hist, int n_hist, int n_vocab) {
    Counts c;
    int hlen = std::min(std::max(p.penalty_last_n, 0), kPenaltyWindowCap);
    if (hist == nullptr || n_hist <= 0 || hlen <= 0) return c;
    hlen = std::min(hlen, n_hist);
    c.w = hist + (n_hist - hlen);
    c.n = hlen;
    c.bits.assign(((size_t) n_vocab + 63) / 64, 0ull);
    for (int i = 0; i < hlen; ++i)
        if (c.w[i] >= 0 && c.w[i] < n_vocab) c.bits[(size_t) c.w[i] >> 6] |= 1ull << (c.w[i] & 63);
    return c;
}

int32_t pick_greedy(const float* l, int n_vocab, const SamplingParams& p, const Counts& w) {
    // serial scan, `s > bv` from -inf: the lowest id wins a tie; all -inf / NaN answers 0 (sampler_greedy_kernel)
    float bv = -INFINITY;
    int best = n_vocab;
    for (int v = 0; v < n_vocab; ++v) {
        const float s = apply_penalties(l[v], w.get(v), p);
        if (s > bv) { bv = s; best = v; }
    }
    return best < n_vocab ? best : 0;
}

}  // namespace

bool is_greedy(const SamplingParams& p) { return !(p.temperature > 0.0f); }

float philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (int i = 0; i < 10; ++i) {
        const uint32_t hi0 = umulhi(0x9E3779B9u, c0), hi1 = umulhi(0xBB67AE85u, c2);
        const uint32_t lo0 = 0x9E3779B9u * c0, lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ (uint32_t) i, n1 = lo1, n2 = hi0 ^ c3 ^ 0u, n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

int32_t sample(const float* l, int n_vocab, const SamplingParams& p, uint64_t pos, const int32_t* hist,
               int n_hist) {
    if (n_vocab <= 0) return 0;
    const Counts w = window_counts(p, hist, n_hist, n_vocab);
    if (is_greedy(p)) return pick_greedy(l, n_vocab, p, w);

    const float inv_t = 1.0f / p.temperature;
    int k = (p.top_k > 0 && p.top_k < kTopKMax) ? p.top_k : kTopKMax;
    if (k > n_vocab) k = n_vocab;

    // ---- top_k: the k largest by the composite key (ordered score desc, id asc) - a bounded insertion list,
    // since k <= 64.  `worst` is the key of the list's last entry once it is full.
    struct Cand { uint32_t u; int32_t id; float s; };
    auto better = [](const Cand& a, const Cand& b) { return a.u > b.u || (a.u == b.u && a.id < b.id); };
    Cand sel[kTopKMax];
    int n = 0;
    for (int v = 0; v < n_vocab; ++v) {
        const float s = apply_penalties(l[v], w.get(v), p);
        const Cand c{ordered(s), v, s};
        if (n == k && !better(c, sel[k - 1])) continue;
        int at = n < k ? n++ : k - 1;
        while (at > 0 && better(c, sel[at - 1])) { sel[at] = sel[at - 1]; --at; }
        sel[at] = c;
    }

    // ---- top_p over the shortlist, double arithmetic (sampler_kernel's serial chain, instruction for instruction)
    int n_keep = k;
    float mx = sel[0].s;
    for (int i = 1; i < k; ++i) mx = std::fmax(mx, sel[i].s);
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) sel[i].s - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) sel[i].s - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    // ---- min_p: the prefix with logit >= head + log(min_p) (the head always survives)
    const float min_p = std::clamp(p.min_p, 0.0f, 1.0f);
    if (min_p > 0.0f) {
        const float thresh = sel[0].s + std::log(min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel[i].s < thresh) { n_keep = i; break; }
    }
    // ---- temperature, then one Philox draw
    auto scaled = [&](int i) { return sel[i].s * inv_t; };
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, scaled(i));
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += std::exp((double) scaled(i) - (double) smx);
    const float u = philox_uniform(p.seed, pos);
    double cum = 0.0;
    int32_t pick = sel[n_keep - 1].id;
    for (int i = 0; i < n_keep; ++i) {
        cum += std::exp((double) scaled(i) - (double) smx) / sum;
        if ((double) u < cum) { pick = sel[i].id; break; }
    }
    return pick;
}

int verify_chain(const float* const* col_logits, int n_cols, int n_vocab, const int32_t* drafts, int n_drafts,
                 const SamplingParams& p, uint64_t pos0, const int32_t* hist, int n_hist, int32_t* out) {
    if (n_cols <= 0) return 0;
    if (n_drafts < 0) n_drafts = 0;
    if (hist == nullptr || n_hist < 0) n_hist = 0;
    if (n_drafts > n_cols - 1) n_drafts = n_cols - 1;
    // row i's history: hist followed by drafts[0..i) (only the penalty window's tail is read)
    std::vector<int32_t> h;
    const bool pen = p.penalty_last_n > 0;
    if (pen) {
        const int keep = std::min(n_hist, std::min(p.penalty_last_n, kPenaltyWindowCap));
        h.assign(hist + (n_hist - keep), hist + n_hist);
    }
    int n_out = 0;
    for (int i = 0; i <= n_drafts; ++i) {
        const int32_t t = sample(col_logits[i], n_vocab, p, pos0 + (uint64_t) i, pen ? h.data() : nullptr,
                                 pen ? (int) h.size() : 0);
        out[n_out++] = t;
        if (i == n_drafts || t != drafts[i]) break;
        if (pen) h.push_back(t);
    }
    return n_out;
}

SamplingParams parse_keys(const std::string& line, bool* seed_given) {
    SamplingParams p;
    bool seeded = false;
    std::istringstream ss(line);
    std::string tok;
    bool in_keys = false;
    while (ss >> tok) {
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            if (in_keys) break;   // the ids (or GENI's file): the keys are over
            continue;             // GEN, max_new
        }
        in_keys = true;
        const std::string key = tok.substr(0, eq);
        const char* v = tok.c_str() + eq + 1;
        const float fv = std::strtof(v, nullptr);
        if (key == "temperature") p.temperature = fv;
        else if (key == "top_p") p.top_p = fv;
        else if (key == "top_k") p.top_k = std::atoi(v);
        else if (key == "min_p") p.min_p = fv;
        else if (key == "penalty_last_n") p.penalty_last_n = std::atoi(v);
        else if (key == "penalty_repeat") p.penalty_repeat = fv;
        else if (key == "penalty_freq") p.penalty_freq = fv;
        else if (key == "penalty_present") p.penalty_present = fv;
        else if (key == "seed") p.seed = std::strtoull(v, nullptr, 10);
    }
    p.min_p = std::clamp(p.min_p, 0.0f, 1.0f);
    p.penalty_last_n = std::max(p.penalty_last_n, 0);
    seeded = p.seed != 0;
    if (seed_given) *seed_given = seeded;
    return p;
}

uint64_t request_seed(uint64_t& count, uint64_t now) {
    auto mix = [](uint64_t z) {
        z += 0x9E3779B97F4A7C15ull;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    };
    const uint64_t s = mix(now ^ mix(++count));
    return s != 0 ? s : 1;
}

}  // namespace abyss::host
