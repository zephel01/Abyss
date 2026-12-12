// metal/host/tests.cpp - abyss_host_tests: the sampler chain's tests, no GPU.  Runs on Linux and macOS.
//
//   cmake -S metal/host -B build-host && cmake --build build-host -j && ./build-host/abyss_host_tests
//
// Each check says what would be wrong if it failed.  The reference below is a slow, separate implementation
// (full sort, no early exits) of the rules in sampling.hpp, so a shared mistake has to be made twice.
#include "ple_host.hpp"
#include "sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

using namespace abyss::host;

void run_prefix_cache_tests(int& pass, int& fail);   // prefix_tests.cpp

static int g_fail = 0, g_pass = 0;
#define CHECK(cond, ...)                                                   \
    do {                                                                   \
        if (cond) ++g_pass;                                                \
        else { ++g_fail; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
               std::printf(__VA_ARGS__); std::printf("\n"); }              \
    } while (0)

namespace {

float pen(float l, int c, const SamplingParams& p) {
    if (c <= 0) return l;
    l = l <= 0.0f ? l * p.penalty_repeat : l / p.penalty_repeat;
    return l - ((float) c * p.penalty_freq + 1.0f * p.penalty_present);
}

// the reference: the kept list (ids in order) and the pick
struct Ref { std::vector<int> keep; std::vector<double> prob; int pick; };

Ref reference(const std::vector<float>& l, const SamplingParams& p, uint64_t counter, const std::vector<int32_t>& h) {
    const int nv = (int) l.size();
    std::map<int, int> cnt;
    int hl = std::min({std::max(p.penalty_last_n, 0), kPenaltyWindowCap, (int) h.size()});
    for (int i = (int) h.size() - hl; i < (int) h.size(); ++i)
        if (h[i] >= 0 && h[i] < nv) cnt[h[i]]++;
    std::vector<float> s(nv);
    for (int v = 0; v < nv; ++v) s[v] = pen(l[v], cnt.count(v) ? cnt[v] : 0, p);
    Ref r;
    if (!(p.temperature > 0.0f)) {
        int best = -1;
        for (int v = 0; v < nv; ++v)
            if (!std::isnan(s[v]) && (best < 0 ? s[v] > -INFINITY : s[v] > s[best])) best = v;
        r.pick = best < 0 ? 0 : best;
        return r;
    }
    std::vector<int> ids(nv);
    std::iota(ids.begin(), ids.end(), 0);
    auto key_gt = [&](int a, int b) {   // NaN lowest, -0 == +0, ties to the lower id
        const bool na = std::isnan(s[a]), nb = std::isnan(s[b]);
        if (na != nb) return nb;
        if (!na && s[a] != s[b]) return s[a] > s[b];
        return a < b;
    };
    std::stable_sort(ids.begin(), ids.end(), key_gt);
    int k = (p.top_k > 0 && p.top_k < kTopKMax) ? p.top_k : kTopKMax;
    k = std::min(k, nv);
    ids.resize(k);
    int keep = k;
    float mx = s[ids[0]];
    for (int i : ids) mx = std::fmax(mx, s[i]);
    if (p.top_p < 1.0f) {
        double sum = 0, cum = 0;
        for (int i : ids) sum += std::exp((double) s[i] - mx);
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) s[ids[i]] - mx) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        keep = std::max(cut, std::min(p.min_keep, k));
    }
    float mp = std::clamp(p.min_p, 0.0f, 1.0f);
    if (mp > 0.0f) {
        const float th = s[ids[0]] + std::log(mp);
        for (int i = 0; i < keep; ++i) if (s[ids[i]] < th) { keep = i; break; }
    }
    const float it = 1.0f / p.temperature;
    float smx = s[ids[0]] * it;
    for (int i = 0; i < keep; ++i) smx = std::fmax(smx, s[ids[i]] * it);
    double sum = 0;
    for (int i = 0; i < keep; ++i) sum += std::exp((double) (s[ids[i]] * it) - smx);
    const double u = philox_uniform(p.seed, counter);
    double cum = 0;
    r.pick = ids[keep - 1];
    bool done = false;
    for (int i = 0; i < keep; ++i) {
        const double pr = std::exp((double) (s[ids[i]] * it) - smx) / sum;
        r.keep.push_back(ids[i]);
        r.prob.push_back(pr);
        cum += pr;
        if (!done && u < cum) { r.pick = ids[i]; done = true; }
    }
    return r;
}

std::vector<float> random_logits(std::mt19937_64& rng, int nv, int mode) {
    std::vector<float> l(nv);
    std::normal_distribution<float> nd(0.0f, mode == 0 ? 2.0f : 6.0f);
    for (auto& x : l) x = nd(rng);
    if (mode == 2) {   // many exact ties, coarse values
        for (auto& x : l) x = std::round(x);
    }
    if (mode == 3) {   // a peaked distribution
        l[rng() % nv] += 25.0f;
    }
    return l;
}

SamplingParams random_params(std::mt19937_64& rng) {
    SamplingParams p;
    std::uniform_real_distribution<float> U(0, 1);
    p.temperature = 0.2f + 1.6f * U(rng);
    const int ks[] = {0, 1, 2, 5, 20, 40, 64, 65, 200};
    p.top_k = ks[rng() % 9];
    p.top_p = (rng() % 3 == 0) ? 1.0f : 0.5f + 0.5f * U(rng);
    p.min_p = (rng() % 3 == 0) ? 0.0f : 0.2f * U(rng);
    p.min_keep = 1 + (int) (rng() % 3);
    if (rng() % 2) {
        p.penalty_last_n = 1 + (int) (rng() % 80);
        p.penalty_repeat = 1.0f + 0.5f * U(rng);
        p.penalty_freq = 0.5f * U(rng);
        p.penalty_present = 0.5f * U(rng);
    }
    p.seed = rng() | 1;
    return p;
}

void test_philox() {
    // the generator is a pure function of (seed, counter), in [0, 1), and not degenerate
    double s = 0;
    float lo = 1, hi = 0;
    for (uint64_t c = 0; c < 200000; ++c) {
        const float u = philox_uniform(12345, c);
        lo = std::min(lo, u); hi = std::max(hi, u); s += u;
    }
    CHECK(lo >= 0.0f && hi < 1.0f, "philox out of [0,1): %g %g", lo, hi);
    CHECK(std::fabs(s / 200000 - 0.5) < 0.005, "philox mean %g", s / 200000);
    CHECK(philox_uniform(7, 3) == philox_uniform(7, 3), "philox not a function of (seed, counter)");
    CHECK(philox_uniform(7, 3) != philox_uniform(8, 3) && philox_uniform(7, 3) != philox_uniform(7, 4),
          "philox ignores seed or counter");
}

void test_philox_kat() {
    // known answers from the CUDA sampler's own philox_uniform (src/kernels/cuda/sampler.cu on main, compiled for
    // HIP and run on an R9700, 2026-12-11): a transcription slip (rounds, round keys, word order, the 24-bit cut)
    // changes these.  Includes a seed and counters past 2^32.
    struct K { uint64_t seed, counter; uint32_t bits; } k[] = {
        {0x0ull, 0x0ull, 0x3f7559f9u},
        {0x1ull, 0x0ull, 0x3eaff422u},
        {0x2aull, 0x0ull, 0x3ebc962cu},
        {0x2aull, 0xfbbull, 0x3f702f00u},
        {0xffffffffull, 0x1ull, 0x3debc188u},
        {0x123456789abcdefull, 0x100000000ull, 0x3f07d701u},
        {0x7ull, 0xffffffffffffffffull, 0x3f188e2bu},
        {0xdeadbeefcafef00dull, 0x1cbe991a14ull, 0x3eafe1f6u},
    };
    for (const K& x : k) {
        const float u = philox_uniform(x.seed, x.counter);
        uint32_t b;
        std::memcpy(&b, &u, 4);
        CHECK(b == x.bits, "philox(%llx, %llx) = %08x, CUDA gives %08x", (unsigned long long) x.seed,
              (unsigned long long) x.counter, b, x.bits);
    }
}

void test_edges() {
    // hand-made rows the random cases never produce; each compared with the reference AND with a stated answer
    auto both = [](const std::vector<float>& l, const SamplingParams& p, uint64_t pos, const std::vector<int32_t>& h,
                   int want, const char* what) {
        const int got = sample(l.data(), (int) l.size(), p, pos, h.data(), (int) h.size());
        const int ref = reference(l, p, pos, h).pick;
        CHECK(got == ref && (want < 0 || got == want), "%s: got %d, reference %d, expected %d", what, got, ref, want);
    };
    SamplingParams p;
    p.temperature = 1.0f; p.top_k = 64; p.top_p = 1.0f; p.seed = 5;
    const float nan = std::nanf(""), inf = INFINITY;
    // NaN sorts below everything: with top_k 1 the head is the best number, never the NaN at id 0
    SamplingParams k1 = p; k1.top_k = 1;
    both({nan, -3.0f, -2.0f, nan}, k1, 0, {}, 2, "NaN must sort below every number");
    // -0 ties with +0: the lower id first, whichever sign it has
    both({-1.0f, 0.0f, -0.0f, -5.0f}, k1, 0, {}, 1, "+0 at id 1 before -0 at id 2");
    both({-1.0f, -0.0f, 0.0f, -5.0f}, k1, 0, {}, 1, "-0 at id 1 before +0 at id 2");
    // an infinite logit: the same arithmetic as the CUDA chain (exp(inf - inf) is NaN there too)
    for (uint64_t pos = 0; pos < 8; ++pos) both({1.0f, inf, 0.5f, -inf}, p, pos, {}, -1, "+inf logit");
    both({-inf, -inf, -inf}, p, 0, {}, -1, "all -inf, sampled");
    // top_p exactly on a cumulative: two equal logits give 0.5 each; top_p 0.5 keeps only the first (cum >= top_p)
    SamplingParams tp = p; tp.top_p = 0.5f; tp.top_k = 2;
    for (uint64_t pos = 0; pos < 32; ++pos) both({3.0f, 3.0f, -50.0f}, tp, pos, {}, 0, "top_p cut exactly at 0.5");
    // min_p over 1 set directly in the struct is clamped to 1: only the head (and its exact ties) survive
    SamplingParams mp = p; mp.min_p = 3.0f;
    for (uint64_t pos = 0; pos < 16; ++pos) both({2.0f, 1.0f, 0.0f}, mp, pos, {}, 0, "min_p 3 clamps to 1");
    // the penalty window is capped at 4096: a token seen only in the oldest 904 of 5000 is not penalised
    std::vector<int32_t> h(5000, 9);
    for (int i = 0; i < 904; ++i) h[(size_t) i] = 0;
    SamplingParams pen; pen.penalty_last_n = 5000; pen.penalty_repeat = 100.0f;   // greedy
    both({5.0f, 4.0f, 0, 0, 0, 0, 0, 0, 0, 0}, pen, 0, h, 0, "a token outside the 4096 window is not penalised");
    h[4500] = 0;
    both({5.0f, 4.0f, 0, 0, 0, 0, 0, 0, 0, 0}, pen, 0, h, 1, "a token inside the window is");
}

void test_greedy() {
    SamplingParams p;   // defaults: greedy
    CHECK(is_greedy(p), "default params must be greedy (a request without temperature)");
    std::vector<float> l = {1.0f, 3.0f, 3.0f, -2.0f};
    CHECK(sample(l.data(), 4, p, 0, nullptr, 0) == 1, "greedy tie must go to the lowest id");
    std::vector<float> n = {NAN, -INFINITY, -INFINITY};
    CHECK(sample(n.data(), 3, p, 0, nullptr, 0) == 0, "all -inf/NaN must answer 0 (the CUDA kernel's rule)");
    std::vector<float> m = {NAN, 0.5f, NAN};
    CHECK(sample(m.data(), 3, p, 0, nullptr, 0) == 1, "NaN must never win");
    // greedy ignores seed and counter
    std::mt19937_64 rng(1);
    auto r = random_logits(rng, 1000, 0);
    const int a = sample(r.data(), 1000, p, 0, nullptr, 0);
    p.seed = 99;
    CHECK(sample(r.data(), 1000, p, 777, nullptr, 0) == a, "greedy must not depend on seed or counter");
    // penalties apply on the greedy path too
    std::vector<float> q = {2.0f, 1.9f};
    p.penalty_last_n = 8; p.penalty_repeat = 1.5f;
    const int32_t h[] = {0};
    CHECK(sample(q.data(), 2, p, 0, h, 1) == 1, "the repeat penalty must apply when greedy");
    // positive logits are divided, negative multiplied
    std::vector<float> ng = {-1.0f, -1.2f};
    CHECK(sample(ng.data(), 2, p, 0, h, 1) == 1, "a negative logit must be MULTIPLIED by the repeat penalty");
}

void test_against_reference() {
    std::mt19937_64 rng(20261211);
    int n = 0, bad = 0;
    for (int it = 0; it < 4000; ++it) {
        const int nv = (it % 4 == 0) ? 5 + (int) (rng() % 60) : 300 + (int) (rng() % 3000);
        auto l = random_logits(rng, nv, (int) (rng() % 4));
        auto p = random_params(rng);
        if (it % 10 == 0) p.temperature = 0.0f;
        std::vector<int32_t> h;
        const int hn = (int) (rng() % 120);
        for (int i = 0; i < hn; ++i) h.push_back((int32_t) (rng() % (nv + 3)) - 1);   // a few out of range
        const uint64_t c = rng() % 5000;
        const int got = sample(l.data(), nv, p, c, h.data(), (int) h.size());
        const int want = reference(l, p, c, h).pick;
        ++n;
        if (got != want) {
            if (++bad <= 5) std::printf("  case %d: nv %d T %g k %d p %g minp %g pen %d -> got %d want %d\n", it, nv,
                                        p.temperature, p.top_k, p.top_p, p.min_p, p.penalty_last_n, got, want);
        }
    }
    CHECK(bad == 0, "sample() differs from the reference in %d of %d cases", bad, n);
}

void test_order_is_observable() {
    // the CUDA test's point: temperature after top_p changes the cut.  At T = 0.3 applied FIRST, top_p 0.9 would
    // keep only the head; applied after (ours), the raw logits keep two tokens.
    std::vector<float> l = {2.0f, 1.5f, -5.0f, -6.0f};
    SamplingParams p;
    p.temperature = 0.3f; p.top_k = 4; p.top_p = 0.9f;
    std::map<int, int> seen;
    for (uint64_t c = 0; c < 4000; ++c) seen[sample(l.data(), 4, p, c, nullptr, 0)]++;
    CHECK(seen[1] > 0, "token 1 never drawn: temperature was applied before top_p");
    CHECK(seen.count(2) == 0 && seen.count(3) == 0, "top_p did not cut the tail");
}

void test_distribution() {
    // the draws follow the kept distribution: chi-square over 40000 counters, 3 configurations
    std::mt19937_64 rng(5);
    for (int cfg = 0; cfg < 3; ++cfg) {
        auto l = random_logits(rng, 500, 0);
        SamplingParams p;
        p.temperature = cfg == 0 ? 0.7f : 1.0f;
        p.top_k = cfg == 2 ? 64 : 20;
        p.top_p = cfg == 1 ? 0.9f : 1.0f;
        p.min_p = cfg == 2 ? 0.02f : 0.0f;
        p.seed = 1000 + cfg;
        Ref r = reference(l, p, 0, {});
        std::map<int, int> cnt;
        const int N = 40000;
        for (int c = 0; c < N; ++c) cnt[sample(l.data(), 500, p, (uint64_t) c, nullptr, 0)]++;
        double chi = 0;
        int df = -1, outside = 0;
        for (size_t i = 0; i < r.keep.size(); ++i) {
            const double e = N * r.prob[i];
            const double o = cnt.count(r.keep[i]) ? cnt[r.keep[i]] : 0;
            if (e >= 5) { chi += (o - e) * (o - e) / e; ++df; }
        }
        int total_kept = 0;
        for (int id : r.keep) total_kept += cnt.count(id) ? cnt[id] : 0;
        outside = N - total_kept;
        // df <= 63; the 99.9% point of chi-square at 63 df is about 103
        CHECK(outside == 0, "cfg %d: %d draws outside the kept list", cfg, outside);
        CHECK(chi < 110.0, "cfg %d: chi-square %g at %d df", cfg, chi, df);
    }
}

void test_verify_chain() {
    // the emitted tokens are exactly the token-by-token answer, for any number of drafts and any draft quality
    std::mt19937_64 rng(77);
    int cases = 0, bad = 0, accepted_total = 0;
    for (int it = 0; it < 3000; ++it) {
        const int nv = 50 + (int) (rng() % 400);
        auto p = random_params(rng);
        if (it % 5 == 0) p.temperature = 0.0f;
        const int n_drafts = (int) (rng() % 4);   // 0..3
        // the "true" continuation: rows are fixed logits per position (a model that ignores its input is enough:
        // what matters is that row i is read with counter0 + i and the history extended by the drafts)
        std::vector<std::vector<float>> rows(n_drafts + 1);
        for (auto& r : rows) r = random_logits(rng, nv, 3);
        std::vector<int32_t> hist;
        for (int i = 0; i < 30; ++i) hist.push_back((int32_t) (rng() % nv));
        const uint64_t c0 = rng() % 1000;
        // token by token, as plain decode would do
        std::vector<int32_t> plain, h = hist;
        for (int i = 0; i <= n_drafts; ++i) {
            plain.push_back(sample(rows[i].data(), nv, p, c0 + i, h.data(), (int) h.size()));
            h.push_back(plain.back());
        }
        // drafts: right up to a random point, then wrong
        std::vector<int32_t> drafts(n_drafts);
        const int right = (int) (rng() % (n_drafts + 1));
        for (int i = 0; i < n_drafts; ++i) drafts[i] = i < right ? plain[i] : (plain[i] + 1) % nv;
        std::vector<const float*> cols;
        for (auto& r : rows) cols.push_back(r.data());
        std::vector<int32_t> out(n_drafts + 1);
        const int n = verify_chain(cols.data(), n_drafts + 1, nv, drafts.data(), n_drafts, p, c0, hist.data(),
                                   (int) hist.size(), out.data());
        ++cases;
        bool ok = n == std::min(right, n_drafts) + 1;
        for (int i = 0; ok && i < n; ++i) ok = out[i] == plain[i];
        accepted_total += n - 1;
        if (!ok && ++bad <= 5) std::printf("  verify case %d: drafts %d right %d -> n %d\n", it, n_drafts, right, n);
    }
    CHECK(bad == 0, "verify_chain differs from token-by-token decode in %d of %d cases", bad, cases);
    CHECK(accepted_total > 0, "no draft was ever accepted (the test does not exercise the chain)");
}

void test_parse_keys() {
    bool sg = true;
    SamplingParams p = parse_keys("GEN 64 rid=3 12,13,14", &sg);
    CHECK(is_greedy(p) && !sg && p.top_k == 20 && p.top_p == 1.0f, "no keys must be greedy with the defaults");
    p = parse_keys("temperature=0.7 top_p=0.9 top_k=40 min_p=0.05 penalty_repeat=1.1 penalty_freq=0.2 "
                   "penalty_present=0.3 penalty_last_n=64 seed=42 think_budget=5", &sg);
    CHECK(!is_greedy(p) && sg && p.seed == 42 && p.top_k == 40 && std::fabs(p.top_p - 0.9f) < 1e-7 &&
              std::fabs(p.min_p - 0.05f) < 1e-7 && p.penalty_last_n == 64 && std::fabs(p.penalty_repeat - 1.1f) < 1e-7 &&
              std::fabs(p.penalty_freq - 0.2f) < 1e-7 && std::fabs(p.penalty_present - 0.3f) < 1e-7,
          "the server's keys were not all read");
    p = parse_keys("temperature=0 top_p=0.5", &sg);
    CHECK(is_greedy(p), "temperature=0 must be greedy");
    p = parse_keys("top_p=0.5", &sg);
    CHECK(is_greedy(p), "top_p alone must stay greedy (qwen4exp: greedy unless temperature > 0)");
    p = parse_keys("temperature=1 min_p=3 penalty_last_n=-4 seed=0", &sg);
    CHECK(p.min_p == 1.0f && p.penalty_last_n == 0 && !sg, "min_p clamp / penalty_last_n floor / seed=0 as absent");
    p = parse_keys("GEN 64 temperature=0.5 12,13,14 seed=9", &sg);
    CHECK(!is_greedy(p) && !sg, "keys after the ids must not be read (the CUDA parser stops at the ids)");
    uint64_t cnt = 0;
    const uint64_t a = request_seed(cnt, 1000), b = request_seed(cnt, 1000);
    CHECK(a != 0 && b != 0 && a != b, "request_seed: same tick must still give different, non-zero seeds");
}

void test_speed() {
    // informational: one sampled pick over a Qwen-size vocabulary (the CPU cost per token on this machine)
    std::mt19937_64 rng(9);
    const int nv = 248320;
    auto l = random_logits(rng, nv, 0);
    SamplingParams p;
    p.temperature = 0.7f; p.top_k = 20; p.top_p = 0.95f; p.seed = 3;
    std::vector<int32_t> h(64);
    for (auto& x : h) x = (int32_t) (rng() % nv);
    for (int mode = 0; mode < 3; ++mode) {
        SamplingParams q = p;
        if (mode == 0) q.temperature = 0.0f;
        if (mode == 2) { q.penalty_last_n = 64; q.penalty_repeat = 1.1f; }
        const int R = 50;
        auto t0 = std::chrono::steady_clock::now();
        volatile int sink = 0;
        for (int r = 0; r < R; ++r) sink += sample(l.data(), nv, q, (uint64_t) r, h.data(), 64);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / R;
        std::printf("  speed: %s %.0f us per pick (n_vocab %d)\n",
                    mode == 0 ? "greedy" : mode == 1 ? "sampled" : "sampled+penalties", us, nv);
    }
}


// the engram's hash rows (ple_host.hpp): the window's tokens as the GPU's ple_row takes them, and the stage copy
void test_ple_host() {
    PleHash a;
    a.eos = 9;
    a.hpn = 8;
    a.ngram = 3;
    a.mult[0] = 3;
    a.mult[1] = 1000003;
    a.mult[2] = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < 16; ++i) { a.size[i] = 1000 + 7 * i; a.off[i] = 20000 * i; }
    CHECK(a.heads() == 16, "heads %u", a.heads());
    auto mix = [&](uint32_t hh, uint64_t s0, uint64_t s1, uint64_t s2) {
        uint64_t m = s0 * a.mult[0] ^ s1 * a.mult[1];
        if (hh / a.hpn + 2 > 2) m ^= s2 * a.mult[2];
        return m % a.size[hh] + a.off[hh];
    };
    const int32_t h[6] = {5, 9, 7, 11, 13, 9};
    for (uint32_t hh : {0u, 7u, 8u, 15u}) {
        // before the start: eos
        CHECK(ple_row(h, a, 0, hh) == mix(hh, 5, 9, 9), "p 0 head %u", hh);
        // p's own eos does not cut: p 1 is eos itself, hist[0] stays
        CHECK(ple_row(h, a, 1, hh) == mix(hh, 9, 5, 9), "p 1 head %u", hh);
        // an eos before p: it and everything before it become eos
        CHECK(ple_row(h, a, 2, hh) == mix(hh, 7, 9, 9), "p 2 head %u", hh);
        CHECK(ple_row(h, a, 3, hh) == mix(hh, 11, 7, 9), "p 3 head %u", hh);
        CHECK(ple_row(h, a, 5, hh) == mix(hh, 9, 13, 11), "p 5 head %u", hh);
    }
    // the stage: position p's head hh at (p * 16 + hh) rows, the table row's bytes
    const uint64_t rb = 4, rows = 20000 * 16;
    std::vector<uint8_t> tab(rows * rb), st(6 * 16 * rb, 0xEE);
    for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t b = 0; b < rb; ++b) tab[r * rb + b] = (uint8_t) (r * 31 + b * 7);
    ple_stage(h, a, tab.data(), rb, 2, 3, st.data(), 6);
    int bad = 0;
    for (int p = 0; p < 6; ++p)
        for (uint32_t hh = 0; hh < 16; ++hh) {
            const uint8_t *g = st.data() + ((uint64_t) p * 16 + hh) * rb;
            for (uint64_t b = 0; b < rb; ++b) {
                const uint8_t want = p >= 2 && p < 5 ? tab[ple_row(h, a, p, hh) * rb + b] : 0xEE;
                bad += g[b] != want;
            }
        }
    CHECK(bad == 0, "ple_stage: %d bytes differ", bad);
    // a ring of 3 slots: positions 2, 3, 4 to slots 2, 0, 1
    std::fill(st.begin(), st.end(), 0xEE);
    ple_stage(h, a, tab.data(), rb, 2, 3, st.data(), 3);
    bad = 0;
    for (int s = 0; s < 6; ++s)
        for (uint32_t hh = 0; hh < 16; ++hh) {
            const uint8_t *g = st.data() + ((uint64_t) s * 16 + hh) * rb;
            const int p = s == 2 ? 2 : s == 0 ? 3 : s == 1 ? 4 : -1;
            for (uint64_t b = 0; b < rb; ++b) {
                const uint8_t want = p >= 0 ? tab[ple_row(h, a, p, hh) * rb + b] : 0xEE;
                bad += g[b] != want;
            }
        }
    CHECK(bad == 0, "ple_stage ring 3: %d bytes differ", bad);
}

// 手順 3: the row cache against a reference model (a map with the same CLOCK), and ple_stage with the cache and the
// parallel copy giving the bytes of the plain one
void test_ple_cache() {
    const uint64_t rb = 8;
    auto row_bytes = [](uint64_t r, uint8_t *o) {
        for (uint64_t b = 0; b < 8; ++b) o[b] = (uint8_t) (r * 131 + b * 17 + (r >> 8));
    };
    for (uint64_t cap : {1ull, 3ull, 64ull, 1000ull}) {
        PleRowCache c(cap * rb, rb);
        CHECK(c.rows() == cap, "cache rows %llu", (unsigned long long) c.rows());
        // the model: slot -> (row, bit), the hand; the same replacement
        std::vector<uint64_t> mk(cap, ~0ull);
        std::vector<uint8_t> mr(cap, 0);
        uint64_t hand = 0;
        uint64_t x = 12345;
        int bad = 0, held = 0;
        for (int it = 0; it < 200000; ++it) {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            const uint64_t r = (x >> 33) % (cap * 3 + 7);
            int ms = -1;
            for (uint64_t i = 0; i < cap; ++i)
                if (mk[i] == r) ms = (int) i;
            const uint8_t *f = c.find(r);
            if ((f != nullptr) != (ms >= 0)) ++bad;
            if (f) {
                uint8_t w[8];
                row_bytes(r, w);
                bad += std::memcmp(f, w, rb) != 0;
                mr[ms] = 1;
                ++held;
            } else {
                uint8_t w[8];
                row_bytes(r, w);
                c.put(r, w);
                while (mr[hand]) { mr[hand] = 0; hand = (hand + 1) % cap; }
                mk[hand] = r;
                hand = (hand + 1) % cap;
                if (x & 1) c.put(r, w);   // a second put of a held row changes nothing
            }
        }
        CHECK(bad == 0, "cache %llu rows: %d differ from the model", (unsigned long long) cap, bad);
        CHECK(held > 0 && c.hits == (uint64_t) held, "cache %llu rows: hits %llu", (unsigned long long) cap,
              (unsigned long long) c.hits);
    }
    PleRowCache off(0, rb);
    CHECK(off.rows() == 0 && off.find(1) == nullptr, "cache 0 bytes is off");

    PleHash a;
    a.eos = 9;
    a.hpn = 8;
    a.ngram = 3;
    a.mult[0] = 3;
    a.mult[1] = 1000003;
    a.mult[2] = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < 16; ++i) { a.size[i] = 50 + 3 * i; a.off[i] = 100 * i; }   // small: rows repeat
    std::vector<int32_t> h(3000);
    uint64_t y = 7;
    for (auto &t : h) { y = y * 6364136223846793005ull + 1; t = (int32_t) ((y >> 40) % 40); }
    const uint64_t rows = 1600, rb2 = 72;
    std::vector<uint8_t> tab(rows * rb2);
    for (uint64_t i = 0; i < tab.size(); ++i) tab[i] = (uint8_t) (i * 2654435761u >> 13);
    const uint32_t ring = 1100;
    std::vector<uint8_t> want(ring * 16 * rb2), got(ring * 16 * rb2);
    PleRowCache c(200 * rb2, rb2);
    int bad = 0;
    for (int p0 = 0, k = 0; p0 < 3000; ++k) {
        const int n = k % 3 == 0 ? 1 : k % 3 == 1 ? 17 : 700;
        const int m = std::min(n, 3000 - p0);
        ple_stage(h.data(), a, tab.data(), rb2, p0, m, want.data(), ring);
        ple_stage(h.data(), a, tab.data(), rb2, p0, m, got.data(), ring, k & 1 ? &c : nullptr, k % 4 < 2 ? 1 : 0);
        bad += std::memcmp(want.data(), got.data(), want.size()) != 0;
        p0 += m;
    }
    CHECK(bad == 0, "ple_stage with the cache / in parallel: %d calls differ", bad);
    CHECK(c.hits > 0 && c.misses > 0, "ple_stage cache hits %llu misses %llu", (unsigned long long) c.hits,
          (unsigned long long) c.misses);

    // 手順 4 C: the misses read from a file (a header of 1000 bytes before the table; pages of 256 and 16384 bytes, so
    // rows of 72 cross page edges and the last page is short) give the same bytes
    const char *td = getenv("TMPDIR");
    std::string ps = std::string(td && *td ? td : "/tmp") + "/abyss_ple_fileXXXXXX";
    std::vector<char> path(ps.begin(), ps.end());
    path.push_back(0);
    const int fd = mkstemp(path.data());
    CHECK(fd >= 0, "mkstemp");
    if (fd >= 0) {
        const uint64_t off = 1000;
        std::vector<uint8_t> file(off, 0xEE);
        file.insert(file.end(), tab.begin(), tab.end());
        CHECK(write(fd, file.data(), file.size()) == (ssize_t) file.size(), "write the table file");
        for (uint32_t page : {256u, 16384u}) {
            PleFile f;
            f.fd = fd;
            f.off = off;
            f.page = page;
            PleRowCache c2(200 * rb2, rb2);
            int bad2 = 0;
            for (int p0 = 0, k = 0; p0 < 3000; ++k) {
                const int n = k % 3 == 0 ? 1 : k % 3 == 1 ? 17 : 700;
                const int m = std::min(n, 3000 - p0);
                std::memset(got.data(), 0, got.size());
                ple_stage(h.data(), a, tab.data(), rb2, p0, m, want.data(), ring);
                ple_stage(h.data(), a, nullptr, rb2, p0, m, got.data(), ring, k & 1 ? &c2 : nullptr, k % 4 < 2 ? 1 : 0, &f);
                for (int q = p0; q < p0 + m; ++q)   // only the slots written this call (got was cleared)
                    bad2 += std::memcmp(want.data() + (uint64_t) (q % ring) * 16 * rb2,
                                        got.data() + (uint64_t) (q % ring) * 16 * rb2, 16 * rb2) != 0;
                p0 += m;
            }
            CHECK(bad2 == 0, "ple_stage from the file (page %u): %d positions differ", page, bad2);
        }
        close(fd);
        unlink(path.data());
    }
}

}  // namespace

int main() {
    test_philox();
    test_philox_kat();
    test_edges();
    test_greedy();
    test_against_reference();
    test_order_is_observable();
    test_distribution();
    test_verify_chain();
    test_parse_keys();
    test_speed();
    test_ple_host();
    test_ple_cache();
    run_prefix_cache_tests(g_pass, g_fail);
    std::printf("abyss_host_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
