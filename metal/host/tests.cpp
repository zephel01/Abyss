// metal/host/tests.cpp - abyss_host_tests: the sampler chain's tests, no GPU.  Runs on Linux and macOS.
//
//   cmake -S metal/host -B build-host && cmake --build build-host -j && ./build-host/abyss_host_tests
//
// Each check says what would be wrong if it failed.  The reference below is a slow, separate implementation
// (full sort, no early exits) of the rules in sampling.hpp, so a shared mistake has to be made twice.
#include "sampling.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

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

}  // namespace

int main() {
    test_philox();
    test_greedy();
    test_against_reference();
    test_order_is_observable();
    test_distribution();
    test_verify_chain();
    test_parse_keys();
    test_speed();
    run_prefix_cache_tests(g_pass, g_fail);
    std::printf("abyss_host_tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
