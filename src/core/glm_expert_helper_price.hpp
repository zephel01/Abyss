#pragma once
// The expert helper's price (#77): is a second GPU worth it against the CPU lane this box already has?
//
// A Decode route's RAM-tier experts (f of the K it routes) are split by the CPU lane's plan: the host computes k of
// them while the GPU pulls the other f - k over PCIe, and the route waits for the slower of the two lanes
// (fast_cpu_lane_setup's split_t):
//     without the helper   T0(f) = max(over + k c, (f - k) p)
// The helper serves the PCIe side's experts it holds (a share `cover` of them): the lane's thread sends them to the
// helper (launch), computes its own k on the CPU, then waits for the helper's answer (a round trip rt(h) = rt0 + h rt1
// from the moment it was sent):
//     with the helper      T1(f) = max(over + max(rt(h), launch + k c), (f - k - h) p),   h = cover (f - k)
// so it saves time only where the PCIe lane was the slower one.  When the CPU does an expert faster than the link the
// plan gives it most of a route (an EPYC with 8-channel DDR4 in #77: 0.136 ms on the CPU vs 0.381 over PCIe, the CPU
// taking up to 6 of 8) and the CPU lane is already the slower side: the helper adds its launch to that side and saves
// little.  Both are averaged over f (binomial: each of the K routed experts is a RAM-tier one with probability q, one
// minus the VRAM hit rate).  The helper is declined here only when it prices clearly slower (saving below `margin`,
// -2%: the start-up timings move a few % between boots, #77); anything above goes to the decode trial below.
// Host only, no CUDA: tests/expert_helper_price_test.cpp.
#include <algorithm>
#include <cmath>

namespace strata::core {

// a route's time with k of its f RAM-tier experts on the host: the slower of the PCIe lane and the CPU lane
// g_ms: the GPU's own experts of the route, which run after the PCIe copies (they sit on the compute stream) but beside
// the CPU lane - a lone RAM-tier expert on the CPU hides behind them, over the link it holds them up (0: not counted)
inline double split_t(int f, int k, double c_ms, double over_ms, double p_ms, double g_ms = 0.0) {
    return k == 0 ? p_ms * f + g_ms : std::max(p_ms * (f - k) + g_ms, over_ms + c_ms * k);
}

// the split's k for f: the least time; ties keep the PCIe lane - unless tie_cpu (fast_cpu_lane_setup's NEAR-TIES),
// then the largest k within 5% of the best
inline int split_k(int f, double c_ms, double over_ms, double p_ms, bool tie_cpu, double g_ms = 0.0) {
    int k = 0;
    double best = split_t(f, 0, c_ms, over_ms, p_ms, g_ms);
    for (int kk = 1; kk <= f; ++kk) {
        const double t = split_t(f, kk, c_ms, over_ms, p_ms, g_ms);
        if (t < best - 1e-9) {
            best = t;
            k = kk;
        }
    }
    for (int kk = f; kk > k && tie_cpu; --kk)
        if (split_t(f, kk, c_ms, over_ms, p_ms, g_ms) <= best * 1.05) return kk;
    return k;
}

// the whole split table for f = 0..F (4 bits each), as fast_cpu_lane_setup derives it (tests)
inline unsigned long long split_plan(int F, double c_ms, double over_ms, double p_ms, bool tie_cpu, double g_ms = 0.0) {
    unsigned long long plan = 0;
    for (int f = 0; f <= std::min(F, 15); ++f) plan |= (unsigned long long) split_k(f, c_ms, over_ms, p_ms, tie_cpu, g_ms) << (4 * f);
    return plan;
}

struct HelperPrice {
    double lane_ms = 0.0;     // the RAM-tier experts' expected time a route without the helper
    double helper_ms = 0.0;   // ... with it
    double saving = 0.0;      // 1 - helper_ms / lane_ms (negative: the helper is slower)
    bool decline = false;     // saving < margin (default -2%: a clear loss)
};

struct HelperCosts {
    double c_ms = 0.0;        // an expert on the CPU lane (the start-up calibration)
    double over_ms = 0.04;    // a lane call's own overhead
    double p_ms = 0.0;        // an expert over PCIe (the decode's zero-copy path)
    unsigned long long plan = 0;   // the split table: 4 bits for each f = 0..15, the CPU's k of f
    int k_routed = 8;         // K: experts a route
    double q_ram = 0.5;       // the chance a routed expert is a RAM-tier one
    double cover = 1.0;       // the share of the PCIe side's experts the helper holds
    double rt0_ms = 0.0, rt1_ms = 0.0;   // the helper's round trip: rt0 + rt1 a expert
    double launch_ms = 0.0;   // the lane thread's own time to send a call (before it computes the CPU's share)
    double margin = -0.02;   // (decline only when the helper prices clearly slower - #77; the decode trial decides the rest)
};

inline HelperPrice price_expert_helper(const HelperCosts& C) {
    HelperPrice r;
    const int K = std::max(0, std::min(15, C.k_routed));
    const double q = std::min(1.0, std::max(0.0, C.q_ram));
    const double cover = std::min(1.0, std::max(0.0, C.cover));
    double s0 = 0.0, s1 = 0.0;
    double binom = 1.0;   // C(K, f)
    for (int f = 0; f <= K; ++f) {
        if (f > 0) binom = binom * (double) (K - f + 1) / (double) f;
        const double w = binom * std::pow(q, f) * std::pow(1.0 - q, K - f);
        const int k = std::min(f, (int) ((C.plan >> (4 * f)) & 15ull));
        const double pcie = (double) (f - k);
        const double t0 = split_t(f, k, C.c_ms, C.over_ms, C.p_ms);
        double t1 = t0;
        const double h = cover * pcie;
        if (h > 0.0)
            t1 = std::max(C.over_ms + std::max(C.rt0_ms + C.rt1_ms * h, C.launch_ms + C.c_ms * k), C.p_ms * (pcie - h));
        s0 += w * t0;
        s1 += w * t1;
    }
    r.lane_ms = s0;
    r.helper_ms = s1;
    r.saving = s0 > 0.0 ? 1.0 - s1 / s0 : 0.0;
    r.decline = r.saving < C.margin;
    return r;
}

// THE TRIAL (#77): the start-up price above cannot see what only the decode shows (the CPU lane under load, a decode
// bound elsewhere, the VRAM tier that stops following the conversation), so a helper it keeps is tried: the decode
// steps alternate in windows with the helper on and off (on off off on on off off on, after a warm-up window), each
// window's median step time is taken, and the helper stays only when it is at least `margin` faster in steps a second
// (on_ms <= off_ms / (1 + margin)) with at least `need` windows on each side.  Anything less: declined.
struct HelperTrial {
    double on_ms = 0.0, off_ms = 0.0;   // the mean of the windows' median step times
    double on_rate = 0.0, off_rate = 0.0;   // steps a second (1000 / ms)
    bool keep = false;
};
// window i of the trial (0: the warm-up, the helper on) runs with the helper on?
inline bool helper_trial_on(int i) { return i <= 0 || (i / 2) % 2 == 0; }   // (1..8: on off off on on off off on)
inline HelperTrial helper_trial_decide(const double sum_ms[2], const int cnt[2], int need, double margin = 0.03) {
    HelperTrial r;
    r.on_ms = cnt[0] > 0 ? sum_ms[0] / cnt[0] : 0.0;
    r.off_ms = cnt[1] > 0 ? sum_ms[1] / cnt[1] : 0.0;
    r.on_rate = r.on_ms > 0.0 ? 1000.0 / r.on_ms : 0.0;
    r.off_rate = r.off_ms > 0.0 ? 1000.0 / r.off_ms : 0.0;
    r.keep = cnt[0] >= need && cnt[1] >= need && r.on_ms > 0.0 && r.off_ms > 0.0 && r.on_ms * (1.0 + margin) <= r.off_ms;
    return r;
}

}   // namespace strata::core
