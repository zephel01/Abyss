// tests/expert_helper_price_test.cpp - the expert helper's price against the CPU lane (src/core/glm_expert_helper_price.hpp,
// #77) on synthetic start-up numbers: declined where the CPU lane already takes a route's RAM-tier experts or the
// helper's round trip is slow, kept where the PCIe lane is the slow side.  Host only.
#include "../src/core/glm_expert_helper_price.hpp"

#include <cstdio>
#include <string>

namespace {
// the split table from its digits ("011233456": f = 0..8)
unsigned long long plan_of(const char* digits) {
    unsigned long long p = 0;
    for (int f = 0; digits[f] != '\0'; ++f) p |= (unsigned long long) (digits[f] - '0') << (4 * f);
    return p;
}
int bad = 0;
void expect(bool ok, const char* what, const strata::core::HelperPrice& r) {
    std::printf("%-58s lane %.3f ms, helper %.3f ms, saving %+.1f%% -> %s%s\n", what, r.lane_ms, r.helper_ms,
                100.0 * r.saving, r.decline ? "declined" : "to the trial", ok ? "" : "   <-- WRONG");
    bad += ok ? 0 : 1;
}
}   // namespace

int main() {
    using strata::core::HelperCosts;
    using strata::core::price_expert_helper;
    // the CPU much faster than the link, every RAM-tier expert on the CPU (the lean, #23): nothing for the helper
    {
        HelperCosts C;
        C.c_ms = 0.055; C.p_ms = 0.282; C.plan = plan_of("012345678");
        C.rt0_ms = 0.03; C.rt1_ms = 0.005; C.launch_ms = 0.01;
        const auto r = price_expert_helper(C);
        expect(!r.decline && r.saving == 0.0, "CPU lane takes every RAM-tier expert (to the trial)", r);
    }
    // a slow CPU (dual-channel DDR4, few cores) against a fast link: the plan keeps most experts on PCIe
    {
        HelperCosts C;
        C.c_ms = 0.45; C.p_ms = 0.15; C.plan = strata::core::split_plan(8, C.c_ms, C.over_ms, C.p_ms, false);
        C.rt0_ms = 0.04; C.rt1_ms = 0.01; C.launch_ms = 0.01; C.cover = 0.7;
        const auto r = price_expert_helper(C);
        expect(!r.decline && r.saving > 0.1, "PCIe lane is the slow side", r);
    }
    // the same box with a helper whose round trip is slow (a congested link, a busy second card)
    {
        HelperCosts C;
        C.c_ms = 0.45; C.p_ms = 0.15; C.plan = strata::core::split_plan(8, C.c_ms, C.over_ms, C.p_ms, false);
        C.rt0_ms = 2.0; C.rt1_ms = 0.2; C.launch_ms = 0.3; C.cover = 0.7;
        const auto r = price_expert_helper(C);
        expect(r.decline && r.saving < 0.0, "helper round trip slower than the lanes", r);
    }
    // a helper that holds none of the PCIe side's experts saves nothing
    {
        HelperCosts C;
        C.c_ms = 0.2; C.p_ms = 0.3; C.plan = plan_of("011223345");
        C.rt0_ms = 0.03; C.cover = 0.0;
        const auto r = price_expert_helper(C);
        expect(!r.decline && r.saving == 0.0, "helper holds nothing (to the trial)", r);
    }
    // the launch on the CPU side's critical path: a box whose CPU lane is the slower side at every f loses by it
    {
        HelperCosts C;
        C.c_ms = 0.1; C.p_ms = 0.5; C.plan = strata::core::split_plan(8, C.c_ms, C.over_ms, C.p_ms, false);
        C.rt0_ms = 0.03; C.rt1_ms = 0.005; C.launch_ms = 0.15;
        C.margin = 0.0;
        const auto r = price_expert_helper(C);
        expect(r.decline, "launch adds to the slower CPU side", r);
    }
    // #77's two boxes (the same start-up timings and split: the EPYC 0.136 / 0.381 ms, 9900X 0.155 / 0.342 ms) - the
    // price is about the same for both: the start-up numbers alone do not tell them apart (printed, not asserted
    // beyond a sane range)
    for (const auto& b : {std::pair<double, double>{0.136, 0.381}, std::pair<double, double>{0.155, 0.342}}) {
        HelperCosts C;
        C.c_ms = b.first; C.p_ms = b.second; C.plan = plan_of("011233456"); C.k_routed = 8; C.q_ram = 0.6;
        C.rt0_ms = 0.03; C.rt1_ms = 0.005; C.launch_ms = 0.011; C.cover = 0.6;
        const auto r = price_expert_helper(C);
        const std::string what = "#77 box: " + std::to_string(b.first).substr(0, 5) + " vs " + std::to_string(b.second).substr(0, 5) + " ms";
        expect(r.saving > -0.5 && r.saving < 0.5, what.c_str(), r);
    }
    // the start-up decline is for a clear loss only (#77: two boots of one box priced -1.4% and -6.3% - both go to the
    // decode trial now); margin -2%
    {
        strata::core::HelperPrice r;
        HelperCosts C;
        C.c_ms = 0.1; C.p_ms = 0.5; C.plan = strata::core::split_plan(8, C.c_ms, C.over_ms, C.p_ms, false);
        C.rt0_ms = 0.03; C.rt1_ms = 0.005;
        for (double la : {0.0, 0.02, 0.05, 0.08, 0.15}) {
            C.launch_ms = la;
            r = price_expert_helper(C);
            const bool clear_loss = r.saving < -0.02;
            const std::string what = "launch " + std::to_string(la).substr(0, 4) + " ms: " + (clear_loss ? "clear loss" : "to the trial");
            expect(r.decline == clear_loss, what.c_str(), r);
        }
    }
    // degenerate inputs: no RAM-tier experts at all, K = 0
    {
        HelperCosts C;
        C.c_ms = 0.1; C.p_ms = 0.3; C.plan = plan_of("011223344"); C.q_ram = 0.0;
        const auto r = price_expert_helper(C);
        expect(r.lane_ms == 0.0 && !r.decline, "no RAM-tier experts", r);
        C.k_routed = 0; C.q_ram = 1.0;
        const auto r0 = price_expert_helper(C);
        expect(r0.lane_ms == 0.0 && !r0.decline, "K = 0", r0);
    }
    // THE TRIAL's decision: kept only when the helper is at least 3% faster in steps a second, with enough windows
    {
        using strata::core::helper_trial_decide;
        using strata::core::helper_trial_on;
        const char* want = "on on off off on on off off on";   // (window 0: the warm-up)
        std::string got;
        for (int i = 0; i <= 8; ++i) got += std::string(i ? " " : "") + (helper_trial_on(i) ? "on" : "off");
        if (got != want) { std::printf("trial windows: %s, not %s   <-- WRONG\n", got.c_str(), want); ++bad; }
        const auto trial = [](double on, double off, int n_on, int n_off) {
            const double sum[2] = {on * n_on, off * n_off};
            const int cnt[2] = {n_on, n_off};
            return helper_trial_decide(sum, cnt, 2);
        };
        const auto check = [&](bool ok, const char* what, const strata::core::HelperTrial& t) {
            std::printf("%-58s on %.2f tok/s, off %.2f tok/s -> %s%s\n", what, t.on_rate, t.off_rate,
                        t.keep ? "kept" : "declined", ok ? "" : "   <-- WRONG");
            bad += ok ? 0 : 1;
        };
        const auto a = trial(90.0, 100.0, 4, 4);   // the helper 11% faster
        check(a.keep && a.on_rate > a.off_rate, "trial: helper 11% faster", a);
        const auto b = trial(98.0, 100.0, 4, 4);   // 2% faster: inside the margin
        check(!b.keep, "trial: helper 2% faster (inside the 3% margin)", b);
        const auto c = trial(100.0, 100.0, 4, 4);
        check(!c.keep, "trial: a tie", c);
        const auto d = trial(110.0, 100.0, 4, 4);   // #77's EPYC: no gain or a loss
        check(!d.keep, "trial: helper slower", d);
        const auto e = trial(90.0, 100.0, 4, 1);    // too few off windows
        check(!e.keep, "trial: too few windows", e);
        const auto f = trial(0.0, 0.0, 0, 0);
        check(!f.keep && f.on_rate == 0.0, "trial: no data", f);
        const auto g = trial(97.0, 100.0, 4, 4);    // exactly ~3%: 97 * 1.03 = 99.91 <= 100
        check(g.keep, "trial: helper 3.1% faster", g);
    }
    std::puts(bad ? "expert_helper_price_test: FAILED" : "expert_helper_price_test: ok");
    return bad ? 1 : 0;
}
