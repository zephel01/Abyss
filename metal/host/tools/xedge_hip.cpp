// metal/host/tools/xedge_hip.cpp - the hand-made edge rows of tests.cpp (NaN, -0/+0, +-inf, top_p exactly on a
// cumulative, min_p 1, the 4096 penalty window) through abyss::host::sample and the CUDA engine's sampler built for HIP.
// Build as tools/xcheck_hip.cpp.  2026-12-11, R9700: 47 cases, 0 differ.
#include "sampling.hpp"
#include "strata/kernels/sampler.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
struct Case { std::vector<float> l; abyss::host::SamplingParams p; uint64_t pos; std::vector<int> h; const char* what; };
int main() {
    const float nan = std::nanf(""), inf = INFINITY;
    abyss::host::SamplingParams p; p.temperature = 1; p.top_k = 64; p.seed = 5;
    auto k1 = p; k1.top_k = 1;
    auto tp = p; tp.top_p = 0.5f; tp.top_k = 2;
    auto mp = p; mp.min_p = 1.0f;   // CUDA clamps at parse time; the struct value 1 is what reaches the kernel
    abyss::host::SamplingParams pen; pen.penalty_last_n = 5000; pen.penalty_repeat = 100.0f;
    std::vector<int> h(5000, 9); for (int i = 0; i < 904; ++i) h[i] = 0;
    std::vector<int> h2 = h; h2[4500] = 0;
    std::vector<Case> cs = {
        {{nan, -3, -2, nan}, k1, 0, {}, "nan"}, {{-1, 0.0f, -0.0f, -5}, k1, 0, {}, "+0/-0"}, {{-1, -0.0f, 0.0f, -5}, k1, 0, {}, "-0/+0"},
        {{-inf, -inf, -inf}, p, 0, {}, "all -inf"},
        {{2, 1, 0}, mp, 3, {}, "min_p 1"},
        {{5, 4, 0, 0, 0, 0, 0, 0, 0, 0}, pen, 0, h, "window cap"}, {{5, 4, 0, 0, 0, 0, 0, 0, 0, 0}, pen, 0, h2, "in window"}};
    for (uint64_t q = 0; q < 8; ++q) cs.push_back({{1, inf, 0.5f, -inf}, p, q, {}, "+inf"});
    for (uint64_t q = 0; q < 32; ++q) cs.push_back({{3, 3, -50}, tp, q, {}, "top_p 0.5"});
    int bad = 0;
    for (auto& c : cs) {
        const int nv = (int) c.l.size();
        strata::kernels::SamplerParams sp;
        sp.greedy = !(c.p.temperature > 0); sp.temperature = c.p.temperature; sp.top_k = c.p.top_k; sp.top_p = c.p.top_p;
        sp.min_p = c.p.min_p; sp.penalty_last_n = c.p.penalty_last_n; sp.penalty_repeat = c.p.penalty_repeat;
        sp.seed = c.p.seed; sp.counter = c.pos;
        float* dl; int* dh = nullptr; int* dout;
        (void) hipMalloc(&dl, nv * 4); (void) hipMalloc(&dout, 4);
        (void) hipMemcpy(dl, c.l.data(), nv * 4, hipMemcpyHostToDevice);
        // the engine stages at most 4096 history tokens (generate.cpp: hist_n = min(penalty_last_n, kPenaltyWindowCap))
        const int hn = (int) std::min<size_t>(c.h.size(), 4096);
        const int* h0 = c.h.data() + (c.h.size() - (size_t) hn);
        if (hn > 0) { (void) hipMalloc(&dh, hn * 4); (void) hipMemcpy(dh, h0, hn * 4, hipMemcpyHostToDevice); }
        strata::kernels::sample_tokens(dl, 1, nv, dh, hn, sp, dout, nullptr);
        int g; (void) hipMemcpy(&g, dout, 4, hipMemcpyDeviceToHost);
        const int cpu = abyss::host::sample(c.l.data(), nv, c.p, c.pos, c.h.empty() ? nullptr : (const int32_t*) c.h.data(), (int) c.h.size());
        if (g != cpu) { ++bad; printf("DIFF %s pos %llu: cpu %d gpu %d\n", c.what, (unsigned long long) c.pos, cpu, g); }
    }
    printf("xedge: %zu cases, %d differ\n", cs.size(), bad);
    return bad != 0;
}
