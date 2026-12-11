// metal/host/tools/xcheck_hip.cpp - abyss::host::sample (CPU) against the CUDA engine's sampler built for HIP
// (strata::kernels::sample_tokens in build-hip/libstrata_kernels.a).  Not part of any build; on a ROCm machine:
//   hipcc -O2 -std=c++17 -Imetal/host -Iinclude -c metal/host/tools/xcheck_hip.cpp -o xcheck.o
//   g++ -O2 -std=c++17 -Imetal/host -c metal/host/sampling.cpp -o sampling.o
//   hipcc xcheck.o sampling.o build-hip/libstrata_kernels.a -o xcheck && ./xcheck
// 2026-12-11, Radeon AI PRO R9700: 6000 picks (greedy, sampled, penalties, n_vocab up to 248320), 0 differ.
// (Its rows are drawn at pos c0 + t, as the CUDA verifier draws at pos0 + t.)
#include "sampling.hpp"
#include "strata/kernels/sampler.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <random>
#include <vector>
#include <cmath>
int main() {
    std::mt19937_64 rng(4242);
    int n = 0, bad = 0;
    const int T = 4;  // rows per launch, counter + t
    for (int it = 0; it < 1500; ++it) {
        const int nv = (it % 50 == 0) ? 248320 : 200 + (int)(rng() % 20000);
        const int mode = (int)(rng() % 4);
        std::vector<float> l((size_t)nv * T);
        std::normal_distribution<float> nd(0.f, mode == 1 ? 6.f : 2.f);
        for (auto& x : l) { x = nd(rng); if (mode == 2) x = std::round(x); }
        if (mode == 3) for (int t = 0; t < T; ++t) l[(size_t)t * nv + rng() % nv] += 25.f;
        std::uniform_real_distribution<float> U(0, 1);
        abyss::host::SamplingParams hp;
        hp.temperature = (it % 8 == 0) ? 0.f : 0.2f + 1.6f * U(rng);
        const int ks[] = {1, 2, 5, 20, 40, 64};
        hp.top_k = ks[rng() % 6];
        hp.top_p = (rng() % 3 == 0) ? 1.f : 0.5f + 0.5f * U(rng);
        hp.min_p = (rng() % 3 == 0) ? 0.f : 0.2f * U(rng);
        const int H = 64;
        std::vector<int> hist((size_t)T * H, -1);
        if (rng() % 2) {
            hp.penalty_last_n = 1 + (int)(rng() % 64);
            hp.penalty_repeat = 1.f + 0.5f * U(rng); hp.penalty_freq = 0.5f * U(rng); hp.penalty_present = 0.5f * U(rng);
            for (auto& x : hist) x = (int)(rng() % nv);
            // make penalised tokens matter: point some history at the top tokens
            for (int t = 0; t < T; ++t) { int best = 0; for (int v = 1; v < nv; ++v) if (l[(size_t)t*nv+v] > l[(size_t)t*nv+best]) best = v; hist[(size_t)t*H + H-1] = best; }
        }
        hp.seed = rng() | 1;
        const uint64_t c0 = rng() % 100000;
        strata::kernels::SamplerParams sp;
        sp.greedy = hp.temperature <= 0.f; sp.temperature = hp.temperature; sp.top_k = hp.top_k; sp.top_p = hp.top_p;
        sp.min_p = hp.min_p; sp.min_keep = hp.min_keep; sp.penalty_last_n = hp.penalty_last_n;
        sp.penalty_repeat = hp.penalty_repeat; sp.penalty_freq = hp.penalty_freq; sp.penalty_present = hp.penalty_present;
        sp.seed = hp.seed; sp.counter = c0;
        float* dl; int* dh; int* dout;
        (void) hipMalloc(&dl, l.size() * 4); (void) hipMalloc(&dh, hist.size() * 4); (void) hipMalloc(&dout, T * 4);
        (void) hipMemcpy(dl, l.data(), l.size() * 4, hipMemcpyHostToDevice);
        (void) hipMemcpy(dh, hist.data(), hist.size() * 4, hipMemcpyHostToDevice);
        strata::kernels::sample_tokens(dl, T, nv, hp.penalty_last_n > 0 ? dh : nullptr, hp.penalty_last_n > 0 ? H : 0, sp, dout, nullptr);
        std::vector<int> gout(T);
        (void) hipMemcpy(gout.data(), dout, T * 4, hipMemcpyDeviceToHost);
        (void) hipFree(dl); (void) hipFree(dh); (void) hipFree(dout);
        for (int t = 0; t < T; ++t) {
            const int c = abyss::host::sample(&l[(size_t)t * nv], nv, hp, c0 + t, hp.penalty_last_n > 0 ? &hist[(size_t)t*H] : nullptr, hp.penalty_last_n > 0 ? H : 0);
            ++n;
            if (c != gout[t] && ++bad <= 8)
                std::printf("diff it %d row %d nv %d T %g k %d p %g minp %g pen %d: cpu %d gpu %d\n", it, t, nv, hp.temperature, hp.top_k, hp.top_p, hp.min_p, hp.penalty_last_n, c, gout[t]);
        }
    }
    std::printf("xcheck: %d picks, %d differ\n", n, bad);
    return bad != 0;
}
