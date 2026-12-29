// tests/hip/hc4_gate_mix.cpp - the hyper-connection's up product and mix in one launch on RDNA4's matrix cores
// (q35::hc4_gate_mix16) against a double-precision reference: row counts that end inside a tile, and nothing written
// past the last row.  A card without the kernel: skipped (0).  Usage: hip_hc4_gate_mix [--bench]
#include "strata/kernels/qwen35_fast.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace q35 = strata::kernels::q35;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> static T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
static uint16_t half(_Float16 h) { uint16_t u; std::memcpy(&u, &h, 2); return u; }
static float unhalf(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (float) h; }

static bool run(int E, int LR, int T, bool bench) {
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int HE = 4 * E;
    std::vector<float> pool(65521);
    for (auto& x : pool) x = nd(rng);
    size_t at = 0;
    const auto fill = [&](std::vector<uint16_t>& v, float s) { for (auto& x : v) x = half((_Float16) (pool[at++ % pool.size()] * s)); };
    std::vector<uint16_t> W((size_t) HE * LR), lo((size_t) T * LR), xn((size_t) T * HE), m16((size_t) (T + 1) * E, 0x1234);
    fill(W, 0.1f); fill(lo, 1.0f); fill(xn, 1.0f);
    std::vector<float> mx((size_t) (T + 1) * E, -77.0f);
    uint16_t *dW = up(W), *dl = up(lo), *dx = up(xn), *d16 = up(m16);
    float* dm = up(mx);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    q35::hc4_gate_mix16(dW, dl, LR, dx, E, T, dm, d16, s);
    ck(cudaStreamSynchronize(s), "run");
    ck(cudaMemcpy(mx.data(), dm, mx.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(m16.data(), d16, m16.size() * 2, cudaMemcpyDeviceToHost), "down");
    double err = 0;
    int64_t bad = 0;
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < E; ++d) {
            const float y = mx[(size_t) t * E + d];
            bad += half((_Float16) y) != m16[(size_t) t * E + d];
            if ((t * 131 + d) % (T > 100 ? 97 : 7)) continue;
            double v = 0;
            for (int c = 0; c < 4; ++c) {
                double g = 0;
                for (int k = 0; k < LR; ++k) g += (double) unhalf(W[((size_t) c * E + d) * LR + k]) * unhalf(lo[(size_t) t * LR + k]);
                v += unhalf(xn[(size_t) t * HE + (size_t) c * E + d]) / (1.0 + std::exp(-g));
            }
            err = std::max(err, std::fabs(y - v / 4));
        }
    for (int d = 0; d < E; ++d) bad += mx[(size_t) T * E + d] != -77.0f || m16[(size_t) T * E + d] != 0x1234;
    const bool ok = bad == 0 && err < 2e-5;
    std::printf("%s E %d low rank %d rows %d: largest error %.1e, %lld wrong", ok ? "OK  " : "FAIL", E, LR, T, err, (long long) bad);
    if (bench) {
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        ck(cudaEventRecord(e0, s), "event");
        for (int r = 0; r < 200; ++r) q35::hc4_gate_mix16(dW, dl, LR, dx, E, T, dm, d16, s);
        ck(cudaEventRecord(e1, s), "event");
        ck(cudaEventSynchronize(e1), "event");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "event");
        std::printf("; %.1f us, %.1f TFLOP/s", ms * 5, 2.0 * HE * LR * T / (ms * 5e-6) * 1e-12);
    }
    std::printf("\n");
    for (void* p : {(void*) dW, (void*) dl, (void*) dx, (void*) d16, (void*) dm}) ck(cudaFree(p), "free");
    ck(cudaStreamDestroy(s), "stream");
    return ok;
}

int main(int argc, char** argv) {
    if (!q35::hc4_gate_mix16_ok(2048, 4, 320)) {
        std::printf("no matrix-core gate mix on this card: skipped\n");
        return 0;
    }
    bool ok = true;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        for (int E : {2048, 2560}) ok &= run(E, 320, 1024, true);
        return ok ? 0 : 1;
    }
    for (int T : {1, 15, 16, 65, 333, 1024}) ok &= run(2048, 320, T, false);
    ok &= run(2560, 320, 130, false);
    ok &= run(256, 32, 70, false);
    std::printf(ok ? "all OK\n" : "FAILED\n");
    return ok ? 0 : 1;
}
