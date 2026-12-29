// tests/hip/route_wave.cpp - the prompt's expert choice with a wave a row (glmb::route on an AMD card) against the kernel
// of eight waves a row (glmb::route_ref): the same bytes, ties, infinities and NaN rows included.
// Usage: hip_route_wave [--bench]
#include "strata/kernels/glm_batch.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gb = strata::kernels::glmb;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> static T* dev(size_t n) { T* d = nullptr; ck(cudaMalloc(&d, n * sizeof(T)), "malloc"); return d; }

static bool run(int NE, int K, int gating, bool norm, bool biased, int T, bool bench) {
    std::mt19937 rng((unsigned) (NE * 31 + K * 7 + gating));
    std::normal_distribution<float> nd;
    std::vector<float> h((size_t) T * NE), b((size_t) NE), bv(b);
    for (auto& x : h) x = nd(rng);
    for (auto& x : b) x = 0.1f * nd(rng);
    for (auto& x : bv) x = 0.1f * nd(rng);
    std::vector<unsigned char> img((size_t) T);
    for (int t = 0; t < T; ++t) {
        img[(size_t) t] = t % 3 == 0;
        float* r = &h[(size_t) t * NE];
        if (bench) continue;
        if (t % 5 == 1) for (int e = 0; e < NE; ++e) r[e] = std::round(r[e] * 2.0f);   // ties
        if (t % 41 == 2) for (int e = 0; e < NE; ++e) r[e] = 0.5f;                      // all the same
        if (t % 97 == 3) r[rng() % NE] = NAN;
        if (t % 97 == 4) r[rng() % NE] = -INFINITY;
        if (t % 97 == 5) r[rng() % NE] = INFINITY;
    }
    const size_t n = (size_t) T * K;
    float *dh = dev<float>(h.size()), *db = dev<float>(b.size()), *dv = dev<float>(b.size()), *w[2] = {dev<float>(n), dev<float>(n)};
    int* ids[2] = {dev<int>(n), dev<int>(n)};
    unsigned char* di = dev<unsigned char>(img.size());
    ck(cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(db, b.data(), b.size() * 4, cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(dv, bv.data(), bv.size() * 4, cudaMemcpyHostToDevice), "up");
    ck(cudaMemcpy(di, img.data(), img.size(), cudaMemcpyHostToDevice), "up");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    const auto go = [&](int v) {
        const float* bp = biased ? db : nullptr;
        if (v == 0) gb::route_ref(dh, bp, NE, K, 1.5f, norm, T, ids[0], w[0], s, gating, nullptr, nullptr, dv, biased ? di : nullptr, 0, 0);
        else gb::route(dh, bp, NE, K, 1.5f, norm, T, ids[1], w[1], s, gating, nullptr, nullptr, dv, biased ? di : nullptr, 0, 0);
    };
    go(0);
    go(1);
    ck(cudaStreamSynchronize(s), "run");
    std::vector<int> i0(n), i1(n);
    std::vector<float> w0(n), w1(n);
    ck(cudaMemcpy(i0.data(), ids[0], n * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(i1.data(), ids[1], n * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(w0.data(), w[0], n * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(w1.data(), w[1], n * 4, cudaMemcpyDeviceToHost), "down");
    size_t di_n = 0, dw_n = 0, invalid = 0;
    for (size_t i = 0; i < n; ++i) {
        di_n += i0[i] != i1[i];
        dw_n += std::memcmp(&w0[i], &w1[i], 4) != 0;
        invalid += i0[i] < 0;
    }
    const bool ok = di_n == 0 && dw_n == 0;
    std::printf("%s %d experts, top %d, gating %d%s%s, %d rows: %zu ids and %zu weights differ (%zu of invalid rows)", ok ? "OK  " : "FAIL",
                NE, K, gating, norm ? ", normed" : "", biased ? ", bias" : "", T, di_n, dw_n, invalid);
    if (bench) {
        float ms[2];
        for (int v = 0; v < 2; ++v) {
            cudaEvent_t a, z;
            ck(cudaEventCreate(&a), "event");
            ck(cudaEventCreate(&z), "event");
            ck(cudaEventRecord(a, s), "event");
            for (int r = 0; r < 50; ++r) go(v);
            ck(cudaEventRecord(z, s), "event");
            ck(cudaEventSynchronize(z), "event");
            ck(cudaEventElapsedTime(&ms[v], a, z), "event");
        }
        std::printf("; %.3f -> %.3f ms", ms[0] / 50, ms[1] / 50);
    }
    std::printf("\n");
    for (void* p : {(void*) dh, (void*) db, (void*) dv, (void*) w[0], (void*) w[1], (void*) ids[0], (void*) ids[1], (void*) di}) ck(cudaFree(p), "free");
    ck(cudaStreamDestroy(s), "stream");
    return ok;
}

int main(int argc, char** argv) {
    bool ok = true;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        ok &= run(256, 8, 2, false, false, 29949, true);
        ok &= run(128, 6, 0, true, true, 29949, true);
        ok &= run(384, 8, 0, true, true, 29949, true);
        return ok ? 0 : 1;
    }
    for (int NE : {60, 128, 160, 256, 384, 512})
        for (int g : {0, 1, 2, 3, 4}) ok &= run(NE, g == 1 ? 6 : g == 3 ? 16 : 8, g, g != 2, g != 2, 3000, false);
    ok &= run(256, 1, 2, false, false, 500, false);
    std::printf(ok ? "all OK\n" : "FAILED\n");
    return ok ? 0 : 1;
}
