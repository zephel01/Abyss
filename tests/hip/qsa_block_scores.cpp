// tests/hip/qsa_block_scores.cpp - the QSA indexer's block scores on RDNA4's matrix cores (qsa_block_scores_tc) against a
// double-precision reference, beside the warp kernel's error: queries that end inside a group, blocks past a query's
// n_bid left untouched, the tail block bitwise the warp kernel's.  A card without the kernel: skipped (0).
// Usage: hip_qsa_block_scores [--bench]
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> static T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}

// rows pos0 .. pos0 + nq - 1 of a context of `ctx` cells; false: a check failed
static bool run(int64_t ctx, int64_t pos0, int64_t nq, float spread, bool bench) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t mb = ctx / 4 + 1;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> pooled((size_t) (mb * 128)), dead(128), q((size_t) (nq * 512));
    for (auto& x : pooled) x = nd(rng) * std::exp(spread * nd(rng));
    for (auto& x : dead) x = nd(rng);
    for (auto& x : q) x = nd(rng) * std::exp(spread * nd(rng));
    std::vector<int32_t> st((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* p = st.data() + i * k::kStepCount;
        p[k::kStepPos] = (int32_t) (pos0 + i);
        p[k::kStepNKv] = (int32_t) (pos0 + i + 1);
        p[k::kStepNBid] = (int32_t) ((pos0 + i + 1) / 4);
        p[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos0 + i + 1, s);
    }
    const float mark = -7.0f;   // (no score is negative)
    std::vector<float> a((size_t) (nq * mb), mark), b(a);
    float *dp = up(pooled), *dd = up(dead), *dq = up(q), *da = up(a), *db = up(b);
    int32_t* ds = up(st);
    const int64_t active = (pos0 + nq) / 4 + 1;
    cudaStream_t str;
    ck(cudaStreamCreate(&str), "stream");
    if (!k::qsa_block_scores_tc(dp, dd, dq, ds, nq, mb, s, db, str, active)) {
        std::printf("no matrix-core scores on this card: skipped\n");
        std::exit(0);
    }
    k::qsa_block_scores(dp, dd, dq, ds, nq, mb, s, da, str, active);
    ck(cudaStreamSynchronize(str), "run");
    ck(cudaMemcpy(a.data(), da, a.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(b.data(), db, b.size() * 4, cudaMemcpyDeviceToHost), "down");
    double ea = 0, eb = 0;
    int64_t bad = 0;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t nb = st[(size_t) (i * k::kStepCount + k::kStepNBid)];
        for (int64_t j = 0; j < mb; ++j) {
            const float x = a[(size_t) (i * mb + j)], y = b[(size_t) (i * mb + j)];
            if (j > nb) { bad += y != mark; continue; }
            if (j == nb) { bad += std::memcmp(&x, &y, 4) != 0; continue; }
            if (nq * nb > 400000 && (i * 31 + j) % 17) continue;   // (a sample of the large cases)
            double ref = 0, mag = 1e-30;
            for (int h = 0; h < 4; ++h) {
                double d = 0;
                for (int c = 0; c < 128; ++c) {
                    const double v = (double) pooled[(size_t) (j * 128 + c)] * q[(size_t) (i * 512 + h * 128 + c)];
                    d += v;
                    mag += std::fabs(v);
                }
                ref += d > 0 ? d : 0;
            }
            ea = std::max(ea, std::fabs(x - ref) / mag);
            eb = std::max(eb, std::fabs(y - ref) / mag);
        }
    }
    const bool ok = bad == 0 && eb < 1e-6;
    std::printf("%s ctx %lld rows %lld + %lld spread %.1f: error / sum |terms| warp %.1e, matrix cores %.1e; %lld wrong cells",
                ok ? "OK  " : "FAIL", (long long) ctx, (long long) pos0, (long long) nq, spread, ea, eb, (long long) bad);
    if (bench) {
        float ms[2];
        for (int v = 0; v < 2; ++v) {
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "event");
            ck(cudaEventCreate(&e1), "event");
            ck(cudaEventRecord(e0, str), "event");
            for (int r = 0; r < 50; ++r)
                if (v == 0) k::qsa_block_scores(dp, dd, dq, ds, nq, mb, s, da, str, active);
                else k::qsa_block_scores_tc(dp, dd, dq, ds, nq, mb, s, db, str, active);
            ck(cudaEventRecord(e1, str), "event");
            ck(cudaEventSynchronize(e1), "time");
            ck(cudaEventElapsedTime(&ms[v], e0, e1), "event");
        }
        std::printf("; %.3f -> %.3f ms (%.1fx)", ms[0] / 50, ms[1] / 50, ms[0] / ms[1]);
    }
    std::printf("\n");
    for (void* p : {(void*) dp, (void*) dd, (void*) dq, (void*) da, (void*) db, (void*) ds}) ck(cudaFree(p), "free");
    ck(cudaStreamDestroy(str), "stream");
    return ok;
}

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    bool ok = true;
    if (bench) {
        for (int64_t n : {4096, 32768, 65536, 131072}) ok &= run(n, n - 256, 256, 0.0f, true);
        return ok ? 0 : 1;
    }
    ok &= run(32768, 2048, 256, 0.0f, false);    // n_bid grows through the group
    ok &= run(32768, 2051, 1, 0.5f, false);
    ok &= run(32768, 4090, 17, 0.5f, false);
    ok &= run(8192, 8192 - 77, 77, 1.0f, false);   // the context's last blocks
    ok &= run(32768, 32768 - 256, 256, 0.5f, false);
    ok &= run(131072, 100000, 40, 0.0f, false);
    std::printf(ok ? "all OK\n" : "FAILED\n");
    return ok ? 0 : 1;
}
