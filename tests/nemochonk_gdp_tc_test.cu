// gdp_tc (BF16 tensor cores) against gdp_scan (FP32, a row at a time): the outputs' and the state's relative error, and the time
#include "strata/kernels/nemochonk_gdp_tc.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace nk = strata::kernels::nc;
int main() {
    constexpr int H = 12, R = 3, D = 128, V = 64, C = H * (D * (1 + R) + V * R);
    if (!nk::gdp_tc_ok(H, R)) { std::printf("skipped: this device does not run gdp_tc\n"); return 0; }
    cudaStream_t s; cudaStreamCreate(&s);
    int bad = 0;
    for (const int T : {1, 15, 16, 17, 100, 777, 4096}) {
        std::mt19937 rng(T);
        std::normal_distribution<float> nd;
        const auto up = [&](size_t n, float mul, float add) {
            std::vector<float> h(n);
            for (auto& x : h) x = nd(rng) * mul + add;
            float* d; cudaMalloc((void**) &d, n * 4); cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice);
            return d;
        };
        float *cv = up((size_t) T * C, 1, 0), *be = up((size_t) T * H * R, 1, 0), *al = up((size_t) T * H, 1, 0),
              *dt = up(H, 1, -4), *sa = up(H, 0.1f, -1), *ga = up((size_t) T * H * V, 1, 0), *nw = up(H * V, 0.1f, 1),
              *s0 = up(H * V * D, 0.1f, 0), *s1 = up(H * V * D, 0, 0), *y0 = up((size_t) T * H * V, 0, 0),
              *y1 = up((size_t) T * H * V, 0, 0);
        cudaMemcpy(s1, s0, (size_t) H * V * D * 4, cudaMemcpyDeviceToDevice);
        const size_t sb = nk::gdp_tc_bytes(H, T > 1000 ? 1024 : T);   // (strips)
        void* sc; cudaMalloc(&sc, sb);
        const auto err = [&](const float* a, const float* b, size_t n) {
            std::vector<float> x(n), y(n);
            cudaMemcpy(x.data(), a, n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(y.data(), b, n * 4, cudaMemcpyDeviceToHost);
            double e = 0, m = 0;
            for (size_t i = 0; i < n; ++i) { e += (double) (x[i] - y[i]) * (x[i] - y[i]); m += (double) x[i] * x[i]; }
            return std::sqrt(e / m);
        };
        nk::gdp_scan(cv, C, be, al, dt, sa, -10.0f, ga, nw, 1e-6f, H, R, T, s0, y0, s);
        cudaStreamSynchronize(s);
        double ms = 1e9;
        std::vector<float> keep((size_t) H * V * D);
        cudaMemcpy(keep.data(), s1, keep.size() * 4, cudaMemcpyDeviceToHost);
        bool ok = true;
        for (int i = 0; i < 5; ++i) {
            cudaMemcpy(s1, keep.data(), keep.size() * 4, cudaMemcpyHostToDevice);
            const auto t0 = std::chrono::steady_clock::now();
            ok = nk::gdp_tc(cv, C, be, al, dt, sa, -10.0f, ga, nw, 1e-6f, H, R, T, sc, sb, s1, y1, s) && ok;
            ok = cudaStreamSynchronize(s) == cudaSuccess && ok;
            ms = std::min(ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        const double ey = err(y0, y1, (size_t) T * H * V), es = err(s0, s1, (size_t) H * V * D);
        const bool good = ok && ey < 2e-2 && es < 2e-2;   // (NaN: not good)
        std::printf("T %5d  y %.2e  state %.2e  %.3f ms  %s\n", T, ey, es, ms, good ? "ok" : "BAD");
        bad += !good;
        for (void* p : {(void*) cv, (void*) be, (void*) al, (void*) dt, (void*) sa, (void*) ga, (void*) nw, (void*) s0, (void*) s1, (void*) y0, (void*) y1, sc}) cudaFree(p);
    }
    return bad != 0;
}
