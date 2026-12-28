// src/prefill/q8_dense_parity.cpp - q8d::gemm against the same sums on the host in FP64, and its time. GPU, no model.
#include "strata/prefill/q8_dense.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace q8d = strata::prefill::q8d;
int main() {
    if (!q8d::available()) { std::puts("q8_dense_parity: not on this device (skipped)"); return 0; }
    struct { int N, K, T; } sh[] = {{12288, 2048, 2048}, {4096, 2048, 2048}, {2048, 4096, 2048}, {256, 8192, 2048},
                                    {8192, 256, 2048}, {512, 2048, 2048}, {4, 8192, 300}, {130, 256, 77}, {48, 128, 1}};
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    bool ok = true;
    for (const auto& q : sh) {
        const int64_t N = q.N, K = q.K, T = q.T, nb = N * K / 32;
        std::vector<uint8_t> w((size_t) nb * 34);
        for (int64_t i = 0; i < nb; ++i) {
            const uint16_t sc = (uint16_t) (0x1400 + (rng() & 0x7ff));   // (FP16, ~0.001 - 0.004)
            std::memcpy(&w[(size_t) i * 34], &sc, 2);
            for (int j = 0; j < 32; ++j) w[(size_t) i * 34 + 2 + j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        }
        std::vector<float> x((size_t) T * K);
        for (auto& v : x) v = nd(rng);
        void *dw, *du, *dx, *dq, *dy;
        cudaMalloc(&dw, w.size()); cudaMalloc(&du, q8d::bytes(N, K)); cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dq, q8d::bytes(T, K)); cudaMalloc(&dy, (size_t) T * N * 4);
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(dy, 0x7f, (size_t) T * N * 4);
        q8d::unpack(dw, N, K, du, nullptr);
        q8d::quantize((const float*) dx, K, K, T, dq, nullptr);
        cudaEvent_t e[4];
        for (auto& v : e) cudaEventCreate(&v);
        q8d::gemm(du, N, K, dq, T, (float*) dy, N, nullptr);
        cudaEventRecord(e[0]);
        for (int i = 0; i < 20; ++i) q8d::gemm(du, N, K, dq, T, (float*) dy, N, nullptr);
        cudaEventRecord(e[1]);
        for (int i = 0; i < 20; ++i) q8d::quantize((const float*) dx, K, K, T, dq, nullptr);
        cudaEventRecord(e[2]);
        for (int i = 0; i < 20; ++i) q8d::unpack(dw, N, K, du, nullptr);
        cudaEventRecord(e[3]);
        cudaEventSynchronize(e[3]);
        float g = 0, qt = 0, u = 0;
        cudaEventElapsedTime(&g, e[0], e[1]); cudaEventElapsedTime(&qt, e[1], e[2]); cudaEventElapsedTime(&u, e[2], e[3]);
        std::vector<float> y((size_t) T * N);
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0;   // the error over the row's |x| |w| (a sample of the outputs, the corners among them)
        for (int s = 0; s < 400; ++s) {
            const int64_t t = s < 4 ? (s & 1 ? T - 1 : 0) : rng() % T, n = s < 4 ? (s & 2 ? N - 1 : 0) : rng() % N;
            double sum = 0, mag = 0;
            for (int64_t b = 0; b < K / 32; ++b) {
                const uint8_t* wb = &w[(size_t) (n * (K / 32) + b) * 34];
                uint16_t h;
                std::memcpy(&h, wb, 2);
                const double sw = std::ldexp(1.0 + (h & 1023) / 1024.0, (h >> 10) - 15);
                float mx = 0;
                for (int j = 0; j < 32; ++j) mx = std::max(mx, std::fabs(x[(size_t) (t * K + b * 32 + j)]));
                const float inv = 127.0f / mx;
                int64_t c = 0;
                for (int j = 0; j < 32; ++j) c += (int64_t) std::nearbyintf(x[(size_t) (t * K + b * 32 + j)] * inv) * (int8_t) wb[2 + j];
                sum += (double) c * sw * (double) (mx / 127.0f);
                mag += std::fabs((double) c * sw * (double) (mx / 127.0f));
            }
            worst = std::max(worst, std::fabs(sum - y[(size_t) (t * N + n)]) / (mag + 1e-30));
        }
        const bool good = worst < 2e-6;
        ok = ok && good;
        std::printf("N %5d K %5d T %4d: error %.1e %s | gemm %6.1f us (%4.0f TOPS), quantize %5.1f us, unpack %5.1f us\n", q.N, q.K, q.T,
                    worst, good ? "ok" : "BAD", g * 50, 2.0 * N * K * T / (g * 50) / 1e6, qt * 50, u * 50);
        for (void* p : {dw, du, dx, dq, dy}) cudaFree(p);
    }
    {   // gate_mix against gemm and the same mix on the host
        const int64_t E = 2048, N = 4 * E, K = 256, T = 2048;
        std::vector<uint8_t> w((size_t) (N * K / 32) * 34);
        for (size_t i = 0; i < w.size(); i += 34) {
            const uint16_t sc = (uint16_t) (0x1400 + (rng() & 0x7ff));
            std::memcpy(&w[i], &sc, 2);
            for (int j = 0; j < 32; ++j) w[i + 2 + j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        }
        std::vector<float> lo((size_t) T * K), y((size_t) T * N), x((size_t) T * E);
        for (auto& v : lo) v = nd(rng) * 0.3f;
        std::vector<uint16_t> xn((size_t) T * N), x16((size_t) T * E);
        const auto h2d = [](uint16_t h) { const int e = (h >> 10) & 31; return (h & 0x8000 ? -1.0 : 1.0) * (e ? std::ldexp(1.0 + (h & 1023) / 1024.0, e - 15) : std::ldexp((h & 1023) / 1024.0, -14)); };
        for (auto& v : xn) v = (uint16_t) ((rng() & 0x8000) | (0x3000 + (rng() & 0xfff)));
        void *dw, *du, *dg, *dl, *dq, *dy, *dn, *dx, *dh;
        cudaMalloc(&dw, w.size()); cudaMalloc(&du, q8d::bytes(N, K)); cudaMalloc(&dg, q8d::bytes(N, K)); cudaMalloc(&dl, lo.size() * 4);
        cudaMalloc(&dq, q8d::bytes(T, K)); cudaMalloc(&dy, y.size() * 4); cudaMalloc(&dn, xn.size() * 2); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dh, x16.size() * 2);
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice); cudaMemcpy(dl, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, xn.data(), xn.size() * 2, cudaMemcpyHostToDevice);
        q8d::unpack(dw, N, K, du, nullptr); q8d::unpack(dw, N, K, dg, nullptr, 4);
        q8d::quantize((const float*) dl, K, K, T, dq, nullptr);
        q8d::gemm(du, N, K, dq, T, (float*) dy, N, nullptr);
        const auto mix = [&] { q8d::gate_mix(dg, N, K, dq, T, (const uint16_t*) dn, (float*) dx, (uint16_t*) dh, nullptr); };
        mix();
        cudaEvent_t e[2];
        for (auto& v : e) cudaEventCreate(&v);
        cudaEventRecord(e[0]);
        for (int i = 0; i < 20; ++i) mix();
        cudaEventRecord(e[1]); cudaEventSynchronize(e[1]);
        float ms = 0;
        cudaEventElapsedTime(&ms, e[0], e[1]);
        cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(x.data(), dx, x.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(x16.data(), dh, x16.size() * 2, cudaMemcpyDeviceToHost);
        double worst = 0, w16 = 0;
        for (int64_t t = 0; t < T; t += 7)
            for (int64_t c = 0; c < E; ++c) {
                double m = 0;
                for (int k = 0; k < 4; ++k) m += h2d(xn[(size_t) ((t * 4 + k) * E + c)]) / (1.0 + std::exp(-(double) y[(size_t) ((t * 4 + k) * E + c)]));
                worst = std::max(worst, std::fabs(m / 4 - x[(size_t) (t * E + c)]));
                w16 = std::max(w16, std::fabs(h2d(x16[(size_t) (t * E + c)]) - x[(size_t) (t * E + c)]));
            }
        const bool good = worst < 1e-6 && w16 < 1e-3;
        ok = ok && good;
        std::printf("gate_mix: error %.1e, FP16 copy %.1e %s | %.1f us\n", worst, w16, good ? "ok" : "BAD", ms * 50);
        for (void* p : {dw, du, dg, dl, dq, dy, dn, dx, dh}) cudaFree(p);
    }
    std::puts(ok ? "q8_dense_parity: OK" : "q8_dense_parity: FAILED");
    return ok ? 0 : 1;
}
