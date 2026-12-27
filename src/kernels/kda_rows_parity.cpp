// kda_rows_parity: a KDA layer's prompt recurrence, four rows a step (kda_rec_split, kv_split 0), against kda_rec (a row
// a step) and FP64: outputs, final state, time.  Usage: kda_rows_parity [reps=10]
#include "strata/kernels/glm_batch.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace gb = strata::kernels::glmb;
namespace {
using V = std::vector<float>;
void ck(cudaError_t e) { if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(2); } }
template <class T> T* dev(size_t n) { T* d = nullptr; ck(cudaMalloc((void**) &d, n * sizeof(T))); return d; }
void put(float* d, const V& h) { ck(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice)); }
V get(const float* d, size_t n) { V h(n); ck(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); return h; }
double h2d(uint16_t u) {
    const int e = (u >> 10) & 31; const double m = u & 1023;
    const double v = e == 0 ? std::ldexp(m, -24) : std::ldexp(1024.0 + m, e - 25);
    return u & 0x8000 ? -v : v;
}
double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }
template <class A> double rel(const A& a, const std::vector<double>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < b.size(); ++i) { n += (a[i] - b[i]) * (a[i] - b[i]); d += b[i] * b[i]; }
    return std::sqrt(n / d);
}
bool run(int T, int reps, std::mt19937& rng) {
    const int H = 64, D = 128; const size_t DI = H * D, N = T * DI; const float lb = -5.0f, eps = 1e-5f;
    std::normal_distribution<float> nd(0, 1);
    const auto rnd = [&](size_t n, float s, float m) { V x(n); for (auto& y : x) y = nd(rng) * s + m; return x; };
    const V q = rnd(N, 1, 0), k = rnd(N, 1, 0), v = rnd(N, 1, 0), g1 = rnd(N, 2, 2), g2 = rnd(N, 1, 0), be = rnd((size_t) T * H, 1, 0),
            dt = rnd(DI, 1, 0), sa = rnd(H, 0.2f, 1), nw = rnd(D, 0.1f, 1), st = rnd((size_t) H * D * D, 0.1f, 0);
    float *dq = dev<float>(N), *dk = dev<float>(N), *dv = dev<float>(N), *d1 = dev<float>(N), *d2 = dev<float>(N),
          *db = dev<float>(be.size()), *dd = dev<float>(DI), *da = dev<float>(H), *dn = dev<float>(D), *ds = dev<float>(st.size());
    uint16_t* o = dev<uint16_t>(N);
    put(d2, g2); put(db, be); put(dd, dt); put(da, sa); put(dn, nw);
    std::vector<double> out[2], S[2]; double us[2];
    for (int m = 0; m < 2; ++m) {
        double t = 0;
        for (int r = 0; r < reps + 1; ++r) {   // (the split form writes its inputs: put again before each)
            put(dq, q); put(dk, k); put(dv, v); put(d1, g1); put(ds, st);
            ck(cudaDeviceSynchronize());
            const auto t0 = std::chrono::steady_clock::now();
            if (m) gb::kda_rec_split(dq, dk, dv, d1, dd, da, lb, db, ds, d2, dn, eps, H, T, o, nullptr);
            else gb::kda_rec(dq, dk, dv, d1, dd, da, lb, db, ds, d2, dn, eps, H, T, o, nullptr);
            ck(cudaDeviceSynchronize());
            if (r) t += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        }
        us[m] = t / reps;
        std::vector<uint16_t> h(N); ck(cudaMemcpy(h.data(), o, N * 2, cudaMemcpyDeviceToHost));
        out[m].resize(N); for (size_t i = 0; i < N; ++i) out[m][i] = h2d(h[i]);
        const V x = get(ds, st.size()); S[m].assign(x.begin(), x.end());
    }
    double eo[2] = {}, es[2] = {};
    for (int h : {0, 37}) {   // FP64: two heads
        std::vector<double> s(st.begin() + (size_t) h * D * D, st.begin() + (size_t) (h + 1) * D * D), ref((size_t) T * D);
        for (int t = 0; t < T; ++t) {
            const size_t b = t * DI + (size_t) h * D;
            double nq = 0, nk = 0, A[128] = {}, O[128] = {}, ss = 0;
            for (int i = 0; i < D; ++i) { nq += (double) q[b + i] * q[b + i]; nk += (double) k[b + i] * k[b + i]; }
            nq = 1 / std::sqrt(nq + 1e-6); nk = 1 / std::sqrt(nk + 1e-6);
            for (int i = 0; i < D; ++i) {
                const double dc = std::exp(lb * sig(-((double) g1[b + i] + dt[h * D + i]) * sa[h]));
                for (int j = 0; j < D; ++j) A[j] += (s[i * D + j] *= dc) * k[b + i] * nk;
            }
            const double bt = sig(be[(size_t) t * H + h]);
            for (int i = 0; i < D; ++i)
                for (int j = 0; j < D; ++j) O[j] += (s[i * D + j] += k[b + i] * nk * bt * (v[b + j] - A[j])) * q[b + i] * nq;
            for (int j = 0; j < D; ++j) ss += O[j] * O[j] / D;
            for (int j = 0; j < D; ++j) ref[(size_t) t * D + j] = O[j] / std::sqrt((double) D) / std::sqrt(ss / D + eps) * nw[j] * sig(g2[b + j]);
        }
        for (int m = 0; m < 2; ++m) {
            std::vector<double> a((size_t) T * D);
            for (int t = 0; t < T; ++t) for (int j = 0; j < D; ++j) a[(size_t) t * D + j] = out[m][t * DI + (size_t) h * D + j];
            eo[m] = std::max(eo[m], rel(a, ref));
            es[m] = std::max(es[m], rel(std::vector<double>(S[m].begin() + (size_t) h * D * D, S[m].begin() + (size_t) (h + 1) * D * D), s));
        }
    }
    const double dn_o = rel(out[1], out[0]), dn_s = rel(S[1], S[0]);   // every head, new against old
    const bool ok = std::isfinite(dn_o) && eo[1] < std::max(1.2 * eo[0], 1e-6) && es[1] < std::max(1.5 * es[0], 2e-6) && dn_o < 1e-3 && dn_s < 1e-5;
    std::printf("T %d: FP64 rel. error outputs old %.2e new %.2e, state old %.2e new %.2e; new-old %.1e / %.1e; %.0f -> %.0f us (%.2fx) %s\n",
                T, eo[0], eo[1], es[0], es[1], dn_o, dn_s, us[0], us[1], us[0] / us[1], ok ? "OK" : "FAIL");
    for (float* p : {dq, dk, dv, d1, d2, db, dd, da, dn, ds}) cudaFree(p);
    cudaFree(o);
    return ok;
}
}  // namespace
int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 10;
    std::mt19937 rng(7);
    bool ok = true;
    for (int T : {2048, 1023, 34, 32}) ok = run(T, reps, rng) && ok;
    std::printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
