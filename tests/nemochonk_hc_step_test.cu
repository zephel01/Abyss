// nemochonk_hc_step_test: hc_step over prompt rows (the shortcut's read into R's 4th slot, FP16 of x) against
// hc_write_rows + two hc_read_rows, byte for byte
#include "strata/kernels/nemochonk_fast.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
namespace nk = strata::kernels::nc;
template <class T> T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
int main() {
    std::mt19937 g(7);
    std::normal_distribution<float> nd;
    int bad = 0;
    for (int hc : {2, 3})
        for (int E : {2048, 4096, 5120})
            for (int T : {1, 37, 600})
                for (int mode = 0; mode < 4; ++mode) {   // bit 0: the write, bit 1: the shortcut's read
                    const int ld = 4 * E;
                    const auto rnd = [&](size_t n) { std::vector<float> v(n); for (auto& x : v) x = nd(g); return v; };
                    const auto R0 = rnd((size_t) T * ld);
                    float *Ra = dev(R0), *Rb = dev(R0), *u = dev(rnd((size_t) T * E)), *M = dev(rnd(hc * hc)), *w = dev(rnd(hc)),
                          *r0 = dev(rnd(hc)), *r1 = dev(rnd(hc)), *n0 = dev(rnd(E)), *n1 = dev(rnd(E));
                    const std::vector<float> z((size_t) T * E, 0.0f);
                    const std::vector<uint16_t> z16((size_t) T * E, 0);
                    float *xa = dev(z), *xb = dev(z);
                    uint16_t *ha = dev(z16), *hb = dev(z16);
                    const bool wr = mode & 1, sc = mode & 2;
                    if (wr) nk::hc_write_rows(Ra, ld, M, w, u, E, hc, E, T, nullptr);
                    if (sc) nk::hc_read_rows(Ra, ld, r0, n0, 1e-5f, hc, E, T, Ra + (size_t) 3 * E, ld, nullptr, nullptr);
                    nk::hc_read_rows(Ra, ld, r1, n1, 1e-5f, hc, E, T, xa, E, ha, nullptr);
                    nk::HcRead a{}, b{};
                    if (sc) { a.w = r0; a.norm_w = n0; a.x = Rb + (size_t) 3 * E; a.ldx = ld; }
                    b.w = r1; b.norm_w = n1; b.x = xb; b.x16 = hb;
                    if (!nk::hc_step(Rb, ld, wr ? M : nullptr, w, u, E, a, b, 1e-5f, hc, E, T, nullptr)) ++bad;
                    cudaDeviceSynchronize();
                    const size_t nR = (size_t) T * ld, nx = (size_t) T * E;
                    const bool same = memcmp(host(Ra, nR).data(), host(Rb, nR).data(), nR * 4) == 0 &&
                                      memcmp(host(xa, nx).data(), host(xb, nx).data(), nx * 4) == 0 &&
                                      memcmp(host(ha, nx).data(), host(hb, nx).data(), nx * 2) == 0;
                    if (!same) { ++bad; printf("differs: hc %d E %d T %d mode %d\n", hc, E, T, mode); }
                    for (float* p : {Ra, Rb, u, M, w, r0, r1, n0, n1, xa, xb}) cudaFree(p);
                    cudaFree(ha); cudaFree(hb);
                }
    printf("hc_step rows: %d of 72 cases bad, %s\n", bad, cudaGetErrorString(cudaGetLastError()));
    return bad != 0;
}
