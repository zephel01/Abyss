// A verify window's mHC reads in one launch (gf::hc_cols) against hc() a column: every output's bits (R_new, pre, post,
// comb, x, xq), and the time of both.  Random residuals and weights, DeepSeek V4.1's width by default.
//   hc_cols_parity [repeats, default 200] [n_embd, default 5120]
#include "strata/kernels/glm_fast.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gf = strata::kernels::glmf;

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::max(1, std::atoi(argv[1])) : 200;
    const int E = argc > 2 ? std::atoi(argv[2]) : 5120;
    constexpr int kCols = gf::kHcCols, kHc = 4, kMix = 24;
    if (E < 512 || E % 512 != 0) { std::fprintf(stderr, "n_embd: a multiple of 512\n"); return 2; }
    std::mt19937 rng(1214);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // inputs [weights | scale | base | norm | per column: block_out, R_old, post_in, comb_in, pre_use], outputs per column
    const size_t HE = (size_t) kHc * E, col_in = E + HE + 4 + 16 + 4, q = (size_t) E / 32 * 36 / 4;
    const size_t col_out = HE + 4 + 4 + 16 + E + q, part = HE / 512 * 36 + 64;
    std::vector<uint16_t> w(kMix * HE);
    for (auto& v : w) { const float f = nd(rng) * 0.01f; uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
    std::vector<float> in(3 + kMix + E + col_in * kCols);
    for (float& v : in) v = nd(rng);
    for (int i = 0; i < E; ++i) in[3 + kMix + i] = 1.0f + 0.1f * in[3 + kMix + i];
    uint16_t* dw = nullptr;
    float *di = nullptr, *dout = nullptr, *dp = nullptr;
    unsigned int* dc = nullptr;
    const size_t out_b = col_out * kCols * 4;
    if (cudaMalloc((void**) &dw, w.size() * 2) || cudaMalloc((void**) &di, in.size() * 4) || cudaMalloc((void**) &dout, out_b) ||
        cudaMalloc((void**) &dp, part * kCols * 4) || cudaMalloc((void**) &dc, kCols * 64)) {
        std::fprintf(stderr, "no VRAM\n");
        return 2;
    }
    cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(di, in.data(), in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dc, 0, kCols * 64);
    cudaStream_t s;
    if (cudaStreamCreate(&s) != cudaSuccess) return 2;
    int bad = 0;
    for (int write = 0; write < 2; ++write)   // (without and with a block output to write first)
        for (int nc = 1; nc <= kCols; ++nc) {
            gf::HcArgs h[kCols];
            for (int t = 0; t < nc; ++t) {
                const float* ci = di + 3 + kMix + E + col_in * t;
                float* co = dout + col_out * t;
                gf::HcArgs& a = h[t];
                a.block_out = write ? ci : nullptr;
                a.R_old = ci + E;
                a.post_in = ci + E + HE;
                a.comb_in = a.post_in + 4;
                a.pre_use = a.comb_in + 16;
                a.R_new = co;
                a.pre = co + HE;
                a.post = a.pre + 4;
                a.comb = a.post + 4;
                a.x = a.comb + 16;
                a.xq = a.x + E;
                a.w_fn = dw;
                a.w_scale = di;
                a.w_base = di + 3;
                a.norm_w = di + 3 + kMix;
                a.n_embd = E;
                a.part = dp + part * t;
                a.counter = dc + 16 * t;
            }
            std::vector<uint8_t> r[2];
            double us[2];
            for (int m = 0; m < 2; ++m) {
                cudaMemset(dout, 0, out_b);
                const auto run = [&] {
                    if (m) gf::hc_cols(h, nc, s);
                    else for (int t = 0; t < nc; ++t) gf::hc(h[t], s);
                };
                run();
                cudaStreamSynchronize(s);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < reps; ++i) run();
                cudaStreamSynchronize(s);
                us[m] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
                r[m].resize(out_b);
                cudaMemcpy(r[m].data(), dout, out_b, cudaMemcpyDeviceToHost);
            }
            const bool same = r[0] == r[1];
            bad += !same;
            std::printf("%s %d columns: %6.1f us a launch a column, %6.1f us in one%s\n", write ? "write + read" : "read        ",
                        nc, us[0], us[1], same ? "" : "   DIFFERENT BITS");
        }
    const bool err = gf::launch_errors() != 0;
    std::printf(bad || err ? "FAILED\n" : "PASS: hc_cols has hc()'s bits\n");
    return bad || err ? 1 : 0;
}
