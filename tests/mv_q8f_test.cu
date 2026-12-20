// glmf::mv with kTypeQ8F - Q8_0 rows (the GGUF's 34-byte blocks) against float activations - against a double
// reference on the CPU: random rows and inputs, a bias and an alpha, several jobs in one call (GPU, no model).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "strata/kernels/glm_fast.hpp"

namespace gf = strata::kernels::glmf;

namespace {

int g_fail = 0;

uint16_t f16_bits(float v) {   // (a value a half holds exactly: the scales below are k / 2048, k < 2048)
    __half h = __float2half(v);
    uint16_t b;
    std::memcpy(&b, &h, 2);
    return b;
}

template<class T> T* dev(const std::vector<T>& v) {
    T* p = nullptr;
    cudaMalloc(&p, v.size() * sizeof(T));
    cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}

struct Case { int n_in, n_out; };

void run(const std::vector<Case>& cases, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> q(-127, 127), sc(1, 2047);
    std::normal_distribution<float> nx(0.0f, 1.5f);
    const float alpha = 0.75f;
    std::vector<gf::MvJob> jobs;
    std::vector<std::vector<double>> refs;
    std::vector<float*> ys;
    std::vector<void*> frees;
    for (const Case& c : cases) {
        const int nb = c.n_in / 32;
        std::vector<uint8_t> w((size_t) c.n_out * nb * 34);
        std::vector<float> x((size_t) c.n_in), bias((size_t) c.n_out);
        for (auto& v : x) v = nx(rng);
        for (auto& v : bias) v = nx(rng);
        std::vector<double> ref((size_t) c.n_out);
        for (int r = 0; r < c.n_out; ++r) {
            double s = 0.0;
            for (int b = 0; b < nb; ++b) {
                uint8_t* blk = w.data() + ((size_t) r * nb + b) * 34;
                const float d = (float) sc(rng) / 2048.0f;
                const uint16_t h = f16_bits(d);
                std::memcpy(blk, &h, 2);
                for (int i = 0; i < 32; ++i) {
                    const int8_t v = (int8_t) q(rng);
                    blk[2 + i] = (uint8_t) v;
                    s += (double) d * v * (double) x[(size_t) b * 32 + i];
                }
            }
            ref[(size_t) r] = alpha * s + bias[(size_t) r];
        }
        gf::MvJob j;
        uint8_t* dw = dev(w);
        float* dx = dev(x);
        float* db = dev(bias);
        float* dy = nullptr;
        cudaMalloc(&dy, (size_t) c.n_out * sizeof(float));
        j.w = dw;
        j.xf = dx;
        j.y = dy;
        j.bias = db;
        j.alpha = alpha;
        j.type = gf::kTypeQ8F;
        j.n_in = c.n_in;
        j.n_out = c.n_out;
        jobs.push_back(j);
        refs.push_back(ref);
        ys.push_back(dy);
        frees.insert(frees.end(), {(void*) dw, (void*) dx, (void*) db, (void*) dy});
    }
    const bool ok = gf::mv(jobs.data(), (int) jobs.size(), 0);
    cudaDeviceSynchronize();
    for (size_t i = 0; i < cases.size(); ++i) {
        std::vector<float> got((size_t) cases[i].n_out);
        cudaMemcpy(got.data(), ys[i], got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        double worst = 0.0, scale = 0.0;
        for (size_t r = 0; r < got.size(); ++r) {
            worst = std::fmax(worst, std::fabs((double) got[r] - refs[i][r]));
            scale = std::fmax(scale, std::fabs(refs[i][r]));
        }
        const bool pass = ok && worst <= 2e-5 * scale;
        std::printf("  q8f %5d x %5d (%zu job%s): worst %.3g of %.3g  %s\n", cases[i].n_out, cases[i].n_in, cases.size(),
                    cases.size() > 1 ? "s" : "", worst, scale, pass ? "ok" : "FAIL");
        if (!pass) ++g_fail;
    }
    for (void* p : frees) cudaFree(p);
}

}  // namespace

int main() {
    run({{2688, 7}}, 1);                         // (fewer rows than a block's warps)
    run({{2688, 1000}}, 2);
    run({{32, 9}, {64, 300}}, 3);                // (a row of one block: 31 idle lanes)
    run({{2688, 4096}, {4096, 2688}, {3712, 2688}}, 4);   // Cascade-3's widths, three jobs in one launch
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::printf("CUDA: %s  FAIL\n", cudaGetErrorString(e));
        ++g_fail;
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
