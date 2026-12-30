// tests/hip/norm_long.cpp - rms_norm_weighted's kernel for a few long rows (a block a row) against the one for many rows:
// the same rows alone and among 12 (more than the long kernel takes), with and without weights, bit by bit.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace strata::kernels {
void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream);
}

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    int bad = 0, n = 0;
    for (const int cols : {1024, 1030, 2048, 2560, 5000, 8192}) {
        for (const int rows : {1, 2, 5, 8}) {
            for (const bool weighted : {true, false}) {
                std::vector<float> x((size_t) 12 * cols), w(cols), a((size_t) rows * cols), b(x.size());
                for (float& v : x) v = nd(rng);
                for (float& v : w) v = nd(rng);
                float *dx, *dy, *dw;
                if (cudaMalloc(&dx, a.size() * 4) != cudaSuccess || cudaMalloc(&dy, x.size() * 4) != cudaSuccess ||
                    cudaMalloc(&dw, w.size() * 4) != cudaSuccess) return 2;
                cudaMemcpy(dx, x.data(), a.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dy, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dw, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
                strata::kernels::rms_norm_weighted(dx, weighted ? dw : nullptr, rows, cols, 1e-6f, nullptr);
                strata::kernels::rms_norm_weighted(dy, weighted ? dw : nullptr, 12, cols, 1e-6f, nullptr);
                if (cudaMemcpy(a.data(), dx, a.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(b.data(), dy, b.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
                const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0 && std::memcmp(a.data(), x.data(), a.size() * 4) != 0;
                if (!same) { ++bad; std::printf("cols %d rows %d weights %d: differ\n", cols, rows, (int) weighted); }
                ++n;
                cudaFree(dx); cudaFree(dy); cudaFree(dw);
            }
        }
    }
    std::printf("hip_norm_long: %d of %d cases the same bits\n", n - bad, n);
    return bad ? 1 : 0;
}
