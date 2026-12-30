// tests/fp4_sparse_down_test.cu - the column-major MXFP4 down product (kernels/fp4_sparse_down.hpp) against a scalar
// reference: the device's kernel (one column and a window), the CPU lane's rows, and the way back to rows, on random weights
// and ReLU^2-like codes (most of them zero; one expert with none in use, one absent from the plan).
#include "strata/kernels/cpu/lane_q81.hpp"
#include "strata/kernels/fp4_sparse_down.hpp"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    using namespace strata::kernels;
    constexpr int E = 768, FF = 4096, K = 10, T = 3, NG = FF / 32;
    const size_t DN = (size_t) E * NG * 17, OFF = 256, ST = OFF + DN;
    static const int val[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    std::mt19937 rng(7);
    std::vector<uint8_t> rows(ST * K), cols;
    for (auto& b : rows) b = (uint8_t) rng();
    for (int k = 0; k < K; ++k)
        for (size_t i = 0; i < DN; i += 17) rows[k * ST + OFF + i] = (uint8_t) (112 + rng() % 12);
    cols = rows;
    for (int k = 0; k < K; ++k) cpu::fp4_colmajor(cols.data() + k * ST + OFF, E, FF);
    std::vector<uint8_t> hq((size_t) T * K * NG * 36, 0);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k)
            for (int g = 0; g < NG; ++g) {
                uint8_t* b = hq.data() + ((size_t) (t * K + k) * NG + g) * 36;
                const __half d = __float2half(0.001f * (1 + rng() % 90));
                std::memcpy(b, &d, 2);
                const unsigned dens = k == 3 ? 0 : k == 5 ? 100 : g % 7 == 0 ? 0 : 12;   // (percent)
                for (int i = 0; i < 32; ++i) b[4 + i] = rng() % 100 < dens ? (uint8_t) (1 + rng() % 127) : 0;
            }
    std::vector<double> ref((size_t) T * K * E, 0.0);
    std::vector<float> ref_mag((size_t) T * E, 0.0f), w((size_t) T * K);
    for (auto& x : w) x = 0.05f + (rng() % 100) * 0.002f;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k)
            for (int r = 0; r < E; ++r)
                for (int g = 0; g < NG; ++g) {
                    const uint8_t* q = hq.data() + ((size_t) (t * K + k) * NG + g) * 36;
                    const uint8_t* b = rows.data() + k * ST + OFF + ((size_t) r * NG + g) * 17;
                    __half d;
                    std::memcpy(&d, q, 2);
                    int s = 0;
                    for (int i = 0; i < 16; ++i) s += val[b[1 + i] & 15] * q[4 + i] + val[b[1 + i] >> 4] * q[20 + i];
                    ref[(size_t) (t * K + k) * E + r] += std::ldexp(0.5, (int) b[0] - 127) * (double) __half2float(d) * s;
                }
    int bad = 0;
    // the CPU lane
    std::vector<float> cpu((size_t) T * K * E);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            std::vector<uint8_t> act(cpu::lane_q81_act_bytes(FF));
            cpu::lane_q81_from_blocks(hq.data() + (size_t) (t * K + k) * NG * 36, FF, act.data());
            const void* a = act.data();
            float* o = cpu.data() + (size_t) (t * K + k) * E;
            for (int r = 0; r < E; r += 64) cpu::fp4_colmajor_rows(cols.data() + k * ST + OFF, E, FF, &a, 1, &o, r, r + 64);
        }
    const auto differ = [&](const char* what, double x, double r, double scale) {
        if (std::fabs(x - r) > 2e-5 * scale + 1e-9 && bad++ < 5) std::printf("  %s: %g, reference %g\n", what, x, r);
    };
    std::vector<double> mag((size_t) T * K, 0.0);
    for (size_t i = 0; i < ref.size(); ++i) mag[i / E] = std::max(mag[i / E], std::fabs(ref[i]));
    for (size_t i = 0; i < ref.size(); ++i) differ("cpu", cpu[i], ref[i], mag[i / E]);
    // the device
    uint8_t *dw, *dh, *back;
    float *dout, *part, *dwt;
    unsigned* cnt;
    unsigned long long* pp;
    glmf::MoeColArgs* ca;
    int* bounds;
    cudaMalloc(&dw, cols.size()); cudaMalloc(&dh, hq.size()); cudaMalloc(&back, (size_t) K * DN);
    cudaMalloc(&dout, T * E * 4); cudaMalloc(&part, T * K * E * 4); cudaMalloc(&dwt, T * K * 4); cudaMalloc(&cnt, T * E);
    cudaMalloc(&pp, T * K * 8); cudaMalloc(&ca, T * sizeof(*ca)); cudaMalloc(&bounds, (K + 1) * 4);
    cudaMemset(cnt, 0, T * E);
    cudaMemcpy(dw, cols.data(), cols.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dh, hq.data(), hq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dwt, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
    std::vector<unsigned long long> hp((size_t) T * K);
    std::vector<glmf::MoeColArgs> hc(T);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) hp[(size_t) t * K + k] = k == 7 ? 0ull : (unsigned long long) (dw + k * ST);
        hc[t].plan_ptr = pp + t * K;
        hc[t].plan_w = dwt + t * K;
    }
    cudaMemcpy(pp, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(ca, hc.data(), T * sizeof(*ca), cudaMemcpyHostToDevice);
    std::vector<float> got((size_t) T * E), one(E), again((size_t) T * E);
    fp4s::Args a;
    a.k = K; a.n_embd = E; a.n_ff = FF; a.down_off = OFF; a.hq = dh; a.out = dout; a.part = part; a.cnt = cnt;
    a.plan_ptr = pp; a.plan_w = dwt;
    if (!fp4s::down(a, 1, nullptr)) ++bad;
    cudaMemcpy(one.data(), dout, E * 4, cudaMemcpyDeviceToHost);
    a.cols = ca; a.hq_cs = (size_t) K * NG * 36; a.out_cs = E;
    for (int i = 0; i < 2; ++i) {
        if (!fp4s::down(a, T, nullptr)) ++bad;
        cudaMemcpy(i ? again.data() : got.data(), dout, T * E * 4, cudaMemcpyDeviceToHost);
    }
    int not_same = std::memcmp(one.data(), got.data(), E * 4) != 0 || std::memcmp(again.data(), got.data(), T * E * 4) != 0, lane_bits = 0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < E; ++r) {
            double s = 0, m = 0;
            float c = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (k == 7) continue;
                s += w[t * K + k] * ref[(size_t) (t * K + k) * E + r];
                m += w[t * K + k] * mag[t * K + k];
                c = fmaf(w[t * K + k], cpu[(size_t) (t * K + k) * E + r], c);
            }
            differ("device", got[(size_t) t * E + r], s, m);
            lane_bits += c != got[(size_t) t * E + r];
        }
    std::vector<int> hb(K + 1);
    for (int k = 0; k <= K; ++k) hb[k] = k;
    cudaMemcpy(bounds, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);
    fp4s::to_rows(dw + OFF, ST, back, DN, K, E, FF, bounds, nullptr);
    std::vector<uint8_t> hk((size_t) K * DN);
    if (cudaMemcpy(hk.data(), back, hk.size(), cudaMemcpyDeviceToHost) != cudaSuccess) ++bad;
    int back_bad = 0;
    for (int k = 0; k < K; ++k) back_bad += std::memcmp(hk.data() + k * DN, rows.data() + k * ST + OFF, DN) != 0;
    std::printf("fp4_sparse_down_test: %d values off, window / repeat bits %s, %d of %d sums differ CPU / GPU in a bit, %d experts wrong back in rows\n",
                bad, not_same ? "DIFFER" : "same", lane_bits, T * E, back_bad);
    return bad || not_same || back_bad;
}
