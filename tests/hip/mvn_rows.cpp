// A verify window's dense GEMVs (gf::mvn_mv) against mv() a column: every column's sums must be the same bits, whatever
// the rows a wave (mv_tune's rows_wave).  Synthetic Q8_0 / Q6_K / Q4_K / BF16 / Q8F / F32 rows at Qwen4's shapes, no model.
#include "strata/kernels/glm_fast.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace gf = strata::kernels::glmf;
namespace {
void check(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e)); std::exit(2); }
}
uint16_t half(float f) { return std::bit_cast<uint16_t>(__float2half(f)); }
size_t row_bytes(int t, int n) {
    switch (t) {
        case gf::kTypeF32: return (size_t) n * 4;
        case gf::kTypeBF16: return (size_t) n * 2;
        case 8: case gf::kTypeQ8F: return (size_t) (n / 32) * 34;
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
    }
    std::abort();
}
// random weights with finite scales
std::vector<uint8_t> weights(int t, int n_in, int n_out, std::mt19937& rng) {
    std::vector<uint8_t> w(row_bytes(t, n_in) * (size_t) n_out);
    std::normal_distribution<float> nd(0.f, 0.05f);
    if (t == gf::kTypeF32) { for (size_t i = 0; i < w.size(); i += 4) { const float f = nd(rng); std::memcpy(&w[i], &f, 4); } return w; }
    if (t == gf::kTypeBF16) {
        for (size_t i = 0; i < w.size(); i += 2) { const uint16_t h = (uint16_t) (std::bit_cast<uint32_t>(nd(rng)) >> 16); std::memcpy(&w[i], &h, 2); }
        return w;
    }
    for (auto& b : w) b = (uint8_t) rng();
    const auto scale = [&] { return half((float) (1 + rng() % 1024) / 65536.f); };
    const size_t bs = t == 12 ? sizeof(block_q4_K) : t == 14 ? sizeof(block_q6_K) : 34;
    for (size_t i = 0; i < w.size(); i += bs) {
        const uint16_t d = scale(), m = scale();
        if (t == 14) std::memcpy(&w[i + bs - 2], &d, 2);
        else std::memcpy(&w[i], &d, 2);
        if (t == 12) std::memcpy(&w[i + 2], &m, 2);
    }
    return w;
}
}

int main() {
    int nd = 0;
    if (hipGetDeviceCount(&nd) != hipSuccess || nd == 0) { std::puts("no HIP device"); return 77; }
    hipStream_t s;
    check(hipStreamCreate(&s), "stream");
    struct Case { int type, n_in, n_out; };
    const Case cases[] = {{8, 4096, 2048}, {8, 2048, 1024}, {8, 8192, 260}, {8, 2048, 64}, {8, 512, 33}, {14, 2048, 1536},
                          {12, 2048, 1024}, {gf::kTypeBF16, 2048, 640}, {gf::kTypeBF16, 256, 8192}, {gf::kTypeF32, 2048, 257},
                          {gf::kTypeQ8F, 256, 8192}, {gf::kTypeQ8F, 256, 30}};
    std::mt19937 rng(7);
    constexpr int NC = 5;
    bool ok = true;
    for (const Case& c : cases) {
        const auto w = weights(c.type, c.n_in, c.n_out, rng);
        std::vector<float> x((size_t) NC * c.n_in);
        std::normal_distribution<float> dist(0.f, 1.f);
        for (auto& v : x) v = dist(rng);
        void *dw, *dx, *dq, *dy, *dr;
        const size_t q8 = (size_t) c.n_in / 32 * sizeof(block_q8_1), yb = (size_t) c.n_out * 4;
        check(hipMalloc(&dw, w.size()), "w"); check(hipMalloc(&dx, x.size() * 4), "x"); check(hipMalloc(&dq, q8 * NC), "xq");
        check(hipMalloc(&dy, yb * NC), "y"); check(hipMalloc(&dr, yb * NC), "ref");
        check(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice), "H2D");
        check(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice), "H2D");
        gf::quantize_q8_1((const float*) dx, dq, NC * c.n_in, s);
        for (int k = 0; k < NC; ++k) {
            gf::MvJob j = {dw, (const uint8_t*) dq + (size_t) k * q8, (const float*) dx + (size_t) k * c.n_in,
                           (float*) dr + (size_t) k * c.n_out, nullptr, 1.0f, c.type, c.n_in, c.n_out};
            if (!gf::mv(&j, 1, s)) return 1;
        }
        for (int nc = 2; nc <= NC; ++nc) {
            check(hipMemset(dy, 0xff, yb * NC), "memset");
            gf::MvJob j = {dw, dq, (const float*) dx, (float*) dy, nullptr, 1.0f, c.type, c.n_in, c.n_out};
            if (!gf::mvn_mv(&j, 1, nc, s)) return 1;
            check(hipStreamSynchronize(s), "sync");
            std::vector<uint32_t> a((size_t) nc * c.n_out), b(a.size());
            check(hipMemcpy(a.data(), dr, a.size() * 4, hipMemcpyDeviceToHost), "D2H");
            check(hipMemcpy(b.data(), dy, b.size() * 4, hipMemcpyDeviceToHost), "D2H");
            size_t bad = 0;
            for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
            ok = ok && bad == 0;
            std::printf("type %d %d x %d, %d columns: %zu of %zu differ %s\n", c.type, c.n_in, c.n_out, nc, bad, a.size(), bad ? "FAIL" : "ok");
        }
        for (void* p : {dw, dx, dq, dy, dr}) check(hipFree(p), "free");
    }
    ok = ok && gf::launch_errors() == 0;
    std::puts(ok ? "hip_mvn_rows: PASS" : "hip_mvn_rows: FAIL");
    return ok ? 0 : 1;
}
