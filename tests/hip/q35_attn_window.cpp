// qwen35moe's decode and verify-window attention (q35::attn_decode / attn_window: the keys in chunks, then merged)
// against attn_prompt (the tensor-core kernel; STRATA_Q35_PATTN=1 the FP32 one), on random FP16 caches: a token and windows of 2-8 rows at short and long
// positions, and their times per layer up to 115K positions (32 heads over 2 KV heads, head_dim 256).
// STRATA_Q35_ATTN=1 times the older kernels.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "strata/kernels/qwen35_fast.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(call) do { const auto e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); return 2; } } while (0)

namespace q35 = strata::kernels::q35;

int main() {
    constexpr int kH = 32, kHkv = 2, kD = 256, kCtx = 131072, kRows = 8;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__half> kc((size_t) kCtx * kHkv * kD), vc(kc.size());
    for (auto& x : kc) x = __float2half(nd(rng));
    for (auto& x : vc) x = __float2half(nd(rng));
    std::vector<float> q((size_t) kRows * kH * kD);
    for (auto& x : q) x = nd(rng);

    __half *dk = nullptr, *dv = nullptr;
    float *dq = nullptr, *da = nullptr, *db = nullptr, *dpart = nullptr;
    const size_t part_n = std::max(q35::attn_window_floats(kH, kD, kCtx, kRows), q35::attn_part_floats(kH, kD, kCtx));
    CHECK(hipMalloc(&dk, kc.size() * 2));
    CHECK(hipMalloc(&dv, vc.size() * 2));
    CHECK(hipMalloc(&dq, q.size() * 4));
    CHECK(hipMalloc(&da, q.size() * 4));
    CHECK(hipMalloc(&db, q.size() * 4));
    CHECK(hipMalloc(&dpart, part_n * 4));
    CHECK(hipMemcpy(dk, kc.data(), kc.size() * 2, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dv, vc.data(), vc.size() * 2, hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice));
    const auto* k16 = reinterpret_cast<const uint16_t*>(dk);
    const auto* v16 = reinterpret_cast<const uint16_t*>(dv);
    const float scale = 1.0f / std::sqrt((float) kD);

    int bad = 0;
    float worst_all = 0.0f;
    // the windows / decode are FP32 (~1e-6 of the row scale against FP32); the prompt's tensor-core kernel FP16
    // operands (STRATA_Q35_PATTN=1: the FP32 kernel, 1e-4)
    const char* pm = std::getenv("STRATA_Q35_PATTN");
    const float tol = pm != nullptr && std::atoi(pm) == 1 ? 1e-4f : 1e-2f;
    for (const int64_t p0 : {0LL, 1LL, 31LL, 127LL, 128LL, 255LL, 256LL, 1000LL, 5000LL, 20000LL, 40000LL}) {
        for (int T = 1; T <= kRows; ++T) {
            if (p0 + T > kCtx) continue;
            q35::attn_prompt(dq, k16, v16, kH, kHkv, kD, p0, T, scale, da, nullptr);
            if (T == 1) q35::attn_decode(dq, k16, v16, kH, kHkv, kD, (int) p0 + 1, scale, dpart, db, nullptr);
            else q35::attn_window(dq, k16, v16, kH, kHkv, kD, p0, T, scale, dpart, db, nullptr);
            CHECK(hipDeviceSynchronize());
            std::vector<float> a((size_t) T * kH * kD), b(a.size());
            CHECK(hipMemcpy(a.data(), da, a.size() * 4, hipMemcpyDeviceToHost));
            CHECK(hipMemcpy(b.data(), db, b.size() * 4, hipMemcpyDeviceToHost));
            // the error against each row's scale (the largest |value| of its head's 256 dims): the prompt kernel's FP16
            // operands put ~1e-3 of that on every element, so a near-zero element's own size is the wrong yardstick
            float worst = 0.0f;
            for (size_t i0 = 0; i0 < a.size(); i0 += kD) {
                float sc = 1e-6f;
                for (int d = 0; d < kD; ++d) sc = std::max(sc, std::fabs(a[i0 + d]));
                for (int d = 0; d < kD; ++d) worst = std::max(worst, std::fabs(a[i0 + d] - b[i0 + d]) / sc);
            }
            worst_all = std::max(worst_all, worst);
            if (!(worst < tol)) {
                std::printf("p0 %lld T %d: relative difference %.3g\n", (long long) p0, T, worst);
                ++bad;
            }
        }
    }
    std::printf("parity: %s, the largest difference %.3g of the row scale\n",
                bad ? "FAIL" : "ok (a token and windows of 2-8 rows, positions 0-40000)", worst_all);

    // the prompt's kernel for the smaller groups (6 / 8 / 12 heads a KV head: attn_prompt_tcg_kernel), over more rows than a
    // block takes, against the FP32 windows of up to 8 rows
    float worst_g = 0.0f;
    int bad_g = 0;
    for (const int G : {6, 8, 12}) {
        const int H = G * kHkv, TG = 45;
        std::vector<float> qg((size_t) TG * H * kD), a(qg.size()), b(qg.size());
        for (auto& x : qg) x = nd(rng);
        float *dqg = nullptr, *dag = nullptr, *dbg = nullptr;
        CHECK(hipMalloc(&dqg, qg.size() * 4));
        CHECK(hipMalloc(&dag, qg.size() * 4));
        CHECK(hipMalloc(&dbg, qg.size() * 4));
        CHECK(hipMemcpy(dqg, qg.data(), qg.size() * 4, hipMemcpyHostToDevice));
        for (const int64_t p0 : {0LL, 1LL, 31LL, 127LL, 1000LL, 5000LL, 20000LL}) {
            for (const int T : {1, 7, 16, 17, TG}) {
                q35::attn_prompt(dqg, k16, v16, H, kHkv, kD, p0, T, scale, dag, nullptr);
                for (int t = 0; t < T; t += kRows)
                    q35::attn_window(dqg + (size_t) t * H * kD, k16, v16, H, kHkv, kD, p0 + t, std::min(kRows, T - t), scale,
                                     dpart, dbg + (size_t) t * H * kD, nullptr);
                CHECK(hipDeviceSynchronize());
                const size_t n = (size_t) T * H * kD;
                CHECK(hipMemcpy(a.data(), dag, n * 4, hipMemcpyDeviceToHost));
                CHECK(hipMemcpy(b.data(), dbg, n * 4, hipMemcpyDeviceToHost));
                float worst = 0.0f;
                for (size_t i0 = 0; i0 < n; i0 += kD) {
                    float sc = 1e-6f;
                    for (int d = 0; d < kD; ++d) sc = std::max(sc, std::fabs(b[i0 + d]));
                    for (int d = 0; d < kD; ++d) {
                        const float e = std::fabs(a[i0 + d] - b[i0 + d]) / sc;
                        worst = e <= worst ? worst : e;   // (a NaN stays)
                    }
                }
                worst_g = worst <= worst_g ? worst_g : worst;
                if (!(worst < tol)) {
                    std::printf("group %d p0 %lld T %d: relative difference %.3g\n", G, (long long) p0, T, worst);
                    ++bad_g;
                }
            }
        }
        hipFree(dqg);
        hipFree(dag);
        hipFree(dbg);
    }
    std::printf("prompt groups of 6 / 8 / 12: %s, the largest difference %.3g of the row scale\n", bad_g ? "FAIL" : "ok", worst_g);
    bad += bad_g;

    // times at the positions a long answer reaches: a single token (attn_decode) and windows of 2-4 rows
    for (const int64_t p0 : {300LL, 2000LL, 20000LL, 57600LL, 115000LL}) {
        std::printf("p0 %6lld:", (long long) p0);
        for (int T = 1; T <= 4; ++T) {
            auto run = [&] {
                if (T == 1) q35::attn_decode(dq, k16, v16, kH, kHkv, kD, (int) p0 + 1, scale, dpart, db, nullptr);
                else q35::attn_window(dq, k16, v16, kH, kHkv, kD, p0, T, scale, dpart, db, nullptr);
            };
            run();
            CHECK(hipDeviceSynchronize());
            const int reps = 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) run();
            CHECK(hipDeviceSynchronize());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
            const double gb = (double) (p0 + T) * kHkv * kD * 2 * 2 / 1e9;   // K + V read once
            std::printf("  %s %.3f ms (%.0f GB/s)", T == 1 ? "decode" : (T == 2 ? "win2" : (T == 3 ? "win3" : "win4")), ms,
                        gb / ms * 1e3);
        }
        std::printf("  (a layer)\n");
    }
    // the prompt path's attention: a sub-batch of 1024 rows at a position (STRATA_Q35_PROMPT_TIMES=1)
    if (std::getenv("STRATA_Q35_PROMPT_TIMES") != nullptr) {
        float* dqp = nullptr;
        float* dop = nullptr;
        const int TP = 1024;
        CHECK(hipMalloc(&dqp, (size_t) TP * kH * kD * 4));
        CHECK(hipMalloc(&dop, (size_t) TP * kH * kD * 4));
        CHECK(hipMemset(dqp, 0, (size_t) TP * kH * kD * 4));
        for (const int64_t p0 : {0LL, 31744LL, 64512LL, 113664LL}) {
            q35::attn_prompt(dqp, k16, v16, kH, kHkv, kD, p0, TP, scale, dop, nullptr);
            CHECK(hipDeviceSynchronize());
            const auto t0 = std::chrono::steady_clock::now();
            q35::attn_prompt(dqp, k16, v16, kH, kHkv, kD, p0, TP, scale, dop, nullptr);
            CHECK(hipDeviceSynchronize());
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::printf("prompt sub-batch of %d rows at p0 %6lld: attn_prompt %.1f ms (a layer)\n", TP, (long long) p0, ms);
        }
        hipFree(dqp);
        hipFree(dop);
    }
    hipFree(dk);
    hipFree(dv);
    hipFree(dq);
    hipFree(da);
    hipFree(db);
    hipFree(dpart);
    return bad ? 1 : 0;
}
