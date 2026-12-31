// The prompt attention on AMD's matrix instructions (fpa::attn_amd) against a plain F32 loop on the CPU: head_dim 128 /
// 256 / 512, 1 to 16 heads a KV head, a ring or not, a window or not, FP16 and int8 caches - and the times a layer.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "strata/kernels/prompt_flash_attn.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

#define CHECK(call) do { const auto e = (call); if (e != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(e)); return 2; } } while (0)

namespace fpa = strata::kernels::fpa;

int main() {
    struct Shape { int H, KV, D, ext = 0; };   // (ext: with Inkling's bias over that many distances, and the sinks)
    const Shape shapes[] = {{8, 8, 256}, {8, 2, 512}, {32, 2, 128}, {24, 4, 256}, {40, 8, 128}, {12, 4, 512}, {32, 8, 128, 1000}, {16, 16, 128, 300}, {48, 8, 128, 64}};
    constexpr int kRows = 6000, kRing = 1100;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int bad = 0;
    for (const auto& sh : shapes)
        for (const int kv : {0, 2}) {
            const int H = sh.H, KV = sh.KV, D = sh.D, G = H / KV;
            const size_t rb = kv == 2 ? D / 16 + D : D * 2, nr = (size_t) kRows * KV;
            std::vector<uint8_t> raw[2];
            std::vector<float> val[2];
            uint16_t* d[2];
            for (int c = 0; c < 2; ++c) {
                raw[c].resize(nr * rb);
                val[c].resize(nr * D);
                for (size_t r = 0; r < nr; ++r) {
                    uint8_t* b = raw[c].data() + r * rb;
                    if (kv == 2)
                        for (int i = 0; i < D / 32; ++i) reinterpret_cast<__half*>(b)[i] = __float2half(0.01f + 0.001f * (float) (rng() % 16));
                    for (int i = 0; i < D; ++i) {
                        float x;
                        if (kv == 2) {
                            const int8_t q = (int8_t) ((int) (rng() % 255) - 127);
                            reinterpret_cast<int8_t*>(b + D / 16)[i] = q;
                            x = (float) q * __half2float(reinterpret_cast<__half*>(b)[i / 32]);
                        } else {
                            const __half h = __float2half(nd(rng));
                            reinterpret_cast<__half*>(b)[i] = h;
                            x = __half2float(h);
                        }
                        val[c][r * D + i] = x;
                    }
                }
                CHECK(hipMalloc(&d[c], raw[c].size()));
                CHECK(hipMemcpy(d[c], raw[c].data(), raw[c].size(), hipMemcpyHostToDevice));
            }
            constexpr int kT = 1024;
            std::vector<float> q((size_t) kT * H * D), a(q.size());
            for (auto& x : q) x = 2.0f * nd(rng);
            float *dq = nullptr, *da = nullptr;
            CHECK(hipMalloc(&dq, q.size() * 4));
            CHECK(hipMalloc(&da, q.size() * 4));
            CHECK(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice));
            float scale = 1.0f / std::sqrt((float) D);
            std::vector<float> rv((size_t) kT * H * 16), sk((size_t) kT * H), rel((size_t) std::max(1, sh.ext) * 16);
            for (auto& x : rv) x = 0.7f * nd(rng);
            for (auto& x : sk) x = 3.0f * nd(rng);
            for (auto& x : rel) x = 0.7f * nd(rng);
            float *dr = nullptr, *dk = nullptr, *db = nullptr;
            CHECK(hipMalloc(&dr, rv.size() * 4));
            CHECK(hipMalloc(&dk, sk.size() * 4));
            CHECK(hipMalloc(&db, rel.size() * 4));
            CHECK(hipMemcpy(dr, rv.data(), rv.size() * 4, hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dk, sk.data(), sk.size() * 4, hipMemcpyHostToDevice));
            CHECK(hipMemcpy(db, rel.data(), rel.size() * 4, hipMemcpyHostToDevice));
            const auto attn = [&](int64_t ring, int window, int64_t p0, int T) {
                return sh.ext > 0 ? fpa::attn_amd_rel(dq, dr, dk, db, sh.ext, d[0], d[1], ring, H, KV, p0, T, window, scale, da, nullptr, kv)
                                  : fpa::attn_amd(dq, d[0], d[1], ring, H, KV, D, p0, T, window, scale, da, nullptr, kv);
            };
            float worst = 0.0f;
            int cases = 0, fail = 0;
            const auto compare = [&](int64_t ring, int window, int64_t p0, int T) -> int {
                CHECK(hipMemsetD32(da, 0x7fc00000, q.size()));   // (NaN: a row not written shows)
                if (!attn(ring, window, p0, T)) {
                    std::printf("attn_amd was not taken\n");
                    return 1;
                }
                CHECK(hipDeviceSynchronize());
                CHECK(hipMemcpy(a.data(), da, a.size() * 4, hipMemcpyDeviceToHost));
                std::atomic<int> next{0};
                std::vector<float> w((size_t) T * H, 0.0f);
                const auto work = [&] {
                    std::vector<float> sc, o((size_t) D);
                    for (int i; (i = next++) < T * H;) {
                        const int t = i / H, h = i % H;
                        const int64_t p = p0 + t, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
                        const auto row = [&](int c, int64_t j) { return val[c].data() + ((size_t) (ring > 0 ? j % ring : j) * KV + h / G) * D; };
                        const float* qq = q.data() + (size_t) i * D;
                        float m = -INFINITY, l = 0.0f, big = 1e-6f;
                        sc.assign((size_t) (p - lo + 1), 0.0f);
                        for (int64_t j = lo; j <= p; ++j) {
                            const float* k = row(0, j);
                            float x = 0.0f;
                            for (int e = 0; e < D; ++e) x += qq[e] * k[e];
                            x *= scale;
                            if (p - j < sh.ext)
                                for (int e = 0; e < 16; ++e) x += rv[(size_t) i * 16 + e] * rel[(size_t) (p - j) * 16 + e];
                            sc[(size_t) (j - lo)] = x;
                            m = std::max(m, x);
                        }
                        for (auto& x : sc) l += x = std::exp(x - m);
                        if (sh.ext > 0) l += std::exp(sk[(size_t) i] - m);
                        std::fill(o.begin(), o.end(), 0.0f);
                        for (int64_t j = lo; j <= p; ++j)
                            for (int e = 0; e < D; ++e) o[(size_t) e] += sc[(size_t) (j - lo)] / l * row(1, j)[e];
                        for (const float x : o) big = std::max(big, std::fabs(x));
                        float ww = 0.0f;
                        for (int e = 0; e < D; ++e) {
                            const float z = std::fabs(a[(size_t) i * D + e] - o[(size_t) e]) / big;
                            ww = z <= ww ? ww : z;   // (a NaN stays)
                        }
                        w[(size_t) i] = ww;
                    }
                };
                std::vector<std::thread> th;
                for (int i = 0; i < 12; ++i) th.emplace_back(work);
                for (auto& x : th) x.join();
                float ww = 0.0f;
                for (const float x : w) ww = x <= ww ? ww : x;
                const size_t end = (size_t) T * H * D;
                const bool past = end < a.size() && !std::isnan(a[end]);   // (nothing past the rows)
                ++cases;
                worst = ww <= worst ? worst : ww;
                if (!(ww < 4e-2f) || past) {
                    std::printf("ring %lld window %d p0 %lld T %d: relative difference %.3g%s\n", (long long) ring, window,
                                (long long) p0, T, ww, past ? ", wrote past the rows" : "");
                    return 1;
                }
                return 0;
            };
            for (const int64_t p0 : {0LL, 1LL, 31LL, 1030LL, 2047LL, 4500LL})
                for (const int T : {1, 5, 45}) {
                    fail += compare(0, 0, p0, T);
                    fail += compare(0, 1000, p0, T);
                    fail += compare(kRing, 1000, p0, T);
                    fail += compare(kRing, 7, p0, T);
                }
            fail += compare(0, 0, 100, 300);
            scale *= 6.0f;   // (scores tens apart: a query's largest one moves far as the keys go by)
            for (const int64_t p0 : {0LL, 1030LL, 4500LL}) {
                fail += compare(0, 0, p0, 45);
                fail += compare(kRing, 1000, p0, 45);
            }
            scale /= 6.0f;
            std::printf("heads %d / %d x %d%s kv %d: %d cases %s, the largest difference %.3g;", H, KV, D, sh.ext > 0 ? " + bias" : "", kv, cases, fail ? "FAIL" : "ok", worst);
            for (const int window : {1024, 0}) {
                const auto run = [&] { attn(0, window, 4900, kT); };
                run();
                CHECK(hipDeviceSynchronize());
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 5; ++r) run();
                CHECK(hipDeviceSynchronize());
                std::printf(" 1,024 rows at 4,900 %s %.2f ms", window ? "window" : "whole",
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5);
            }
            std::printf("\n");
            bad += fail;
            for (auto* p : d) (void) hipFree(p);
            for (auto* p : {dr, dk, db}) (void) hipFree(p);
            (void) hipFree(dq);
            (void) hipFree(da);
        }
    return bad ? 1 : 0;
}
