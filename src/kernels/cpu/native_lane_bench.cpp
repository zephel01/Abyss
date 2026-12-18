// src/kernels/cpu/native_lane_bench.cpp - the CPU lane's native expert rows (native_expert.hpp: ggml's arithmetic,
// what a DeepSeek / GLM decode's lane runs) on synthetic experts: a benchmark and a bit check, no model file.
//
//   native_lane_bench --hash                      every type x token count x length: a hash of the rows' bits (the same
//                                                 line on every ISA and before / after a kernel change: bit-identical)
//   native_lane_bench --st [reps]                 one thread, cache-resident rows: ns a 256 values a token, the median
//                                                 of `reps` timings (default 9) with their spread
//   native_lane_bench --mt <threads> [experts] [reps]   whole experts from DRAM on a spinning pool (gate/up, h, down),
//                                                 the layer classes of unsloth's DeepSeek-V4.1-Flash UD-Q2_K_XL
//                                                 (5120 x 2304) and their weighted mean
// The ISA is the engine's run-time pick: STRATA_FORCE_AVX2=1 takes the AVX2 kernels on an AVX-512 CPU,
// STRATA_NO_AVXVNNI=1 drops AVX-VNNI too.
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace kc = strata::kernels::cpu;

namespace {

uint64_t st = 0x9E3779B97F4A7C15ull;
uint64_t rnd() {
    st ^= st << 13;
    st ^= st >> 7;
    st ^= st << 17;
    return st;
}
float frnd() { return (float) ((rnd() >> 11) * (1.0 / 9007199254740992.0)); }

uint16_t f2h(float f) {   // (small normal values only)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t e = ((u >> 23) & 0xff) - 127 + 15, m = (u >> 13) & 0x3ff;
    return (uint16_t) ((u >> 16 & 0x8000) | (e << 10) | m);
}
void put_h(uint8_t* p, float v) {
    const uint16_t h = f2h(v);
    std::memcpy(p, &h, 2);
}

struct Ty {
    int t, qk;
    size_t bytes;
    const char* name;
};
const Ty kTypes[] = {
    {16, 256, 66, "IQ2_XXS"}, {17, 256, 74, "IQ2_XS"}, {22, 256, 82, "IQ2_S"},  {18, 256, 98, "IQ3_XXS"},
    {21, 256, 110, "IQ3_S"},  {39, 32, 17, "MXFP4"},   {19, 256, 50, "IQ1_S"},  {29, 256, 56, "IQ1_M"},
    {23, 256, 136, "IQ4_XS"}, {20, 32, 18, "IQ4_NL"},  {8, 32, 34, "Q8_0"},     {10, 256, 84, "Q2_K"},
    {11, 256, 110, "Q3_K"},   {12, 256, 144, "Q4_K"},  {13, 256, 176, "Q5_K"},  {14, 256, 210, "Q6_K"},
};
const Ty* type_of(int t) {
    for (const Ty& T : kTypes)
        if (T.t == t) return &T;
    return nullptr;
}

// random codes, sane scales
void make_rows(const Ty& T, int n, int rows, uint8_t* w) {
    const size_t rb = (size_t) n / T.qk * T.bytes, tot = rb * rows;
    size_t i = 0;
    for (; i + 8 <= tot; i += 8) {
        const uint64_t v = rnd();
        std::memcpy(w + i, &v, 8);
    }
    for (; i < tot; ++i) w[i] = (uint8_t) rnd();
    for (size_t o = 0; o < tot; o += T.bytes) {
        uint8_t* b = w + o;
        const float d = 0.002f + 0.001f * (float) (rnd() % 16);
        switch (T.t) {
            case 39: b[0] = (uint8_t) (118 + rnd() % 12); break;
            case 10: put_h(b + 80, d); put_h(b + 82, 0.001f + 0.0005f * (float) (rnd() % 16)); break;
            case 11: put_h(b + 108, d); break;
            case 12: case 13: put_h(b, d); put_h(b + 2, 0.001f + 0.0005f * (float) (rnd() % 16)); break;
            case 14: put_h(b + 208, d); break;
            case 29: {
                const uint16_t h = f2h(d);
                uint16_t sc[4];
                std::memcpy(sc, b + 48, 8);
                for (int k = 0; k < 4; ++k) sc[k] = (uint16_t) ((sc[k] & 0x0FFF) | (((h >> (4 * k)) & 0xF) << 12));
                std::memcpy(b + 48, sc, 8);
                break;
            }
            default: put_h(b, d); break;
        }
    }
}
void make_x(int n, std::vector<float>& x) {
    x.resize((size_t) n);
    for (int i = 0; i < n; ++i) {
        float v = frnd() * 2.0f - 1.0f;
        if (rnd() % 97 == 0) v *= 12.0f;
        x[(size_t) i] = v;
    }
}

// nt - 1 spinning helpers + the caller (glm_cpu_bench's pool)
class Spin {
public:
    explicit Spin(int nt) : nt_(nt) {
        for (int t = 1; t < nt; ++t)
            th_.emplace_back([this, t] {
                uint64_t seen = 0;
                for (;;) {
                    uint64_t g;
                    while ((g = gen_.load(std::memory_order_acquire)) == seen) {
                    }
                    if (quit_.load(std::memory_order_relaxed)) return;
                    seen = g;
                    (*fn_)(t, nt_);
                    done_.fetch_add(1, std::memory_order_acq_rel);
                }
            });
    }
    ~Spin() {
        quit_.store(true);
        gen_.fetch_add(1, std::memory_order_acq_rel);
        for (auto& t : th_) t.join();
    }
    void run(const std::function<void(int, int)>& fn) {
        fn_ = &fn;
        done_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_acq_rel);
        fn(0, nt_);
        while (done_.load(std::memory_order_acquire) < nt_ - 1) {
        }
    }

private:
    int nt_;
    std::vector<std::thread> th_;
    const std::function<void(int, int)>* fn_ = nullptr;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> quit_{false};
};

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

double now_ns() {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Stat {
    double med, lo, hi;
};
Stat stat_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v.front(), v.back()};
}

const char* isa() {
    return kc::cpu_avx512_ok() ? "AVX-512" : kc::cpu_avxvnni_ok() ? "AVX2 + AVX-VNNI" : kc::cpu_avx2_ok() ? "AVX2" : "portable";
}

int do_hash() {
    // the down rows of every type (a row kernel on its own) and a gate/up pair with the epilogue, 1-5 and 8 tokens
    uint64_t all = 1469598103934665603ull;
    for (const Ty& T : kTypes) {
        for (int n : {5120, 2304, 512}) {
            if (n % T.qk != 0 || n % 256 != 0) continue;
            const int rows = 23;
            const size_t rb = (size_t) n / T.qk * T.bytes;
            st = 0x9E3779B97F4A7C15ull ^ (uint64_t) (T.t * 1000003 + n);
            std::vector<uint8_t> w(rb * rows * 2 + 64);
            make_rows(T, n, rows * 2, w.data());
            kc::NativeFmt f;
            std::string err;
            if (!kc::native_fmt(T.t, T.t, T.t, n, 256, f, err)) {
                std::printf("%-8s n %4d: %s\n", T.name, n, err.c_str());
                continue;
            }
            f.n_ff = n;   // (the down rows below: rows of n values against the same activation)
            f.d_row = rb;
            std::string line;
            for (int nt : {1, 2, 3, 4, 5, 8}) {
                std::vector<std::vector<uint8_t>> a((size_t) nt, std::vector<uint8_t>(kc::kNativeActBytes));
                std::vector<const void*> ap((size_t) nt);
                std::vector<float> out((size_t) nt * rows), ff((size_t) nt * rows);
                std::vector<float*> op((size_t) nt), fp((size_t) nt);
                for (int k = 0; k < nt; ++k) {
                    std::vector<float> x;
                    make_x(n, x);
                    kc::native_quant_act(f, x.data(), a[(size_t) k].data());
                    ap[(size_t) k] = a[(size_t) k].data();
                    op[(size_t) k] = out.data() + (size_t) k * rows;
                    fp[(size_t) k] = ff.data() + (size_t) k * rows;
                }
                // (in two row ranges, as the lane's jobs cut them)
                kc::native_down_rows_split(f, w.data(), ap.data(), nt, op.data(), 0, 7);
                kc::native_down_rows_split(f, w.data(), ap.data(), nt, op.data(), 7, rows);
                kc::native_gu_rows_split(f, w.data(), w.data() + rb * rows, ap.data(), nt, fp.data(), 0, 9,
                                         std::numeric_limits<float>::infinity());
                kc::native_gu_rows_split(f, w.data(), w.data() + rb * rows, ap.data(), nt, fp.data(), 9, rows,
                                         std::numeric_limits<float>::infinity());
                bool finite = true;
                for (float v : out) finite = finite && std::isfinite(v);
                const uint64_t h = fnv(ff.data(), ff.size() * 4, fnv(out.data(), out.size() * 4));
                all = fnv(&h, 8, all);
                char buf[64];
                std::snprintf(buf, sizeof buf, " %d:%016llx%s", nt, (unsigned long long) h, finite ? "" : "(!finite)");
                line += buf;
            }
            std::printf("%-8s n %4d:%s\n", T.name, n, line.c_str());
        }
    }
    std::printf("all: %016llx\n", (unsigned long long) all);
    return 0;
}

int do_st(int reps) {
    std::printf("native rows, one thread, %s: ns a 256 values a token - median of %d (min .. max)\n", isa(), reps);
    for (const Ty& T : kTypes) {
        if (T.t != 16 && T.t != 17 && T.t != 22 && T.t != 18 && T.t != 21 && T.t != 39 && getenv("BENCH_ALL") == nullptr)
            continue;
        const int n = T.t == 39 || T.t == 21 ? 2304 : 5120;   // (a down type at the down rows' length)
        const int rows = 96;                                    // ~100-250 KB of rows: L2-resident
        const size_t rb = (size_t) n / T.qk * T.bytes;
        std::vector<uint8_t> w(rb * rows + 64);
        make_rows(T, n, rows, w.data());
        kc::NativeFmt f;
        std::string err;
        if (!kc::native_fmt(T.t, T.t, T.t, n, 256, f, err)) continue;
        f.n_ff = n;   // (down rows of n values against x's activation: a row kernel on its own)
        f.d_row = rb;
        std::string line;
        for (int nt : {1, 2, 4}) {
            std::vector<std::vector<uint8_t>> a((size_t) nt, std::vector<uint8_t>(kc::kNativeActBytes));
            std::vector<const void*> ap((size_t) nt);
            std::vector<float> out((size_t) nt * rows);
            std::vector<float*> op((size_t) nt);
            for (int k = 0; k < nt; ++k) {
                std::vector<float> x;
                make_x(n, x);
                kc::native_quant_act(f, x.data(), a[(size_t) k].data());
                ap[(size_t) k] = a[(size_t) k].data();
                op[(size_t) k] = out.data() + (size_t) k * rows;
            }
            std::vector<double> v;
            for (int rep = 0; rep < reps + 2; ++rep) {
                const double t0 = now_ns();
                for (int it = 0; it < 8; ++it) kc::native_down_rows_split(f, w.data(), ap.data(), nt, op.data(), 0, rows);
                const double dt = (now_ns() - t0) / (8.0 * rows * (n / 256) * nt);
                if (rep >= 2) v.push_back(dt);
            }
            const Stat s = stat_of(v);
            char buf[96];
            std::snprintf(buf, sizeof buf, "  %d tok %6.2f (%5.2f .. %5.2f)", nt, s.med, s.lo, s.hi);
            line += buf;
        }
        std::printf("%-8s n %4d:%s\n", T.name, n, line.c_str());
    }
    return 0;
}

int do_mt(int th, int n_exp, int reps) {
    // unsloth's DeepSeek-V4.1-Flash UD-Q2_K_XL (1017 and 1214: the same recipe): the layers' gate/up and down types
    struct Cls {
        int gu, d, layers;
    };
    const Cls cls[] = {{16, 16, 3}, {16, 18, 10}, {17, 39, 2}, {22, 39, 5}, {22, 21, 5}, {18, 21, 5}, {18, 18, 10}};
    const int n_embd = 5120, n_ff = 2304;
    std::printf("native experts %d x %d from DRAM, %d threads, %s, %d experts cycled: us an expert - median of %d laps "
                "(min .. max)\n", n_embd, n_ff, th, isa(), n_exp, reps);
    Spin pool(th);
    double wsum = 0, wmin = 0, wmb = 0;
    int wl = 0;
    for (const Cls& c : cls) {
        const Ty& G = *type_of(c.gu);
        const Ty& D = *type_of(c.d);
        kc::NativeFmt f;
        std::string err;
        if (!kc::native_fmt(c.gu, c.gu, c.d, n_embd, n_ff, f, err)) {
            std::printf("%s\n", err.c_str());
            return 1;
        }
        const size_t gub = f.gu_row * (size_t) n_ff, dnb = f.d_row * (size_t) n_embd, eb = 2 * gub + dnb;
        std::vector<uint8_t> blobs(eb * n_exp + 64);
        make_rows(G, n_embd, 2 * n_ff, blobs.data());
        make_rows(D, n_ff, n_embd, blobs.data() + 2 * gub);
        for (int e = 1; e < n_exp; ++e) std::memcpy(blobs.data() + eb * e, blobs.data(), eb);
        std::vector<float> x;
        make_x(n_embd, x);
        std::vector<uint8_t> act(kc::kNativeActBytes), hq(kc::kNativeHBytes);
        std::vector<float> ff(n_ff), dn(n_embd);
        kc::native_quant_act(f, x.data(), act.data());
        std::vector<double> laps, lg, ld;
        for (int rep = 0; rep < reps + 1; ++rep) {
            double tg = 0, td = 0;
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* b = blobs.data() + eb * (size_t) e;
                const double t0 = now_ns();
                pool.run([&](int t, int nn) {
                    const int r0 = n_ff * t / nn, r1 = n_ff * (t + 1) / nn;
                    const void* a[1] = {act.data()};
                    float* o[1] = {ff.data()};
                    kc::native_gu_rows_split(f, b, b + gub, a, 1, o, r0, r1, 10.0f);
                });
                const double t1 = now_ns();
                kc::native_quant_h(f, ff.data(), hq.data());
                pool.run([&](int t, int nn) {
                    const int r0 = n_embd * t / nn, r1 = n_embd * (t + 1) / nn;
                    const void* h[1] = {hq.data()};
                    float* o[1] = {dn.data()};
                    kc::native_down_rows_split(f, b + 2 * gub, h, 1, o, r0, r1);
                });
                const double t2 = now_ns();
                tg += t1 - t0;
                td += t2 - t1;
            }
            if (rep == 0) continue;   // (the first lap warms the pool)
            laps.push_back((tg + td) / n_exp / 1e3);
            lg.push_back(tg / n_exp / 1e3);
            ld.push_back(td / n_exp / 1e3);
        }
        const Stat s = stat_of(laps), g = stat_of(lg), d = stat_of(ld);
        std::printf("%-8s / %-8s x%2d layers, %5.2f MB: expert %7.1f (%6.1f .. %6.1f)  gate/up %7.1f  down %7.1f  %5.1f GB/s\n",
                    G.name, D.name, c.layers, (double) eb / 1e6, s.med, s.lo, s.hi, g.med, d.med, (double) eb / s.med / 1e3);
        wsum += s.med * c.layers;
        wmin += s.lo * c.layers;
        wmb += (double) eb / 1e6 * c.layers;
        wl += c.layers;
    }
    std::printf("weighted by layers: %.1f us an expert (%.2f MB, %.1f GB/s); the fastest laps %.1f us\n", wsum / wl,
                wmb / wl, wmb / wsum * 1e3, wmin / wl);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--hash") return do_hash();
    if (mode == "--st") return do_st(argc > 2 ? std::atoi(argv[2]) : 9);
    if (mode == "--mt" && argc > 2)
        return do_mt(std::max(1, std::atoi(argv[2])), argc > 3 ? std::max(1, std::atoi(argv[3])) : 48,
                     argc > 4 ? std::max(1, std::atoi(argv[4])) : 5);
    std::fprintf(stderr, "usage: %s --hash | --st [reps] | --mt <threads> [experts] [reps]\n", argv[0]);
    return 2;
}
