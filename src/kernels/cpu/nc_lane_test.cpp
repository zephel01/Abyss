// src/kernels/cpu/nc_lane_test.cpp - the CPU lane's rows on NemoChonk-shaped experts (Mistral 5 Nano: a 768-wide
// latent in and out, 4096 hidden, ReLU^2 with NO gate role - the blob is [up | down], limit -3), every up / down type
// pair of the packs: MXFP4 / MXFP4, IQ2_XXS / IQ2_XXS, IQ2_XXS / Q2_K, Q4_K / Q4_K, Q4_K / Q6_K, IQ2_S / IQ2_S,
// IQ2_S / IQ3_S.  Synthetic (random weights through ggml's quantizers), CPU only.  Per pair:
//   1. the layout: native_fmt refuses the shape for the pool's buffers (h past kNativeHBytes), gives it with
//      device_only, and native_fmt_no_up's blob has the pack's bytes; the activations fit the lane's buffers;
//   2. the lane's steps (native_quant_act -> native_gu_rows_split under limit -3 with a NULL up base: the up rows are
//      never read -> native_quant_h -> native_down_rows_split) against a scalar reference: the rows dequantized by
//      qtypes' to_float, the quantized activations dequantized here, sums in double - relative L2 <= 2e-5;
//   3. the lane's job shapes, bit for bit: row ranges in pieces, a window's tokens in one call, x and h quantized in
//      pieces of blocks;
//   4. the same through lane_q81 (STRATA_GLM_CPU_EXACT=1: the device's arithmetic) against its transcribed reference;
//   5. for the record: the whole expert against an all-float chain (no activation quantization).
// The blob ends at a PROT_NONE page (Linux): a read past the down rows faults.  A checksum of every output is
// printed a pair - the native rows give the same bits on every x86 ISA tier (compare runs with STRATA_FORCE_AVX2=1 /
// STRATA_NO_AVXVNNI=1).  `--bench [threads]`: an expert's time, one thread and a pool (4 experts a call from 32
// copies, as the lane's calibration).
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/lane_q81.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/qtypes.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace kc = strata::kernels::cpu;
namespace qt = strata::qt;

namespace {

constexpr int X = 768, FF = 4096;       // the latent, the hidden
constexpr float kRelu2 = -3.0f;         // Glm5Geometry::kRelu2Limit
constexpr size_t kLaneHMax = 8192;      // fast_cpu_lane_setup's

struct Pair {
    int up, dn;
    size_t blob;   // the pack's blob bytes (recipes/nemochonk/DESIGN.md)
    const char* name;
};
const Pair kPairs[] = {
    {39, 39, 3342336, "MXFP4/MXFP4"},     {16, 16, 1622016, "IQ2_XXS/IQ2_XXS"}, {16, 10, 1843200, "IQ2_XXS/Q2_K"},
    {12, 12, 3538944, "Q4_K/Q4_K"},       {12, 14, 4349952, "Q4_K/Q6_K"},       {22, 22, 2015232, "IQ2_S/IQ2_S"},
    {22, 21, 2359296, "IQ2_S/IQ3_S"},
};

int g_fail = 0;
void check(bool ok, const char* pair, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "nc_lane_test: FAIL %s: %s\n", pair, what);
    ++g_fail;
}

uint64_t rs = 0x9E3779B97F4A7C15ull;
uint64_t rnd() {
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return rs;
}
double urnd() { return (double) (rnd() >> 11) * (1.0 / 9007199254740992.0); }          // [0, 1)
double nrnd() { return urnd() + urnd() + urnd() + urnd() + urnd() + urnd() - 3.0; }   // ~N(0, 0.5)

uint64_t fnv(uint64_t h, const void* p, size_t n) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001B3ull;
    return h;
}

// rows x n random weights of `type` (ggml's quantizer, a flat importance matrix), on up to 8 threads
std::vector<uint8_t> quant_rows(int type, int rows, int n, double amp) {
    std::vector<float> w((size_t) rows * n);
    for (auto& v : w) v = (float) (amp * nrnd());
    const size_t rb = qt::row_size(type, n);
    std::vector<uint8_t> out(rb * (size_t) rows);
    const std::vector<float> imat((size_t) n, 1.0f);
    ggml_quantize_init((ggml_type) type);
    const int nth = std::max(1, std::min(8, (int) std::thread::hardware_concurrency() / 2));
    std::vector<std::thread> th;
    for (int k = 0; k < nth; ++k)
        th.emplace_back([&, k] {
            const int r0 = rows * k / nth, r1 = rows * (k + 1) / nth;
            if (r1 > r0)
                ggml_quantize_chunk((ggml_type) type, w.data() + (size_t) r0 * n, out.data() + (size_t) r0 * rb, 0, r1 - r0,
                                    n, imat.data());
        });
    for (auto& t : th) t.join();
    return out;
}

// a buffer whose end is the start of an unreadable page
struct Guarded {
    uint8_t* p = nullptr;      // the blob
    void* map = nullptr;
    size_t map_len = 0;
    std::vector<uint8_t> plain;
    explicit Guarded(size_t n) {
#ifdef __linux__
        const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
        const size_t body = (n + pg - 1) / pg * pg;
        map_len = body + pg;
        map = mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map != MAP_FAILED && mprotect((uint8_t*) map + body, pg, PROT_NONE) == 0) {
            p = (uint8_t*) map + body - n;
            return;
        }
        if (map != MAP_FAILED) munmap(map, map_len);
        map = nullptr;
#endif
        plain.resize(n);
        p = plain.data();
    }
    Guarded(const Guarded&) = delete;
    Guarded& operator=(const Guarded&) = delete;
    ~Guarded() {
#ifdef __linux__
        if (map != nullptr) munmap(map, map_len);
#endif
    }
};

// a quantized activation (Q8_0: an FP16 scale a 32 values; Q8_K: a float scale a 256) -> the values it means
void deq_act(int act_type, const uint8_t* a, int n, std::vector<double>& v) {
    v.resize((size_t) n);
    if (act_type == qt::Q8_0) {
        for (int b = 0; b < n / 32; ++b, a += 34) {
            uint16_t h;
            std::memcpy(&h, a, 2);
            const double d = qt::fp16_to_fp32(h);
            for (int j = 0; j < 32; ++j) v[(size_t) b * 32 + j] = d * (double) (int8_t) a[2 + j];
        }
    } else {   // Q8_K: { float d; int8 qs[256]; int16 bsums[16]; }
        for (int b = 0; b < n / 256; ++b, a += 292) {
            float d;
            std::memcpy(&d, a, 4);
            for (int j = 0; j < 256; ++j) v[(size_t) b * 256 + j] = (double) d * (double) (int8_t) a[4 + j];
        }
    }
}

double relu2d(double g) {
    const double v = std::max(16.0 * std::tanh(g / 16.0), 0.0);
    return v * v;
}

double rel_l2(const float* a, const double* r, size_t n) {
    double e = 0, s = 0;
    for (size_t i = 0; i < n; ++i) {
        e += ((double) a[i] - r[i]) * ((double) a[i] - r[i]);
        s += r[i] * r[i];
    }
    return std::sqrt(e / std::max(s, 1e-300));
}

struct Experts {
    kc::NativeFmt f;
    std::vector<std::unique_ptr<Guarded>> blob;   // [up | down], each ending at a guard page
};

// expert e of a pair from the quantized up / down rows: the rows rotated by e (other values a row, valid blocks)
void build(const Pair& P, const std::vector<uint8_t>& up, const std::vector<uint8_t>& dn, int n_exp, Experts& E) {
    for (int e = 0; e < n_exp; ++e) {
        E.blob.emplace_back(new Guarded(E.f.bytes));
        uint8_t* b = E.blob.back()->p;
        for (int r = 0; r < FF; ++r)
            std::memcpy(b + (size_t) r * E.f.gu_row, up.data() + (size_t) ((r + 37 * e) % FF) * E.f.gu_row, E.f.gu_row);
        for (int r = 0; r < X; ++r)
            std::memcpy(b + E.f.down_off + (size_t) r * E.f.d_row, dn.data() + (size_t) ((r + 11 * e) % X) * E.f.d_row,
                        E.f.d_row);
    }
    (void) P;
}

bool layout(const Pair& P, kc::NativeFmt& f) {
    std::string err;
    kc::NativeFmt pool;
    check(!kc::native_fmt(P.up, P.up, P.dn, X, FF, pool, err), P.name, "the pool's buffer limits refuse n_ff 4096");
    if (!kc::native_fmt(P.up, P.up, P.dn, X, FF, f, err, true)) {
        check(false, P.name, err.c_str());
        return false;
    }
    kc::native_fmt_no_up(f);
    check(f.bytes == P.blob, P.name, "the blob's bytes are the pack's");
    check(f.up_row == 0 && f.down_off == f.gu_row * (size_t) FF && !f.mixed(), P.name, "no up role: down after the gate rows");
    check(f.gu_row == qt::row_size(P.up, X) && f.d_row == qt::row_size(P.dn, FF), P.name, "row bytes");
    check(f.act_bytes <= kc::kNativeActBytes, P.name, "x's activation fits kNativeActBytes");
    check(f.h_bytes > kc::kNativeHBytes && f.h_bytes <= kLaneHMax, P.name, "h's activation: past kNativeHBytes, inside the lane's");
    check(kc::lane_q81_act_bytes(X) <= kc::kNativeActBytes && kc::lane_q81_act_bytes(FF) <= kLaneHMax, P.name,
          "lane_q81's activations fit the lane's buffers");
    check(kc::native_act_blocks(f) >= 3 && kc::native_h_blocks(f) >= 16, P.name, "whole activation blocks");
    return true;
}

// rows [0, n) in the uneven pieces a pool's jobs take
template <class Fn>
void pieces(int n, Fn fn) {
    const int cut[] = {0, 1, 33, n / 5, n / 5 + 7, n / 2 + 129, n - 31, n};
    for (size_t i = 0; i + 1 < sizeof cut / sizeof cut[0]; ++i)
        if (cut[i + 1] > cut[i]) fn(cut[i], cut[i + 1]);
}

void test_pair(const Pair& P, const std::vector<uint8_t>& up, const std::vector<uint8_t>& dn) {
    Experts E;
    if (!layout(P, E.f)) return;
    const kc::NativeFmt& f = E.f;
    constexpr int NE = 3, NT = 3;
    build(P, up, dn, NE, E);
    const qt::Traits* tu = qt::traits(P.up);
    const qt::Traits* td = qt::traits(P.dn);
    if (tu == nullptr || tu->to_float == nullptr || td == nullptr || td->to_float == nullptr) {
        check(false, P.name, "no dequantizer for the reference");
        return;
    }
    // the tokens' latents: unit-scale values, a few large ones (a real latent's outliers)
    std::vector<std::vector<float>> x(NT, std::vector<float>(X));
    for (int t = 0; t < NT; ++t)
        for (auto& v : x[(size_t) t]) v = (float) ((t == 1 ? 0.2 : 1.0) * nrnd() * (urnd() < 0.01 ? 8.0 : 1.0));
    const float w[NE] = {0.4567f, 0.3021f, 0.2412f};
    uint64_t h_native = 0xcbf29ce484222325ull, h_q81 = h_native;
    double worst_gu = 0, worst_dn = 0, worst_gq = 0, worst_dq = 0, worst_f = 0, worst_fq = 0, clip = 0, zero = 0;

    // ---- 2 + 3: the native rows (the lane's default arithmetic)
    std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(f.act_bytes)), actp(NT, std::vector<uint8_t>(f.act_bytes));
    std::vector<const void*> ap(NT);
    for (int t = 0; t < NT; ++t) {
        kc::native_quant_act(f, x[(size_t) t].data(), act[(size_t) t].data());
        const int64_t nb = kc::native_act_blocks(f);
        for (int64_t b = 0; b < nb; ++b) kc::native_quant_act_blocks(f, x[(size_t) t].data(), actp[(size_t) t].data(), b, b + 1);
        check(act[(size_t) t] == actp[(size_t) t], P.name, "x quantized in pieces of blocks: the same bytes");
        ap[(size_t) t] = act[(size_t) t].data();
    }
    std::vector<float> row((size_t) std::max(X, FF));
    std::vector<double> xa, ha, ref_h((size_t) FF), ref_d((size_t) X);
    // (out[t]: the lane's weighted sum; fl[t]: the all-float chain's)
    std::vector<std::vector<float>> out(NT, std::vector<float>(X, 0.0f));
    std::vector<std::vector<double>> fl(NT, std::vector<double>(X, 0.0));
    std::vector<std::vector<float>> ff((size_t) NE * NT, std::vector<float>(FF)), dnv((size_t) NE * NT, std::vector<float>(X));
    std::vector<std::vector<uint8_t>> hq((size_t) NE * NT, std::vector<uint8_t>(f.h_bytes));
    for (int e = 0; e < NE; ++e) {
        const uint8_t* b = E.blob[(size_t) e]->p;
        // one token a call, the whole range - the base the other shapes must equal bit for bit
        for (int t = 0; t < NT; ++t) {
            float* o[1] = {ff[(size_t) e * NT + t].data()};
            kc::native_gu_rows_split(f, b, nullptr, &ap[(size_t) t], 1, o, 0, FF, kRelu2);
        }
        {   // pieces
            std::vector<float> p((size_t) FF, -1.0f);
            float* o[1] = {p.data()};
            pieces(FF, [&](int r0, int r1) { kc::native_gu_rows_split(f, b, nullptr, &ap[0], 1, o, r0, r1, kRelu2); });
            check(p == ff[(size_t) e * NT], P.name, "gate rows in pieces: the same bits");
        }
        {   // a window's tokens in one call (the multi-token rows), in pieces too
            std::vector<std::vector<float>> m(NT, std::vector<float>(FF, -1.0f));
            float* o[NT];
            for (int t = 0; t < NT; ++t) o[t] = m[(size_t) t].data();
            pieces(FF, [&](int r0, int r1) { kc::native_gu_rows_split(f, b, nullptr, ap.data(), NT, o, r0, r1, kRelu2); });
            for (int t = 0; t < NT; ++t)
                check(m[(size_t) t] == ff[(size_t) e * NT + t], P.name, "gate rows, 3 tokens a call: each token's bits");
        }
        // the reference: g = up row . x's dequantized activation, h = relu(16 tanh(g / 16))^2
        std::vector<std::vector<double>> hf(NT, std::vector<double>(FF));   // (the all-float chain's h)
        std::vector<std::vector<double>> rh(NT, std::vector<double>(FF));
        std::vector<std::vector<double>> xd(NT);
        for (int t = 0; t < NT; ++t) deq_act(f.gu_act, act[(size_t) t].data(), X, xd[(size_t) t]);
        for (int r = 0; r < FF; ++r) {
            tu->to_float(b + (size_t) r * f.gu_row, row.data(), X);
            for (int t = 0; t < NT; ++t) {
                double g = 0, gf = 0;
                for (int j = 0; j < X; ++j) {
                    g += (double) row[(size_t) j] * xd[(size_t) t][(size_t) j];
                    gf += (double) row[(size_t) j] * (double) x[(size_t) t][(size_t) j];
                }
                rh[(size_t) t][(size_t) r] = relu2d(g);
                hf[(size_t) t][(size_t) r] = relu2d(gf);
                if (g <= 0) zero += 1;
                if (g > 24.0) clip += 1;
            }
        }
        for (int t = 0; t < NT; ++t)
            worst_gu = std::max(worst_gu, rel_l2(ff[(size_t) e * NT + t].data(), rh[(size_t) t].data(), FF));
        // h's activation, whole and in pieces
        for (int t = 0; t < NT; ++t) {
            const float* h = ff[(size_t) e * NT + t].data();
            uint8_t* q = hq[(size_t) e * NT + t].data();
            kc::native_quant_h(f, h, q);
            std::vector<uint8_t> qp(f.h_bytes);
            const int64_t nb = kc::native_h_blocks(f), per = (nb + 7) / 8;
            for (int64_t b0 = 0; b0 < nb; b0 += per) kc::native_quant_h_blocks(f, h, qp.data(), b0, std::min(nb, b0 + per));
            check(std::memcmp(q, qp.data(), f.h_bytes) == 0, P.name, "h quantized in 8 pieces of blocks: the same bytes");
        }
        // down
        for (int t = 0; t < NT; ++t) {
            const void* h1[1] = {hq[(size_t) e * NT + t].data()};
            float* o[1] = {dnv[(size_t) e * NT + t].data()};
            kc::native_down_rows_split(f, b + f.down_off, h1, 1, o, 0, X);
        }
        {
            std::vector<float> p((size_t) X, -1.0f);
            const void* h1[1] = {hq[(size_t) e * NT].data()};
            float* o[1] = {p.data()};
            pieces(X, [&](int r0, int r1) { kc::native_down_rows_split(f, b + f.down_off, h1, 1, o, r0, r1); });
            check(p == dnv[(size_t) e * NT], P.name, "down rows in pieces: the same bits");
            std::vector<std::vector<float>> m(NT, std::vector<float>(X, -1.0f));
            const void* hN[NT];
            float* oN[NT];
            for (int t = 0; t < NT; ++t) {
                hN[t] = hq[(size_t) e * NT + t].data();
                oN[t] = m[(size_t) t].data();
            }
            pieces(X, [&](int r0, int r1) { kc::native_down_rows_split(f, b + f.down_off, hN, NT, oN, r0, r1); });
            for (int t = 0; t < NT; ++t)
                check(m[(size_t) t] == dnv[(size_t) e * NT + t], P.name, "down rows, 3 tokens a call: each token's bits");
        }
        std::vector<std::vector<double>> hd(NT);
        for (int t = 0; t < NT; ++t) deq_act(f.d_act, hq[(size_t) e * NT + t].data(), FF, hd[(size_t) t]);
        for (int t = 0; t < NT; ++t) {
            for (int r = 0; r < X; ++r) {
                td->to_float(b + f.down_off + (size_t) r * f.d_row, row.data(), FF);
                double s = 0, sf = 0;
                for (int j = 0; j < FF; ++j) {
                    s += (double) row[(size_t) j] * hd[(size_t) t][(size_t) j];
                    sf += (double) row[(size_t) j] * hf[(size_t) t][(size_t) j];
                }
                ref_d[(size_t) r] = s;
                fl[(size_t) t][(size_t) r] += (double) w[e] * sf;
            }
            worst_dn = std::max(worst_dn, rel_l2(dnv[(size_t) e * NT + t].data(), ref_d.data(), X));
        }
    }
    // the lane's weighted sum (glm_fast_path.cu's lane_wsum_rows: expert order, float)
    for (int t = 0; t < NT; ++t) {
        for (int r = 0; r < X; ++r) {
            float m = 0.0f;
            for (int e = 0; e < NE; ++e) m += w[e] * dnv[(size_t) e * NT + t][(size_t) r];
            out[(size_t) t][(size_t) r] = m;
        }
        worst_f = std::max(worst_f, rel_l2(out[(size_t) t].data(), fl[(size_t) t].data(), X));
        h_native = fnv(h_native, out[(size_t) t].data(), (size_t) X * sizeof(float));
        for (int e = 0; e < NE; ++e) h_native = fnv(h_native, ff[(size_t) e * NT + t].data(), (size_t) FF * sizeof(float));
    }
    check(worst_gu <= 2e-5, P.name, "gate rows + ReLU^2 against the scalar reference (relative L2 <= 2e-5)");
    check(worst_dn <= 2e-5, P.name, "down rows against the scalar reference (relative L2 <= 2e-5)");
    check(worst_f <= 0.08, P.name, "the lane's sum against the all-float chain (relative L2 <= 8%)");

    // ---- 4: lane_q81 (the device's arithmetic), 2 experts x 2 tokens against its transcribed reference
    if (kc::lane_q81_type(P.up) && kc::lane_q81_type(P.dn)) {
        constexpr int QE = 2, QT = 2;
        const size_t ab = kc::lane_q81_act_bytes(X), hb = kc::lane_q81_act_bytes(FF);
        std::vector<std::vector<uint8_t>> qa(QT, std::vector<uint8_t>(ab));
        std::vector<const void*> qap(QT);
        for (int t = 0; t < QT; ++t) {
            kc::lane_q81_quant(x[(size_t) t].data(), X, qa[(size_t) t].data());
            qap[(size_t) t] = qa[(size_t) t].data();
        }
        std::vector<std::vector<float>> qo(QT, std::vector<float>(X, 0.0f));
        for (int e = 0; e < QE; ++e) {
            const uint8_t* b = E.blob[(size_t) e]->p;
            std::vector<std::vector<float>> qf(QT, std::vector<float>(FF)), qd(QT, std::vector<float>(X));
            std::vector<std::vector<uint8_t>> qh(QT, std::vector<uint8_t>(hb));
            for (int t = 0; t < QT; ++t) {
                float* o[1] = {qf[(size_t) t].data()};
                kc::lane_q81_gu_rows(P.up, P.up, b, f.gu_row, nullptr, f.gu_row, X, &qap[(size_t) t], 1, o, 0, FF, kRelu2, 1.0f);
            }
            {   // the tokens in one call, in pieces
                std::vector<std::vector<float>> m(QT, std::vector<float>(FF, -1.0f));
                float* o[QT];
                for (int t = 0; t < QT; ++t) o[t] = m[(size_t) t].data();
                pieces(FF, [&](int r0, int r1) {
                    kc::lane_q81_gu_rows(P.up, P.up, b, f.gu_row, nullptr, f.gu_row, X, qap.data(), QT, o, r0, r1, kRelu2, 1.0f);
                });
                for (int t = 0; t < QT; ++t) check(m[(size_t) t] == qf[(size_t) t], P.name, "lane_q81 gate rows, pieces / 2 tokens: the same bits");
            }
            for (int t = 0; t < QT; ++t) {
                for (int r = 0; r < FF; ++r) {
                    const float g = (float) kc::lane_q81_ref_dot(P.up, b + (size_t) r * f.gu_row, X, qap[(size_t) t]);
                    const float v = std::fmax(16.0f * std::tanh(g * 0.0625f), 0.0f);
                    ref_h[(size_t) r] = (double) (v * v);
                }
                worst_gq = std::max(worst_gq, rel_l2(qf[(size_t) t].data(), ref_h.data(), FF));
                kc::lane_q81_quant(qf[(size_t) t].data(), FF, qh[(size_t) t].data());
                const void* h1[1] = {qh[(size_t) t].data()};
                float* o[1] = {qd[(size_t) t].data()};
                kc::lane_q81_rows(P.dn, b + f.down_off, f.d_row, FF, h1, 1, o, 0, X);
                for (int r = 0; r < X; ++r)
                    ref_d[(size_t) r] = kc::lane_q81_ref_dot(P.dn, b + f.down_off + (size_t) r * f.d_row, FF, h1[0]);
                worst_dq = std::max(worst_dq, rel_l2(qd[(size_t) t].data(), ref_d.data(), X));
                std::vector<float> p((size_t) X, -1.0f);
                float* op[1] = {p.data()};
                pieces(X, [&](int r0, int r1) { kc::lane_q81_rows(P.dn, b + f.down_off, f.d_row, FF, h1, 1, op, r0, r1); });
                check(p == qd[(size_t) t], P.name, "lane_q81 down rows in pieces: the same bits");
                for (int r = 0; r < X; ++r) qo[(size_t) t][(size_t) r] += w[e] * qd[(size_t) t][(size_t) r];
                h_q81 = fnv(h_q81, qf[(size_t) t].data(), (size_t) FF * sizeof(float));
            }
        }
        for (int t = 0; t < QT; ++t) {
            // (against the all-float chain of the same two experts: fl holds three - the q81 sum of two is compared
            // with the native sum of the same two)
            std::vector<double> n2((size_t) X);
            for (int r = 0; r < X; ++r)
                n2[(size_t) r] = (double) w[0] * dnv[(size_t) 0 * NT + t][(size_t) r] + (double) w[1] * dnv[(size_t) 1 * NT + t][(size_t) r];
            worst_fq = std::max(worst_fq, rel_l2(qo[(size_t) t].data(), n2.data(), X));
            h_q81 = fnv(h_q81, qo[(size_t) t].data(), (size_t) X * sizeof(float));
        }
        check(worst_gq <= 2e-5, P.name, "lane_q81 gate rows + ReLU^2 against the device reference (relative L2 <= 2e-5)");
        check(worst_dq <= 2e-5, P.name, "lane_q81 down rows against the device reference (relative L2 <= 2e-5)");
        check(worst_fq <= 0.08, P.name, "lane_q81's sum against the native rows' (relative L2 <= 8%)");
    } else {
        check(false, P.name, "lane_q81 has no rows for the pair");
    }
    const double nh = (double) NE * NT * FF;
    std::printf("nc_lane_test: %-16s blob %7zu B, act %4zu / h %4zu B | native: gu %.1e dn %.1e vs scalar ref, sum vs float "
                "chain %.4f | q81: gu %.1e dn %.1e vs device ref, sum vs native %.4f | h: %.0f%% zero, %.1f%% past g 24 | "
                "fnv native %016llx q81 %016llx\n",
                P.name, f.bytes, f.act_bytes, f.h_bytes, worst_gu, worst_dn, worst_f, worst_gq, worst_dq, worst_fq,
                100.0 * zero / nh, 100.0 * clip / nh, (unsigned long long) h_native, (unsigned long long) h_q81);
}

// ---------------------------------------------------------------- --bench
inline void relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

// a spinning pool: run(jobs, fn) claims jobs 0..jobs-1 on the workers and the caller
struct Pool {
    std::vector<std::thread> th;
    std::atomic<uint64_t> gen{0};
    std::atomic<int> next{0}, total{0}, done{0}, idle{0};
    std::atomic<bool> stop{false};
    std::function<void(int)> fn;
    explicit Pool(int workers) {
        for (int k = 0; k < workers; ++k)
            th.emplace_back([this] {
                uint64_t seen = 0;
                for (;;) {
                    int spins = 0;
                    while (gen.load(std::memory_order_acquire) == seen && !stop.load(std::memory_order_relaxed)) {
                        relax();
                        if (++spins > 200000) std::this_thread::sleep_for(std::chrono::microseconds(200));
                    }
                    if (stop.load(std::memory_order_relaxed)) return;
                    seen = gen.load(std::memory_order_acquire);
                    claim();
                    idle.fetch_add(1, std::memory_order_release);
                }
            });
    }
    void claim() {
        for (;;) {
            const int j = next.fetch_add(1, std::memory_order_acq_rel);
            if (j >= total.load(std::memory_order_acquire)) break;
            fn(j);
            done.fetch_add(1, std::memory_order_release);
        }
    }
    void run(int jobs, std::function<void(int)> f) {
        fn = std::move(f);
        idle.store(0);
        done.store(0);
        next.store(0);
        total.store(jobs);
        gen.fetch_add(1, std::memory_order_release);
        claim();
        while (done.load(std::memory_order_acquire) < jobs) relax();
        while (idle.load(std::memory_order_acquire) < (int) th.size()) relax();   // (every worker out of fn)
    }
    ~Pool() {
        stop.store(true);
        for (auto& t : th) t.join();
    }
};

void bench_pair(const Pair& P, const std::vector<uint8_t>& up, const std::vector<uint8_t>& dn, int threads) {
    Experts E;
    if (!layout(P, E.f)) return;
    const kc::NativeFmt& f = E.f;
    constexpr int kCopies = 32, kCall = 4, kReps = 40;
    build(P, up, dn, 3, E);
    // 32 copies of the three, apart in memory (the lane reads its experts from DRAM, not from the caches)
    std::vector<std::vector<uint8_t>> copy(kCopies);
    for (int c = 0; c < kCopies; ++c) copy[(size_t) c].assign(E.blob[(size_t) c % 3]->p, E.blob[(size_t) c % 3]->p + f.bytes + 0);
    std::vector<float> x(X);
    for (auto& v : x) v = (float) nrnd();
    const size_t hb = std::max(f.h_bytes, kc::lane_q81_act_bytes(FF));
    std::vector<uint8_t> act(kc::kNativeActBytes), hq((size_t) kCall * hb);
    std::vector<float> ff((size_t) kCall * FF), dv((size_t) kCall * X), out(X);
    double res[2][2] = {};
    for (int mode = 0; mode < 2; ++mode) {       // 0 the native rows, 1 lane_q81
        for (int pass = 0; pass < 2; ++pass) {   // one thread, the pool
            const int nth = pass == 0 ? 1 : threads;
            Pool pool(nth - 1);
            const int T = nth * std::max(1, std::min(8, 48 / nth));
            int set = 0;
            const auto call = [&] {
                const uint8_t* b[kCall];
                for (int i = 0; i < kCall; ++i) b[i] = copy[(size_t) ((set + i) % kCopies)].data();
                set += kCall;
                const void* a[1] = {act.data()};
                if (mode == 0) kc::native_quant_act(f, x.data(), act.data());
                else kc::lane_q81_quant(x.data(), X, act.data());
                const int gu_tot = kCall * FF, dn_tot = kCall * X;
                pool.run(T, [&](int job) {
                    const int q1 = (int) ((int64_t) gu_tot * (job + 1) / T);
                    for (int q = (int) ((int64_t) gu_tot * job / T); q < q1;) {
                        const int i = q / FF, r0 = q % FF, r1 = std::min(FF, r0 + (q1 - q));
                        float* o[1] = {ff.data() + (size_t) i * FF};
                        if (mode == 0) kc::native_gu_rows_split(f, b[i], nullptr, a, 1, o, r0, r1, kRelu2);
                        else kc::lane_q81_gu_rows(P.up, P.up, b[i], f.gu_row, nullptr, f.gu_row, X, a, 1, o, r0, r1, kRelu2, 1.0f);
                        q += r1 - r0;
                    }
                });
                for (int i = 0; i < kCall; ++i) {
                    if (mode == 0) kc::native_quant_h(f, ff.data() + (size_t) i * FF, hq.data() + (size_t) i * hb);
                    else kc::lane_q81_quant(ff.data() + (size_t) i * FF, FF, hq.data() + (size_t) i * hb);
                }
                pool.run(T, [&](int job) {
                    const int q1 = (int) ((int64_t) dn_tot * (job + 1) / T);
                    for (int q = (int) ((int64_t) dn_tot * job / T); q < q1;) {
                        const int i = q / X, r0 = q % X, r1 = std::min(X, r0 + (q1 - q));
                        const void* h[1] = {hq.data() + (size_t) i * hb};
                        float* o[1] = {dv.data() + (size_t) i * X};
                        if (mode == 0) kc::native_down_rows_split(f, b[i] + f.down_off, h, 1, o, r0, r1);
                        else kc::lane_q81_rows(P.dn, b[i] + f.down_off, f.d_row, FF, h, 1, o, r0, r1);
                        q += r1 - r0;
                    }
                });
                for (int r = 0; r < X; ++r) {
                    float m = 0.0f;
                    for (int i = 0; i < kCall; ++i) m += 0.25f * dv[(size_t) i * X + r];
                    out[(size_t) r] = m;
                }
            };
            for (const auto t0 = std::chrono::steady_clock::now();
                 std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(100);)
                call();
            std::vector<double> us;
            for (int rep = 0; rep < kReps; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                call();
                us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kCall);
            }
            std::sort(us.begin(), us.end());
            res[mode][pass] = 0.5 * (us[kReps / 2 - 1] + us[kReps / 2]);
        }
    }
    std::printf("nc_lane_test bench: %-16s %5.2f MB | native rows: %7.1f us an expert on 1 thread, %6.1f on %d (%.1f GB/s) | "
                "lane_q81: %7.1f / %6.1f (%.1f GB/s)\n",
                P.name, (double) f.bytes / 1048576.0, res[0][0], res[0][1], threads, (double) f.bytes / res[0][1] / 1e3,
                res[1][0], res[1][1], (double) f.bytes / res[1][1] / 1e3);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    int threads = 8;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            bench = true;
            if (i + 1 < argc && std::atoi(argv[i + 1]) > 0) threads = std::max(2, std::min(32, std::atoi(argv[++i])));
        }
    }
    ggml_cpu_init();
    std::printf("nc_lane_test: x %d, n_ff %d, ReLU^2 (limit -3), no up role | AVX2 %d, AVX-512 (VNNI, VBMI) %d, AVX-VNNI %d | "
                "multi-token rows exact:",
                X, FF, kc::cpu_avx2_ok() ? 1 : 0, kc::cpu_avx512_ok() ? 1 : 0, kc::cpu_avxvnni_ok() ? 1 : 0);
    for (int t : {39, 16, 10, 12, 14, 22, 21}) std::printf(" %s %d", qt::type_name(t), kc::native_multi_rows_exact(t) ? 1 : 0);
    std::printf(" | lane_q81 vector rows:");
    for (int t : {39, 16, 10, 12, 14, 22, 21}) std::printf(" %s %d", qt::type_name(t), kc::lane_q81_fast(t) ? 1 : 0);
    std::printf("\n");
    // each type's up (4096 x 768) and down (768 x 4096) rows once; a pre-activation of ~N(0, 8): about half the
    // hidden values zero, a few past the tanh clamp's knee
    std::map<int, std::vector<uint8_t>> ups, dns;
    for (const Pair& P : kPairs) {
        if (!ups.count(P.up)) ups[P.up] = quant_rows(P.up, FF, X, 0.58);
        if (!dns.count(P.dn)) dns[P.dn] = quant_rows(P.dn, X, FF, 0.02);
    }
    for (const Pair& P : kPairs) {
        if (bench) bench_pair(P, ups[P.up], dns[P.dn], threads);
        else test_pair(P, ups[P.up], dns[P.dn]);
    }
    if (g_fail != 0) {
        std::fprintf(stderr, "nc_lane_test: %d checks FAILED\n", g_fail);
        return 1;
    }
    std::printf("nc_lane_test: %s\n", bench ? "bench done" : "OK");
    return 0;
}
