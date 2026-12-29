// src/kernels/q4x_prompt_parity.cpp - qwen4exp's prompt kernels (Qwen4-35B-A3B, Qwen3.8-Flash-Next) against the ones they replace, synthetic, no model.
//   attention : qsa_group_attn + attn_merge_rows (rows share their K / V reads) against attn_decode_rows, both also
//               against FP64 on the host for a few rows; selections that overlap like a prompt's, or not at all
//               by_row: qsa_row_attn (each row over its own selection), 8 and 12 query heads a KV head
//   gate mix  : hc4_gate_mix16 against the up product and hc4_mix16's arithmetic in FP64
//   recurrence: gdn_scan's prompt kernel (32 rows and more) against a row at a time (its old kernel), and FP64
// Usage: q4x_prompt_parity [reps=20]
#include "strata/kernels/qsa_group_attn.hpp"
#include "strata/kernels/qsa_row_attn.hpp"
#include "strata/kernels/qwen35_fast.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace q35 = strata::kernels::q35;
namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <class T> T* dev(size_t n) { T* d = nullptr; ck(cudaMalloc((void**) &d, n * sizeof(T) + 256), "malloc"); return d; }
template <class T> T* up(const std::vector<T>& h) {
    T* d = dev<T>(h.size());
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
uint16_t f2h(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sg = (x >> 16) & 0x8000u; const int e = (int) ((x >> 23) & 0xff) - 112; const uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t) sg;
    uint32_t h = sg | ((uint32_t) e << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}
double h2d(uint16_t u) {
    const int e = (u >> 10) & 31; const double m = u & 1023;
    const double v = e == 0 ? std::ldexp(m, -24) : std::ldexp(1024.0 + m, e - 25);
    return u & 0x8000 ? -v : v;
}
template <class F> double us(int reps, F&& f) {
    f(); ck(cudaDeviceSynchronize(), "sync");
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    ck(cudaDeviceSynchronize(), "sync");
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}
double rel(const std::vector<float>& a, const std::vector<double>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < b.size(); ++i) { n += (a[i] - b[i]) * (a[i] - b[i]); d += b[i] * b[i]; }
    return std::sqrt(n / d);
}

bool attention(int ctx, int rows, double overlap, float sharp, int reps, std::mt19937& rng, bool by_row = false, int GH = 8) {
    const int NKV = 2, NH = GH * NKV, D = 256, cap = 2051, HD = NH * D, KV = NKV * D;
    const float scale = 1.0f / 16.0f;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::vector<uint16_t> kc((size_t) ctx * KV), vc((size_t) ctx * KV);
    for (auto& x : kc) x = f2h(nd(rng) * 0.5f);
    for (auto& x : vc) x = f2h(nd(rng));
    std::vector<float> q((size_t) rows * HD);
    for (auto& x : q) x = nd(rng) * sharp;
    std::vector<int32_t> ids((size_t) rows * cap, 0), st((size_t) rows * 4, 0);
    std::vector<double> pr(ctx / 4);
    for (auto& x : pr) x = ud(rng);
    for (int r = 0; r < rows; ++r) {   // blocks of 4 cells by a score that rows share in part
        const int w = r % 5 == 4 ? 2048 : 2051, nb = w / 4;
        std::vector<std::pair<double, int>> o(ctx / 4 - 1);
        for (int b = 0; b < (int) o.size(); ++b) o[b] = {-(overlap * pr[b] + (1 - overlap) * ud(rng)), b};
        std::nth_element(o.begin(), o.begin() + nb, o.end());
        std::vector<int> c;
        for (int i = 0; i < nb; ++i) for (int j = 0; j < 4; ++j) c.push_back(o[i].second * 4 + j);
        while ((int) c.size() < w) c.push_back(ctx - 4 + (int) c.size() - nb * 4);
        std::sort(c.begin(), c.end());
        std::copy(c.begin(), c.end(), ids.begin() + (size_t) r * cap);
        st[(size_t) r * 4 + 3] = w;
    }
    auto *dk = up(kc), *dv = up(vc); auto* dq = up(q); auto *di = up(ids), *ds = up(st);
    float *oa = dev<float>((size_t) rows * HD), *ob = dev<float>((size_t) rows * HD);
    float* pa = dev<float>(q35::attn_rows_part_floats(rows, NH, D, cap));
    float* pb = dev<float>(k::qsa_group_part_floats(rows, NH));
    auto* sc = dev<uint8_t>(k::qsa_group_scratch_bytes(rows, cap));
    bool okb = true;
    const int nsp = k::qsa_group_splits(rows, NKV);
    const auto fa = [&] { okb = q35::attn_decode_rows(dq, dk, dv, di, cap, ds, rows, cap, NH, NKV, D, scale, pa, oa, nullptr, 0, 0, true) && okb; };
    const auto fb = [&] {
        if (by_row) {
            okb = k::qsa_row_attn(dq, dk, dv, di, ds, cap, rows, NH, NKV, D, scale, ob, nullptr) && okb;
            return;
        }
        okb = k::qsa_group_attn(dq, dk, dv, di, ds, cap, rows, ctx, NH, NKV, D, scale, sc, pb, nsp, nullptr) && okb;
        q35::attn_merge_rows(pb, rows, NH, nsp, ob, nullptr);
    };
    const double ta = us(reps, fa), tb = us(reps, fb);
    if (!okb) { std::printf("attention: a kernel refused the shape\n"); return false; }
    const auto ha = down(oa, (size_t) rows * HD), hb = down(ob, (size_t) rows * HD);
    const int un = by_row ? 0 : down((const int32_t*) sc, 1)[0];
    // FP64 reference: 3 rows
    double ea = 0, eb = 0;
    for (int r : {0, rows / 2, rows - 1}) {
        std::vector<double> ref(HD, 0.0);
        const int w = st[(size_t) r * 4 + 3];
        for (int h = 0; h < NH; ++h) {
            std::vector<double> s(w);
            const int g = h / GH;
            for (int j = 0; j < w; ++j) {
                double a = 0;
                for (int d = 0; d < D; ++d) a += (double) q[((size_t) r * NH + h) * D + d] * h2d(kc[((size_t) ids[(size_t) r * cap + j] * NKV + g) * D + d]);
                s[j] = a * scale;
            }
            const double m = *std::max_element(s.begin(), s.end());
            double l = 0;
            for (int j = 0; j < w; ++j) {
                const double p = std::exp(s[j] - m);
                l += p;
                for (int d = 0; d < D; ++d) ref[(size_t) h * D + d] += p * h2d(vc[((size_t) ids[(size_t) r * cap + j] * NKV + g) * D + d]);
            }
            for (int d = 0; d < D; ++d) ref[(size_t) h * D + d] /= l;
        }
        ea = std::max(ea, rel({ha.begin() + (size_t) r * HD, ha.begin() + (size_t) (r + 1) * HD}, ref));
        eb = std::max(eb, rel({hb.begin() + (size_t) r * HD, hb.begin() + (size_t) (r + 1) * HD}, ref));
    }
    double all = 0;   // every row against the old kernel
    for (int r = 0; r < rows; ++r) {
        std::vector<double> o(ha.begin() + (size_t) r * HD, ha.begin() + (size_t) (r + 1) * HD);
        const double e = rel({hb.begin() + (size_t) r * HD, hb.begin() + (size_t) (r + 1) * HD}, o);
        all = std::isfinite(e) ? std::max(all, e) : 1e9;
    }
    const bool ok = all < 2e-3;
    std::printf("attention %s heads %d ctx %d rows %d overlap %.2f sharp %.0f: union %d; rel. error old %.1e new %.1e, worst row new-old %.1e; "
                "%.0f -> %.0f us (%.2fx) %s\n", by_row ? "by row" : "union", NH, ctx, rows, overlap, sharp, un, ea, eb, all, ta, tb, ta / tb, ok ? "OK" : "FAIL");
    for (void* p : {(void*) dk, (void*) dv, (void*) dq, (void*) di, (void*) ds, (void*) oa, (void*) ob, (void*) pa, (void*) pb, (void*) sc}) cudaFree(p);
    return ok;
}
// T rows of the hyper-connection's up product and mix: gate = lo . W^T, x = mean_c xn[c] sigmoid(gate[c])
bool gate_mix(int E, int LR, int T, int reps, std::mt19937& rng) {
    const int HC = 4;
    if (!q35::hc4_gate_mix16_ok(E, HC, LR)) { std::printf("gate mix: refused\n"); return false; }
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> w((size_t) HC * E * LR), lo((size_t) T * LR), xn((size_t) T * HC * E);
    for (auto& x : w) x = f2h(nd(rng) * 0.1f);
    for (auto& x : lo) x = f2h(nd(rng));
    for (auto& x : xn) x = f2h(nd(rng));
    auto *dw = up(w), *dl = up(lo), *dx = up(xn);
    float* m = dev<float>((size_t) T * E);
    auto* m16 = dev<uint16_t>((size_t) T * E);
    const double t = us(reps, [&] { q35::hc4_gate_mix16(dw, dl, LR, dx, E, T, m, m16, nullptr); });
    const auto h = down(m, (size_t) T * E);
    const auto h16 = down(m16, (size_t) T * E);
    bool same = true;
    for (size_t i = 0; i < h.size(); ++i) same &= h16[i] == f2h(h[i]) || std::fabs(h[i]) < 7e-5f;
    std::vector<float> a;
    std::vector<double> ref;
    for (int s = 0; s < 3000; ++s) {
        const int r = s < 8 ? (s & 1 ? T - 1 : 0) : (int) (rng() % T), e = s < 8 ? (s & 2 ? E - 1 : 0) : (int) (rng() % E);
        double v = 0;
        for (int c = 0; c < HC; ++c) {
            double g = 0;
            for (int i = 0; i < LR; ++i) g += h2d(lo[(size_t) r * LR + i]) * h2d(w[((size_t) c * E + e) * LR + i]);
            v += h2d(xn[((size_t) r * HC + c) * E + e]) / (1.0 + std::exp(-g));
        }
        a.push_back(h[(size_t) r * E + e]);
        ref.push_back(v / HC);
    }
    const double e = rel(a, ref);
    const bool ok = e < 1e-6 && same;
    std::printf("gate mix E %d rank %d T %d: rel. error %.1e, FP16 copy %s; %.0f us %s\n", E, LR, T, e, same ? "same" : "DIFFERS", t, ok ? "OK" : "FAIL");
    for (void* p : {(void*) dw, (void*) dl, (void*) dx, (void*) m, (void*) m16}) cudaFree(p);
    return ok;
}
// T rows through gdn_scan in one call (the prompt kernel) and in calls of 16 rows (the old one, state carried over)
bool recurrence(int T, float gate_mean, int reps, std::mt19937& rng, int HV = 32) {
    const int S = 128, HK = 16, C = (2 * HK + HV) * S;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::vector<float> h((size_t) T * C), gate((size_t) T * HV), beta((size_t) T * HV), st((size_t) S * HV * S);
    for (int t = 0; t < T; ++t) {
        float* r = h.data() + (size_t) t * C;
        for (int i = 0; i < C; ++i) r[i] = nd(rng);
        for (int i = 0; i < 2 * HK; ++i) {
            double n = 0;
            for (int d = 0; d < S; ++d) n += r[i * S + d] * r[i * S + d];
            for (int d = 0; d < S; ++d) r[i * S + d] = (float) (r[i * S + d] / std::sqrt(n));
        }
    }
    for (auto& x : gate) x = -gate_mean * ud(rng);
    for (auto& x : beta) x = ud(rng);
    for (auto& x : st) x = nd(rng) * 0.1f;
    float *dh = up(h), *dg = up(gate), *db = up(beta), *sa = up(st), *sb = up(st), *si = up(st);
    float *oa = dev<float>((size_t) T * HV * S), *ob = dev<float>((size_t) T * HV * S);
    const auto fa = [&] {
        cudaMemcpyAsync(sa, si, st.size() * 4, cudaMemcpyDeviceToDevice, nullptr);
        for (int t = 0; t < T; t += 16)
            q35::gdn_scan(sa, dh + (size_t) t * C, std::min(16, T - t), C, dg + (size_t) t * HV, db + (size_t) t * HV, S, HK, HV,
                          oa + (size_t) t * HV * S, nullptr);
    };
    const auto fb = [&] {
        cudaMemcpyAsync(sb, si, st.size() * 4, cudaMemcpyDeviceToDevice, nullptr);
        q35::gdn_scan(sb, dh, T, C, dg, db, S, HK, HV, ob, nullptr);
    };
    const double ta = us(reps, fa), tb = us(reps, fb);
    const auto ha = down(oa, (size_t) T * HV * S), hb = down(ob, (size_t) T * HV * S), za = down(sa, st.size()), zb = down(sb, st.size());
    // FP64: v head 5
    const int hv = 5;
    std::vector<double> z((size_t) S * S), ro((size_t) T * S);
    for (int i = 0; i < S; ++i) for (int j = 0; j < S; ++j) z[(size_t) i * S + j] = st[((size_t) i * HV + hv) * S + j];
    for (int t = 0; t < T; ++t) {
        const float* r = h.data() + (size_t) t * C;
        const float *q = r + (hv % HK) * S, *kk = r + (HK + hv % HK) * S, *v = r + (2 * HK + hv) * S;
        const double dec = std::exp((double) gate[(size_t) t * HV + hv]), b = beta[(size_t) t * HV + hv];
        std::vector<double> x(S, 0.0), o(S, 0.0);
        for (int i = 0; i < S; ++i) for (int j = 0; j < S; ++j) x[j] += (z[(size_t) i * S + j] *= dec) * kk[i];
        for (int i = 0; i < S; ++i) for (int j = 0; j < S; ++j) o[j] += (z[(size_t) i * S + j] += kk[i] * (v[j] - x[j]) * b) * q[i];
        std::copy(o.begin(), o.end(), ro.begin() + (size_t) t * S);
    }
    const auto pick = [&](const std::vector<float>& o) {
        std::vector<float> r((size_t) T * S);
        for (int t = 0; t < T; ++t) std::copy_n(o.begin() + ((size_t) t * HV + hv) * S, S, r.begin() + (size_t) t * S);
        return r;
    };
    const double ea = rel(pick(ha), ro), eb = rel(pick(hb), ro), eo = rel(hb, {ha.begin(), ha.end()}), es = rel(zb, {za.begin(), za.end()});
    const bool ok = eo < 2e-6 && es < 2e-6 && eb < 1e-6;
    std::printf("recurrence heads %d T %d gate %.3f: rel. error old %.1e new %.1e; new-old outputs %.1e state %.1e; %.0f -> %.0f us (%.2fx) %s\n",
                HV, T, gate_mean, ea, eb, eo, es, ta, tb, ta / tb, ok ? "OK" : "FAIL");
    for (void* p : {(void*) dh, (void*) dg, (void*) db, (void*) sa, (void*) sb, (void*) si, (void*) oa, (void*) ob}) cudaFree(p);
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 20;
    std::mt19937 rng(7);
    bool ok = true;
    ok &= attention(32768, 256, 0.9, 1, reps, rng);
    ok &= attention(32768, 256, 0.9, 8, reps, rng);
    ok &= attention(12288, 256, 0.8, 1, reps, rng);
    ok &= attention(20000, 61, 0.0, 3, reps, rng);
    ok &= attention(4096, 3, 0.5, 1, reps, rng);
    for (int gh : {8, 12, 16}) {
        if (!k::qsa_row_attn_ok(gh * 2, 2, 256)) { std::printf("by row: no kernel for %d heads a KV head here\n", gh); continue; }
        ok &= attention(32768, 256, 0.9, 1, reps, rng, true, gh);
        ok &= attention(32768, 256, 0.9, 8, reps, rng, true, gh);
        ok &= attention(20000, 61, 0.0, 3, reps, rng, true, gh);
        ok &= attention(4096, 3, 0.5, 1, reps, rng, true, gh);
    }
    ok &= gate_mix(2560, 320, 1024, reps, rng);
    ok &= gate_mix(2048, 256, 77, reps, rng);
    ok &= gate_mix(2560, 320, 1, reps, rng);
    ok &= recurrence(1024, 0.01f, reps, rng);
    ok &= recurrence(1024, 1.0f, reps, rng);
    ok &= recurrence(33, 0.1f, reps, rng);
    for (int hv : {32, 48})   // (gdn_tc.cu: chunks of 32 rows, 512 rows a launch)
        for (int T : {32, 64, 511, 513, 2048}) ok &= recurrence(T, 0.05f, reps, rng, hv);
    std::printf("%s\n", ok ? "ALL OK" : "FAILED");
    return ok ? 0 : 1;
}
