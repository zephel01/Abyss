// kernels.mm - every kernel against a CPU reference (double precision, written from ref/qwen4.py's semantics and
// ggml's dequantizers, not from the kernels).  Floats: max |gpu - ref| / max |ref| <= 1e-5 (GEMV: per row, over
// sum |w x|); ids, ranks, selections and copies: exact.  Run before and after a kernel is replaced (STAGE1 2a).
#include <tuple>
#include "forward.h"
#include "memfit.h"
#include "ple_host.hpp"

#include "../shaders/common.h"
#include "../shaders/iq_tables.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
#include <functional>
#include <string>
#include <vector>

using namespace abyss;
typedef __fp16 f16;

static Mtl M;
static int n_fail = 0, n_pass = 0;

// ---------------------------------------------------------------- harness
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() {
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return rs;
}
static float urand(float lo = -1.f, float hi = 1.f) { return lo + (hi - lo) * (float) ((rnd() >> 40) * (1.0 / (1ull << 24))); }
static std::vector<float> fvec(size_t n, float lo = -1.f, float hi = 1.f) {
    std::vector<float> v(n);
    for (auto &x : v) x = urand(lo, hi);
    return v;
}

static id<MTLBuffer> buf(const void *p, size_t n) {
    id<MTLBuffer> b = [M.dev newBufferWithLength:(n ? n : 16) options:MTLResourceStorageModeShared];
    if (p) memcpy(b.contents, p, n);
    else memset(b.contents, 0, n ? n : 16);
    return b;
}
template <class T> static id<MTLBuffer> vbuf(const std::vector<T> &v) { return buf(v.data(), v.size() * sizeof(T)); }
static id<MTLBuffer> zbuf(size_t n) { return buf(nullptr, n); }
template <class T> static std::vector<T> rd(id<MTLBuffer> b, size_t n, size_t off = 0) {
    std::vector<T> v(n);
    memcpy(v.data(), (const char *) b.contents + off, n * sizeof(T));
    return v;
}

struct Bind { int idx; id<MTLBuffer> b; uint64_t off = 0; };
static double run(const char *k, std::vector<Bind> bs, const void *args, size_t argsz, int argidx, MTLSize grid,
                  MTLSize tg) {
    id<MTLCommandBuffer> cb = [M.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:M.pso(k, (uint64_t) tg.width * tg.height * tg.depth)];
    for (auto &x : bs) [enc setBuffer:x.b offset:x.off atIndex:x.idx];
    if (args) [enc setBytes:args length:argsz atIndex:argidx];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) printf("  (%s: %s)\n", k, cb.error.localizedDescription.UTF8String);
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;   // ms
}
static MTLSize S1(uint64_t x, uint64_t y = 1) { return MTLSizeMake(x, y, 1); }

static void report(const std::string &name, bool ok, double err, const char *what = "err") {
    printf("%s %-34s %s %.2e\n", ok ? "PASS" : "FAIL", name.c_str(), what, err);
    ok ? ++n_pass : ++n_fail;
}
// max |g - r| / max |r|
static void cmpf(const std::string &name, const float *g, const std::vector<double> &r, double tol = 1e-5) {
    double mx = 1e-30, e = 0;
    bool nan = false;
    for (size_t i = 0; i < r.size(); ++i) {
        mx = std::max(mx, std::fabs(r[i]));
        if (!std::isfinite(g[i])) nan = true;
        e = std::max(e, std::fabs((double) g[i] - r[i]));
    }
    report(name, !nan && e / mx <= tol, nan ? INFINITY : e / mx);
}
template <class T> static void cmpx(const std::string &name, const T *g, const std::vector<T> &r) {
    size_t bad = 0;
    for (size_t i = 0; i < r.size(); ++i) bad += !(g[i] == r[i]);
    report(name, bad == 0, (double) bad, "mismatches");
}

static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }
static double silu(double x) { return x * sigm(x); }
static double softplus(double x) { return x > 20 ? x : std::log1p(std::exp(x)); }

// ---------------------------------------------------------------- ggml dequantizers (ggml-quants.c layouts)
static const int8_t kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static float h2f(const uint8_t *p) { f16 h; memcpy(&h, p, 2); return (float) h; }
static void put_h(uint8_t *p, float v) { f16 h = (f16) v; memcpy(p, &h, 2); }

struct QType { uint32_t t; const char *name; int blk, bytes; };
static const QType QT[] = {{T_F32, "f32", 1, 4},       {T_F16, "f16", 1, 2},          {T_BF16, "bf16", 1, 2},
                           {T_Q8_0, "q8_0", 32, 34},   {T_IQ4_NL, "iq4_nl", 32, 18}, {T_Q4_K, "q4_k", 256, 144},
                           {T_Q5_K, "q5_k", 256, 176}, {T_Q6_K, "q6_k", 256, 210},
                           // MLX affine (QT[8..12]): bf16 scale, bf16 bias, then the values as a little-endian bit stream
                           {T_A4G64, "a4g64", 64, 36}, {T_A6G64, "a6g64", 64, 52}, {T_A8G64, "a8g64", 64, 68},
                           {T_A8G128, "a8g128", 128, 132}, {T_A4G32, "a4g32", 32, 20},
                           // steps 4 and 5: ggml's IQ quants (QT[13..17])
                           {T_IQ2_XXS, "iq2_xxs", 256, 66}, {T_IQ2_XS, "iq2_xs", 256, 74}, {T_IQ2_S, "iq2_s", 256, 82},
                           {T_IQ3_XXS, "iq3_xxs", 256, 98}, {T_IQ3_S, "iq3_s", 256, 110}};
static bool is_iq(uint32_t t) { return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS ||
                                  t == T_IQ3_S; }
static float bf2f(const uint8_t *p) { uint32_t u = (uint32_t) (p[0] | (p[1] << 8)) << 16; float v; memcpy(&v, &u, 4); return v; }
static void put_bf(uint8_t *p, float v) { uint32_t u; memcpy(&u, &v, 4); p[0] = (u >> 16) & 255; p[1] = u >> 24; }
static int abits(uint32_t t) { return t == T_A6G64 ? 6 : t == T_A8G64 || t == T_A8G128 ? 8 : 4; }

static void k_scale_min(int j, const uint8_t *q, int &d, int &m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ggml's dequantize_row_iq2_xxs / _iq2_xs / _iq2_s / _iq3_xxs / _iq3_s for one 256-weight block, read from the format
// (ggml-common.h's block_iq*, the grids and ksigns_iq2xs from iq_tables.h): a group of 8 weights is db x grid byte x
// sign, float products in ggml's order, so a kernel's dequantized weight must equal this bit for bit
static uint32_t le32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t) p[3] << 24; }
static void iq_block(uint32_t t, const uint8_t *p, float *y) {
    const float d = h2f(p);
    for (int ib = 0; ib < 8; ++ib)
        for (int l = 0; l < 4; ++l) {
            uint8_t g[8], sg;
            float db;
            if (t == T_IQ2_XXS) {
                const uint8_t *q = p + 2 + 8 * ib;
                const uint32_t a1 = le32(q + 4);
                db = d * (0.5f + (a1 >> 28)) * 0.25f;
                memcpy(g, &iq2xxs_grid[q[l]], 8);
                sg = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
            } else if (t == T_IQ2_XS) {
                const uint16_t v = (uint16_t) (p[2 + 8 * ib + 2 * l] | p[3 + 8 * ib + 2 * l] << 8);
                db = d * (0.5f + ((p[66 + ib] >> (4 * (l / 2))) & 15)) * 0.25f;
                memcpy(g, &iq2xs_grid[v & 511], 8);
                sg = ksigns_iq2xs[v >> 9];
            } else if (t == T_IQ2_S) {
                const int idx = p[2 + 4 * ib + l] | ((p[66 + ib] << (8 - 2 * l)) & 0x300);
                db = d * (0.5f + ((p[74 + ib] >> (4 * (l / 2))) & 15)) * 0.25f;
                memcpy(g, &iq2s_grid[idx], 8);
                sg = p[34 + 4 * ib + l];
            } else if (t == T_IQ3_S) {   // the unit's scale nibble, a group's 2 indices with their 9th bits from qh
                const int s = (p[106 + ib / 2] >> (4 * (ib % 2))) & 15;
                db = d * (1 + 2 * s);
                const int h = p[66 + ib];
                memcpy(g, &iq3s_grid[p[2 + 8 * ib + 2 * l] | ((h << (8 - 2 * l)) & 256)], 4);
                memcpy(g + 4, &iq3s_grid[p[3 + 8 * ib + 2 * l] | ((h << (7 - 2 * l)) & 256)], 4);
                sg = p[74 + 4 * ib + l];
            } else {   // IQ3_XXS
                const uint32_t a = le32(p + 66 + 4 * ib);
                db = d * (0.5f + (a >> 28)) * 0.5f;
                memcpy(g, &iq3xxs_grid[p[2 + 8 * ib + 2 * l]], 4);
                memcpy(g + 4, &iq3xxs_grid[p[3 + 8 * ib + 2 * l]], 4);
                sg = ksigns_iq2xs[(a >> (7 * l)) & 127];
            }
            for (int k = 0; k < 8; ++k) y[32 * ib + 8 * l + k] = db * g[k] * ((sg >> k) & 1 ? -1.f : 1.f);
        }
}

// one row of n elements
static void dequant(const QType &q, const uint8_t *row, int n, double *y) {
    switch (q.t) {
    case T_F32: for (int i = 0; i < n; ++i) { float v; memcpy(&v, row + 4 * i, 4); y[i] = v; } break;
    case T_F16: for (int i = 0; i < n; ++i) y[i] = h2f(row + 2 * i); break;
    case T_BF16:
        for (int i = 0; i < n; ++i) { uint32_t u = (uint32_t) (row[2 * i] | (row[2 * i + 1] << 8)) << 16; float v; memcpy(&v, &u, 4); y[i] = v; }
        break;
    case T_Q8_0:
        for (int b = 0; b < n / 32; ++b) {
            const uint8_t *p = row + b * 34;
            for (int j = 0; j < 32; ++j) y[b * 32 + j] = (double) h2f(p) * (int8_t) p[2 + j];
        }
        break;
    case T_IQ4_NL:
        for (int b = 0; b < n / 32; ++b) {
            const uint8_t *p = row + b * 18;
            const double d = h2f(p);
            for (int j = 0; j < 16; ++j) {
                y[b * 32 + j] = d * kv_iq4nl[p[2 + j] & 15];
                y[b * 32 + j + 16] = d * kv_iq4nl[p[2 + j] >> 4];
            }
        }
        break;
    case T_Q4_K:
        for (int b = 0; b < n / 256; ++b) {
            const uint8_t *p = row + b * 144, *sc = p + 4, *qs = p + 16;
            const double d = h2f(p), dmin = h2f(p + 2);
            double *o = y + b * 256;
            for (int j = 0, is = 0; j < 256; j += 64, is += 2, qs += 32) {
                int s1, m1, s2, m2;
                k_scale_min(is, sc, s1, m1);
                k_scale_min(is + 1, sc, s2, m2);
                for (int l = 0; l < 32; ++l) *o++ = d * s1 * (qs[l] & 0xF) - dmin * m1;
                for (int l = 0; l < 32; ++l) *o++ = d * s2 * (qs[l] >> 4) - dmin * m2;
            }
        }
        break;
    case T_Q5_K:
        for (int b = 0; b < n / 256; ++b) {
            const uint8_t *p = row + b * 176, *sc = p + 4, *qh = p + 16, *ql = p + 48;
            const double d = h2f(p), dmin = h2f(p + 2);
            double *o = y + b * 256;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0, is = 0; j < 256; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
                int s1, m1, s2, m2;
                k_scale_min(is, sc, s1, m1);
                k_scale_min(is + 1, sc, s2, m2);
                for (int l = 0; l < 32; ++l) *o++ = d * s1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - dmin * m1;
                for (int l = 0; l < 32; ++l) *o++ = d * s2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - dmin * m2;
            }
        }
        break;
    case T_Q6_K:
        for (int b = 0; b < n / 256; ++b) {
            const uint8_t *p = row + b * 210, *ql = p, *qh = p + 128;
            const int8_t *sc = (const int8_t *) (p + 192);
            const double d = h2f(p + 208);
            double *o = y + b * 256;
            for (int nn = 0; nn < 256; nn += 128, o += 128, ql += 64, qh += 32, sc += 8)
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    o[l] = d * sc[is] * q1;
                    o[l + 32] = d * sc[is + 2] * q2;
                    o[l + 64] = d * sc[is + 4] * q3;
                    o[l + 96] = d * sc[is + 6] * q4;
                }
        }
        break;
    case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: case T_IQ3_S:
        for (int b = 0; b < n / 256; ++b) {
            float f[256];
            iq_block(q.t, row + b * q.bytes, f);
            for (int i = 0; i < 256; ++i) y[b * 256 + i] = f[i];
        }
        break;
    case T_A4G64: case T_A6G64: case T_A8G64: case T_A8G128: case T_A4G32: {
        const int bits = abits(q.t);
        for (int b = 0; b < n / q.blk; ++b) {
            const uint8_t *p = row + b * q.bytes, *v = p + 4;
            const double sc = bf2f(p), bi = bf2f(p + 2);
            for (int j = 0; j < q.blk; ++j) {
                const int bit = j * bits;
                const uint32_t w = (uint32_t) v[bit / 8] | (bit / 8 + 1 < q.bytes - 4 ? (uint32_t) v[bit / 8 + 1] << 8 : 0);
                y[b * q.blk + j] = sc * ((w >> (bit % 8)) & ((1u << bits) - 1)) + bi;
            }
        }
    } break;
    }
}

// random rows of a type, the scales kept finite and small
static std::vector<uint8_t> qrows(const QType &q, int rows, int n) {
    const size_t rb = (size_t) n / q.blk * q.bytes;
    std::vector<uint8_t> w(rb * rows);
    for (auto &b : w) b = (uint8_t) rnd();
    for (int r = 0; r < rows; ++r) {
        uint8_t *row = w.data() + r * rb;
        for (int b = 0; b < n / q.blk; ++b) {
            uint8_t *p = row + b * q.bytes;
            switch (q.t) {
            case T_F32: { float v = urand(); memcpy(p, &v, 4); } break;
            case T_F16: put_h(p, urand()); break;
            case T_BF16: { float v = urand(); uint32_t u; memcpy(&u, &v, 4); p[0] = (u >> 16) & 255; p[1] = u >> 24; } break;
            case T_Q8_0: case T_IQ4_NL: put_h(p, urand(0.001f, 0.01f)); break;
            case T_Q4_K: case T_Q5_K: put_h(p, urand(0.0005f, 0.002f)); put_h(p + 2, urand(0.0005f, 0.002f)); break;
            case T_Q6_K: put_h(p + 208, urand(0.0005f, 0.002f)); break;
            case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: case T_IQ3_S: put_h(p, urand(0.0005f, 0.002f)); break;
            case T_A4G64: case T_A6G64: case T_A8G64: case T_A8G128: case T_A4G32: {
                const float sc = urand(0.0005f, 0.002f) * 16.f / (float) (1 << abits(q.t));
                put_bf(p, sc);
                put_bf(p + 2, -sc * (float) (1 << (abits(q.t) - 1)) * urand(0.8f, 1.2f));
            } break;
            }
        }
    }
    return w;
}

static void geom(const char *k, uint32_t &nr, uint32_t &nsg) {
    nr = GEMV_NR; nsg = GEMV_NSG;
    unsigned a, b;
    if (sscanf(k, "gemv_q6k_r%us%u", &a, &b) == 2) { nr = a; nsg = b; }
}
static const char *gemv_name(uint32_t t) {
    for (auto &q : QT) if (q.t == t) { static std::string s; s = std::string("gemv_") + q.name; return s.c_str(); }
    return nullptr;
}

// ---------------------------------------------------------------- GEMV
// nmat stacked matrices [M, K]; batch b uses ids[b] (or b); x at b * x_bs, y at b * y_bs
// 0.2.7 (#75): the memory check on a 16 GB Mac (mem_fit: the limit's source, fits with MEM_MARGIN_MB, the suggestion)
// 0.2.7 (#75): Mtl::warm builds pipelines in the background; a pso() that comes before they are done waits for them
// (not made again), one not warmed is made on use, a name not in the metallib is left out.  Its own Mtl: the
// pipelines are new to it
static void test_psowarm() {
    Mtl W;
    std::string err;
    if (!W.init(err)) { report("psowarm init", false, 0, err.c_str()); return; }
    const std::vector<std::string> names = {"argmax_part", "argmax_final", "moe_combine", "hc_lo", "copy_f32",
                                            "gemv_q8_0_c8", "gemv_q8_0", "no_such_kernel"};
    const int n = W.warm(names);
    report("psowarm skips a missing name", n == (int) names.size() - 1, n, "started");
    report("psowarm counts", W.warm_n == n, W.warm_n, "warm_n");
    // at once, in reverse: the last started are the least likely done
    bool all = true, same = true;
    for (int i = (int) names.size() - 2; i >= 0; --i) {
        id<MTLComputePipelineState> a = W.pso(names[i]), b = W.pso(names[i]);
        all &= a != nil && a.maxTotalThreadsPerThreadgroup > 0;
        same &= a == b;
    }
    report("psowarm pipelines usable before warm-up ends", all, 0, "");
    report("psowarm one pipeline a name", same, 0, "");
    report("psowarm none made again on use", W.pso_n == 0, W.pso_n, "pso_n");
    report("psowarm all done", W.warm_done.load() == n, W.warm_done.load(), "warm_done");
    W.pso("rms_rows");   // not warmed: made on use
    report("psowarm a name not warmed is made", W.pso_n == 1, W.pso_n, "pso_n");
    // a second warm() of done names starts nothing
    report("psowarm again starts nothing", W.warm(names) == 0, 0, "");
}

static void test_memfit() {
    const uint64_t MB = 1048576, mem = 16384;
    struct Case {
        const char *name;
        uint64_t need_mb, rec_mb;
        long long wired;
        bool fits;
        const char *src;
        uint64_t lim, suggest;
    } cs[] = {
        // macOS 27.3's default (sysctl 0): recommendedMaxWorkingSetSize 12124 MB, the 16 GB settings' 11.5 GB
        {"memfit 16G sysctl 0, rec 12124", 11500, 12124, 0, true, "metal", 12124, 12800},
        // the sysctl set (SMALL_MAC.ja.md's 12800): it is the limit (the device's value follows it)
        {"memfit 16G sysctl 12800", 11500, 12800, 12800, true, "sysctl", 12800, 12800},
        // macOS 27.2.1's default, 2/3 of 16 GB: does not fit, 12800 suggested
        {"memfit 16G sysctl 0, rec 10922", 11500, 10922, 0, false, "metal", 10922, 12800},
        // the margin's edge: need + 512 = the limit fits, one MB more does not
        {"memfit 16G margin edge fits", 12124 - MEM_MARGIN_MB, 12124, 0, true, "metal", 12124, 12800},
        {"memfit 16G margin edge over", 12124 - MEM_MARGIN_MB + 1, 12124, 0, false, "metal", 12124, 12800},
        // the full settings (13.1 GB): does not fit; the suggestion is over 12800 (need + 1.5 GB)
        {"memfit 16G need 13.1 GB", 13100, 12124, 0, false, "metal", 12124, 14848},
    };
    for (const Case &c : cs) {
        const MemFit f = mem_fit(c.need_mb * MB, c.rec_mb * MB, c.wired, mem);
        const bool ok = f.fits == c.fits && !strcmp(f.source, c.src) && f.lim_mb == c.lim && f.suggest_mb == c.suggest &&
                        f.need_mb == c.need_mb;
        report(c.name, ok, (double) f.lim_mb, "lim_mb");
        if (!ok)
            printf("  got fits %d source %s lim %llu suggest %llu need %llu\n", f.fits, f.source,
                   (unsigned long long) f.lim_mb, (unsigned long long) f.suggest_mb, (unsigned long long) f.need_mb);
    }
    // too small: a 13.1 GB need's suggestion leaves under 3 GB of 16 GB
    const MemFit t = mem_fit(13100 * MB, 12124 * MB, 0, mem);
    report("memfit 16G too small", t.too_small, (double) t.suggest_mb, "suggest_mb");
    // a byte over a MB rounds the need up
    const MemFit r = mem_fit(11500 * MB + 1, 12124 * MB, 0, mem);
    report("memfit need rounds up", r.need_mb == 11501, (double) r.need_mb, "need_mb");
}

static void test_gemv(const QType &q, int K, int Mr, int nmat, std::vector<int> ids, uint32_t x_bs, uint32_t y_bs,
                      const char *kernel = nullptr) {
    const int batch = ids.empty() ? 1 : (int) ids.size();
    const size_t rb = (size_t) K / q.blk * q.bytes;
    std::vector<uint8_t> w = qrows(q, Mr * nmat, K);
    std::vector<float> x = fvec((size_t) (batch - 1) * x_bs + K);
    const size_t ny = (size_t) (batch - 1) * y_bs + Mr;
    id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), by = zbuf(ny * 4), bi = ids.empty() ? zbuf(16) : vbuf(ids);
    GemvArgs a{};
    a.K = K; a.M = Mr; a.use_ids = !ids.empty(); a.x_bstride = x_bs; a.y_bstride = y_bs;
    a.row_bytes = rb; a.w_bstride = nmat > 1 ? rb * Mr : 0;
    const char *kn = kernel ? kernel : gemv_name(q.t);
    uint32_t nr, nsg;
    geom(kn, nr, nsg);
    const uint32_t rows_tg = nsg * nr;
    run(kn, {{0, bw}, {1, bx}, {2, by}, {4, bi}}, &a, sizeof a, 3, S1((Mr + rows_tg - 1) / rows_tg, batch), S1(32 * nsg));
    std::vector<float> y = rd<float>(by, ny);
    std::vector<double> row(K);
    double e = 0;
    for (int b = 0; b < batch; ++b) {
        const int m = ids.empty() ? b : ids[b];
        for (int r = 0; r < Mr; ++r) {
            dequant(q, w.data() + ((size_t) m * Mr + r) * rb, K, row.data());
            double s = 0, sa = 1e-30;
            for (int k = 0; k < K; ++k) { s += row[k] * x[(size_t) b * x_bs + k]; sa += std::fabs(row[k] * x[(size_t) b * x_bs + k]); }
            const float g = y[(size_t) b * y_bs + r];
            e = std::max(e, std::isfinite(g) ? std::fabs(g - s) / sa : INFINITY);
        }
    }
    char nm[96];
    snprintf(nm, sizeof nm, "%s K%d M%d b%d%s", kernel ? kernel : gemv_name(q.t), K, Mr, batch, ids.empty() ? "" : " ids");
    report(nm, e <= 1e-5, e);
}

// ---------------------------------------------------------------- step 4: dq_<iq type> (mm.metal's deq16, iq.h's g8)
// rows to float against iq_block, bit for bit
static size_t dq_bad(const QType &q, const std::vector<uint8_t> &w, int rows, int K) {
    const uint64_t rb = (uint64_t) K / 256 * q.bytes;
    id<MTLBuffer> by = zbuf((size_t) rows * K * 4);
    MmArgs a{};
    a.K = K; a.M = rows; a.row_bytes = rb;
    const std::string kn = std::string("dq_") + q.name;
    run(kn.c_str(), {{0, vbuf(w)}, {1, by}}, &a, sizeof a, 2, S1((K / 32 + 31) / 32, (rows + 3) / 4), S1(32, 4));
    auto g = rd<float>(by, (size_t) rows * K);
    std::vector<float> f(K);
    size_t bad = 0;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < K / 256; ++b) iq_block(q.t, w.data() + r * rb + b * q.bytes, f.data() + b * 256);
        for (int i = 0; i < K; ++i) bad += memcmp(&f[i], &g[(size_t) r * K + i], 4) != 0;
    }
    return bad;
}
static void test_dq(const QType &q, int rows, int K) {
    const size_t bad = dq_bad(q, qrows(q, rows, K), rows, K);
    char nm[80];
    snprintf(nm, sizeof nm, "dq_%s %dx%d random", q.name, rows, K);
    report(nm, bad == 0, (double) bad, "bits");
}
// rows of a real model (ABYSS_TEST_IQ_GGUF: a GGUF with the IQ types): n rows of each IQ type, spread over its tensors
static void test_dq_real(const char *path, int n) {
    Gguf g;
    std::string err;
    if (!g.open(path, err)) { report(std::string("dq real: ") + err, false, 0); return; }
    for (const QType &q : QT) {
        if (!is_iq(q.t)) continue;
        std::vector<int64_t> Ks;   // gate/up and down differ in K: check each K
        for (const Tensor &t : g.tensors())
            if (t.type == q.t && std::find(Ks.begin(), Ks.end(), t.ne[0]) == Ks.end()) Ks.push_back(t.ne[0]);
        for (const int64_t K64 : Ks) {
        std::vector<const Tensor *> ts;
        for (const Tensor &t : g.tensors()) if (t.type == q.t && t.ne[0] == K64) ts.push_back(&t);
        const int K = (int) K64;
        const uint64_t rb = ts[0]->row_bytes();
        std::vector<uint8_t> w;
        std::mt19937 rng(77);
        int rows = 0;
        for (int i = 0; i < n; ++i) {
            const Tensor *t = ts[i % ts.size()];
            const uint64_t nr = t->nbytes / rb;
            const uint64_t r = std::uniform_int_distribution<uint64_t>(0, nr - 1)(rng);
            const uint8_t *p = g.data() + t->offset + r * rb;
            w.insert(w.end(), p, p + rb);
            ++rows;
        }
        const size_t bad = dq_bad(q, w, rows, K);
        char nm[96];
        snprintf(nm, sizeof nm, "dq_%s real %d rows x%d (%zu tensors)", q.name, rows, K, ts.size());
        report(nm, bad == 0, (double) bad, "bits");
        }
    }
}

// ---------------------------------------------------------------- small ops
static void test_embed() {
    const QType &q = QT[4];
    const int E = 2048, hc = 4, V = 50, p = 3;
    std::vector<uint8_t> w = qrows(q, V, E);
    std::vector<int> hist = {7, 1, 2, 41, 5};
    id<MTLBuffer> bR = zbuf(hc * E * 4);
    EmbedArgs a{(uint32_t) p, E, hc, 0, (uint64_t) E / 32 * 18};
    run("embed_iq4nl", {{0, vbuf(w)}, {1, vbuf(hist)}, {2, bR}}, &a, sizeof a, 3, S1(E / 256), S1(256));
    std::vector<double> row(E), ref(hc * E);
    dequant(q, w.data() + (size_t) hist[p] * a.row_bytes, E, row.data());
    for (int c = 0; c < hc; ++c) for (int i = 0; i < E; ++i) ref[c * E + i] = row[i];
    cmpf("embed_iq4nl", rd<float>(bR, hc * E).data(), ref, 0);
}

static void test_rms() {
    const int n = 2048, rows = 4;
    auto x = fvec(rows * n), w = fvec(rows * n, 0.5f, 1.5f);
    id<MTLBuffer> by = zbuf(rows * n * 4);
    RmsArgs a{n, n, 1e-6f, 0};
    run("rms_rows", {{0, vbuf(x)}, {1, vbuf(w)}, {2, by}}, &a, sizeof a, 3, S1(rows), S1(256));
    std::vector<double> ref(rows * n);
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int i = 0; i < n; ++i) ss += (double) x[r * n + i] * x[r * n + i];
        const double sc = 1.0 / std::sqrt(ss / n + 1e-6);
        for (int i = 0; i < n; ++i) ref[r * n + i] = x[r * n + i] * sc * w[r * n + i];
    }
    cmpf("rms_rows", rd<float>(by, rows * n).data(), ref);
}

static void test_hc() {
    const int E = 2048, hc = 4, nlo = 300;
    auto t = fvec(nlo + hc, -4, 4);
    id<MTLBuffer> blo = zbuf(nlo * 4), binj = zbuf(16 * 4);
    HcArgs a{E, hc, nlo, 1};
    run("hc_lo", {{0, vbuf(t)}, {1, blo}, {2, binj}}, &a, sizeof a, 3, S1((nlo + 255) / 256), S1(256));
    std::vector<double> rlo(nlo), rinj(hc);
    for (int i = 0; i < nlo; ++i) rlo[i] = silu(t[i] / hc);
    for (int i = 0; i < hc; ++i) rinj[i] = 2 * sigm(t[nlo + i] / hc);
    cmpf("hc_lo lo", rd<float>(blo, nlo).data(), rlo);
    cmpf("hc_lo inject", rd<float>(binj, hc).data(), rinj);

    auto u = fvec(hc * E, -3, 3), xn = fvec(hc * E);
    id<MTLBuffer> bx = zbuf(E * 4);
    run("hc_combine", {{0, vbuf(u)}, {1, vbuf(xn)}, {2, bx}}, &a, sizeof a, 3, S1(E / 256), S1(256));
    std::vector<double> rx(E);
    for (int i = 0; i < E; ++i) {
        double s = 0;
        for (int c = 0; c < hc; ++c) s += sigm(u[c * E + i]) * xn[c * E + i];
        rx[i] = s / hc;
    }
    cmpf("hc_combine", rd<float>(bx, E).data(), rx);

    auto R = fvec(hc * E), y = fvec(E), inj = fvec(hc, 0, 2);
    id<MTLBuffer> bR = vbuf(R);
    run("resid_add", {{0, bR}, {1, vbuf(y)}, {2, vbuf(inj)}}, &a, sizeof a, 3, S1((hc * E + 255) / 256), S1(256));
    std::vector<double> rR(hc * E);
    for (int c = 0; c < hc; ++c) for (int i = 0; i < E; ++i) rR[c * E + i] = R[c * E + i] + (double) inj[c] * y[i];
    cmpf("resid_add", rd<float>(bR, hc * E).data(), rR);
}

static void test_gdn(bool first) {
    const int HK = 2, HV = 4, S = 128, C = 2 * HK * S + HV * S;
    const std::string sfx = first ? " first" : "";
    // conv
    auto qkvz = fvec(C + HV * S), w = fvec(C * 4), st = fvec(3 * C);
    id<MTLBuffer> bst_new = zbuf(3 * C * 4), bh = zbuf(C * 4);
    GdnArgs a{(uint32_t) C, HK, HV, S, first ? 1u : 0u, 1e-6f, 0, 0};
    run("gdn_conv", {{0, vbuf(qkvz)}, {1, vbuf(w)}, {2, vbuf(st)}, {3, bst_new}, {4, bh}}, &a, sizeof a, 5,
        S1((C + 255) / 256), S1(256));
    std::vector<double> rh(C), rst(3 * C);
    for (int ch = 0; ch < C; ++ch) {
        double win[4];
        for (int t = 0; t < 3; ++t) win[t] = first ? 0 : st[t * C + ch];
        win[3] = qkvz[ch];
        double s = 0;
        for (int t = 0; t < 4; ++t) s += w[ch * 4 + t] * win[t];
        rh[ch] = silu(s);
        for (int t = 0; t < 3; ++t) rst[t * C + ch] = win[t + 1];
    }
    cmpf("gdn_conv h" + sfx, rd<float>(bh, C).data(), rh);
    cmpf("gdn_conv state" + sfx, rd<float>(bst_new, 3 * C).data(), rst, 0);

    // step
    auto h = fvec(C), ba = fvec(2 * HV), ssm_a = fvec(HV, -2, -0.1f), dtb = fvec(HV), nrm = fvec(S, 0.5f, 1.5f);
    auto Sp = fvec((size_t) HV * S * S, -0.5f, 0.5f);
    id<MTLBuffer> bSn = zbuf((size_t) HV * S * S * 4), by = zbuf(HV * S * 4);
    run("gdn_step", {{0, vbuf(h)}, {1, vbuf(qkvz)}, {2, vbuf(ba)}, {3, vbuf(ssm_a)}, {4, vbuf(dtb)}, {5, vbuf(nrm)},
                     {6, vbuf(Sp)}, {7, bSn}, {8, by}}, &a, sizeof a, 9, S1(HV), S1(S));
    std::vector<double> rSn((size_t) HV * S * S), ry(HV * S);
    for (int j = 0; j < HV; ++j) {
        const int kh = j % HK;
        std::vector<double> q(S), k(S), v(S), o(S, 0), kS(S, 0);
        double qs = 0, ks = 0;
        for (int c = 0; c < S; ++c) { q[c] = h[kh * S + c]; k[c] = h[HK * S + kh * S + c]; v[c] = h[2 * HK * S + j * S + c]; qs += q[c] * q[c]; ks += k[c] * k[c]; }
        for (int c = 0; c < S; ++c) { q[c] = q[c] / std::sqrt(qs + 1e-6) / std::sqrt((double) S); k[c] /= std::sqrt(ks + 1e-6); }
        const double beta = sigm(ba[j]), eg = std::exp(ssm_a[j] * softplus(ba[HV + j] + dtb[j]));
        const float *sp = Sp.data() + (size_t) j * S * S;
        for (int c = 0; c < S; ++c)
            for (int i = 0; i < S; ++i) kS[c] += first ? 0 : k[i] * sp[i * S + c] * eg;
        for (int c = 0; c < S; ++c) {
            const double delta = (v[c] - kS[c]) * beta;
            for (int i = 0; i < S; ++i) {
                const double s = (first ? 0 : sp[i * S + c] * eg) + k[i] * delta;
                rSn[(size_t) j * S * S + i * S + c] = s;
                o[c] += q[i] * s;
            }
        }
        double os = 0;
        for (int c = 0; c < S; ++c) os += o[c] * o[c];
        for (int c = 0; c < S; ++c) ry[j * S + c] = o[c] / std::sqrt(os / S + 1e-6) * nrm[c] * sigm(qkvz[C + j * S + c]);
    }
    cmpf("gdn_step state" + sfx, rd<float>(bSn, (size_t) HV * S * S).data(), rSn);
    cmpf("gdn_step y" + sfx, rd<float>(by, HV * S).data(), ry);
}

// ---------------------------------------------------------------- attention
static std::vector<float> rope_table(int n, int n_rot) {
    std::vector<float> r((size_t) n * n_rot);
    for (int p = 0; p < n; ++p)
        for (int i = 0; i < n_rot / 2; ++i) {
            const double a = p * std::pow(1e7, -2.0 * i / n_rot);
            r[((size_t) p * (n_rot / 2) + i) * 2] = (float) std::cos(a);
            r[((size_t) p * (n_rot / 2) + i) * 2 + 1] = (float) std::sin(a);
        }
    return r;
}
static void ref_rope(std::vector<double> &x, int n_rot, const float *cs) {
    std::vector<double> o = x;
    const int hf = n_rot / 2;
    for (int i = 0; i < hf; ++i) {
        o[i] = x[i] * cs[2 * i] - x[i + hf] * cs[2 * i + 1];
        o[i + hf] = x[i + hf] * cs[2 * i] + x[i] * cs[2 * i + 1];
    }
    x = o;
}
static std::vector<double> ref_norm(const float *x, int n, const float *w, double eps) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    std::vector<double> o(n);
    for (int i = 0; i < n; ++i) o[i] = x[i] / std::sqrt(ss / n + eps) * w[i];
    return o;
}

static void test_attn_prep(int p) {
    const int H = 4, KV = 2, D = 256, IH = 2, ID = 128, n_rot = 64, G = 4, ctx = 64;
    const double eps = 1e-6;
    auto qg = fvec(2 * H * D), kraw = fvec(KV * D), vraw = fvec(KV * D), qn = fvec(D, .5f, 1.5f), kn = fvec(D, .5f, 1.5f);
    auto iqraw = fvec(IH * ID), ikraw = fvec(ID), iqn = fvec(ID, .5f, 1.5f), ikn = fvec(ID, .5f, 1.5f);
    auto rope = rope_table(ctx, n_rot);
    auto ikc = fvec((size_t) ctx * ID);
    id<MTLBuffer> bqr = zbuf(H * D * 4), bK = zbuf((size_t) ctx * KV * D * 2), bV = zbuf((size_t) ctx * KV * D * 2);
    id<MTLBuffer> biqr = zbuf(IH * ID * 4), bikc = vbuf(ikc), bpool = zbuf((size_t) ctx / G * ID * 4);
    AttnPrepArgs a{(uint32_t) p, H, KV, D, IH, ID, n_rot, G, (float) eps, 0, 0, 0};
    run("attn_prep", {{0, vbuf(qg)}, {1, vbuf(kraw)}, {2, vbuf(vraw)}, {3, vbuf(qn)}, {4, vbuf(kn)}, {5, vbuf(rope)},
                      {6, bqr}, {7, bK}, {8, bV}, {9, vbuf(iqraw)}, {10, vbuf(ikraw)}, {11, vbuf(iqn)},
                      {12, vbuf(ikn)}, {13, biqr}, {14, bikc}, {15, bpool}}, &a, sizeof a, 16, S1(H + KV + IH + 1), S1(D));
    const float *cs = rope.data() + (size_t) p * n_rot;
    std::vector<double> rq, rk, rv, riq;
    for (int t = 0; t < H; ++t) { auto v = ref_norm(qg.data() + t * 2 * D, D, qn.data(), eps); ref_rope(v, n_rot, cs); rq.insert(rq.end(), v.begin(), v.end()); }
    for (int t = 0; t < KV; ++t) {
        auto v = ref_norm(kraw.data() + t * D, D, kn.data(), eps); ref_rope(v, n_rot, cs); rk.insert(rk.end(), v.begin(), v.end());
        for (int i = 0; i < D; ++i) rv.push_back((double) (f16) vraw[t * D + i]);
    }
    for (int t = 0; t < IH; ++t) { auto v = ref_norm(iqraw.data() + t * ID, ID, iqn.data(), eps); ref_rope(v, n_rot, cs); riq.insert(riq.end(), v.begin(), v.end()); }
    const std::string sfx = " p" + std::to_string(p);
    cmpf("attn_prep q" + sfx, rd<float>(bqr, H * D).data(), rq);
    auto hk = rd<f16>(bK, KV * D, (size_t) p * KV * D * 2), hv = rd<f16>(bV, KV * D, (size_t) p * KV * D * 2);
    std::vector<float> fk(hk.begin(), hk.end()), fv(hv.begin(), hv.end());
    cmpf("attn_prep K (half)" + sfx, fk.data(), rk, 1e-3);
    cmpf("attn_prep V (half)" + sfx, fv.data(), rv, 0);
    cmpf("attn_prep iq" + sfx, rd<float>(biqr, IH * ID).data(), riq);
    std::vector<float> rik(ikraw.begin(), ikraw.end());
    cmpx("attn_prep ik cache" + sfx, rd<float>(bikc, ID, (size_t) p * ID * 4).data(), rik);
    if ((p + 1) % G == 0) {
        const int b = p / G;
        std::vector<float> kb(ID);
        for (int i = 0; i < ID; ++i) {
            double s = 0;
            for (int j = 0; j + 1 < G; ++j) s += ikc[(size_t) (b * G + j) * ID + i];
            kb[i] = (float) ((s + ikraw[i]) / G);
        }
        auto v = ref_norm(kb.data(), ID, ikn.data(), eps);
        ref_rope(v, n_rot, rope.data() + (size_t) b * G * n_rot);
        cmpf("attn_prep pooled" + sfx, rd<float>(bpool, ID, (size_t) b * ID * 4).data(), v);
    }
    // rows (an MTP row in a prefill): a grid of KV + 1 groups writes the same cache rows bit for bit, no q / iq
    {
        id<MTLBuffer> rqr = zbuf(H * D * 4), rK = zbuf((size_t) ctx * KV * D * 2), rV = zbuf((size_t) ctx * KV * D * 2);
        id<MTLBuffer> riqr = zbuf(IH * ID * 4), rikc = vbuf(ikc), rpool = zbuf((size_t) ctx / G * ID * 4);
        AttnPrepArgs ar = a;
        ar.rows = 1;
        run("attn_prep", {{0, vbuf(qg)}, {1, vbuf(kraw)}, {2, vbuf(vraw)}, {3, vbuf(qn)}, {4, vbuf(kn)}, {5, vbuf(rope)},
                          {6, rqr}, {7, rK}, {8, rV}, {9, vbuf(iqraw)}, {10, vbuf(ikraw)}, {11, vbuf(iqn)},
                          {12, vbuf(ikn)}, {13, riqr}, {14, rikc}, {15, rpool}}, &ar, sizeof ar, 16, S1(KV + 1), S1(D));
        auto u16 = [](id<MTLBuffer> b, size_t n) { return rd<uint16_t>(b, n); };
        auto u32 = [](id<MTLBuffer> b, size_t n) { return rd<uint32_t>(b, n); };
        cmpx("attn_prep rows K" + sfx, u16(rK, (size_t) ctx * KV * D).data(), u16(bK, (size_t) ctx * KV * D));
        cmpx("attn_prep rows V" + sfx, u16(rV, (size_t) ctx * KV * D).data(), u16(bV, (size_t) ctx * KV * D));
        cmpx("attn_prep rows ik cache" + sfx, u32(rikc, (size_t) ctx * ID).data(), u32(bikc, (size_t) ctx * ID));
        cmpx("attn_prep rows pooled" + sfx, u32(rpool, (size_t) ctx / G * ID).data(), u32(bpool, (size_t) ctx / G * ID));
        cmpx("attn_prep rows no q" + sfx, u32(rqr, H * D).data(), std::vector<uint32_t>(H * D, 0));
        cmpx("attn_prep rows no iq" + sfx, u32(riqr, IH * ID).data(), std::vector<uint32_t>(IH * ID, 0));
    }
}

static void test_qsa() {
    const int nblk = 37, ID = 128, IH = 4, budget = 10;
    auto iqr = fvec(IH * ID), pooled = fvec((size_t) nblk * ID);
    id<MTLBuffer> bsc = zbuf(nblk * 4);
    QsaArgs a{nblk, budget, ID, IH};
    run("qsa_score", {{0, vbuf(iqr)}, {1, vbuf(pooled)}, {2, bsc}}, &a, sizeof a, 3, S1((nblk + 7) / 8), S1(256));
    std::vector<double> rsc(nblk);
    for (int b = 0; b < nblk; ++b) {
        double tot = 0;
        for (int h = 0; h < IH; ++h) {
            double d = 0;
            for (int i = 0; i < ID; ++i) d += (double) iqr[h * ID + i] * pooled[(size_t) b * ID + i];
            tot += std::max(d, 0.0);
        }
        rsc[b] = tot / std::sqrt((double) ID);
    }
    cmpf("qsa_score", rd<float>(bsc, nblk).data(), rsc);

    std::vector<float> sc = fvec(nblk);
    sc[5] = sc[20] = sc[30] = 2.f;   // ties at the top: the lower blocks first
    sc[3] = sc[9] = 0.25f;
    id<MTLBuffer> bsel = zbuf(nblk * 4);
    run("qsa_rank", {{0, vbuf(sc)}, {1, bsel}}, &a, sizeof a, 2, S1((nblk + 255) / 256), S1(256));
    std::vector<uint32_t> rsel(nblk);
    for (int b = 0; b < nblk; ++b) {
        int rank = 0;
        for (int j = 0; j < nblk; ++j) rank += sc[j] > sc[b] || (sc[j] == sc[b] && j < b);
        rsel[b] = rank < budget;
    }
    cmpx("qsa_rank", rd<uint32_t>(bsel, nblk).data(), rsel);
}

static void test_attn_decode(int n, bool use_sel) {
    const int H = 4, KV = 2, D = 256, G = 4, complete = n / G;
    auto qr = fvec(H * D), qg = fvec(2 * H * D, -3, 3);
    std::vector<f16> K((size_t) n * KV * D), V((size_t) n * KV * D);
    for (auto &v : K) v = (f16) urand(-2, 2);
    for (auto &v : V) v = (f16) urand();
    std::vector<uint32_t> sel(complete + 1);
    for (auto &s : sel) s = (rnd() >> 33) & 1;
    if (complete) sel[0] = 0;
    id<MTLBuffer> bo = zbuf(H * D * 4);
    AttnArgs a{(uint32_t) n, (uint32_t) complete, use_sel ? 1u : 0u, H, KV, D, G, (float) (1.0 / std::sqrt((double) D))};
    run("attn_decode", {{0, vbuf(qr)}, {1, vbuf(K)}, {2, vbuf(V)}, {3, vbuf(sel)}, {4, vbuf(qg)}, {5, bo}}, &a, sizeof a,
        6, S1(H), S1(256));
    std::vector<double> ro(H * D);
    for (int h = 0; h < H; ++h) {
        const int kvh = h / (H / KV);
        std::vector<double> s;
        std::vector<int> cells;
        for (int c = 0; c < n; ++c) {
            if (use_sel && c < complete * G && !sel[c / G]) continue;
            double d = 0;
            for (int i = 0; i < D; ++i) d += (double) qr[h * D + i] * (double) K[((size_t) c * KV + kvh) * D + i];
            s.push_back(d / std::sqrt((double) D));
            cells.push_back(c);
        }
        double mx = -INFINITY, L = 0;
        for (double v : s) mx = std::max(mx, v);
        for (double &v : s) { v = std::exp(v - mx); L += v; }
        for (int i = 0; i < D; ++i) {
            double o = 0;
            for (size_t j = 0; j < cells.size(); ++j) o += s[j] * (double) V[((size_t) cells[j] * KV + kvh) * D + i];
            ro[h * D + i] = o / L * sigm(qg[h * 2 * D + D + i]);
        }
    }
    cmpf("attn_decode n" + std::to_string(n) + (use_sel ? " sel" : ""), rd<float>(bo, H * D).data(), ro);
}

// step 2.5: qsa_rank_sg and qsa_select (0d) are qsa_rank exactly; qsa_list lists the kept blocks in order.
// ties: runs of equal scores around the cut, and -0 / +0 (equal as floats)
static void test_qsa_rank_list(int nblk, int budget, bool ties) {
    auto sc = fvec(nblk);
    if (ties) for (int b = 0; b < nblk; b += 7) sc[b] = 0.5f;
    if (ties) for (int b = 3; b < nblk; b += 11) sc[b] = (b / 11) & 1 ? -0.f : 0.f;
    QsaArgs a{(uint32_t) nblk, (uint32_t) budget, 128, 4};
    id<MTLBuffer> bsc = vbuf(sc), b0 = zbuf(nblk * 4), b1 = zbuf(nblk * 4), b2 = zbuf(nblk * 4), bl = zbuf(nblk * 4);
    run("qsa_rank", {{0, bsc}, {1, b0}}, &a, sizeof a, 2, S1((nblk + 255) / 256), S1(256));
    run("qsa_rank_sg", {{0, bsc}, {1, b1}}, &a, sizeof a, 2, S1((nblk + 7) / 8), S1(256));
    run("qsa_select", {{0, bsc}, {1, b2}}, &a, sizeof a, 2, S1(1), S1(1024));
    std::vector<uint32_t> rsel(nblk), rlist;
    for (int b = 0; b < nblk; ++b) {
        int rank = 0;
        for (int j = 0; j < nblk; ++j) rank += sc[j] > sc[b] || (sc[j] == sc[b] && j < b);
        rsel[b] = rank < budget;
        if (rsel[b]) rlist.push_back(b);
    }
    const std::string sfx = " n" + std::to_string(nblk) + " b" + std::to_string(budget) + (ties ? " ties" : "");
    cmpx("qsa_rank" + sfx, rd<uint32_t>(b0, nblk).data(), rsel);
    cmpx("qsa_rank_sg" + sfx, rd<uint32_t>(b1, nblk).data(), rsel);
    cmpx("qsa_select" + sfx, rd<uint32_t>(b2, nblk).data(), rsel);
    run("qsa_list", {{0, b1}, {1, bl}}, &a, sizeof a, 2, S1(1), S1(1024));
    cmpx("qsa_list" + sfx, rd<uint32_t>(bl, rlist.size()).data(), rlist);
}

// step 2.5: attn_split + attn_merge against the CPU and against v0's attn_decode on the same inputs
static void test_attn_split(int n, bool use_sel, int H, int nseg) {
    const int KV = 2, D = 256, G = 4, complete = n / G;
    auto qr = fvec(H * D), qg = fvec(2 * H * D, -3, 3);
    std::vector<f16> K((size_t) n * KV * D), V((size_t) n * KV * D);
    for (auto &v : K) v = (f16) urand(-2, 2);
    for (auto &v : V) v = (f16) urand();
    std::vector<uint32_t> sel(complete + 1, 0), list;
    for (int b = 0; b < complete; ++b) { sel[b] = (rnd() >> 33) & 1; if (sel[b]) list.push_back(b); }
    list.push_back(0);   // (a non-empty buffer)
    const uint32_t nsel = (uint32_t) list.size() - 1;
    id<MTLBuffer> bq = vbuf(qr), bK = vbuf(K), bV = vbuf(V), bg = vbuf(qg), bo0 = zbuf(H * D * 4), bo1 = zbuf(H * D * 4);
    id<MTLBuffer> bpo = zbuf((size_t) H * nseg * D * 4), bpm = zbuf((size_t) H * nseg * 2 * 4);
    const float scale = (float) (1.0 / std::sqrt((double) D));
    AttnArgs a0{(uint32_t) n, (uint32_t) complete, use_sel ? 1u : 0u, (uint32_t) H, KV, D, G, scale};
    run("attn_decode", {{0, bq}, {1, bK}, {2, bV}, {3, vbuf(sel)}, {4, bg}, {5, bo0}}, &a0, sizeof a0, 6, S1(H), S1(256));
    AttnSplitArgs a1{(uint32_t) n, (uint32_t) complete, use_sel ? 1u : 0u, (uint32_t) H, KV, D, G, (uint32_t) nseg,
                     nsel, scale, 0, 0};
    run("attn_split", {{0, bq}, {1, bK}, {2, bV}, {3, vbuf(list)}, {4, bpo}, {5, bpm}}, &a1, sizeof a1, 6,
        S1(nseg, H), S1(256));
    run("attn_merge", {{0, bpo}, {1, bpm}, {2, bg}, {3, bo1}}, &a1, sizeof a1, 4, S1(H), S1(256));
    std::vector<double> ro(H * D);
    for (int h = 0; h < H; ++h) {
        const int kvh = h / (H / KV);
        std::vector<double> sv;
        std::vector<int> cells;
        for (int c = 0; c < n; ++c) {
            if (use_sel && c < complete * G && !sel[c / G]) continue;
            double d = 0;
            for (int i = 0; i < D; ++i) d += (double) qr[h * D + i] * (double) K[((size_t) c * KV + kvh) * D + i];
            sv.push_back(d / std::sqrt((double) D));
            cells.push_back(c);
        }
        double mx = -INFINITY, L = 0;
        for (double v : sv) mx = std::max(mx, v);
        for (double &v : sv) { v = std::exp(v - mx); L += v; }
        for (int i = 0; i < D; ++i) {
            double o = 0;
            for (size_t j = 0; j < cells.size(); ++j) o += sv[j] * (double) V[((size_t) cells[j] * KV + kvh) * D + i];
            ro[h * D + i] = o / L * sigm(qg[h * 2 * D + D + i]);
        }
    }
    const std::string sfx = " n" + std::to_string(n) + " H" + std::to_string(H) + " s" + std::to_string(nseg) +
                            (use_sel ? " sel" : "");
    auto g1 = rd<float>(bo1, H * D);
    cmpf("attn_split" + sfx, g1.data(), ro);
    auto g0 = rd<float>(bo0, H * D);
    cmpf("attn_split vs v0" + sfx, g1.data(), std::vector<double>(g0.begin(), g0.end()));
}

// ---------------------------------------------------------------- MoE
static void test_moe_topk(int n, int k) {
    auto lg = fvec(n, -4, 4);
    lg[17] = lg[200 % n] = lg[3] = 6.f;   // a tie at the top: the lower expert first
    id<MTLBuffer> bid = zbuf(16 * 4), bwt = zbuf(16 * 4);
    TopkArgs a{(uint32_t) n, (uint32_t) k, 1, 0};
    run("moe_topk", {{0, vbuf(lg)}, {1, bid}, {2, bwt}}, &a, sizeof a, 3, S1(1), S1(256));
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return lg[x] > lg[y]; });
    double mx = -INFINITY, Z = 0, sel = 0;
    for (float v : lg) mx = std::max(mx, (double) v);
    for (float v : lg) Z += std::exp(v - mx);
    std::vector<int> rid(order.begin(), order.begin() + k);
    std::vector<double> rwt(k);
    for (int r = 0; r < k; ++r) sel += std::exp(lg[rid[r]] - mx) / Z;
    for (int r = 0; r < k; ++r) rwt[r] = std::exp(lg[rid[r]] - mx) / Z / sel;
    const std::string sfx = " n" + std::to_string(n) + " k" + std::to_string(k);
    cmpx("moe_topk ids" + sfx, rd<int>(bid, k).data(), rid);
    cmpf("moe_topk weights" + sfx, rd<float>(bwt, k).data(), rwt);
}

static void test_moe_misc() {
    const uint32_t n = 9 * 512 + 77;
    auto g = fvec(n, -6, 6), u = fvec(n);
    id<MTLBuffer> bo = zbuf(n * 4);
    run("swiglu", {{0, vbuf(g)}, {1, vbuf(u)}, {2, bo}}, &n, 4, 3, S1((n + 255) / 256), S1(256));
    std::vector<double> ro(n);
    for (uint32_t i = 0; i < n; ++i) ro[i] = silu(g[i]) * u[i];
    cmpf("swiglu", rd<float>(bo, n).data(), ro);

    const int E = 2048, hc = 4, k = 8;
    auto d = fvec((k + 1) * E), wt = fvec(k, 0, 1), sgr = fvec(1, -2, 2), R = fvec(hc * E), inj = fvec(hc, 0, 2);
    id<MTLBuffer> bR = vbuf(R);
    CombineArgs a{E, hc, k, 0};
    run("moe_combine", {{0, vbuf(d)}, {1, vbuf(wt)}, {2, vbuf(sgr)}, {3, bR}, {4, vbuf(inj)}}, &a, sizeof a, 5, S1(E / 256), S1(256));
    std::vector<double> rR(hc * E);
    for (int i = 0; i < E; ++i) {
        double y = 0;
        for (int r = 0; r < k; ++r) y += (double) wt[r] * d[r * E + i];
        y += sigm(sgr[0]) * d[k * E + i];
        for (int c = 0; c < hc; ++c) rR[c * E + i] = R[c * E + i] + inj[c] * y;
    }
    cmpf("moe_combine", rd<float>(bR, hc * E).data(), rR);
}

// ---------------------------------------------------------------- PLE
static void test_ple_gather(int p, std::vector<int> hist) {
    const QType &q = QT[4];
    const uint32_t eos = 9, hpn = 8, ngram = 3, nh = hpn * (ngram - 1);
    PleGatherArgs a{};
    a.p = p; a.eos = eos; a.hpn = hpn; a.ngram = ngram; a.row_bytes = 128 / 32 * 18;
    for (int i = 0; i < 4; ++i) a.mult[i] = rnd() | 1;
    uint64_t off = 0;
    for (uint32_t i = 0; i < nh; ++i) { a.size[i] = 53 + 7 * i; a.off[i] = off; off += a.size[i]; }
    std::vector<uint8_t> tab = qrows(q, (int) off, 128);
    id<MTLBuffer> be = zbuf(nh * 128 * 4);
    run("ple_gather", {{0, vbuf(hist)}, {1, vbuf(tab)}, {2, be}}, &a, sizeof a, 3, S1(nh), S1(128));
    std::vector<double> ref(nh * 128);
    uint64_t sh[4];
    for (uint32_t s = 0; s < ngram; ++s) {
        const int src = p - (int) s;
        bool e = src < 0;
        for (int j = std::max(src, 0); !e && j < p; ++j) e = (uint32_t) hist[j] == eos;
        sh[s] = e ? eos : (uint64_t) (uint32_t) hist[src];
    }
    for (uint32_t hh = 0; hh < nh; ++hh) {
        const uint32_t n = hh / hpn + 2;
        uint64_t mixed = sh[0] * a.mult[0];
        for (uint32_t j = 1; j < n; ++j) mixed ^= sh[j] * a.mult[j];
        dequant(q, tab.data() + (mixed % a.size[hh] + a.off[hh]) * a.row_bytes, 128, ref.data() + hh * 128);
    }
    cmpf("ple_gather p" + std::to_string(p), rd<float>(be, nh * 128).data(), ref, 0);
}

static void test_ple_mix(int p) {
    const int E = 2048, hc = 4, ring = 16, kconv = 4, dil = 3, HE = hc * E;
    const double eps = 1e-6;
    auto R = fvec(HE), key = fvec(HE), val = fvec(E), nk = fvec(HE, .5f, 1.5f), nq = fvec(HE, .5f, 1.5f), nc = fvec(HE, .5f, 1.5f);
    auto rg = fvec((size_t) ring * HE);
    std::vector<f16> cw(HE * kconv);
    for (auto &v : cw) v = (f16) urand();
    id<MTLBuffer> bR = vbuf(R), bring = vbuf(rg);
    PleMixArgs a{(uint32_t) p, E, hc, ring, kconv, dil, (float) eps, 0};
    run("ple_mix", {{0, bR}, {1, vbuf(key)}, {2, vbuf(val)}, {3, vbuf(nk)}, {4, vbuf(nq)}, {5, vbuf(nc)}, {6, vbuf(cw)},
                    {7, bring}}, &a, sizeof a, 8, S1(hc), S1(1024));
    std::vector<double> rR(HE), rn(HE);
    for (int c = 0; c < hc; ++c) {
        const int b = c * E;
        double kss = 0, rss = 0, dt = 0, gss = 0;
        for (int i = 0; i < E; ++i) { kss += (double) key[b + i] * key[b + i]; rss += (double) R[b + i] * R[b + i]; }
        const double ks = 1 / std::sqrt(kss / E + eps), rsc = 1 / std::sqrt(rss / E + eps);
        for (int i = 0; i < E; ++i) dt += key[b + i] * ks * nk[b + i] * (R[b + i] * rsc * nq[b + i]);
        double gt = dt / std::sqrt((double) E);
        gt = (gt > 0 ? 1 : gt < 0 ? -1 : 0) * std::sqrt(std::max(std::fabs(gt), 1e-6));
        const double sg = sigm(gt);
        for (int i = 0; i < E; ++i) gss += sg * val[i] * sg * val[i];
        const double gs = 1 / std::sqrt(gss / E + eps);
        for (int i = 0; i < E; ++i) {
            const int ch = b + i;
            const double gv = sg * val[i], normed = gv * gs * nc[ch];
            rn[ch] = normed;
            double conv = 0;
            for (int k = 0; k < kconv; ++k) {
                const int back = (kconv - 1 - k) * dil;
                if (p < back) continue;
                const double hv = back == 0 ? normed : rg[(size_t) ((p - back) % ring) * HE + ch];
                conv += (double) cw[ch * kconv + k] * hv;
            }
            rR[ch] = R[ch] + gv + silu(conv);
        }
    }
    const std::string sfx = " p" + std::to_string(p);
    cmpf("ple_mix R" + sfx, rd<float>(bR, HE).data(), rR);
    cmpf("ple_mix ring" + sfx, rd<float>(bring, HE, (size_t) (p % ring) * HE * 4).data(), rn);
}

// ---------------------------------------------------------------- argmax
static void test_argmax(int n, const char *what, std::function<void(std::vector<float> &)> plant) {
    const uint32_t chunk = 4096, nparts = (n + chunk - 1) / chunk, p = 5, slot = 3;
    std::vector<float> x = fvec(n, -10, 10);
    plant(x);
    id<MTLBuffer> bpv = zbuf(nparts * 4), bpi = zbuf(nparts * 4), bh = zbuf(64 * 4), bout = zbuf(64 * 4);
    ArgmaxArgs a{(uint32_t) n, chunk, nparts, p, 1, 0, 0, 0};
    run("argmax_part", {{0, vbuf(x)}, {1, bpv}, {2, bpi}}, &a, sizeof a, 3, S1(nparts), S1(1024));
    run("argmax_final", {{0, bpv}, {1, bpi}, {2, bh}, {3, bout, slot * 4}}, &a, sizeof a, 4, S1(1), S1(32));
    int best = -1;
    for (int i = 0; i < n; ++i)
        if (!std::isnan(x[i]) && (best < 0 || x[i] > x[best])) best = i;
    if (best < 0) best = 0;
    const int got = rd<int>(bout, 1, slot * 4)[0], gh = rd<int>(bh, 1, (p + 1) * 4)[0];
    report(std::string("argmax ") + what, got == best && gh == best, got == best ? 0 : 1, "wrong");
}

// ---------------------------------------------------------------- bench: the output GEMV (Q6_K 2048 -> 248320)
static void bench_output(const char *kernel, int iters) {
    const QType &q = QT[7];
    const int K = 2048, Mr = 248320;
    const size_t rb = (size_t) K / 256 * 210, bytes = rb * Mr;
    id<MTLBuffer> bw = [M.dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    uint8_t *w = (uint8_t *) bw.contents;
    for (size_t i = 0; i < bytes; i += 8) { const uint64_t r = rnd(); memcpy(w + i, &r, std::min<size_t>(8, bytes - i)); }
    for (size_t b = 0; b < bytes / 210; ++b) put_h(w + b * 210 + 208, urand(0.0005f, 0.002f));
    (void) q;
    auto x = fvec(K);
    id<MTLBuffer> bx = vbuf(x), by = zbuf((size_t) Mr * 4), bi = zbuf(16);
    GemvArgs a{};
    a.K = K; a.M = Mr; a.row_bytes = rb;
    uint32_t nr, nsg;
    geom(kernel, nr, nsg);
    const uint32_t rows_tg = nsg * nr;
    std::vector<double> ts;
    for (int it = 0; it < iters; ++it) {
        id<MTLCommandBuffer> cb = [M.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:M.pso(kernel)];
        [enc setBuffer:bw offset:0 atIndex:0];
        [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBuffer:by offset:0 atIndex:2];
        [enc setBytes:&a length:sizeof a atIndex:3];
        [enc setBuffer:bi offset:0 atIndex:4];
        [enc dispatchThreadgroups:S1((Mr + rows_tg - 1) / rows_tg) threadsPerThreadgroup:S1(32 * nsg)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (it) ts.push_back(cb.GPUEndTime - cb.GPUStartTime);
    }
    std::sort(ts.begin(), ts.end());
    const double med = ts[ts.size() / 2];
    printf("BENCH %-12s %.3f ms  %.1f GB/s  (min %.3f ms)\n", kernel, med * 1e3, bytes / med / 1e9, ts[0] * 1e3);
}

// ---------------------------------------------------------------- bench: a small kernel, n dispatches in one serial
// encoder (each waits for the one before), minus as many nop dispatches: us a dispatch (the median of 7)
struct SmallStep {
    const char *k;
    std::vector<Bind> bs;
    MTLSize grid, tg;
};
static double small_us(const std::vector<SmallStep> &steps, const void *args, size_t argsz, int argidx, int n = 400) {
    auto once = [&](bool nop) {
        id<MTLCommandBuffer> cb = [M.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        for (int i = 0; i < n; ++i)
            for (auto &st : steps) {
                [enc setComputePipelineState:M.pso(nop ? "nop" : st.k)];
                for (auto &x : st.bs) [enc setBuffer:x.b offset:x.off atIndex:x.idx];
                if (args) [enc setBytes:args length:argsz atIndex:argidx];
                if (nop) [enc dispatchThreadgroups:S1(1) threadsPerThreadgroup:S1(32)];
                else [enc dispatchThreadgroups:st.grid threadsPerThreadgroup:st.tg];
            }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / n;
    };
    std::vector<double> d;
    for (int r = 0; r < 7; ++r) d.push_back(once(false) - once(true));
    std::sort(d.begin(), d.end());
    return d[3];
}
static double small_us(const char *k, const std::vector<Bind> &bs, const void *args, size_t argsz, int argidx,
                       MTLSize grid, MTLSize tg, int n = 400) {
    return small_us({{k, bs, grid, tg}}, args, argsz, argidx, n);
}
static void bench_small() {
    {   // moe_topk: 256 experts, top 8
        auto lg = fvec(256, -3, 3);
        TopkArgs a{256, 8, 1, 0};
        for (const char *k : {"moe_topk", "moe_topk4"})
            if ([M.lib newFunctionWithName:@(k)])
                printf("SMALL %-12s %.2f us\n", k, small_us(k, {{0, vbuf(lg)}, {1, zbuf(64)}, {2, zbuf(64)}}, &a, sizeof a, 3, S1(1),
                                                             S1(strcmp(k, "moe_topk4") ? 256 : 1024)));
    }
    {   // the hc GEMVs: 8192 -> 260 (gemv_q8_0 / gemv_q8w) and hc_up (256 -> 4 x 2048, Q8_0)
        const QType &q = QT[3];
        std::vector<uint8_t> w = qrows(q, 260, 8192), wu = qrows(q, 8192, 256);
        auto x = fvec(8192), t = fvec(260), xn = fvec(8192);
        GemvArgs ga{};
        ga.K = 8192; ga.M = 260; ga.row_bytes = 8192 / 32 * 34;
        id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), by = zbuf(260 * 4);
        printf("SMALL %-14s %.2f us\n", "gemv_q8_0 260", small_us("gemv_q8_0", {{0, bw}, {1, bx}, {2, by}, {4, zbuf(16)}}, &ga, sizeof ga, 3, S1(33), S1(128)));
        for (auto [kn, nr, nsg] : {std::make_tuple("gemv_q8w_r2s4", 2, 4), std::make_tuple("gemv_q8w_r1s4", 1, 4),
                                   std::make_tuple("gemv_q8w_r1s2", 1, 2), std::make_tuple("gemv_q8w_r1s1", 1, 1)})
            printf("SMALL %-14s %.2f us\n", kn, small_us(kn, {{0, bw}, {1, bx}, {2, by}}, &ga, sizeof ga, 3, S1((260 + nr * nsg - 1) / (nr * nsg)), S1(32 * nsg)));
        {   // the experts' down: Q5_K, 512 -> 2048, 8 experts of 256
            const QType &q5 = QT[6];
            std::vector<uint8_t> w5 = qrows(q5, 2048 * 16, 512);
            std::vector<int> ids = {3, 0, 11, 7, 15, 1, 9, 4};
            auto x5 = fvec(8 * 512);
            GemvArgs a5{};
            a5.K = 512; a5.M = 2048; a5.use_ids = 1; a5.x_bstride = 512; a5.y_bstride = 2048; a5.row_bytes = 352; a5.w_bstride = 352 * 2048;
            id<MTLBuffer> b5 = vbuf(w5), bx5 = vbuf(x5), bi5 = vbuf(ids), by5 = zbuf(8 * 2048 * 4);
            printf("SMALL %-14s %.2f us\n", "gemv_q5_k", small_us("gemv_q5_k", {{0, b5}, {1, bx5}, {2, by5}, {4, bi5}}, &a5, sizeof a5, 3, MTLSizeMake(256, 8, 1), S1(128)));
            for (auto [kn, nr] : {std::make_pair("gemv_q5w_r2s4", 2), std::make_pair("gemv_q5w_r4s4", 4), std::make_pair("gemv_q5w_r1s4", 1)})
                printf("SMALL %-14s %.2f us\n", kn, small_us(kn, {{0, b5}, {1, bx5}, {2, by5}, {4, bi5}}, &a5, sizeof a5, 3, MTLSizeMake(2048 / (4 * nr), 8, 1), S1(128)));
            // the experts' gate and up: Q5_K, 2048 -> 512, 8 experts of 256
            std::vector<uint8_t> wg = qrows(q5, 512 * 16, 2048), wu = qrows(q5, 512 * 16, 2048);
            auto xg = fvec(2048);
            GemvArgs ag{};
            ag.K = 2048; ag.M = 512; ag.use_ids = 1; ag.y_bstride = 512; ag.row_bytes = 1408; ag.w_bstride = 1408 * 512;
            id<MTLBuffer> bg = vbuf(wg), bu = vbuf(wu), bxg = vbuf(xg), byg = zbuf(8 * 512 * 4);
            printf("SMALL %-14s %.2f us\n", "gemv_gu_q5_k", small_us("gemv_gu_q5_k", {{0, bg}, {1, bxg}, {2, byg}, {4, bi5}, {5, bu}}, &ag, sizeof ag, 3, MTLSizeMake(64, 8, 1), S1(128)));
            for (auto [kn, nr, nsg] : {std::make_tuple("gemv_guq5w_r2s4", 2, 4), std::make_tuple("gemv_guq5w_r1s4", 1, 4),
                                       std::make_tuple("gemv_guq5w_r4s4", 4, 4), std::make_tuple("gemv_guq5w_r1s2", 1, 2)})
                printf("SMALL %-14s %.2f us\n", kn, small_us(kn, {{0, bg}, {1, bxg}, {2, byg}, {4, bi5}, {5, bu}}, &ag, sizeof ag, 3, MTLSizeMake(512 / (nr * nsg), 8, 1), S1(32 * nsg)));
        }
        HcUpArgs ua{2048, 4, 256, 1, 256 / 32 * 34};
        id<MTLBuffer> bwu = vbuf(wu), bt = vbuf(t), bxn = vbuf(xn), bxo = zbuf(2048 * 4), binj = zbuf(16);
        printf("SMALL %-14s %.2f us\n", "hc_up_q8_0", small_us("hc_up_q8_0", {{0, bwu}, {1, bt}, {2, bxn}, {3, bxo}, {4, binj}}, &ua, sizeof ua, 5, S1(512), S1(128)));
        for (auto [kn, nsg] : {std::make_pair("hc_up8_a4", 4), std::make_pair("hc_up8_a2", 2)})
            printf("SMALL %-14s %.2f us\n", kn, small_us(kn, {{0, bwu}, {1, bt}, {2, bxn}, {3, bxo}, {4, binj}}, &ua, sizeof ua, 5, S1(2048 / (4 * nsg)), S1(32 * nsg)));
    }
    {   // hc_pre: 4 streams of 2048, pend 2 (the MoE's combine)
        const int E = 2048, hc = 4, k = 8;
        auto R = fvec(hc * E), w = fvec(hc * E, 0.5f, 1.5f), y = fvec((k + 1) * E), inj = fvec(hc), wt = fvec(k), sg = fvec(1);
        for (uint32_t pend : {0u, 2u})
            for (const char *kn : {"hc_pre", "hc_pre2"})
                if ([M.lib newFunctionWithName:@(kn)]) {
                    HcPreArgs a{(uint32_t) E, (uint32_t) hc, pend, (uint32_t) k, 1e-6f, 0, 0, 0};
                    printf("SMALL %-12s pend %u %.2f us\n", kn, pend,
                           small_us(kn, {{0, vbuf(R)}, {1, vbuf(w)}, {2, zbuf(hc * E * 4)}, {3, vbuf(y)}, {4, vbuf(inj)},
                                         {5, vbuf(wt)}, {6, vbuf(sg)}}, &a, sizeof a, 7, S1(hc), S1(strcmp(kn, "hc_pre") ? 1024 : 256)));
                }
    }
}

// ---------------------------------------------------------------- bench: the routed experts' GEMVs, one column (8
// experts of 256, the model's shapes): us a call and the weight bytes read / us; read_ids reads the same bytes with
// uint4 loads and no dequant (the read ceiling)
static void bench_exp() {
    const int ne = 256, k = 8, NS = 16;   // NS steps a round, each its own 8 (16 for gate + up) experts: no cache reuse
    std::vector<id<MTLBuffer>> bis;
    for (int st = 0; st < NS; ++st) {
        std::vector<int> ids;
        for (int j = 0; j < 2 * k; ++j) ids.push_back((st * 2 * k + j * 37) % ne);
        bis.push_back(vbuf(ids));
    }
    struct G { const QType *q; const char *kn; int nr, nsg; bool gu; int K, M; };
    const G gs[] = {{&QT[5], "gemv_gu_q4_k", GEMV_NR, GEMV_NSG, true, 2048, 512},
                    {&QT[6], "gemv_guq5w_r2s4", 2, 4, true, 2048, 512},
                    {&QT[6], "gemv_gu_q5_k", GEMV_NR, GEMV_NSG, true, 2048, 512},
                    {&QT[6], "gemv_q5w_r2s4", 2, 4, false, 512, 2048},
                    {&QT[7], "gemv_q6_k", GEMV_NR, GEMV_NSG, false, 512, 2048},
                    {&QT[5], "gemv_q4_k", GEMV_NR, GEMV_NSG, false, 512, 2048}};
    for (const G &g : gs) {
        const uint64_t rb = (uint64_t) g.K / g.q->blk * g.q->bytes, mb = rb * g.M;
        std::vector<uint8_t> w = qrows(*g.q, g.M * ne, g.K), wu;
        if (g.gu) wu = qrows(*g.q, g.M * ne, g.K);
        auto x = fvec((size_t) k * g.K);
        GemvArgs a{};
        a.K = g.K; a.M = g.M; a.use_ids = 1; a.x_bstride = g.gu ? 0 : g.K; a.y_bstride = g.M; a.row_bytes = rb; a.w_bstride = mb;
        id<MTLBuffer> bw = vbuf(w), bu = g.gu ? vbuf(wu) : zbuf(16), bx = vbuf(x), by = zbuf((size_t) k * g.M * 4);
        const uint32_t rt = g.nr * g.nsg;
        const int mats = g.gu ? 2 : 1;
        GemvArgs r{};
        r.K = (uint32_t) (mb / 16); r.M = 1024; r.w_bstride = mb;
        std::vector<SmallStep> sg, sr;
        for (int st = 0; st < NS; ++st) {
            std::vector<Bind> bs = {{0, bw}, {1, bx}, {2, by}, {4, bis[st]}};
            if (g.gu) bs.push_back({5, bu});
            sg.push_back({g.kn, bs, MTLSizeMake((g.M + rt - 1) / rt, k, 1), S1(32 * g.nsg)});
            sr.push_back({"read_ids", {{0, bw}, {2, zbuf(16)}, {4, bis[st]}}, MTLSizeMake((r.K + r.M - 1) / r.M, k * mats, 1), S1(256)});
        }
        const double us = small_us(sg, &a, sizeof a, 3, 20) / NS, ro = small_us(sr, &r, sizeof r, 3, 20) / NS;
        const double bytes = (double) k * mats * mb;
        printf("EXP %-16s %4dx%-4d x%d  %7.2f us %6.1f GB/s | read only %7.2f us %6.1f GB/s | %.0f%%\n", g.kn, g.K, g.M, k,
               us, bytes / us / 1e3, ro, bytes / ro / 1e3, 100 * ro / us);
    }
}

// ---------------------------------------------------------------- bench: one attention layer at position n-1
// (the model's sizes: H16 KV2 D256, indexer 4 x 128, top_k 2048 = 512 blocks of G4); the median GPU time of each kernel
static double med_ms(std::function<double()> f, int iters = 50) {
    std::vector<double> ts;
    for (int i = 0; i < iters + 1; ++i) { const double t = f(); if (i) ts.push_back(t); }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2];
}
static void bench_attn(int n) {
    const uint32_t H = 16, KV = 2, D = 256, IH = 4, ID = 128, G = 4, n_rot = 64, budget = 2048 / G;
    const uint32_t p = n - 1, complete = n / G, ctx = (n + G - 1) / G * G;
    const bool use_sel = complete > budget;
    std::vector<f16> K((size_t) ctx * KV * D), V((size_t) ctx * KV * D);
    for (auto &v : K) v = (f16) urand(-2, 2);
    for (auto &v : V) v = (f16) urand();
    id<MTLBuffer> bK = vbuf(K), bV = vbuf(V), bqg = vbuf(fvec(2 * H * D)), bkr = vbuf(fvec(KV * D)), bvr = vbuf(fvec(KV * D));
    id<MTLBuffer> bqn = vbuf(fvec(D, .5f, 1.5f)), bkn = vbuf(fvec(D, .5f, 1.5f)), brope = vbuf(rope_table(ctx, n_rot));
    id<MTLBuffer> bqr = zbuf(H * D * 4), biqraw = vbuf(fvec(IH * ID)), bikraw = vbuf(fvec(ID));
    id<MTLBuffer> biqn = vbuf(fvec(ID, .5f, 1.5f)), bikn = vbuf(fvec(ID, .5f, 1.5f)), biqr = zbuf(IH * ID * 4);
    id<MTLBuffer> bikc = vbuf(fvec((size_t) ctx * ID)), bpool = vbuf(fvec((size_t) (ctx / G) * ID));
    id<MTLBuffer> bsc = zbuf((complete + 1) * 4), bsel = zbuf((complete + 1) * 4), bo = zbuf(H * D * 4);
    AttnPrepArgs pa{p, H, KV, D, IH, ID, n_rot, G, 1e-6f, 0, 0, 0};
    const double t_prep = med_ms([&] {
        return run("attn_prep", {{0, bqg}, {1, bkr}, {2, bvr}, {3, bqn}, {4, bkn}, {5, brope}, {6, bqr}, {7, bK}, {8, bV},
                                 {9, biqraw}, {10, bikraw}, {11, biqn}, {12, bikn}, {13, biqr}, {14, bikc}, {15, bpool}},
                   &pa, sizeof pa, 16, S1(H + KV + IH + 1), S1(D));
    });
    QsaArgs qa{complete, budget, ID, IH};
    double t_score = 0, t_rank = 0;
    if (use_sel) {
        t_score = med_ms([&] { return run("qsa_score", {{0, biqr}, {1, bpool}, {2, bsc}}, &qa, sizeof qa, 3,
                                          S1((complete + 7) / 8), S1(256)); });
        t_rank = med_ms([&] { return run("qsa_rank", {{0, bsc}, {1, bsel}}, &qa, sizeof qa, 2,
                                         S1((complete + 255) / 256), S1(256)); });
    }
    AttnArgs aa{(uint32_t) n, complete, use_sel ? 1u : 0u, H, KV, D, G, (float) (1.0 / std::sqrt((double) D))};
    const double t_dec = med_ms([&] {
        return run("attn_decode", {{0, bqr}, {1, bK}, {2, bV}, {3, bsel}, {4, bqg}, {5, bo}}, &aa, sizeof aa, 6, S1(H),
                   S1(256));
    });
    // step 2.5: qsa_rank_sg + qsa_list + attn_split + attn_merge, at a few segment counts
    double t_rsg = 0, t_list = 0;
    id<MTLBuffer> blist = zbuf((complete + 1) * 4);
    if (use_sel) {
        run("qsa_rank_sg", {{0, bsc}, {1, bsel}}, &qa, sizeof qa, 2, S1((complete + 7) / 8), S1(256));
        t_rsg = med_ms([&] { return run("qsa_rank_sg", {{0, bsc}, {1, bsel}}, &qa, sizeof qa, 2,
                                        S1((complete + 7) / 8), S1(256)); });
        t_list = med_ms([&] { return run("qsa_list", {{0, bsel}, {1, blist}}, &qa, sizeof qa, 2, S1(1), S1(1024)); });
        const double t_selk = med_ms([&] { return run("qsa_select", {{0, bsc}, {1, bsel}}, &qa, sizeof qa, 2, S1(1), S1(1024)); });
        printf("BENCH qsa n=%-6d nblk %-5u rank_sg %.4f  select %.4f ms\n", n, complete, t_rsg, t_selk);
    }
    for (uint32_t nseg : {4u, 8u, 16u, 32u}) {
        id<MTLBuffer> bpo = zbuf((size_t) H * nseg * D * 4), bpm = zbuf((size_t) H * nseg * 2 * 4);
        AttnSplitArgs sa{(uint32_t) n, complete, use_sel ? 1u : 0u, H, KV, D, G, nseg, budget,
                         (float) (1.0 / std::sqrt((double) D)), 0, 0};
        const double t_split = med_ms([&] {
            return run("attn_split", {{0, bqr}, {1, bK}, {2, bV}, {3, blist}, {4, bpo}, {5, bpm}}, &sa, sizeof sa, 6,
                       S1(nseg, H), S1(256));
        });
        const double t_merge = med_ms([&] {
            return run("attn_merge", {{0, bpo}, {1, bpm}, {2, bqg}, {3, bo}}, &sa, sizeof sa, 4, S1(H), S1(256));
        });
        printf("BENCH split n=%-6d nseg %-3u rank_sg %.4f  list %.4f  split %.4f  merge %.4f  sum(+prep,score) %.4f ms\n",
               n, nseg, t_rsg, t_list, t_split, t_merge, t_prep + t_score + t_rsg + t_list + t_split + t_merge);
    }
    const uint32_t cells = use_sel ? budget * G + (n - complete * G) : n;
    printf("BENCH attn n=%-6d cells %-5u prep %.4f  score %.4f  rank %.4f  decode %.4f  sum %.4f ms (x10 layers %.3f)\n",
           n, cells, t_prep, t_score, t_rank, t_dec, t_prep + t_score + t_rank + t_dec,
           10 * (t_prep + t_score + t_rank + t_dec));
}


// ---------------------------------------------------------------- 3a: barriers on the concurrent encoder
// ---------------------------------------------------------------- prefill GEMM: mm_<type> (T tokens at once)
// against a double reference; X goes in as half (xf32: as float), so the tolerance is the half rounding's
static void test_mm(const QType &q, int K, int M, int T, bool xf32) {
    const uint64_t rb = (uint64_t) K / q.blk * q.bytes;
    const uint32_t xs = K + 32, ys = M + 8;   // strides with gaps
    std::vector<uint8_t> w = qrows(q, M, K);
    auto x = fvec((size_t) T * xs, -2, 2);
    std::vector<double> wd((size_t) M * K), ref((size_t) T * ys, 0.0);
    for (int m = 0; m < M; ++m) dequant(q, w.data() + m * rb, K, wd.data() + (size_t) m * K);
    for (int t = 0; t < T; ++t)
        for (int m = 0; m < M; ++m) {
            double s = 0;
            const double *wr = wd.data() + (size_t) m * K;
            const float *xr = x.data() + (size_t) t * xs;
            for (int k = 0; k < K; ++k) s += wr[k] * xr[k];
            ref[(size_t) t * ys + m] = s;
        }
    std::vector<float> y0((size_t) T * ys, 777.f);   // the gaps must stay as they are
    id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), by = vbuf(y0);
    MmArgs a{};
    a.K = K; a.M = M; a.T = T; a.x_stride = xs; a.y_stride = ys; a.row_bytes = rb;
    const std::string kn = std::string("mm_") + q.name + (xf32 ? "_xf32" : "");
    run(kn.c_str(), {{0, bw}, {1, bx}, {2, by}}, &a, sizeof a, 3, S1((M + 63) / 64, (T + 31) / 32), S1(128));
    auto g = rd<float>(by, (size_t) T * ys);
    size_t gap = 0;
    for (int t = 0; t < T; ++t)
        for (int m = M; m < (int) ys; ++m) { gap += g[(size_t) t * ys + m] != 777.f; g[(size_t) t * ys + m] = 0; }
    char nm[96];
    snprintf(nm, sizeof nm, "%s %dx%d T%d", kn.c_str(), K, M, T);
    cmpf(nm, g.data(), ref, xf32 ? 1e-5 : 4e-3);
    if (gap) report(std::string(nm) + " gaps", false, (double) gap, "written");
}
// G2: moe_map (the rows per expert in token order, the pieces) and mm_id_<type> against a double reference.
// nexp experts of M x K stacked; T tokens x k slots, each token k distinct experts (skewed: low ids more often, so
// some experts get more than 32 rows and some none).  per_slot: x a slot apart (down's act), else one x a token.
static void test_mm_id(const QType &q, int K, int M, int T, int k, int nexp, bool per_slot, bool xf32) {
    const uint64_t rb = (uint64_t) K / q.blk * q.bytes;
    std::vector<uint8_t> w = qrows(q, nexp * M, K);
    std::mt19937 rng(1234 + T + nexp);
    const uint32_t es = 16;   // eid column stride
    std::vector<int32_t> eid((size_t) T * es, -1);
    for (int t = 0; t < T; ++t) {
        std::vector<int> used;
        while ((int) used.size() < k) {
            const double u = std::uniform_real_distribution<double>(0, 1)(rng);
            const int e = (int) (u * u * nexp);
            if (std::find(used.begin(), used.end(), e) == used.end()) used.push_back(e);
        }
        for (int j = 0; j < k; ++j) eid[(size_t) t * es + j] = used[j];
    }
    const uint32_t x_ss = per_slot ? K + 32 : 0, x_ts = per_slot ? (k + 1) * x_ss : K + 32;
    const uint32_t y_ss = M + 8, y_ts = (k + 1) * y_ss;
    auto x = fvec((size_t) T * x_ts, -2, 2);
    std::vector<double> wd((size_t) nexp * M * K);
    for (int r = 0; r < nexp * M; ++r) dequant(q, w.data() + r * rb, K, wd.data() + (size_t) r * K);
    std::vector<double> ref((size_t) T * y_ts, 0.0);
    std::vector<float> y0((size_t) T * y_ts, 777.f);
    std::vector<char> live((size_t) T * y_ts, 0);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < k; ++j) {
            const int e = eid[(size_t) t * es + j];
            const float *xr = x.data() + (size_t) t * x_ts + (size_t) j * x_ss;
            for (int m = 0; m < M; ++m) {
                const double *wr = wd.data() + ((size_t) e * M + m) * K;
                double s = 0;
                for (int i = 0; i < K; ++i) s += wr[i] * xr[i];
                ref[(size_t) t * y_ts + j * y_ss + m] = s;
                live[(size_t) t * y_ts + j * y_ss + m] = 1;
            }
        }
    const uint32_t wmax = (uint32_t) ((T * k + 31) / 32 + nexp);
    id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), by = vbuf(y0), be = vbuf(eid);
    id<MTLBuffer> bm = zbuf((4 + 4 * (size_t) wmax + (size_t) T * k) * 4);
    MoeMapArgs ma{(uint32_t) T, (uint32_t) k, (uint32_t) nexp, es, wmax, {0, 0, 0}};
    run("moe_map", {{0, be}, {1, bm}}, &ma, sizeof ma, 2, S1(1), S1(256));
    char nm[112];
    // the map: pieces in expert order, each expert's rows in token order, every row once
    {
        const uint32_t *mp = (const uint32_t *) bm.contents;
        std::vector<uint32_t> want_rows, got_rows;
        std::vector<uint32_t> want_w, got_w;
        for (int e = 0; e < nexp; ++e) {
            std::vector<uint32_t> rs;
            for (int i = 0; i < T * k; ++i)
                if (eid[(size_t) (i / k) * es + i % k] == e) rs.push_back((uint32_t) i);
            for (size_t j = 0; j < rs.size(); j += 32) {
                want_w.push_back(e); want_w.push_back((uint32_t) (want_rows.size() + j));
                want_w.push_back((uint32_t) std::min<size_t>(32, rs.size() - j));
            }
            want_rows.insert(want_rows.end(), rs.begin(), rs.end());
        }
        const uint32_t nw = mp[0];
        for (uint32_t j = 0; j < nw && j < wmax; ++j)
            for (int i = 0; i < 3; ++i) got_w.push_back(mp[4 + 4 * j + i]);
        got_rows.assign(mp + 4 + 4 * wmax, mp + 4 + 4 * wmax + T * k);
        snprintf(nm, sizeof nm, "moe_map T%d k%d E%d", T, k, nexp);
        const bool ok = nw == want_w.size() / 3 && got_w == want_w && got_rows == want_rows;
        report(nm, ok, (double) nw, "pieces");
    }
    MmIdArgs a{};
    a.K = K; a.M = M; a.k = k; a.wmax = wmax; a.x_ts = x_ts; a.x_ss = x_ss; a.y_ts = y_ts; a.y_ss = y_ss;
    a.row_bytes = rb; a.w_bstride = (uint64_t) M * rb;
    const std::string kn = std::string("mm_id_") + q.name + (xf32 ? "_xf32" : "");
    run(kn.c_str(), {{0, bw}, {1, bx}, {2, by}, {4, bm}}, &a, sizeof a, 3, S1((M + 63) / 64, wmax), S1(128));
    auto g = rd<float>(by, (size_t) T * y_ts);
    size_t gap = 0;
    for (size_t i = 0; i < g.size(); ++i)
        if (!live[i]) { gap += g[i] != 777.f; g[i] = 0; }
    snprintf(nm, sizeof nm, "%s %dx%d T%d k%d E%d%s", kn.c_str(), K, M, T, k, nexp, per_slot ? " slot" : "");
    cmpf(nm, g.data(), ref, xf32 ? 1e-5 : 4e-3);
    if (gap) report(std::string(nm) + " gaps", false, (double) gap, "written");
}

// TFLOPS of mm_<type> at the shapes of the prefill (2 M K T flops)
static void bench_mm() {
    struct G { const QType *q; const char *what; int K, M; };
    const G gs[] = {{&QT[3], "qkv_gate", 2048, 12288}, {&QT[3], "ssm_out", 4096, 2048},
                    {&QT[5], "exp gate", 2048, 512},   {&QT[6], "exp gate", 2048, 512},
                    {&QT[7], "exp down", 512, 2048},   {&QT[2], "ple_key", 2048, 8192}};
    for (const G &g : gs) {
        const uint64_t rb = (uint64_t) g.K / g.q->blk * g.q->bytes;
        std::vector<uint8_t> w = qrows(*g.q, g.M, g.K);
        const int TM = 512;
        auto x = fvec((size_t) TM * g.K);
        id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), by = zbuf((size_t) TM * g.M * 4);
        for (const char *sfx : {"", "_xf32"}) {
            const std::string kn = std::string("mm_") + g.q->name + sfx;
            printf("MM %-12s %-8s %5dx%-5d", kn.c_str(), g.what, g.K, g.M);
            for (int T : {32, 64, 128, 256, 512}) {
                MmArgs a{};
                a.K = g.K; a.M = g.M; a.T = T; a.x_stride = g.K; a.y_stride = g.M; a.row_bytes = rb;
                const double ms = med_ms([&] {
                    return run(kn.c_str(), {{0, bw}, {1, bx}, {2, by}}, &a, sizeof a, 3, S1((g.M + 63) / 64, (T + 31) / 32), S1(128));
                }, 20);
                printf(" | T%-3d %7.1f us %5.2f TF", T, ms * 1e3, 2.0 * g.M * g.K * T / (ms * 1e-3) / 1e12);
            }
            printf("\n");
        }
    }
}

static void test_hazards() {
    int a = 0, b = 0;   // two buffers (identity only)
    auto one = [](std::vector<Range> rs, std::vector<Range> ws, std::vector<Range> r2, std::vector<Range> w2) {
        Hazards h;
        h.reset();
        for (auto &r : rs) h.read(r.buf, r.lo, r.hi);
        for (auto &w : ws) h.write(w.buf, w.lo, w.hi);
        h.commit();
        for (auto &r : r2) h.read(r.buf, r.lo, r.hi);
        for (auto &w : w2) h.write(w.buf, w.lo, w.hi);
        return h.commit();
    };
    struct C { const char *name; bool got, want; };
    C cs[] = {
        {"RAW", one({}, {{&a, 0, 64}}, {{&a, 32, 40}}, {}), true},
        {"WAR", one({{&a, 0, 64}}, {}, {}, {{&a, 60, 64}}), true},
        {"WAW", one({}, {{&a, 0, 64}}, {}, {{&a, 0, 4}}), true},
        {"read after read", one({{&a, 0, 64}}, {}, {{&a, 0, 64}}, {}), false},
        {"disjoint writes, one buffer", one({}, {{&a, 0, 64}}, {}, {{&a, 64, 128}}), false},
        {"other buffer", one({{&a, 0, 64}}, {{&a, 0, 64}}, {{&b, 0, 64}}, {{&b, 0, 64}}), false},
    };
    for (auto &c : cs) report(std::string("hazard ") + c.name, c.got == c.want, c.got, "barrier");
    // after a barrier only the new dispatch's ranges count
    Hazards h;
    h.reset();
    h.write(&a, 0, 64); h.commit();
    h.read(&a, 0, 64); h.write(&b, 0, 64); bool b1 = h.commit();     // RAW on a: barrier
    h.read(&a, 0, 64); bool b2 = h.commit();                         // a's write is behind the barrier now
    h.write(&a, 0, 4); bool b3 = h.commit();                         // WAR on a (both reads)
    report("hazard after a barrier", b1 && !b2 && b3 && h.groups() == 3, h.groups(), "groups");

    // on the GPU: three accumulators, 24 resid_adds each, interleaved; the concurrent encoder with the barriers of
    // Hazards against the serial encoder, bit for bit, and the groups (one a round: the three are independent)
    const uint32_t E = 2048, hc = 4, n = E * hc, rounds = 24;
    std::vector<float> R0 = fvec(n), y = fvec(E), inj = fvec(hc, 0, 2);
    id<MTLBuffer> by = vbuf(y), bi = vbuf(inj);
    HcArgs ha{E, hc, 0, 1};
    std::vector<float> out[2];
    int groups = 0;
    for (int conc = 0; conc < 2; ++conc) {
        id<MTLBuffer> R[3] = {vbuf(R0), vbuf(R0), vbuf(R0)};
        id<MTLCommandBuffer> cb = [M.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
        [enc setComputePipelineState:M.pso("resid_add")];
        Hazards hz;
        hz.reset();
        for (uint32_t r = 0; r < rounds; ++r)
            for (int j = 0; j < 3; ++j) {
                hz.read((__bridge const void *) R[j], 0, n * 4);
                hz.write((__bridge const void *) R[j], 0, n * 4);
                hz.read((__bridge const void *) by, 0, E * 4);
                hz.read((__bridge const void *) bi, 0, hc * 4);
                if (hz.commit() && conc) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setBuffer:R[j] offset:0 atIndex:0];
                [enc setBuffer:by offset:0 atIndex:1];
                [enc setBuffer:bi offset:0 atIndex:2];
                [enc setBytes:&ha length:sizeof ha atIndex:3];
                [enc dispatchThreadgroups:S1(n / 256) threadsPerThreadgroup:S1(256)];
            }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        for (int j = 0; j < 3; ++j) {
            auto v = rd<float>(R[j], n);
            out[conc].insert(out[conc].end(), v.begin(), v.end());
        }
        groups = hz.groups();
    }
    size_t bad = 0;
    for (size_t i = 0; i < out[0].size(); ++i) bad += memcmp(&out[0][i], &out[1][i], 4) != 0;
    report("concurrent + barriers == serial", bad == 0 && groups == (int) rounds, (double) bad, "diff");
    printf("     (%d groups for %u dispatches)\n", groups, rounds * 3);
}


// ---------------------------------------------------------------- 3b: hc_pre + hc_up against the kernels they replace
template <class T> static size_t bitdiff(const std::vector<T> &a, const std::vector<T> &b) {
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return bad;
}
static void test_hc_fused(uint32_t pend, uint32_t has_inject) {
    const uint32_t E = 2048, hc = 4, nlo = 256, k = 8;
    const QType &q = QT[3];   // Q8_0, the hc up weights' type
    auto R = fvec(hc * E, -3, 3), nw = fvec(hc * E, 0.5f, 1.5f), y = fvec(E), d = fvec((k + 1) * E), wt = fvec(k, 0, 1),
         sgr = fvec(1, -2, 2), inj = fvec(hc, 0, 2), t = fvec(nlo + hc, -4, 4);
    std::vector<uint8_t> w = qrows(q, hc * E, nlo);
    const uint64_t rb = nlo / q.blk * q.bytes;
    id<MTLBuffer> bw = vbuf(w), bnw = vbuf(nw), by = vbuf(y), bd = vbuf(d), bwt = vbuf(wt), bsg = vbuf(sgr),
                  binj = vbuf(inj), bt = vbuf(t);
    const float eps = 1e-6f;
    // before: resid_add or moe_combine, rms_rows, hc_lo, gemv_q8_0, hc_combine
    id<MTLBuffer> R1 = vbuf(R), xn1 = zbuf(hc * E * 4), lo1 = zbuf(nlo * 4), inj1 = vbuf(inj), u1 = zbuf(hc * E * 4),
                  x1 = zbuf(E * 4);
    HcArgs ha{E, hc, nlo, has_inject};
    if (pend == 1) run("resid_add", {{0, R1}, {1, by}, {2, binj}}, &ha, sizeof ha, 3, S1(hc * E / 256), S1(256));
    if (pend == 2) {
        CombineArgs ca{E, hc, k, 0};
        run("moe_combine", {{0, bd}, {1, bwt}, {2, bsg}, {3, R1}, {4, binj}}, &ca, sizeof ca, 5, S1(E / 256), S1(256));
    }
    RmsArgs ra{E, E, eps, 0};
    run("rms_rows", {{0, R1}, {1, bnw}, {2, xn1}}, &ra, sizeof ra, 3, S1(hc), S1(256));
    run("hc_lo", {{0, bt}, {1, lo1}, {2, inj1}}, &ha, sizeof ha, 3, S1((nlo + 255) / 256), S1(256));
    GemvArgs ga{};
    ga.K = nlo; ga.M = hc * E; ga.row_bytes = rb;
    run("gemv_q8_0", {{0, bw}, {1, lo1}, {2, u1}, {4, zbuf(16)}}, &ga, sizeof ga, 3,
        S1(hc * E / (GEMV_NSG * GEMV_NR)), S1(32 * GEMV_NSG));
    run("hc_combine", {{0, u1}, {1, xn1}, {2, x1}}, &ha, sizeof ha, 3, S1(E / 256), S1(256));
    // after: hc_pre, (the down GEMV is unchanged), hc_up
    id<MTLBuffer> R2 = vbuf(R), xn2 = zbuf(hc * E * 4), inj2 = vbuf(inj), x2 = zbuf(E * 4);
    HcPreArgs pa{E, hc, pend, k, eps, 0, 0, 0};
    run("hc_pre", {{0, R2}, {1, bnw}, {2, xn2}, {3, pend == 2 ? bd : by}, {4, binj}, {5, bwt}, {6, bsg}}, &pa, sizeof pa, 7,
        S1(hc), S1(256));
    HcUpArgs ua{E, hc, nlo, has_inject, rb};
    run("hc_up_q8_0", {{0, bw}, {1, bt}, {2, xn2}, {3, x2}, {4, inj2}}, &ua, sizeof ua, 5, S1(E / GEMV_NSG),
        S1(32 * GEMV_NSG));
    char name[64];
    snprintf(name, sizeof name, "hc_pre+hc_up pend %u inject %u", pend, has_inject);
    const size_t bad = bitdiff(rd<float>(R1, hc * E), rd<float>(R2, hc * E)) + bitdiff(rd<float>(xn1, hc * E), rd<float>(xn2, hc * E)) +
                       bitdiff(rd<float>(x1, E), rd<float>(x2, E)) + bitdiff(rd<float>(inj1, hc), rd<float>(inj2, hc));
    report(name, bad == 0, (double) bad, "bits");
}


// ---------------------------------------------------------------- the hc GEMVs: gemv_q8w against gemv_q8_0, hc_up8 against
// hc_up_q8_0 (bits)
static void test_q8w(int M, int K) {
    const QType &q = QT[3];
    std::vector<uint8_t> w = qrows(q, M, K);
    const uint64_t rb = K / 32 * 34;
    auto x = fvec(K, -2, 2);
    id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), y0 = zbuf(M * 4);
    GemvArgs ga{};
    ga.K = K; ga.M = M; ga.row_bytes = rb;
    run("gemv_q8_0", {{0, bw}, {1, bx}, {2, y0}, {4, zbuf(16)}}, &ga, sizeof ga, 3, S1((M + 7) / 8), S1(32 * GEMV_NSG));
    for (auto [kn, nr, nsg] : {std::make_tuple("gemv_q8w_r2s4", 2, 4), std::make_tuple("gemv_q8w_r1s4", 1, 4),
                               std::make_tuple("gemv_q8w_r1s2", 1, 2), std::make_tuple("gemv_q8w_r1s1", 1, 1)}) {
        id<MTLBuffer> y1 = zbuf(M * 4);
        run(kn, {{0, bw}, {1, bx}, {2, y1}}, &ga, sizeof ga, 3, S1((M + nr * nsg - 1) / (nr * nsg)), S1(32 * nsg));
        const size_t bad = bitdiff(rd<float>(y0, M), rd<float>(y1, M));
        report(std::string(kn) + " M " + std::to_string(M) + " K " + std::to_string(K), bad == 0, (double) bad, "bits");
    }
}
static void test_q5w(int K, int M, int nmat, std::vector<int> ids) {
    const QType &q = QT[6];
    const int batch = (int) ids.size();
    const size_t rb = (size_t) K / 256 * 176;
    std::vector<uint8_t> w = qrows(q, M * nmat, K);
    auto x = fvec((size_t) batch * K, -2, 2);
    GemvArgs a{};
    a.K = K; a.M = M; a.use_ids = 1; a.x_bstride = K; a.y_bstride = M; a.row_bytes = rb; a.w_bstride = rb * M;
    id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), bi = vbuf(ids), y0 = zbuf(batch * M * 4);
    run("gemv_q5_k", {{0, bw}, {1, bx}, {2, y0}, {4, bi}}, &a, sizeof a, 3, S1((M + 7) / 8, batch), S1(32 * GEMV_NSG));
    for (auto [kn, nr, nsg] : {std::make_tuple("gemv_q5w_r2s4", 2, 4), std::make_tuple("gemv_q5w_r4s4", 4, 4),
                               std::make_tuple("gemv_q5w_r1s4", 1, 4)}) {
        id<MTLBuffer> y1 = zbuf(batch * M * 4);
        run(kn, {{0, bw}, {1, bx}, {2, y1}, {4, bi}}, &a, sizeof a, 3, S1((M + nr * nsg - 1) / (nr * nsg), batch), S1(32 * nsg));
        const size_t bad = bitdiff(rd<float>(y0, batch * M), rd<float>(y1, batch * M));
        report(std::string(kn) + " K " + std::to_string(K) + " M " + std::to_string(M), bad == 0, (double) bad, "bits");
    }
}
static void test_hc_up8(uint32_t has_inject, uint32_t nlo) {
    const uint32_t E = 2048, hc = 4;
    const QType &q = QT[3];
    auto xn = fvec(hc * E, -3, 3), inj = fvec(hc, 0, 2), t = fvec(nlo + hc, -4, 4);
    std::vector<uint8_t> w = qrows(q, hc * E, nlo);
    const uint64_t rb = nlo / 32 * 34;
    id<MTLBuffer> bw = vbuf(w), bxn = vbuf(xn), bt = vbuf(t), x0 = zbuf(E * 4), inj0 = vbuf(inj);
    HcUpArgs ua{E, hc, nlo, has_inject, rb};
    run("hc_up_q8_0", {{0, bw}, {1, bt}, {2, bxn}, {3, x0}, {4, inj0}}, &ua, sizeof ua, 5, S1(E / GEMV_NSG), S1(32 * GEMV_NSG));
    for (auto [kn, nsg] : {std::make_pair("hc_up8_a4", 4), std::make_pair("hc_up8_a2", 2)}) {
        id<MTLBuffer> x1 = zbuf(E * 4), inj1 = vbuf(inj);
        run(kn, {{0, bw}, {1, bt}, {2, bxn}, {3, x1}, {4, inj1}}, &ua, sizeof ua, 5, S1(E / (4 * nsg)), S1(32 * nsg));
        const size_t bad = bitdiff(rd<float>(x0, E), rd<float>(x1, E)) + bitdiff(rd<float>(inj0, hc), rd<float>(inj1, hc));
        char name[80];
        snprintf(name, sizeof name, "%s nlo %u inject %u", kn, nlo, has_inject);
        report(name, bad == 0, (double) bad, "bits");
    }
}

// ---------------------------------------------------------------- an MLX model's hc GEMVs: gemv_r1_<a> against gemv_<a>,
// hc_up8_<a> against hc_lo + gemv_<a> + hc_combine (bits)
static uint64_t arow(const QType &q, int K) { return (uint64_t) K / q.blk * q.bytes; }
static void test_hc_aff(const QType &q, int M, int K, uint32_t has_inject, uint32_t nlo) {
    std::vector<uint8_t> w = qrows(q, M, K);
    auto x = fvec(K, -2, 2);
    GemvArgs ga{};
    ga.K = K; ga.M = M; ga.row_bytes = arow(q, K);
    id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), y0 = zbuf(M * 4), y1 = zbuf(M * 4);
    const std::string gk = std::string("gemv_") + q.name;
    run(gk.c_str(), {{0, bw}, {1, bx}, {2, y0}, {4, zbuf(16)}}, &ga, sizeof ga, 3,
        S1((M + GEMV_NSG * GEMV_NR - 1) / (GEMV_NSG * GEMV_NR)), S1(32 * GEMV_NSG));
    const std::string rk = std::string("gemv_r1_") + q.name;
    run(rk.c_str(), {{0, bw}, {1, bx}, {2, y1}}, &ga, sizeof ga, 3, S1(M), S1(32));
    size_t bad = bitdiff(rd<float>(y0, M), rd<float>(y1, M));
    report(rk + " M " + std::to_string(M) + " K " + std::to_string(K), bad == 0, (double) bad, "bits");
    // hc_up8_<a>
    const uint32_t E = 2048, hc = 4;
    auto xn = fvec(hc * E, -3, 3), inj = fvec(hc, 0, 2), t = fvec(nlo + hc, -4, 4);
    std::vector<uint8_t> wu = qrows(q, hc * E, nlo);
    const uint64_t rb = arow(q, nlo);
    id<MTLBuffer> bwu = vbuf(wu), bxn = vbuf(xn), bt = vbuf(t), lo = zbuf(nlo * 4), u = zbuf(hc * E * 4), x0 = zbuf(E * 4),
                  inj0 = vbuf(inj), x1 = zbuf(E * 4), inj1 = vbuf(inj);
    HcArgs ha{E, hc, nlo, has_inject};
    run("hc_lo", {{0, bt}, {1, lo}, {2, inj0}}, &ha, sizeof ha, 3, S1((nlo + 255) / 256), S1(256));
    GemvArgs gu{};
    gu.K = nlo; gu.M = hc * E; gu.row_bytes = rb;
    run(gk.c_str(), {{0, bwu}, {1, lo}, {2, u}, {4, zbuf(16)}}, &gu, sizeof gu, 3,
        S1(hc * E / (GEMV_NSG * GEMV_NR)), S1(32 * GEMV_NSG));
    run("hc_combine", {{0, u}, {1, bxn}, {2, x0}}, &ha, sizeof ha, 3, S1(E / 256), S1(256));
    HcUpArgs ua{E, hc, nlo, has_inject, rb};
    const std::string uk = std::string("hc_up8_") + q.name;
    run(uk.c_str(), {{0, bwu}, {1, bt}, {2, bxn}, {3, x1}, {4, inj1}}, &ua, sizeof ua, 5, S1(E / 16), S1(128));
    bad = bitdiff(rd<float>(x0, E), rd<float>(x1, E)) + bitdiff(rd<float>(inj0, hc), rd<float>(inj1, hc));
    char name[80];
    snprintf(name, sizeof name, "%s nlo %u inject %u", uk.c_str(), nlo, has_inject);
    report(name, bad == 0, (double) bad, "bits");
}

// ---------------------------------------------------------------- hc_pre2 against hc_pre, moe_topk4 against moe_topk
// (bits: the same sums in the same order)
static void test_hc_pre2(uint32_t pend) {
    const uint32_t E = 2048, hc = 4, k = 8;
    auto R = fvec(hc * E, -3, 3), nw = fvec(hc * E, 0.5f, 1.5f), y = fvec((k + 1) * E), wt = fvec(k, 0, 1),
         sgr = fvec(1, -2, 2), inj = fvec(hc, 0, 2);
    id<MTLBuffer> by = vbuf(y), bnw = vbuf(nw), bwt = vbuf(wt), bsg = vbuf(sgr), binj = vbuf(inj);
    id<MTLBuffer> R1 = vbuf(R), R2 = vbuf(R), xn1 = zbuf(hc * E * 4), xn2 = zbuf(hc * E * 4);
    HcPreArgs pa{E, hc, pend, k, 1e-6f, 0, 0, 0};
    run("hc_pre", {{0, R1}, {1, bnw}, {2, xn1}, {3, by}, {4, binj}, {5, bwt}, {6, bsg}}, &pa, sizeof pa, 7, S1(hc), S1(256));
    run("hc_pre2", {{0, R2}, {1, bnw}, {2, xn2}, {3, by}, {4, binj}, {5, bwt}, {6, bsg}}, &pa, sizeof pa, 7, S1(hc), S1(1024));
    const size_t bad = bitdiff(rd<float>(R1, hc * E), rd<float>(R2, hc * E)) + bitdiff(rd<float>(xn1, hc * E), rd<float>(xn2, hc * E));
    report("hc_pre2 pend " + std::to_string(pend), bad == 0, (double) bad, "bits");
}
static void test_topk4(int n, int k, bool ties) {
    size_t bad = 0;
    for (int it = 0; it < 20; ++it) {
        auto lg = fvec(n, -4, 4);
        if (ties)
            for (int i = 0; i < n; ++i) lg[i] = std::round(lg[i] * 2) / 2;   // many equal logits
        TopkArgs a{(uint32_t) n, (uint32_t) k, 1, 0};
        id<MTLBuffer> bl = vbuf(lg), i1 = zbuf(64), w1 = zbuf(64);
        run("moe_topk", {{0, bl}, {1, i1}, {2, w1}}, &a, sizeof a, 3, S1(1), S1(256));
        id<MTLBuffer> i4 = zbuf(64), w4 = zbuf(64);
        run("moe_topk4", {{0, bl}, {1, i4}, {2, w4}}, &a, sizeof a, 3, S1(1), S1(1024));
        auto a1 = rd<int>(i1, k), a4 = rd<int>(i4, k);
        for (int r = 0; r < k; ++r) bad += a1[r] != a4[r];
        bad += bitdiff(rd<float>(w1, k), rd<float>(w4, k));
    }
    char name[64];
    snprintf(name, sizeof name, "moe_topk4 n %d k %d%s x20", n, k, ties ? " ties" : "");
    report(name, bad == 0, (double) bad, "bits");
}

// ---------------------------------------------------------------- 3c: gemv_gu against gemv gate, gemv up, swiglu
static void test_gu(const QType &q, const char *kn, int K, int Mr, int nmat, std::vector<int> ids, uint32_t y_bs) {
    const int batch = ids.empty() ? 1 : (int) ids.size();
    const uint64_t rb = (uint64_t) K / q.blk * q.bytes;
    std::vector<uint8_t> wg = qrows(q, Mr * nmat, K), wu = qrows(q, Mr * nmat, K);
    auto x = fvec(K);
    const size_t ny = (size_t) (batch - 1) * y_bs + Mr;
    id<MTLBuffer> bg = vbuf(wg), bu = vbuf(wu), bx = vbuf(x), bi = ids.empty() ? zbuf(16) : vbuf(ids);
    id<MTLBuffer> g = zbuf(ny * 4), u = zbuf(ny * 4), act1 = zbuf(ny * 4), act2 = zbuf(ny * 4);
    GemvArgs a{};
    a.K = K; a.M = Mr; a.use_ids = !ids.empty(); a.y_bstride = y_bs; a.row_bytes = rb; a.w_bstride = nmat > 1 ? rb * Mr : 0;
    const MTLSize grid = S1((Mr + GEMV_NSG * GEMV_NR - 1) / (GEMV_NSG * GEMV_NR), batch), tg = S1(32 * GEMV_NSG);
    run(gemv_name(q.t), {{0, bg}, {1, bx}, {2, g}, {4, bi}}, &a, sizeof a, 3, grid, tg);
    run(gemv_name(q.t), {{0, bu}, {1, bx}, {2, u}, {4, bi}}, &a, sizeof a, 3, grid, tg);
    const uint32_t n = (uint32_t) ny;
    run("swiglu", {{0, g}, {1, u}, {2, act1}}, &n, 4, 3, S1((n + 255) / 256), S1(256));
    run(kn, {{0, bg}, {1, bx}, {2, act2}, {4, bi}, {5, bu}}, &a, sizeof a, 3, grid, tg);
    // only the rows written (y_bs may leave gaps)
    size_t bad = 0;
    auto r1 = rd<float>(act1, ny), r2 = rd<float>(act2, ny);
    for (int b = 0; b < batch; ++b)
        for (int r = 0; r < Mr; ++r) bad += memcmp(&r1[b * y_bs + r], &r2[b * y_bs + r], 4) != 0;
    char name[80];
    snprintf(name, sizeof name, "%s %dx%d x%d", kn, K, Mr, batch);
    report(name, bad == 0, (double) bad, "bits");
}

// gemv_guq5w against gemv_gu_q5_k (bits); NR x NSG rows a threadgroup
static void test_guq5w(int K, int Mr, int nmat, std::vector<int> ids, uint32_t y_bs) {
    const QType &q = QT[6];
    const int batch = (int) ids.size();
    const uint64_t rb = (uint64_t) K / q.blk * q.bytes;
    std::vector<uint8_t> wg = qrows(q, Mr * nmat, K), wu = qrows(q, Mr * nmat, K);
    auto x = fvec(K);
    const size_t ny = (size_t) (batch - 1) * y_bs + Mr;
    id<MTLBuffer> bg = vbuf(wg), bu = vbuf(wu), bx = vbuf(x), bi = vbuf(ids), a0 = zbuf(ny * 4);
    GemvArgs a{};
    a.K = K; a.M = Mr; a.use_ids = 1; a.y_bstride = y_bs; a.row_bytes = rb; a.w_bstride = rb * Mr;
    run("gemv_gu_q5_k", {{0, bg}, {1, bx}, {2, a0}, {4, bi}, {5, bu}}, &a, sizeof a, 3,
        S1((Mr + GEMV_NSG * GEMV_NR - 1) / (GEMV_NSG * GEMV_NR), batch), S1(32 * GEMV_NSG));
    auto r0 = rd<float>(a0, ny);
    for (auto [kn, nr, nsg] : {std::make_tuple("gemv_guq5w_r2s4", 2, 4), std::make_tuple("gemv_guq5w_r1s4", 1, 4),
                               std::make_tuple("gemv_guq5w_r4s4", 4, 4), std::make_tuple("gemv_guq5w_r1s2", 1, 2)}) {
        id<MTLBuffer> a1 = zbuf(ny * 4);
        run(kn, {{0, bg}, {1, bx}, {2, a1}, {4, bi}, {5, bu}}, &a, sizeof a, 3, S1((Mr + nr * nsg - 1) / (nr * nsg), batch), S1(32 * nsg));
        auto r1 = rd<float>(a1, ny);
        size_t bad = 0;
        for (int b = 0; b < batch; ++b)
            for (int r = 0; r < Mr; ++r) bad += memcmp(&r0[b * y_bs + r], &r1[b * y_bs + r], 4) != 0;
        char name[80];
        snprintf(name, sizeof name, "%s %dx%d x%d", kn, K, Mr, batch);
        report(name, bad == 0, (double) bad, "bits");
    }
}

// ---------------------------------------------------------------- 3d: gdn_conv_step against gdn_conv, gdn_step
static void test_conv_step(bool first, int HK, int HV) {
    const int S = 128, C = 2 * HK * S + HV * S;
    auto qkvz = fvec(C + HV * S), w = fvec(C * 4), st = fvec(3 * C), ba = fvec(2 * HV), ssm_a = fvec(HV, -2, -0.1f),
         dtb = fvec(HV), nrm = fvec(S, 0.5f, 1.5f), Sp = fvec((size_t) HV * S * S, -0.5f, 0.5f);
    GdnArgs a{(uint32_t) C, (uint32_t) HK, (uint32_t) HV, S, first ? 1u : 0u, 1e-6f, 0, 0};
    id<MTLBuffer> bq = vbuf(qkvz), bw = vbuf(w), bst = vbuf(st), bba = vbuf(ba), bsa = vbuf(ssm_a), bdt = vbuf(dtb),
                  bn = vbuf(nrm), bSp = vbuf(Sp);
    const size_t nS = (size_t) HV * S * S;
    id<MTLBuffer> cst1 = zbuf(3 * C * 4), h1 = zbuf(C * 4), Sn1 = zbuf(nS * 4), y1 = zbuf(HV * S * 4);
    id<MTLBuffer> cst2 = zbuf(3 * C * 4), Sn2 = zbuf(nS * 4), y2 = zbuf(HV * S * 4);
    run("gdn_conv", {{0, bq}, {1, bw}, {2, bst}, {3, cst1}, {4, h1}}, &a, sizeof a, 5, S1((C + 255) / 256), S1(256));
    run("gdn_step", {{0, h1}, {1, bq}, {2, bba}, {3, bsa}, {4, bdt}, {5, bn}, {6, bSp}, {7, Sn1}, {8, y1}}, &a, sizeof a, 9,
        S1(HV), S1(S));
    run("gdn_conv_step", {{0, bw}, {1, bq}, {2, bba}, {3, bsa}, {4, bdt}, {5, bn}, {6, bSp}, {7, Sn2}, {8, y2},
                          {10, bst}, {11, cst2}}, &a, sizeof a, 9, S1(HV), S1(S));
    const size_t bad = bitdiff(rd<float>(cst1, 3 * C), rd<float>(cst2, 3 * C)) + bitdiff(rd<float>(Sn1, nS), rd<float>(Sn2, nS)) +
                       bitdiff(rd<float>(y1, HV * S), rd<float>(y2, HV * S));
    char name[80];
    snprintf(name, sizeof name, "gdn_conv_step HK %d HV %d%s", HK, HV, first ? " first" : "");
    report(name, bad == 0, (double) bad, "bits");
}

// ---------------------------------------------------------------- gdn_t4 / gdn_t8 (the transposed state) against
// gdn_conv_step over 3 steps (the first from a random state or from zero); y and the state within a tolerance (the
// sums' order differs), the conv state bit-equal, and the same kernel twice bit-equal
static void test_gdn_t(int NC, int HK, int HV, bool first) {
    const int S = 128, C = 2 * HK * S + HV * S, T = 3;
    const size_t nS = (size_t) HV * S * S;
    auto w = fvec(C * 4), st = fvec(3 * C), ssm_a = fvec(HV, -2, -0.1f), dtb = fvec(HV), nrm = fvec(S, 0.5f, 1.5f),
         Sp = fvec(nS, -0.5f, 0.5f);
    std::vector<float> Spt(nS);
    for (int j = 0; j < HV; ++j)
        for (int i = 0; i < S; ++i)
            for (int c = 0; c < S; ++c) Spt[(size_t) j * S * S + c * S + i] = Sp[(size_t) j * S * S + i * S + c];
    id<MTLBuffer> bw = vbuf(w), bsa = vbuf(ssm_a), bdt = vbuf(dtb), bn = vbuf(nrm);
    id<MTLBuffer> So[2] = {vbuf(Sp), zbuf(nS * 4)}, Sn[2] = {vbuf(Spt), zbuf(nS * 4)}, Sr[2] = {vbuf(Spt), zbuf(nS * 4)};
    id<MTLBuffer> co[2] = {vbuf(st), zbuf(3 * C * 4)}, cn[2] = {vbuf(st), zbuf(3 * C * 4)}, cr[2] = {vbuf(st), zbuf(3 * C * 4)};
    id<MTLBuffer> yo = zbuf(HV * S * 4), yn = zbuf(HV * S * 4), yr = zbuf(HV * S * 4);
    char kn[16];
    snprintf(kn, sizeof kn, "gdn_t%d", NC);
    double e_y = 0, e_s = 0;
    size_t bad_c = 0, bad_r = 0;
    for (int t = 0; t < T; ++t) {
        const int a0 = t & 1, a1 = a0 ^ 1;
        auto qkvz = fvec(C + HV * S, -2, 2), ba = fvec(2 * HV, -2, 2);
        id<MTLBuffer> bq = vbuf(qkvz), bba = vbuf(ba);
        GdnArgs a{(uint32_t) C, (uint32_t) HK, (uint32_t) HV, S, first && t == 0 ? 1u : 0u, 1e-6f, 0, 0};
        run("gdn_conv_step", {{0, bw}, {1, bq}, {2, bba}, {3, bsa}, {4, bdt}, {5, bn}, {6, So[a0]}, {7, So[a1]}, {8, yo},
                              {10, co[a0]}, {11, co[a1]}}, &a, sizeof a, 9, S1(HV), S1(S));
        for (auto [Sx, cx, yx] : {std::make_tuple(Sn, cn, yn), std::make_tuple(Sr, cr, yr)})
            run(kn, {{0, bw}, {1, bq}, {2, bba}, {3, bsa}, {4, bdt}, {5, bn}, {6, Sx[a0]}, {7, Sx[a1]}, {8, yx},
                     {10, cx[a0]}, {11, cx[a1]}}, &a, sizeof a, 9, S1(HV), S1(S / NC * 32));
        auto y0 = rd<float>(yo, HV * S), y1 = rd<float>(yn, HV * S);
        double my = 1e-30, ms = 1e-30;
        for (int i = 0; i < HV * S; ++i) my = std::max(my, (double) std::fabs(y0[i]));
        double ey = 0;
        for (int i = 0; i < HV * S; ++i) ey = std::max(ey, (double) std::fabs(y1[i] - y0[i]));
        auto s0 = rd<float>(So[a1], nS), s1 = rd<float>(Sn[a1], nS);
        double es = 0;
        for (int j = 0; j < HV; ++j)
            for (int i = 0; i < S; ++i)
                for (int c = 0; c < S; ++c) {
                    const float r = s0[(size_t) j * S * S + i * S + c], g = s1[(size_t) j * S * S + c * S + i];
                    ms = std::max(ms, (double) std::fabs(r));
                    es = std::max(es, (double) std::fabs(g - r));
                }
        e_y = std::max(e_y, ey / my);
        e_s = std::max(e_s, es / ms);
        bad_c += bitdiff(rd<float>(co[a1], 3 * C), rd<float>(cn[a1], 3 * C));
        bad_r += bitdiff(s1, rd<float>(Sr[a1], nS)) + bitdiff(y1, rd<float>(yr, HV * S)) +
                 bitdiff(rd<float>(cn[a1], 3 * C), rd<float>(cr[a1], 3 * C));
    }
    char name[80];
    snprintf(name, sizeof name, "%s HK %d HV %d%s y", kn, HK, HV, first ? " first" : "");
    report(name, e_y <= 2e-5, e_y);
    snprintf(name, sizeof name, "%s HK %d HV %d%s state", kn, HK, HV, first ? " first" : "");
    report(name, e_s <= 2e-5, e_s);
    snprintf(name, sizeof name, "%s HK %d HV %d%s conv/rerun", kn, HK, HV, first ? " first" : "");
    report(name, bad_c + bad_r == 0, (double) (bad_c + bad_r), "bits");
}

// ---------------------------------------------------------------- 3e: gemv_rg against two gemv
static void test_rg(const QType &q, const char *kn, int K, int M) {
    const uint64_t rb = (uint64_t) K / q.blk * q.bytes;
    std::vector<uint8_t> w = qrows(q, M, K), w2 = qrows(q, 1, K);
    auto x = fvec(K);
    id<MTLBuffer> bw = vbuf(w), bw2 = vbuf(w2), bx = vbuf(x), y1 = zbuf(M * 4), g1 = zbuf(4), y2 = zbuf(M * 4), g2 = zbuf(4);
    GemvArgs a{};
    a.K = K; a.M = M; a.row_bytes = rb;
    const uint32_t rt = GEMV_NSG * GEMV_NR;
    run(gemv_name(q.t), {{0, bw}, {1, bx}, {2, y1}, {4, zbuf(16)}}, &a, sizeof a, 3, S1((M + rt - 1) / rt), S1(32 * GEMV_NSG));
    GemvArgs a1 = a;
    a1.M = 1;
    run(gemv_name(q.t), {{0, bw2}, {1, bx}, {2, g1}, {4, zbuf(16)}}, &a1, sizeof a1, 3, S1(1), S1(32 * GEMV_NSG));
    run(kn, {{0, bw}, {1, bx}, {2, y2}, {5, bw2}, {6, g2}}, &a, sizeof a, 3, S1((M + 1 + rt - 1) / rt), S1(32 * GEMV_NSG));
    const size_t bad = bitdiff(rd<float>(y1, M), rd<float>(y2, M)) + bitdiff(rd<float>(g1, 1), rd<float>(g2, 1));
    char name[80];
    snprintf(name, sizeof name, "%s %dx%d+1", kn, K, M);
    report(name, bad == 0, (double) bad, "bits");
}

// ---------------------------------------------------------------- MTP 段 4: the NC-column kernels against the one-column
// kernel run on each column (bits)
static void test_nc_gemv(const QType &q, int K, int M, int nc) {
    const uint64_t rb = (uint64_t) K / q.blk * q.bytes;
    const uint32_t xs = K + 64, ys = M + 40;   // column strides with gaps
    std::vector<uint8_t> w = qrows(q, M, K);
    auto x = fvec((size_t) nc * xs, -2, 2);
    id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), y0 = zbuf((size_t) nc * ys * 4), y1 = zbuf((size_t) nc * ys * 4);
    GemvArgs a{};
    a.K = K; a.M = M; a.row_bytes = rb;
    const uint32_t rt = GEMV_NSG * GEMV_NR;
    for (int c = 0; c < nc; ++c)
        run(gemv_name(q.t), {{0, bw}, {1, bx, (uint64_t) c * xs * 4}, {2, y0, (uint64_t) c * ys * 4}, {4, zbuf(16)}}, &a,
            sizeof a, 3, S1((M + rt - 1) / rt), S1(32 * GEMV_NSG));
    GemvArgs an = a;
    an.x_bstride = xs; an.y_bstride = ys;
    const std::string kn = std::string(gemv_name(q.t)) + "_c" + std::to_string(nc);
    run(kn.c_str(), {{0, bw}, {1, bx}, {2, y1}}, &an, sizeof an, 3, S1((M + rt - 1) / rt), S1(32 * GEMV_NSG));
    const size_t bad = bitdiff(rd<float>(y0, (size_t) nc * ys), rd<float>(y1, (size_t) nc * ys));
    report(kn + " " + std::to_string(K) + "x" + std::to_string(M), bad == 0, (double) bad, "bits");
}
static void test_nc_rg(const QType &q, int K, int M, int nc) {
    const uint64_t rb = (uint64_t) K / q.blk * q.bytes;
    const uint32_t xs = K + 32, ys = M + 8, gs = 4;
    std::vector<uint8_t> w = qrows(q, M, K), w2 = qrows(q, 1, K);
    auto x = fvec((size_t) nc * xs);
    id<MTLBuffer> bw = vbuf(w), bw2 = vbuf(w2), bx = vbuf(x), y0 = zbuf(nc * ys * 4), g0 = zbuf(nc * gs * 4),
                  y1 = zbuf(nc * ys * 4), g1 = zbuf(nc * gs * 4);
    GemvArgs a{};
    a.K = K; a.M = M; a.row_bytes = rb;
    const uint32_t rt = GEMV_NSG * GEMV_NR;
    const std::string k1 = std::string("gemv_rg_") + q.name;
    for (int c = 0; c < nc; ++c)
        run(k1.c_str(), {{0, bw}, {1, bx, (uint64_t) c * xs * 4}, {2, y0, (uint64_t) c * ys * 4}, {5, bw2}, {6, g0, (uint64_t) c * gs * 4}},
            &a, sizeof a, 3, S1((M + 1 + rt - 1) / rt), S1(32 * GEMV_NSG));
    GemvArgs an = a;
    an.x_bstride = xs; an.y_bstride = ys; an.pad = gs;
    const std::string kn = k1 + "_c" + std::to_string(nc);
    run(kn.c_str(), {{0, bw}, {1, bx}, {2, y1}, {5, bw2}, {6, g1}}, &an, sizeof an, 3, S1((M + 1 + rt - 1) / rt), S1(32 * GEMV_NSG));
    const size_t bad = bitdiff(rd<float>(y0, nc * ys), rd<float>(y1, nc * ys)) + bitdiff(rd<float>(g0, nc * gs), rd<float>(g1, nc * gs));
    report(kn + " " + std::to_string(K) + "x" + std::to_string(M) + "+1", bad == 0, (double) bad, "bits");
}
static void test_nc_gu(const QType &q, int K, int M, int nc) {
    const uint64_t rb = (uint64_t) K / q.blk * q.bytes;
    const uint32_t xs = K + 32, ys = M + 24;
    std::vector<uint8_t> wg = qrows(q, M, K), wu = qrows(q, M, K);
    auto x = fvec((size_t) nc * xs);
    id<MTLBuffer> bg = vbuf(wg), bu = vbuf(wu), bx = vbuf(x), y0 = zbuf(nc * ys * 4), y1 = zbuf(nc * ys * 4);
    GemvArgs a{};
    a.K = K; a.M = M; a.row_bytes = rb;
    const uint32_t rt = GEMV_NSG * GEMV_NR;
    const std::string k1 = std::string("gemv_gu_") + q.name;
    for (int c = 0; c < nc; ++c)
        run(k1.c_str(), {{0, bg}, {1, bx, (uint64_t) c * xs * 4}, {2, y0, (uint64_t) c * ys * 4}, {4, zbuf(16)}, {5, bu}}, &a,
            sizeof a, 3, S1((M + rt - 1) / rt), S1(32 * GEMV_NSG));
    GemvArgs an = a;
    an.x_bstride = xs; an.y_bstride = ys;
    const std::string kn = k1 + "_c" + std::to_string(nc);
    run(kn.c_str(), {{0, bg}, {1, bx}, {2, y1}, {5, bu}}, &an, sizeof an, 3, S1((M + rt - 1) / rt), S1(32 * GEMV_NSG));
    const size_t bad = bitdiff(rd<float>(y0, nc * ys), rd<float>(y1, nc * ys));
    report(kn + " " + std::to_string(K) + "x" + std::to_string(M), bad == 0, (double) bad, "bits");
}
// ---------------------------------------------------------------- MTP 段 5: moe_union and the union GEMVs against the
// one-column kernels run on each column's top-k (bits).  gu: gate + up + SwiGLU (x one a column, y k slots of M);
// else the down (x k slots of K, y k slots of M).  The columns' top-k drawn from n_exp experts (overlapping).
static void test_union(const QType &q, int K, int M, int n_exp, int nc, int k, bool gu, const char *k1, const char *stem) {
    const uint64_t rb = (uint64_t) K / q.blk * q.bytes;
    const uint32_t ecs = 16, xss = gu ? 0 : K, yss = M;
    const uint32_t xcs = (gu ? K : (uint32_t) k * K) + 32, ycs = (uint32_t) k * M + 24;
    std::vector<uint8_t> wg = qrows(q, M * n_exp, K), wu = qrows(q, M * n_exp, K);
    std::vector<int> eid((size_t) nc * ecs, -1);
    for (int c = 0; c < nc; ++c) {
        std::vector<int> pool(n_exp);
        for (int i = 0; i < n_exp; ++i) pool[i] = i;
        for (int j = 0; j < k; ++j) {
            const int r = j + (int) (rnd() % (uint64_t) (n_exp - j));
            std::swap(pool[j], pool[r]);
            eid[(size_t) c * ecs + j] = pool[j];
        }
    }
    auto x = fvec((size_t) nc * xcs, -2, 2);
    id<MTLBuffer> bg = vbuf(wg), bu = vbuf(wu), bx = vbuf(x), be = vbuf(eid), bun = zbuf((1 + 2 * MOE_UMAX) * 4),
                  y0 = zbuf((size_t) nc * ycs * 4), y1 = zbuf((size_t) nc * ycs * 4);
    // the union table against the CPU's
    UnionArgs ua{(uint32_t) nc, (uint32_t) k, ecs, (uint32_t) n_exp};
    run("moe_union", {{0, be}, {1, bun}}, &ua, sizeof ua, 2, S1(1), S1(256));
    auto un = rd<uint32_t>(bun, 1 + 2 * MOE_UMAX);
    std::vector<uint32_t> ids, sl;
    for (int e = 0; e < n_exp; ++e) {
        uint32_t v = 0xFFFFFFFFu;
        for (int c = 0; c < nc; ++c)
            for (int j = 0; j < k; ++j)
                if (eid[(size_t) c * ecs + j] == e) v = (v & ~(0xFu << (4 * c))) | ((uint32_t) j << (4 * c));
        if (v != 0xFFFFFFFFu) { ids.push_back(e); sl.push_back(v); }
    }
    size_t tbad = un[0] != ids.size();
    for (size_t i = 0; i < ids.size() && !tbad; ++i) tbad += un[1 + i] != ids[i] || un[1 + MOE_UMAX + i] != sl[i];
    char nm[128];
    snprintf(nm, sizeof nm, "moe_union nc%d k%d n_exp%d (%zu experts)", nc, k, n_exp, ids.size());
    report(nm, tbad == 0, (double) tbad, "wrong");
    // each column with the one-column kernel (batch k, its ids)
    GemvArgs a{};
    a.K = K; a.M = M; a.use_ids = 1; a.x_bstride = xss; a.y_bstride = yss; a.row_bytes = rb; a.w_bstride = rb * M;
    const uint32_t rt = GEMV_NSG * GEMV_NR;
    for (int c = 0; c < nc; ++c)
        run(k1, {{0, bg}, {1, bx, (uint64_t) c * xcs * 4}, {2, y0, (uint64_t) c * ycs * 4}, {4, be, (uint64_t) c * ecs * 4}, {5, bu}},
            &a, sizeof a, 3, S1((M + rt - 1) / rt, k), S1(32 * GEMV_NSG));
    UnArgs b{};
    b.K = K; b.M = M; b.xcs = xcs; b.ycs = ycs; b.xss = xss; b.yss = yss; b.row_bytes = rb; b.w_bstride = rb * M;
    const std::string kn = std::string(stem) + "_c" + std::to_string(nc);
    run(kn.c_str(), {{0, bg}, {1, bx}, {2, y1}, {4, bun}, {5, bu}}, &b, sizeof b, 3, S1((M + rt - 1) / rt, nc * k),
        S1(32 * GEMV_NSG));
    const size_t bad = bitdiff(rd<float>(y0, (size_t) nc * ycs), rd<float>(y1, (size_t) nc * ycs));
    snprintf(nm, sizeof nm, "%s %dx%d k%d n_exp%d", kn.c_str(), K, M, k, n_exp);
    report(nm, bad == 0, (double) bad, "bits");
}
static void test_nc_q8w1(int K, int M, int nc) {
    const QType &q = QT[3];
    const uint64_t rb = (uint64_t) K / 32 * 34;
    const uint32_t xs = K + 32, ys = M + 4;
    std::vector<uint8_t> w = qrows(q, M, K);
    auto x = fvec((size_t) nc * xs, -2, 2);
    id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), y0 = zbuf(nc * ys * 4), y1 = zbuf(nc * ys * 4);
    GemvArgs a{};
    a.K = K; a.M = M; a.row_bytes = rb;
    for (int c = 0; c < nc; ++c)
        run("gemv_q8w_r1s1", {{0, bw}, {1, bx, (uint64_t) c * xs * 4}, {2, y0, (uint64_t) c * ys * 4}}, &a, sizeof a, 3, S1(M), S1(32));
    GemvArgs an = a;
    an.x_bstride = xs; an.y_bstride = ys;
    const std::string kn = "gemv_q8w_r1s1_c" + std::to_string(nc);
    run(kn.c_str(), {{0, bw}, {1, bx}, {2, y1}}, &an, sizeof an, 3, S1(M), S1(32));
    const size_t bad = bitdiff(rd<float>(y0, nc * ys), rd<float>(y1, nc * ys));
    report(kn + " " + std::to_string(K) + "x" + std::to_string(M), bad == 0, (double) bad, "bits");
}
static void test_nc_hc_up8(uint32_t has_inject, uint32_t nlo, int nc) {
    const uint32_t E = 2048, hc = 4;
    const uint32_t ts = 1024, xns = hc * E + 64, xs = E + 64, is = 16;
    const QType &q = QT[3];
    auto xn = fvec((size_t) nc * xns, -3, 3), inj = fvec(nc * is, 0, 2), t = fvec(nc * ts, -4, 4);
    std::vector<uint8_t> w = qrows(q, hc * E, nlo);
    const uint64_t rb = nlo / 32 * 34;
    id<MTLBuffer> bw = vbuf(w), bxn = vbuf(xn), bt = vbuf(t), x0 = zbuf(nc * xs * 4), inj0 = vbuf(inj), x1 = zbuf(nc * xs * 4),
                  inj1 = vbuf(inj);
    HcUpArgs ua{E, hc, nlo, has_inject, rb};
    for (int c = 0; c < nc; ++c)
        run("hc_up8_a4", {{0, bw}, {1, bt, (uint64_t) c * ts * 4}, {2, bxn, (uint64_t) c * xns * 4}, {3, x0, (uint64_t) c * xs * 4},
                          {4, inj0, (uint64_t) c * is * 4}}, &ua, sizeof ua, 5, S1(E / 16), S1(128));
    HcUpNArgs un{E, hc, nlo, has_inject, rb, ts, xns, xs, is};
    const std::string kn = "hc_up8_a4_c" + std::to_string(nc);
    run(kn.c_str(), {{0, bw}, {1, bt}, {2, bxn}, {3, x1}, {4, inj1}}, &un, sizeof un, 5, S1(E / 16), S1(128));
    const size_t bad = bitdiff(rd<float>(x0, nc * xs), rd<float>(x1, nc * xs)) + bitdiff(rd<float>(inj0, nc * is), rd<float>(inj1, nc * is));
    char name[80];
    snprintf(name, sizeof name, "%s nlo %u inject %u", kn.c_str(), nlo, has_inject);
    report(name, bad == 0, (double) bad, "bits");
}

// an MLX model's hc GEMVs, NC columns: gemv_r1_<a>_cN and hc_up8_<a>_cN against the one-column kernel on each column
static void test_nc_r1_aff(const QType &q, int K, int M, int nc) {
    const uint32_t xs = K + 32, ys = M + 4;
    std::vector<uint8_t> w = qrows(q, M, K);
    auto x = fvec((size_t) nc * xs, -2, 2);
    id<MTLBuffer> bw = vbuf(w), bx = vbuf(x), y0 = zbuf(nc * ys * 4), y1 = zbuf(nc * ys * 4);
    GemvArgs a{};
    a.K = K; a.M = M; a.row_bytes = arow(q, K);
    const std::string k1 = std::string("gemv_r1_") + q.name;
    for (int c = 0; c < nc; ++c)
        run(k1.c_str(), {{0, bw}, {1, bx, (uint64_t) c * xs * 4}, {2, y0, (uint64_t) c * ys * 4}}, &a, sizeof a, 3, S1(M), S1(32));
    GemvArgs an = a;
    an.x_bstride = xs; an.y_bstride = ys;
    const std::string kn = k1 + "_c" + std::to_string(nc);
    run(kn.c_str(), {{0, bw}, {1, bx}, {2, y1}}, &an, sizeof an, 3, S1(M), S1(32));
    const size_t bad = bitdiff(rd<float>(y0, nc * ys), rd<float>(y1, nc * ys));
    report(kn + " " + std::to_string(K) + "x" + std::to_string(M), bad == 0, (double) bad, "bits");
}
static void test_nc_hc_up8_aff(const QType &q, uint32_t has_inject, uint32_t nlo, int nc) {
    const uint32_t E = 2048, hc = 4;
    const uint32_t ts = 1024, xns = hc * E + 64, xs = E + 64, is = 16;
    auto xn = fvec((size_t) nc * xns, -3, 3), inj = fvec(nc * is, 0, 2), t = fvec(nc * ts, -4, 4);
    std::vector<uint8_t> w = qrows(q, hc * E, nlo);
    const uint64_t rb = arow(q, nlo);
    id<MTLBuffer> bw = vbuf(w), bxn = vbuf(xn), bt = vbuf(t), x0 = zbuf(nc * xs * 4), inj0 = vbuf(inj), x1 = zbuf(nc * xs * 4),
                  inj1 = vbuf(inj);
    HcUpArgs ua{E, hc, nlo, has_inject, rb};
    const std::string k1 = std::string("hc_up8_") + q.name;
    for (int c = 0; c < nc; ++c)
        run(k1.c_str(), {{0, bw}, {1, bt, (uint64_t) c * ts * 4}, {2, bxn, (uint64_t) c * xns * 4}, {3, x0, (uint64_t) c * xs * 4},
                         {4, inj0, (uint64_t) c * is * 4}}, &ua, sizeof ua, 5, S1(E / 16), S1(128));
    HcUpNArgs un{E, hc, nlo, has_inject, rb, ts, xns, xs, is};
    const std::string kn = k1 + "_c" + std::to_string(nc);
    run(kn.c_str(), {{0, bw}, {1, bt}, {2, bxn}, {3, x1}, {4, inj1}}, &un, sizeof un, 5, S1(E / 16), S1(128));
    const size_t bad = bitdiff(rd<float>(x0, nc * xs), rd<float>(x1, nc * xs)) + bitdiff(rd<float>(inj0, nc * is), rd<float>(inj1, nc * is));
    char name[80];
    snprintf(name, sizeof name, "%s nlo %u inject %u", kn.c_str(), nlo, has_inject);
    report(name, bad == 0, (double) bad, "bits");
}

// ---------------------------------------------------------------- G1: the T-column kernels against the one-token
// kernels a token at a time (bits: the same expressions, a token's column at its stride)
static id<MTLBuffer> tokbuf(uint32_t p0, uint32_t T, std::vector<uint32_t> st, uint32_t n = 0) {
    TokArgs t{};
    t.p0 = p0;
    t.T = T;
    t.n = n;
    for (size_t i = 0; i < st.size(); ++i) t.s[i] = st[i];
    return buf(&t, sizeof t);
}
static void test_t_small(int T) {
    const uint32_t E = 2048, hc = 4, k = 8, HE = hc * E;
    const std::string sfx = " T" + std::to_string(T);
    {   // embed_iq4nl_t: R at stride cs, tokens hist[p0 + tok]
        const QType &q = QT[4];
        const int V = 50, p0 = 2;
        std::vector<uint8_t> w = qrows(q, V, E);
        std::vector<int> hist(p0 + T);
        for (auto &v : hist) v = (int) (rnd() % V);
        const uint32_t cs = HE + 64;
        id<MTLBuffer> bw = vbuf(w), bh = vbuf(hist), b1 = zbuf((size_t) T * cs * 4), b2 = zbuf((size_t) T * cs * 4);
        EmbedArgs a{0, E, hc, 0, (uint64_t) E / 32 * 18};
        for (int t = 0; t < T; ++t) {
            a.p = p0 + t;
            run("embed_iq4nl", {{0, bw}, {1, bh}, {2, b1, (uint64_t) t * cs * 4}}, &a, sizeof a, 3, S1(E / 256), S1(256));
        }
        run("embed_iq4nl_t", {{0, bw}, {1, bh}, {2, b2}, {20, tokbuf(p0, T, {cs})}}, &a, sizeof a, 3, S1(E / 256, T), S1(256));
        const size_t bad = bitdiff(rd<float>(b1, (size_t) T * cs), rd<float>(b2, (size_t) T * cs));
        report("embed_iq4nl_t" + sfx, bad == 0, (double) bad, "bits");
    }
    {   // hc_lo_t, hc_combine_t
        const uint32_t nlo = 300, ct = 320, cl = 384, ci = 64, cu = HE + 32, cx = E + 64;
        auto t_ = fvec((size_t) T * ct, -4, 4), u = fvec((size_t) T * cu, -3, 3), xn = fvec((size_t) T * cu);
        id<MTLBuffer> bt = vbuf(t_), bu = vbuf(u), bxn = vbuf(xn);
        id<MTLBuffer> l1 = zbuf((size_t) T * cl * 4), l2 = zbuf((size_t) T * cl * 4), i1 = zbuf((size_t) T * ci * 4),
                      i2 = zbuf((size_t) T * ci * 4), x1 = zbuf((size_t) T * cx * 4), x2 = zbuf((size_t) T * cx * 4);
        HcArgs a{E, hc, nlo, 1};
        for (int t = 0; t < T; ++t) {
            run("hc_lo", {{0, bt, (uint64_t) t * ct * 4}, {1, l1, (uint64_t) t * cl * 4}, {2, i1, (uint64_t) t * ci * 4}},
                &a, sizeof a, 3, S1((nlo + 255) / 256), S1(256));
            run("hc_combine", {{0, bu, (uint64_t) t * cu * 4}, {1, bxn, (uint64_t) t * cu * 4}, {2, x1, (uint64_t) t * cx * 4}},
                &a, sizeof a, 3, S1(E / 256), S1(256));
        }
        run("hc_lo_t", {{0, bt}, {1, l2}, {2, i2}, {20, tokbuf(0, T, {ct, cl, ci})}}, &a, sizeof a, 3,
            S1((nlo + 255) / 256, T), S1(256));
        run("hc_combine_t", {{0, bu}, {1, bxn}, {2, x2}, {20, tokbuf(0, T, {cu, cu, cx})}}, &a, sizeof a, 3, S1(E / 256, T), S1(256));
        size_t bad = bitdiff(rd<float>(l1, (size_t) T * cl), rd<float>(l2, (size_t) T * cl)) +
                     bitdiff(rd<float>(i1, (size_t) T * ci), rd<float>(i2, (size_t) T * ci));
        report("hc_lo_t" + sfx, bad == 0, (double) bad, "bits");
        bad = bitdiff(rd<float>(x1, (size_t) T * cx), rd<float>(x2, (size_t) T * cx));
        report("hc_combine_t" + sfx, bad == 0, (double) bad, "bits");
    }
    {   // swiglu_t (n elements at an offset), moe_combine_t
        const uint32_t n = 9 * 512 + 77, cg = n + 64, off = 128;
        auto g = fvec((size_t) T * cg, -6, 6), u = fvec((size_t) T * cg);
        id<MTLBuffer> bg = vbuf(g), bu = vbuf(u), o1 = zbuf((size_t) T * cg * 4), o2 = zbuf((size_t) T * cg * 4);
        const uint32_t nn = n - off;
        for (int t = 0; t < T; ++t) {
            const uint64_t o = ((uint64_t) t * cg + off) * 4;
            run("swiglu", {{0, bg, o}, {1, bu, o}, {2, o1, o}}, &nn, 4, 3, S1((nn + 255) / 256), S1(256));
        }
        run("swiglu_t", {{0, bg, off * 4}, {1, bu, off * 4}, {2, o2, off * 4}, {20, tokbuf(0, T, {cg, cg, cg}, nn)}},
            nullptr, 0, 0, S1((nn + 255) / 256, T), S1(256));
        size_t bad = bitdiff(rd<float>(o1, (size_t) T * cg), rd<float>(o2, (size_t) T * cg));
        report("swiglu_t" + sfx, bad == 0, (double) bad, "bits");

        const uint32_t cd = (k + 1) * E + 64, cw = 64, cR = HE + 64;
        auto d = fvec((size_t) T * cd), wt = fvec((size_t) T * cw, 0, 1), sgr = fvec((size_t) T * cw, -2, 2),
             R = fvec((size_t) T * cR), inj = fvec((size_t) T * cw, 0, 2);
        id<MTLBuffer> bd = vbuf(d), bwt = vbuf(wt), bsg = vbuf(sgr), binj = vbuf(inj), R1 = vbuf(R), R2 = vbuf(R);
        CombineArgs a{E, hc, k, 0};
        for (int t = 0; t < T; ++t)
            run("moe_combine", {{0, bd, (uint64_t) t * cd * 4}, {1, bwt, (uint64_t) t * cw * 4}, {2, bsg, (uint64_t) t * cw * 4},
                                {3, R1, (uint64_t) t * cR * 4}, {4, binj, (uint64_t) t * cw * 4}}, &a, sizeof a, 5, S1(E / 256), S1(256));
        run("moe_combine_t", {{0, bd}, {1, bwt}, {2, bsg}, {3, R2}, {4, binj}, {20, tokbuf(0, T, {cd, cw, cw, cR, cw})}},
            &a, sizeof a, 5, S1(E / 256, T), S1(256));
        bad = bitdiff(rd<float>(R1, (size_t) T * cR), rd<float>(R2, (size_t) T * cR));
        report("moe_combine_t" + sfx, bad == 0, (double) bad, "bits");
    }
    for (uint32_t pend : {0u, 1u, 2u}) {   // hc_pre2_t
        const uint32_t cR = HE + 64, cy = (k + 1) * E + 64, cw = 64;
        auto R = fvec((size_t) T * cR, -3, 3), nw = fvec(HE, 0.5f, 1.5f), y = fvec((size_t) T * cy),
             wt = fvec((size_t) T * cw, 0, 1), sgr = fvec((size_t) T * cw, -2, 2), inj = fvec((size_t) T * cw, 0, 2);
        id<MTLBuffer> bnw = vbuf(nw), by = vbuf(y), bwt = vbuf(wt), bsg = vbuf(sgr), binj = vbuf(inj);
        id<MTLBuffer> R1 = vbuf(R), R2 = vbuf(R), x1 = zbuf((size_t) T * cR * 4), x2 = zbuf((size_t) T * cR * 4);
        HcPreArgs pa{E, hc, pend, k, 1e-6f, 0, 0, 0};
        for (int t = 0; t < T; ++t)
            run("hc_pre2", {{0, R1, (uint64_t) t * cR * 4}, {1, bnw}, {2, x1, (uint64_t) t * cR * 4}, {3, by, (uint64_t) t * cy * 4},
                            {4, binj, (uint64_t) t * cw * 4}, {5, bwt, (uint64_t) t * cw * 4}, {6, bsg, (uint64_t) t * cw * 4}},
                &pa, sizeof pa, 7, S1(hc), S1(1024));
        run("hc_pre2_t", {{0, R2}, {1, bnw}, {2, x2}, {3, by}, {4, binj}, {5, bwt}, {6, bsg},
                          {20, tokbuf(0, T, {cR, cR, cy, cw, cw, cw})}}, &pa, sizeof pa, 7, S1(hc, T), S1(1024));
        const size_t bad = bitdiff(rd<float>(R1, (size_t) T * cR), rd<float>(R2, (size_t) T * cR)) +
                           bitdiff(rd<float>(x1, (size_t) T * cR), rd<float>(x2, (size_t) T * cR));
        report("hc_pre2_t pend " + std::to_string(pend) + sfx, bad == 0, (double) bad, "bits");
    }
    {   // moe_topk4_t
        const uint32_t n = 256, cl = 320, ci = 64;
        auto lg = fvec((size_t) T * cl, -4, 4);
        for (auto &v : lg) v = std::round(v * 2) / 2;   // ties
        id<MTLBuffer> bl = vbuf(lg), i1 = zbuf((size_t) T * ci * 4), i2 = zbuf((size_t) T * ci * 4),
                      w1 = zbuf((size_t) T * ci * 4), w2 = zbuf((size_t) T * ci * 4);
        TopkArgs a{n, k, 1, 0};
        for (int t = 0; t < T; ++t)
            run("moe_topk4", {{0, bl, (uint64_t) t * cl * 4}, {1, i1, (uint64_t) t * ci * 4}, {2, w1, (uint64_t) t * ci * 4}},
                &a, sizeof a, 3, S1(1), S1(1024));
        run("moe_topk4_t", {{0, bl}, {1, i2}, {2, w2}, {20, tokbuf(0, T, {cl, ci, ci})}}, &a, sizeof a, 3, S1(1, T), S1(1024));
        const size_t bad = bitdiff(rd<int>(i1, (size_t) T * ci), rd<int>(i2, (size_t) T * ci)) +
                           bitdiff(rd<float>(w1, (size_t) T * ci), rd<float>(w2, (size_t) T * ci));
        report("moe_topk4_t" + sfx, bad == 0, (double) bad, "bits");
    }
    {   // ple_gather_t
        const QType &q = QT[4];
        const uint32_t eos = 9, hpn = 8, ngram = 3, nh = hpn * (ngram - 1), p0 = 3, ce = nh * 128 + 64;
        PleGatherArgs a{};
        a.eos = eos; a.hpn = hpn; a.ngram = ngram; a.row_bytes = 128 / 32 * 18;
        for (int i = 0; i < 4; ++i) a.mult[i] = rnd() | 1;
        uint64_t off = 0;
        for (uint32_t i = 0; i < nh; ++i) { a.size[i] = 53 + 7 * i; a.off[i] = off; off += a.size[i]; }
        std::vector<uint8_t> tab = qrows(q, (int) off, 128);
        std::vector<int> hist(p0 + T);
        for (auto &v : hist) v = (int) (rnd() % 12);   // some eos
        id<MTLBuffer> bh = vbuf(hist), bt = vbuf(tab), e1 = zbuf((size_t) T * ce * 4), e2 = zbuf((size_t) T * ce * 4);
        for (int t = 0; t < T; ++t) {
            a.p = p0 + t;
            run("ple_gather", {{0, bh}, {1, bt}, {2, e1, (uint64_t) t * ce * 4}}, &a, sizeof a, 3, S1(nh), S1(128));
        }
        run("ple_gather_t", {{0, bh}, {1, bt}, {2, e2}, {20, tokbuf(p0, T, {ce})}}, &a, sizeof a, 3, S1(nh, T), S1(128));
        const size_t bad = bitdiff(rd<float>(e1, (size_t) T * ce), rd<float>(e2, (size_t) T * ce));
        report("ple_gather_t" + sfx, bad == 0, (double) bad, "bits");
    }
}

// ABYSS_PLE=host (docs/metal/SMALL_MAC.ja.md 手順 2): the host's ple_row against the GPU's over random histories
// with eos mixed in, and the staged gather (rows the host copied) against the table gather, bit for bit
static void test_ple_host() {
    const QType &q = QT[4];
    const uint32_t eos = 9, hpn = 8, ngram = 3, nh = hpn * (ngram - 1);
    PleGatherArgs a{};
    a.eos = eos; a.hpn = hpn; a.ngram = ngram; a.row_bytes = 128 / 32 * 18;
    for (int i = 0; i < 4; ++i) a.mult[i] = rnd() | 1;
    uint64_t off = 0;
    for (uint32_t i = 0; i < nh; ++i) { a.size[i] = 1000003 + 7919 * i; a.off[i] = off; off += a.size[i]; }
    abyss::host::PleHash h;
    h.eos = eos; h.hpn = hpn; h.ngram = ngram;
    for (int i = 0; i < 4; ++i) h.mult[i] = a.mult[i];
    for (uint32_t i = 0; i < nh; ++i) { h.size[i] = a.size[i]; h.off[i] = a.off[i]; }
    {   // ple_row: 10k cases
        const int L = 4096, N = 10000;
        std::vector<int> hist(L), ps(N);
        std::vector<uint32_t> hs(N);
        for (auto &v : hist) v = (rnd() % 16 == 0) ? (int) eos : (int) (rnd() % 248320);
        for (int i = 0; i < N; ++i) { ps[i] = (int) (rnd() % L); hs[i] = (uint32_t) (rnd() % nh); }
        for (int i = 0; i < 8; ++i) ps[i] = i % 3;   // the start
        id<MTLBuffer> br = zbuf((size_t) N * 8);
        const uint32_t n = N;
        id<MTLBuffer> bn = buf(&n, 4);
        run("ple_rows", {{0, vbuf(hist)}, {1, vbuf(ps)}, {2, vbuf(hs)}, {4, br}, {5, bn}}, &a, sizeof a, 3,
            S1((N + 255) / 256), S1(256));
        auto g = rd<uint64_t>(br, N);
        size_t bad = 0;
        for (int i = 0; i < N; ++i) bad += g[i] != abyss::host::ple_row(hist.data(), h, ps[i], hs[i]);
        report("ple_row host == gpu (10k)", bad == 0, (double) bad, "diff");
    }
    {   // staged vs table gather (one position; T positions through a ring that wraps)
        for (auto &s : a.size) s = 0;
        off = 0;
        for (uint32_t i = 0; i < nh; ++i) { a.size[i] = 53 + 7 * i; a.off[i] = off; off += a.size[i]; h.size[i] = a.size[i]; h.off[i] = off - a.size[i]; }
        std::vector<uint8_t> tab = qrows(q, (int) off, 128);
        const uint32_t p0 = 5, T = 7, ring = 4, ce = nh * 128 + 64;
        std::vector<int> hist(p0 + T);
        for (auto &v : hist) v = (int) (rnd() % 12);   // some eos
        id<MTLBuffer> bh = vbuf(hist), bt = vbuf(tab), st = zbuf((size_t) ring * nh * a.row_bytes);
        size_t bad = 0;
        for (uint32_t p = 0; p < p0 + T; ++p) {
            a.p = p;
            abyss::host::ple_stage(hist.data(), h, tab.data(), a.row_bytes, (int) p, 1, (uint8_t *) st.contents, ring);
            id<MTLBuffer> e1 = zbuf(nh * 128 * 4), e2 = zbuf(nh * 128 * 4);
            run("ple_gather", {{0, bh}, {1, bt}, {2, e1}}, &a, sizeof a, 3, S1(nh), S1(128));
            PleStagedArgs sa{p % ring, ring, nh, 0, a.row_bytes};
            run("ple_gather_staged", {{1, st}, {2, e2}}, &sa, sizeof sa, 3, S1(nh), S1(128));
            bad += bitdiff(rd<float>(e1, nh * 128), rd<float>(e2, nh * 128));
        }
        report("ple_gather_staged", bad == 0, (double) bad, "bits");
        // T > ring would overwrite within one dispatch: stage T positions in a ring of T + 3 starting mid-ring
        const uint32_t ring2 = T + 3;
        id<MTLBuffer> st2 = zbuf((size_t) ring2 * nh * a.row_bytes), e1 = zbuf((size_t) T * ce * 4), e2 = zbuf((size_t) T * ce * 4);
        abyss::host::ple_stage(hist.data(), h, tab.data(), a.row_bytes, (int) p0, (int) T, (uint8_t *) st2.contents, ring2);
        run("ple_gather_t", {{0, bh}, {1, bt}, {2, e1}, {20, tokbuf(p0, T, {ce})}}, &a, sizeof a, 3, S1(nh, T), S1(128));
        PleStagedArgs sa{p0 % ring2, ring2, nh, 0, a.row_bytes};
        run("ple_gather_staged_t", {{1, st2}, {2, e2}, {20, tokbuf(p0, T, {ce})}}, &sa, sizeof sa, 3, S1(nh, T), S1(128));
        const size_t bad2 = bitdiff(rd<float>(e1, (size_t) T * ce), rd<float>(e2, (size_t) T * ce));
        report("ple_gather_staged_t (wrap)", bad2 == 0, (double) bad2, "bits");
    }
}

// attn_prep_t + pool_ub against attn_prep a position at a time over [p0, p0 + T) (the pooled rows of the blocks
// that close there, a block that began before p0 included)
static void test_attn_prep_t(int p0, int T) {
    const uint32_t H = 4, KV = 2, D = 256, IH = 2, ID = 128, n_rot = 64, G = 4, ctx = 64;
    const uint32_t cq = 2 * H * D + 64, ck = KV * D + 64, cr = H * D + 64, ci = IH * ID + 64, cik = ID + 64;
    auto qg = fvec((size_t) T * cq), kraw = fvec((size_t) T * ck), vraw = fvec((size_t) T * ck), qn = fvec(D, .5f, 1.5f),
         kn = fvec(D, .5f, 1.5f), iqraw = fvec((size_t) T * ci), ikraw = fvec((size_t) T * cik), iqn = fvec(ID, .5f, 1.5f),
         ikn = fvec(ID, .5f, 1.5f), ikc = fvec((size_t) ctx * ID);
    auto rope = rope_table(ctx, n_rot);
    id<MTLBuffer> bqg = vbuf(qg), bkr = vbuf(kraw), bvr = vbuf(vraw), bqn = vbuf(qn), bkn = vbuf(kn), brope = vbuf(rope),
                  biq = vbuf(iqraw), bik = vbuf(ikraw), biqn = vbuf(iqn), bikn = vbuf(ikn);
    id<MTLBuffer> qr[2], Kc[2], Vc[2], iqr[2], ikcb[2], pool[2];
    for (int v = 0; v < 2; ++v) {
        qr[v] = zbuf((size_t) T * cr * 4);
        Kc[v] = zbuf((size_t) ctx * KV * D * 2);
        Vc[v] = zbuf((size_t) ctx * KV * D * 2);
        iqr[v] = zbuf((size_t) T * ci * 4);
        ikcb[v] = vbuf(ikc);
        pool[v] = zbuf((size_t) ctx / G * ID * 4);
    }
    AttnPrepArgs a{0, H, KV, D, IH, ID, n_rot, G, 1e-6f, 0, 0, 0};
    for (int t = 0; t < T; ++t) {
        a.p = p0 + t;
        run("attn_prep", {{0, bqg, (uint64_t) t * cq * 4}, {1, bkr, (uint64_t) t * ck * 4}, {2, bvr, (uint64_t) t * ck * 4},
                          {3, bqn}, {4, bkn}, {5, brope}, {6, qr[0], (uint64_t) t * cr * 4}, {7, Kc[0]}, {8, Vc[0]},
                          {9, biq, (uint64_t) t * ci * 4}, {10, bik, (uint64_t) t * cik * 4}, {11, biqn}, {12, bikn},
                          {13, iqr[0], (uint64_t) t * ci * 4}, {14, ikcb[0]}, {15, pool[0]}},
            &a, sizeof a, 16, S1(H + KV + IH + 1), S1(D));
    }
    a.p = p0;
    id<MTLBuffer> tb = tokbuf(p0, T, {cq, ck, ck, cr, ci, cik, ci});
    run("attn_prep_t", {{0, bqg}, {1, bkr}, {2, bvr}, {3, bqn}, {4, bkn}, {5, brope}, {6, qr[1]}, {7, Kc[1]}, {8, Vc[1]},
                        {9, biq}, {10, bik}, {11, biqn}, {12, bikn}, {13, iqr[1]}, {14, ikcb[1]}, {15, pool[1]}, {20, tb}},
        &a, sizeof a, 16, S1(H + KV + IH + 1, T), S1(D));
    const int b_lo = p0 / G, b_hi = (p0 + T) / G;
    if (b_hi > b_lo)
        run("pool_ub", {{5, brope}, {12, bikn}, {14, ikcb[1]}, {15, pool[1]}, {20, tb}}, &a, sizeof a, 16, S1(b_hi - b_lo), S1(D));
    size_t bad = bitdiff(rd<float>(qr[0], (size_t) T * cr), rd<float>(qr[1], (size_t) T * cr)) +
                 bitdiff(rd<f16>(Kc[0], (size_t) ctx * KV * D), rd<f16>(Kc[1], (size_t) ctx * KV * D)) +
                 bitdiff(rd<f16>(Vc[0], (size_t) ctx * KV * D), rd<f16>(Vc[1], (size_t) ctx * KV * D)) +
                 bitdiff(rd<float>(iqr[0], (size_t) T * ci), rd<float>(iqr[1], (size_t) T * ci)) +
                 bitdiff(rd<float>(ikcb[0], (size_t) ctx * ID), rd<float>(ikcb[1], (size_t) ctx * ID));
    report("attn_prep_t p0 " + std::to_string(p0) + " T" + std::to_string(T), bad == 0, (double) bad, "bits");
    bad = bitdiff(rd<float>(pool[0], (size_t) ctx / G * ID), rd<float>(pool[1], (size_t) ctx / G * ID));
    report("pool_ub p0 " + std::to_string(p0) + " T" + std::to_string(T), bad == 0, (double) bad, "bits");
}

// gdn_seq + gdn_conv_save against gdn_t4 a token at a time (ping-pong states), from position 0 or a random state;
// the T tokens' y, the last ssm state and the last conv state.  T even: gdn_seq's M_new and gdn_conv_save's end are
// the buffers they read (prev), as encode_ub binds them.
static void test_gdn_seq(int HK, int HV, int T, bool first) {
    const uint32_t S = 128, C = 2 * HK * S + HV * S, cq = C + HV * S + 64, cb = 64, cy = HV * S + 64;
    const size_t nS = (size_t) HV * S * S;
    auto w = fvec(C * 4), st = fvec(3 * C), ssm_a = fvec(HV, -2, -0.1f), dtb = fvec(HV), nrm = fvec(S, 0.5f, 1.5f),
         Sp = fvec(nS, -0.5f, 0.5f), qkvz = fvec((size_t) T * cq, -2, 2), ba = fvec((size_t) T * cb, -2, 2);
    id<MTLBuffer> bw = vbuf(w), bsa = vbuf(ssm_a), bdt = vbuf(dtb), bn = vbuf(nrm), bq = vbuf(qkvz), bba = vbuf(ba);
    id<MTLBuffer> Sa[2] = {vbuf(Sp), zbuf(nS * 4)}, ca[2] = {vbuf(st), zbuf(3 * C * 4)};
    id<MTLBuffer> y1 = zbuf((size_t) T * cy * 4), y2 = zbuf((size_t) T * cy * 4);
    for (int t = 0; t < T; ++t) {
        const int a0 = t & 1, a1 = a0 ^ 1;
        GdnArgs a{C, (uint32_t) HK, (uint32_t) HV, S, first && t == 0 ? 1u : 0u, 1e-6f, 0, 0};
        run("gdn_t4", {{0, bw}, {1, bq, (uint64_t) t * cq * 4}, {2, bba, (uint64_t) t * cb * 4}, {3, bsa}, {4, bdt}, {5, bn},
                       {6, Sa[a0]}, {7, Sa[a1]}, {8, y1, (uint64_t) t * cy * 4}, {10, ca[a0]}, {11, ca[a1]}},
            &a, sizeof a, 9, S1(HV), S1(S / 4 * 32));
    }
    const int last = T & 1;   // gdn_t4's last state
    id<MTLBuffer> Sb[2] = {vbuf(Sp), zbuf(nS * 4)}, cb2[2] = {vbuf(st), zbuf(3 * C * 4)};
    const int out = (T - 1) & 1 ? 1 : 0;   // encode_ub: prev = 0 here, cur = (T - 1) & 1
    GdnArgs a{C, (uint32_t) HK, (uint32_t) HV, S, first ? 1u : 0u, 1e-6f, 0, 0};
    id<MTLBuffer> tb = tokbuf(0, T, {cq, cb, cy});
    run("gdn_seq", {{0, bw}, {1, bq}, {2, bba}, {3, bsa}, {4, bdt}, {5, bn}, {6, Sb[0]}, {7, Sb[out]}, {8, y2}, {10, cb2[0]},
                    {20, tb}}, &a, sizeof a, 9, S1(HV), S1(S / 4 * 32));
    run("gdn_conv_save", {{1, bq}, {10, cb2[0]}, {11, cb2[out]}, {20, tb}}, &a, sizeof a, 9, S1((C + 255) / 256), S1(256));
    const std::string name = "gdn_seq HK " + std::to_string(HK) + " HV " + std::to_string(HV) + " T" + std::to_string(T) +
                             (first ? " first" : "");
    size_t bad = bitdiff(rd<float>(y1, (size_t) T * cy), rd<float>(y2, (size_t) T * cy));
    report(name + " y", bad == 0, (double) bad, "bits");
    bad = bitdiff(rd<float>(Sa[last], nS), rd<float>(Sb[out], nS));
    report(name + " state", bad == 0, (double) bad, "bits");
    bad = bitdiff(rd<float>(ca[last], 3 * C), rd<float>(cb2[out], 3 * C));
    report(name + " conv", bad == 0, (double) bad, "bits");
}

// the engine's NC self-check (Engine::nc_pass through gemv_n's): synthetic weights pass; ABYSS_NC_CHECK=fail: (nc_fail)
// turns the shape to its fallback; the answer is kept (a second ask does not check again)
static void test_nccheck(const QType &q, int K, int Mr, int nc) {
    std::vector<uint8_t> wv = qrows(q, Mr, K);
    WRef w;
    w.buf = vbuf(wv);
    w.row_bytes = (uint64_t) K / q.blk * q.bytes;
    w.nbytes = w.row_bytes * Mr;
    w.type = q.t;
    w.ne[0] = K;
    w.ne[1] = Mr;
    const std::string nm = std::string("nccheck ") + q.name + " " + std::to_string(K) + "x" + std::to_string(Mr) + " c" + std::to_string(nc);
    Engine a;
    const bool p1 = a.nc_check_gemv(M, w, nc), p2 = a.nc_check_gemv(M, w, nc);
    report(nm + " pass", p1 && p2 && a.ncc_pass_n == 1 && a.ncc_fail_n == 0, a.ncc_fail_n, "off");
    Engine b;
    b.nc_fail = "all";
    const bool f1 = b.nc_check_gemv(M, w, nc), f2 = b.nc_check_gemv(M, w, nc);
    report(nm + " fail:all", !f1 && !f2 && b.ncc_pass_n == 0 && b.ncc_fail_n == 1, b.ncc_pass_n, "ok");
    Engine c;
    c.nc_fail = std::string(q.name == std::string("q8_0") ? "q8_0_c" : "_c") + std::to_string(nc);   // a part of the name
    report(nm + " fail:part", !c.nc_check_gemv(M, w, nc) && c.ncc_fail_n == 1, c.ncc_pass_n, "ok");
}

int main(int argc, char **argv) {
    std::string err;
    if (!M.init(err)) { printf("FAIL %s\n", err.c_str()); return 1; }
    if (argc > 1 && !strcmp(argv[1], "--bench")) {
        for (int i = 2; i < argc; ++i) bench_output(argv[i], 50);
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-exp")) {
        bench_exp();
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-mm")) {
        bench_mm();
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-small")) {
        bench_small();
        return 0;
    }
    if (argc > 1 && !strcmp(argv[1], "--bench-attn")) {   // positions (n = cells so far, this token's included)
        for (int i = 2; i < argc; ++i) bench_attn(atoi(argv[i]));
        return 0;
    }
    const char *only = argc > 1 ? argv[1] : nullptr;
    auto want = [&](const char *g) { return !only || strstr(g, only); };

    if (want("memfit")) test_memfit();
    if (want("psowarm")) test_psowarm();
    if (want("nccheck")) {
        for (int nc : {2, 8}) {
            test_nccheck(QT[3], 2048, 1003, nc);   // Q8_0, a ragged M
            test_nccheck(QT[7], 768, 3, nc);       // Q6_K, M < rows a threadgroup
        }
    }
    if (want("gemv")) {
        for (const QType &q : QT) {
            test_gemv(q, 2048, 37, 1, {}, 0, 0);
            test_gemv(q, 512, 21, 5, {4, 0, 2}, 512, 24);   // stacked experts by id, strided x / y
        }
        test_gemv(QT[7], 2048, 1003, 1, {}, 0, 0);         // the output's type, a ragged M
        test_gemv(QT[7], 768, 3, 1, {}, 0, 0);              // an odd super-block count, M < rows a threadgroup
        test_gemv(QT[3], 2048, 1003, 1, {}, 0, 0);
        test_gemv(QT[3], 4096, 64, 1, {}, 0, 0);
    }
    if (want("dq")) {
        for (int i = 13; i <= 17; ++i) { test_dq(QT[i], 37, 2048); test_dq(QT[i], 5, 512); }
        if (const char *p = getenv("ABYSS_TEST_IQ_GGUF")) test_dq_real(p, 1000);
    }
    if (want("embed")) test_embed();
    if (want("rms")) test_rms();
    if (want("hc")) {
        test_hc();
        for (uint32_t pend : {0u, 1u, 2u}) test_hc_fused(pend, 1);
        test_hc_fused(2, 0);
    }
    if (want("gdn")) { test_gdn(true); test_gdn(false); }
    if (want("conv")) {
        for (bool f : {true, false}) test_conv_step(f, 2, 4);
        test_conv_step(false, 16, 32);   // the model's heads
        test_conv_step(false, 3, 3);
    }
    if (want("gdn_t"))
        for (int nc : {4, 8}) {
            test_gdn_t(nc, 16, 32, true);
            test_gdn_t(nc, 16, 32, false);
            test_gdn_t(nc, 2, 4, false);
            test_gdn_t(nc, 3, 3, false);
        }
    if (want("attn")) {
        test_attn_prep(6);
        test_attn_prep(7);
        test_attn_prep(0);
        test_qsa();
        test_attn_decode(5, false);
        test_attn_decode(1003, false);
        test_attn_decode(1003, true);
        test_attn_decode(4099, true);
        test_qsa_rank_list(37, 10, true);
        test_qsa_rank_list(1025, 512, false);
        test_qsa_rank_list(1025, 512, true);
        test_qsa_rank_list(8192, 512, true);
        test_qsa_rank_list(3000, 512, false);   // a run of 3 a thread in qsa_list
        test_qsa_rank_list(600, 0, true);       // qsa_select's ends: nothing kept, everything kept
        test_qsa_rank_list(600, 600, true);
        test_qsa_rank_list(600, 599, true);
        test_qsa_rank_list(20000, 512, true);
        test_qsa_rank_list(1000, 1200, true);   // budget > nblk
        test_qsa_rank_list(1000, 333, true);    // nblk < 1024, not a multiple of 32
        test_qsa_rank_list(45, 44, false);
        for (int nseg : {1, ATTN_NSEG}) {
            test_attn_split(1, false, 4, nseg);     // fewer cells than segments
            test_attn_split(5, false, 4, nseg);
            test_attn_split(1003, false, 4, nseg);
            test_attn_split(1003, true, 4, nseg);
            test_attn_split(4099, true, 16, nseg);
        }
        test_attn_split(4099, true, 16, 7);         // segments that do not divide the cells
    }
    if (want("gu")) {
        test_gu(QT[5], "gemv_gu_q4_k", 2048, 512, 6, {4, 0, 2, 5}, 512);
        test_gu(QT[6], "gemv_gu_q5_k", 2048, 512, 6, {4, 0, 2, 5}, 512);
        test_gu(QT[3], "gemv_gu_q8_0", 2048, 512, 1, {}, 0);
        test_gu(QT[3], "gemv_gu_q8_0", 2048, 37, 3, {2, 1}, 40);   // a ragged M, gaps between the rows written
        for (int i = 8; i <= 12; ++i) test_gu(QT[i], (std::string("gemv_gu_") + QT[i].name).c_str(), 2048, 37, 3, {2, 1}, 40);
        for (int i = 13; i <= 17; ++i) {
            test_gu(QT[i], (std::string("gemv_gu_") + QT[i].name).c_str(), 2048, 512, 6, {4, 0, 2, 5}, 512);
            test_gu(QT[i], (std::string("gemv_gu_") + QT[i].name).c_str(), 512, 37, 3, {2, 1}, 40);
        }
    }
    if (want("router")) {
        test_rg(QT[0], "gemv_rg_f32", 2048, 256);
        test_rg(QT[0], "gemv_rg_f32", 2048, 255);   // the gate row inside a simdgroup with a router row
        test_rg(QT[0], "gemv_rg_f32", 512, 37);
        test_rg(QT[3], "gemv_rg_q8_0", 2048, 128);
        test_rg(QT[1], "gemv_rg_f16", 1024, 64);
        for (int i = 8; i <= 12; ++i) test_rg(QT[i], (std::string("gemv_rg_") + QT[i].name).c_str(), 2048, 255);
    }
    if (want("moe")) { test_moe_topk(256, 8); test_moe_topk(128, 4); test_moe_misc(); }
    if (want("guq5w")) { test_guq5w(2048, 512, 12, {3, 0, 11, 7, 7, 1, 9, 4}, 512); test_guq5w(768, 37, 3, {2, 0}, 40); }
    if (want("q8w")) { test_q8w(260, 8192); test_q8w(256, 8192); test_q8w(37, 256); test_q8w(2048, 2048); }
    if (want("q5w")) { test_q5w(512, 2048, 12, {3, 0, 11, 7, 7, 1, 9, 4}); test_q5w(768, 37, 3, {2, 0}); test_q5w(256, 37, 3, {2, 0, 1}); test_q5w(512, 300, 4, {3, 3}); }
    if (want("hc_up8")) for (uint32_t inj : {0u, 1u}) for (uint32_t nlo : {256u, 128u}) test_hc_up8(inj, nlo);
    if (want("hc_aff")) {
        test_hc_aff(QT[10], 260, 8192, 1, 256);
        test_hc_aff(QT[10], 37, 256, 0, 128);
        test_hc_aff(QT[8], 260, 2048, 1, 256);
        test_hc_aff(QT[9], 100, 1024, 0, 256);
        test_hc_aff(QT[11], 260, 1024, 1, 256);
        test_hc_aff(QT[12], 64, 512, 0, 64);
    }
    if (want("topk4")) { test_topk4(256, 8, false); test_topk4(256, 8, true); test_topk4(128, 4, true); test_topk4(250, 8, false); }
    if (want("hc_pre2")) for (uint32_t pend : {0u, 1u, 2u}) test_hc_pre2(pend);
    if (want("ple")) {
        test_ple_gather(0, {5});
        test_ple_gather(1, {5, 6});
        test_ple_gather(4, {5, 9, 7, 8, 3});
        test_ple_gather(6, {5, 9, 7, 8, 3, 9, 2});
        test_ple_gather(12, {1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14});
        test_ple_mix(2);
        test_ple_mix(20);
        test_ple_host();
    }
    if (want("hazard")) test_hazards();
    if (want("argmax")) {
        test_argmax(248320, "plain", [](std::vector<float> &) {});
        test_argmax(248320, "tie (lower id)", [](std::vector<float> &x) { x[200001] = x[77777] = x[5000] = 50.f; });
        test_argmax(248320, "NaN", [](std::vector<float> &x) { x[3] = NAN; x[100] = NAN; x[9999] = 40.f; });
        test_argmax(5000, "all -inf", [](std::vector<float> &x) { for (auto &v : x) v = -INFINITY; });
        test_argmax(4097, "one past a chunk", [](std::vector<float> &x) { x[4096] = 99.f; });
    }
    if (want("union")) {
        for (int nc : {2, 3, 4, 8}) {
            const int ne = nc == 8 ? 40 : 12;
            test_union(QT[5], 2048, 512, ne, nc, 8, true, "gemv_gu_q4_k", "gemv_gu_un_q4_k");
            test_union(QT[6], 2048, 512, ne, nc, 8, true, "gemv_gu_q5_k", "gemv_gu_un_q5_k");
            test_union(QT[6], 2048, 512, ne, nc, 8, true, "gemv_guq5w_r2s4", "gemv_gu_un_q5w");
            test_union(QT[3], 2048, 37, ne, nc, 8, true, "gemv_gu_q8_0", "gemv_gu_un_q8_0");
            test_union(QT[6], 512, 2048, ne, nc, 8, false, "gemv_q5w_r2s4", "gemv_un_q5w");
            test_union(QT[6], 512, 2048, ne, nc, 8, false, "gemv_q5_k", "gemv_un_q5_k");
            test_union(QT[7], 512, 2048, ne, nc, 8, false, "gemv_q6_k", "gemv_un_q6_k");
            test_union(QT[7], 768, 37, ne, nc, 8, false, "gemv_q6_k", "gemv_un_q6_k");
            test_union(QT[5], 512, 2048, ne, nc, 8, false, "gemv_q4_k", "gemv_un_q4_k");
            test_union(QT[3], 512, 300, ne, nc, 8, false, "gemv_q8_0", "gemv_un_q8_0");
        }
        test_union(QT[7], 512, 64, 256, 8, 8, false, "gemv_q6_k", "gemv_un_q6_k");   // 256 experts, little overlap
        test_union(QT[6], 512, 64, 9, 4, 8, false, "gemv_q5w_r2s4", "gemv_un_q5w");    // nearly all shared
    }
    if (want("ncol")) {
        for (int nc : {2, 3, 4, 8}) {
            test_nc_gemv(QT[3], 2048, 1003, nc);    // Q8_0, a ragged M
            test_nc_gemv(QT[3], 4096, 64, nc);
            test_nc_gemv(QT[2], 2048, 128, nc);     // BF16 (the indexer's)
            test_nc_gemv(QT[0], 512, 37, nc);
            test_nc_gemv(QT[7], 2048, 1003, nc);    // Q6_K (the output's type)
            test_nc_gemv(QT[7], 768, 3, nc);
            test_nc_rg(QT[0], 2048, 256, nc);
            test_nc_rg(QT[0], 2048, 255, nc);
            test_nc_gu(QT[3], 2048, 512, nc);
            test_nc_gu(QT[3], 2048, 37, nc);
            test_nc_gu(QT[5], 2048, 512, nc);       // Q4_K
            test_nc_gu(QT[6], 2048, 512, nc);       // Q5_K
            test_nc_gu(QT[5], 2048, 37, nc);
            test_nc_q8w1(8192, 260, nc);
            test_nc_q8w1(256, 37, nc);
            for (uint32_t inj : {0u, 1u}) test_nc_hc_up8(inj, 256, nc);
            test_nc_hc_up8(1, 128, nc);
            for (int qi = 8; qi <= 12; ++qi) {      // the MLX affine types (Ld<DqA>)
                const QType &q = QT[qi];
                test_nc_gemv(q, 2048, 1003, nc);
                test_nc_gemv(q, 512, 37, nc);
                test_nc_rg(q, 2048, 255, nc);
                test_nc_gu(q, 2048, 512, nc);
                test_nc_gu(q, 512, 37, nc);
                test_nc_r1_aff(q, 8192, 260, nc);
                test_nc_r1_aff(q, 256, 37, nc);
                for (uint32_t inj : {0u, 1u}) test_nc_hc_up8_aff(q, inj, 256, nc);
                test_nc_hc_up8_aff(q, 1, 128, nc);
            }
        }
    }
    if (want("mm")) {
        for (bool xf : {false, true}) {
            for (int T : {1, 31, 32, 33, 511}) test_mm(QT[3], 2048, 1003, T, xf);   // Q8_0, a ragged M
            test_mm(QT[3], 256, 260, 77, xf);                                       // the hc inject's 260 rows
            test_mm(QT[5], 2048, 512, 33, xf);                                      // Q4_K
            test_mm(QT[6], 2048, 512, 33, xf);                                      // Q5_K (Q5W)
            test_mm(QT[7], 512, 2048, 33, xf);                                      // Q6_K
            test_mm(QT[7], 768, 37, 5, xf);
            test_mm(QT[2], 2048, 128, 64, xf);                                      // BF16
            test_mm(QT[1], 512, 96, 40, xf);                                        // F16
            test_mm(QT[0], 2048, 256, 33, xf);                                      // F32 (the router's)
            test_mm(QT[8], 2048, 512, 33, xf);                                      // MLX a4g64
            test_mm(QT[9], 2048, 260, 33, xf);                                      // a6g64
            test_mm(QT[10], 2048, 1003, 33, xf);                                    // a8g64, a ragged M
            test_mm(QT[11], 512, 2048, 5, xf);                                      // a8g128
            test_mm(QT[12], 256, 96, 40, xf);                                       // a4g32
            for (int i = 13; i <= 17; ++i) {                                        // the IQ types (steps 4, 5)
                test_mm(QT[i], 2048, 512, 33, xf);
                test_mm(QT[i], 512, 70, 5, xf);
            }
        }
    }
    if (want("g2")) {
        for (bool xf : {false, true}) {
            test_mm_id(QT[5], 256, 96, 1, 8, 256, false, xf);      // Q4_K, one token
            test_mm_id(QT[5], 512, 128, 77, 8, 32, false, xf);     // experts with more than 32 rows
            test_mm_id(QT[6], 512, 70, 40, 8, 256, false, xf);     // Q5_K, a ragged M
            test_mm_id(QT[7], 256, 128, 33, 8, 64, true, xf);      // Q6_K, x a slot (down)
            test_mm_id(QT[3], 256, 64, 129, 4, 16, true, xf);      // Q8_0, k 4
            test_mm_id(QT[8], 512, 128, 77, 8, 32, false, xf);     // MLX a4g64 (the experts' gate / up)
            test_mm_id(QT[8], 512, 70, 33, 8, 256, true, xf);      // a4g64 x a slot (down), a ragged M
            test_mm_id(QT[11], 256, 64, 40, 8, 64, false, xf);     // a8g128
            test_mm_id(QT[9], 256, 96, 1, 8, 256, false, xf);      // a6g64, one token
            for (int i = 13; i <= 17; ++i) {                       // the IQ types: gate / up, down (steps 4, 5)
                test_mm_id(QT[i], 512, 128, 77, 8, 32, false, xf);
                test_mm_id(QT[i], 256, 70, 33, 8, 64, true, xf);
            }
        }
        test_mm_id(QT[5], 2048, 512, 512, 8, 256, false, false);   // the model's gate / up shape
        test_mm_id(QT[7], 512, 2048, 300, 8, 256, true, false);    // and down's
        test_mm_id(QT[13], 2048, 512, 512, 8, 256, false, false);  // IQ2_XXS at the model's gate / up shape
        test_mm_id(QT[14], 512, 2048, 300, 8, 256, true, false);   // IQ2_XS at down's
        test_mm_id(QT[17], 512, 2048, 300, 8, 256, true, false);   // IQ3_S at down's (UD-IQ2_M's experts' down)
    }
    if (want("g1")) {
        for (int T : {1, 5, 33}) test_t_small(T);
        for (auto [p0, T] : {std::make_pair(0, 1), std::make_pair(0, 9), std::make_pair(2, 13), std::make_pair(5, 3),
                             std::make_pair(6, 1), std::make_pair(7, 40)})
            test_attn_prep_t(p0, T);
        for (bool first : {true, false})
            for (int T : {1, 2, 3, 8}) test_gdn_seq(2, 4, T, first);
        test_gdn_seq(16, 32, 5, false);
    }
    printf("%s: %d passed, %d failed\n", n_fail ? "FAIL" : "OK", n_pass, n_fail);
    return n_fail != 0;
}
