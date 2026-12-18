// The Decode expert helper (src/core/glm_expert_helper.hpp, STRATA_GLM_EXPERT_HELPER) without a model: synthetic
// DeepSeek V4.1-shaped experts, the helper's answers against the same kernels run on the model's GPU.
//
//   build-hip/hip_expert_helper                 two visible GPUs: the model's GPU 0, the helper GPU 1
//                                               one visible GPU: the helper on GPU 0 itself (the code path only)
//   build-hip/hip_expert_helper --helper 2      another helper card;  --primary N another model card
//   build-hip/hip_expert_helper --bench         also times a route's round trip (8 experts) on both cards
//   --shape 4096x2048   --pair 16,16 (gate/up type, down type; repeatable)
//
// Two cards of one architecture must agree bit for bit (the same code object, the same order of sums); two
// architectures are compared with a tolerance.  Exit code 0: every check passed.
#include "../../src/core/glm_expert_helper.hpp"
#include <hip/hip_fp16.h>
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#include <bit>
#include <cmath>
#include <random>
#include <thread>
#include <utility>

namespace gf = strata::kernels::glmf;
using strata::core::GlmExpertHelper;

namespace {
int EMB = 5120, FF = 2304;
constexpr int L = 2, NE = 24, SLOTS = 18;   // layers, experts a layer, helper slots a layer
int failures = 0;

void must(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
void expect(bool ok, const char* what) {
    std::printf("%-58s %s\n", what, ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}
int block_bytes(int t) {
    switch (t) {
        case 10: return sizeof(block_q2_K);
        case 16: return sizeof(block_iq2_xxs);
        case 17: return sizeof(block_iq2_xs);
        case 18: return sizeof(block_iq3_xxs);
        case 19: return sizeof(block_iq1_s);
        case 22: return sizeof(block_iq2_s);
        default: std::fprintf(stderr, "--pair: types 10, 16, 17, 18, 19, 22\n"); std::exit(2);
    }
}
uint16_t half_bits(float f) { return std::bit_cast<uint16_t>(__float2half(f)); }
// (tests/hip/expert_kernel_bench.cpp's: finite signed scales, every other bit a valid grid / sign index)
void weights(uint8_t* dst, size_t bytes, int t, std::mt19937& rng) {
    const int bs = block_bytes(t);
    for (size_t i = 0; i < bytes; i += bs) {
        for (int j = 0; j < bs; ++j) dst[i + j] = rng() & 255;
        const float magnitude = (1 + (rng() % 1024)) / 65536.f;
        const uint16_t d = half_bits((rng() & 1) ? magnitude : -magnitude);
        std::memcpy(dst + i + (t == 10 ? bs - 4 : 0), &d, 2);
        if (t == 10) {
            const uint16_t m = half_bits((1 + (rng() % 1024)) / 65536.f);
            std::memcpy(dst + i + bs - 2, &m, 2);
        }
    }
}
std::string arch_of(int dev) {
    cudaDeviceProp p{};
    must(cudaGetDeviceProperties(&p, dev), "device properties");
    std::string a = p.gcnArchName;
    if (const size_t c = a.find(':'); c != std::string::npos) a.resize(c);
    return std::string(p.name) + " (" + a + ")";
}
std::string base_arch(int dev) {
    const std::string s = arch_of(dev);
    return s.substr(s.rfind('('));
}

// the reference: the same three kernels on the model's GPU, the experts in a pool of its own
struct Reference {
    int dev;
    cudaStream_t s = nullptr;
    uint8_t* pool = nullptr;
    float *x = nullptr, *out = nullptr;
    void *xq = nullptr, *hq = nullptr;
    gf::MoeDev md;
    size_t blob;
    Reference(int d, const std::vector<std::vector<uint8_t>>& host, size_t blob_bytes) : dev(d), blob(blob_bytes) {
        must(cudaSetDevice(dev), "select the model's GPU");
        must(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        must(cudaMalloc((void**) &pool, host.size() * blob), "reference pool");
        must(cudaMalloc((void**) &x, (size_t) EMB * 4), "x");
        must(cudaMalloc((void**) &out, (size_t) EMB * 4), "out");
        must(cudaMalloc(&xq, (size_t) EMB / 32 * 36), "xq");
        must(cudaMalloc(&hq, (size_t) gf::kMaxK * FF / 32 * 36), "hq");
        must(cudaMalloc((void**) &md.plan_ptr, gf::kMaxK * 8), "plan");
        must(cudaMalloc((void**) &md.plan_w, gf::kMaxK * 4), "weights");
        must(cudaMalloc((void**) &md.cpu_flag, 4), "flag");
        must(cudaMalloc((void**) &md.cpu_part, (size_t) EMB * 4), "part");
        must(cudaMemset(md.cpu_flag, 0, 4), "flag");
        for (size_t k = 0; k < host.size(); ++k)
            must(cudaMemcpy(pool + k * blob, host[k].data(), blob, cudaMemcpyHostToDevice), "reference upload");
    }
    std::vector<float> run(int il, int ne, const int* ids, const float* w, const float* xh, int gu, int dn,
                           size_t down_off, float limit) {
        must(cudaSetDevice(dev), "select the model's GPU");
        unsigned long long ptr[gf::kMaxK];
        for (int i = 0; i < ne; ++i) ptr[i] = (unsigned long long) (pool + ((size_t) il * NE + ids[i]) * blob);
        must(cudaMemcpy(x, xh, (size_t) EMB * 4, cudaMemcpyHostToDevice), "x");
        must(cudaMemcpy(md.plan_ptr, ptr, (size_t) ne * 8, cudaMemcpyHostToDevice), "plan");
        must(cudaMemcpy(md.plan_w, w, (size_t) ne * 4, cudaMemcpyHostToDevice), "weights");
        gf::quantize_q8_1(x, xq, EMB, s);
        gf::moe_gate_up(gu, md, ne, EMB, FF, limit, xq, hq, nullptr, 0, nullptr, 0, nullptr, s);
        gf::moe_down(dn, md, ne, EMB, FF, down_off, hq, nullptr, out, s);
        must(cudaStreamSynchronize(s), "reference kernels");
        std::vector<float> r((size_t) EMB);
        must(cudaMemcpy(r.data(), out, (size_t) EMB * 4, cudaMemcpyDeviceToHost), "reference answer");
        return r;
    }
    ~Reference() {
        cudaSetDevice(dev);
        for (void* p : {(void*) pool, (void*) x, (void*) out, xq, hq, (void*) md.plan_ptr, (void*) md.plan_w,
                        (void*) md.cpu_flag, (void*) md.cpu_part}) cudaFree(p);
        cudaStreamDestroy(s);
    }
};

bool same(const std::vector<float>& a, const float* b, const std::vector<float>& base, bool exact, double* worst) {
    double num = 0, den = 0;
    bool bits = true, finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        const float want = a[i] + base[i];   // (finish adds the helper's part to what the CPU lane wrote)
        finite = finite && std::isfinite(b[i]);
        bits = bits && std::memcmp(&want, &b[i], 4) == 0;
        num += ((double) want - b[i]) * ((double) want - b[i]);
        den += (double) want * want;
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    *worst = std::max(*worst, rel);
    return finite && (exact ? bits : rel <= 1e-5);
}

bool run_pair(int primary, int helper, int gu, int dn, bool bench) {
    const int before = failures;
    const size_t gu_bytes = (size_t) 2 * FF * (EMB / 256) * block_bytes(gu);
    const size_t dn_bytes = (size_t) EMB * (FF / 256) * block_bytes(dn);
    const size_t blob = gu_bytes + dn_bytes;
    const bool exact = base_arch(primary) == base_arch(helper);
    std::printf("\nfixture gate/up %d down %d, %d x %d, %d layers x %d experts of %.2f MB; %s\n", gu, dn, EMB, FF, L, NE,
                (double) blob / 1e6, exact ? "one architecture: bit for bit" : "two architectures: rel L2 <= 1e-5");
    std::mt19937 rng(0x77u + (unsigned) gu * 31u + (unsigned) dn);
    // the RAM tier's stand-in: plain (pageable) memory for the even keys, pinned for the odd ones
    std::vector<std::vector<uint8_t>> host((size_t) L * NE, std::vector<uint8_t>(blob));
    std::vector<uint8_t*> pinned((size_t) L * NE, nullptr);
    for (int k = 0; k < L * NE; ++k) {
        weights(host[(size_t) k].data(), gu_bytes, gu, rng);
        weights(host[(size_t) k].data() + gu_bytes, dn_bytes, dn, rng);
        if (k & 1) {
            must(cudaHostAlloc((void**) &pinned[(size_t) k], blob, cudaHostAllocPortable), "pinned source");
            std::memcpy(pinned[(size_t) k], host[(size_t) k].data(), blob);
        }
    }
    Reference ref(primary, host, blob);
    const float limit = 10.f;
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto input = [&] { std::vector<float> v((size_t) EMB); for (auto& f : v) f = nd(rng); return v; };
    {
        must(cudaSetDevice(primary), "select the model's GPU");
        GlmExpertHelper H(helper, (size_t) L * SLOTS * blob);
        std::string err;
        const bool opened = H.open(primary, EMB, FF, L, NE, err);
        expect(opened, "open (pool, staging, ownership table on the model's GPU)");
        if (!opened) { std::fprintf(stderr, "  %s\n", err.c_str()); return false; }
        std::vector<std::vector<int>> ranked((size_t) L);
        std::vector<size_t> blobs((size_t) L, blob);
        for (int il = 0; il < L; ++il)
            for (int e = 0; e < NE; ++e) ranked[(size_t) il].push_back(il * NE + e);   // (the first SLOTS are kept)
        const std::function<const uint8_t*(int)> source = [&](int key) -> const uint8_t* {
            return pinned[(size_t) key] ? pinned[(size_t) key] : host[(size_t) key].data();
        };
        expect(H.prepare(ranked, blobs, source, err), "prepare (uploads from pageable and pinned memory)");
        if (!err.empty()) std::fprintf(stderr, "  %s\n", err.c_str());
        bool own_ok = true;
        for (int il = 0; il < L; ++il)
            for (int e = 0; e < NE; ++e) own_ok = own_ok && H.owns(il * NE + e) == (e < SLOTS);
        std::vector<uint8_t> table((size_t) L * NE);
        must(cudaMemcpy(table.data(), H.owned_d, table.size(), cudaMemcpyDeviceToHost), "ownership table");
        for (int k = 0; k < L * NE; ++k) own_ok = own_ok && table[(size_t) k] == (k % NE < SLOTS ? 1 : 0);
        expect(own_ok, "ownership: host table and the device copy the route reads");
        int cur = -1;
        must(cudaGetDevice(&cur), "current device");
        expect(cur == primary, "the caller's GPU is current again after prepare");

        // one route (begin / finish): 1, 3, 8 and kPer experts, the answer ADDED to the CPU lane's part
        double worst = 0;
        bool route_ok = true;
        for (const int ne : {1, 3, 8, GlmExpertHelper::kPer}) {
            const int il = ne & 1;
            int ids[gf::kMaxK];
            float w[gf::kMaxK];
            for (int i = 0; i < ne; ++i) { ids[i] = (i * 5 + ne) % SLOTS; w[i] = (float) (i + 1) / 36.f; }
            for (int i = 0; i < ne; ++i)   // (distinct ids: 5 and SLOTS are coprime)
                for (int j = 0; j < i; ++j) route_ok = route_ok && ids[i] != ids[j];
            const auto x = input();
            std::vector<float> base((size_t) EMB), sum;
            for (int i = 0; i < EMB; ++i) base[(size_t) i] = (float) ((i % 31) - 15) / 32.f;
            sum = base;
            const auto want = ref.run(il, ne, ids, w, x.data(), gu, dn, gu_bytes, limit);
            must(cudaSetDevice(primary), "select the model's GPU");
            route_ok = route_ok && H.begin(il, ne, ids, w, x.data(), gu, dn, gu_bytes, limit, err) && H.finish(sum.data(), err);
            route_ok = route_ok && same(want, sum.data(), base, exact, &worst);
        }
        if (!err.empty()) std::fprintf(stderr, "  %s\n", err.c_str());
        std::printf("  (rel L2 %.3g)\n", worst);
        expect(route_ok, "a route's experts (begin / finish) against the model's GPU");

        // a verify window's columns (begin_cols / finish_cols): 8 columns, some empty, one full
        {
            const int n = GlmExpertHelper::kCols, il = 1;
            const int ne[GlmExpertHelper::kCols] = {3, 0, 8, 1, GlmExpertHelper::kPer, 0, 5, 2};
            std::vector<int> ids((size_t) gf::kMaxK * n, 0);
            std::vector<float> w((size_t) gf::kMaxK * n, 0.f);
            std::vector<std::vector<float>> xs, outs, bases;
            const float* xp[GlmExpertHelper::kCols];
            float* op[GlmExpertHelper::kCols];
            for (int c = 0; c < n; ++c) {
                for (int i = 0; i < ne[c]; ++i) {
                    ids[(size_t) gf::kMaxK * c + i] = (i * 7 + c) % SLOTS;
                    w[(size_t) gf::kMaxK * c + i] = (float) (i + c + 1) / 40.f;
                }
                xs.push_back(input());
                bases.emplace_back((size_t) EMB, (float) c - 3.5f);
                outs.push_back(bases.back());
            }
            for (int c = 0; c < n; ++c) { xp[c] = xs[(size_t) c].data(); op[c] = outs[(size_t) c].data(); }
            must(cudaSetDevice(primary), "select the model's GPU");
            bool ok = H.begin_cols(il, n, ne, ids.data(), w.data(), xp, gu, dn, gu_bytes, limit, err) &&
                      H.finish_cols(n, ne, op, err);
            worst = 0;
            for (int c = 0; ok && c < n; ++c) {
                if (ne[c] == 0) {   // (a skipped column is left as the caller wrote it)
                    ok = outs[(size_t) c] == bases[(size_t) c];
                    continue;
                }
                const auto want = ref.run(il, ne[c], ids.data() + (size_t) gf::kMaxK * c, w.data() + (size_t) gf::kMaxK * c,
                                          xp[c], gu, dn, gu_bytes, limit);
                ok = same(want, op[c], bases[(size_t) c], exact, &worst);
            }
            if (!err.empty()) std::fprintf(stderr, "  %s\n", err.c_str());
            std::printf("  (rel L2 %.3g)\n", worst);
            expect(ok, "a window's 8 columns (begin_cols / finish_cols)");
        }

        // the CPU lane's service thread: another thread, the model's GPU current on it
        {
            bool ok = false;
            int after = -1;
            std::thread lane([&] {
                must(cudaSetDevice(primary), "select the model's GPU");
                int ids[8];
                float w[8];
                for (int i = 0; i < 8; ++i) { ids[i] = SLOTS - 1 - i; w[i] = 0.125f; }
                const auto x = input();
                std::vector<float> base((size_t) EMB, 0.f), sum((size_t) EMB, 0.f);
                const auto want = ref.run(0, 8, ids, w, x.data(), gu, dn, gu_bytes, limit);
                std::string e2;
                double w2 = 0;
                ok = H.begin(0, 8, ids, w, x.data(), gu, dn, gu_bytes, limit, e2) && H.finish(sum.data(), e2) &&
                     same(want, sum.data(), base, exact, &w2);
                cudaGetDevice(&after);
            });
            lane.join();
            expect(ok && after == primary, "from another thread (the lane's), its GPU current again after");
        }

        // the next request's prepare: another ranking - evictions, new uploads, kept slots
        {
            for (int il = 0; il < L; ++il) {
                ranked[(size_t) il].clear();
                for (int e = NE - 1; e >= 0; --e) ranked[(size_t) il].push_back(il * NE + e);   // (the LAST SLOTS now)
            }
            bool ok = H.prepare(ranked, blobs, source, err);
            for (int il = 0; il < L; ++il)
                for (int e = 0; e < NE; ++e) ok = ok && H.owns(il * NE + e) == (e >= NE - SLOTS);
            must(cudaMemcpy(table.data(), H.owned_d, table.size(), cudaMemcpyDeviceToHost), "ownership table");
            for (int k = 0; k < L * NE; ++k) ok = ok && table[(size_t) k] == (k % NE >= NE - SLOTS ? 1 : 0);
            int ids[8];
            float w[8];
            for (int i = 0; i < 8; ++i) { ids[i] = NE - 1 - 2 * i; w[i] = (float) (8 - i) / 16.f; }
            const auto x = input();
            std::vector<float> base((size_t) EMB, 0.25f), sum = base;
            const auto want = ref.run(1, 8, ids, w, x.data(), gu, dn, gu_bytes, limit);
            must(cudaSetDevice(primary), "select the model's GPU");
            worst = 0;
            ok = ok && H.begin(1, 8, ids, w, x.data(), gu, dn, gu_bytes, limit, err) && H.finish(sum.data(), err) &&
                 same(want, sum.data(), base, exact, &worst);
            if (!err.empty()) std::fprintf(stderr, "  %s\n", err.c_str());
            expect(ok, "a second prepare (evictions, new uploads) and a route after it");
        }

        if (bench) {
            int ids[8];
            float w[8];
            for (int i = 0; i < 8; ++i) { ids[i] = NE - 1 - i; w[i] = 0.125f; }
            const auto x = input();
            std::vector<float> sum((size_t) EMB, 0.f);
            const int reps = 400;
            for (int warm = 0; warm < 2; ++warm) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r)
                    if (!H.begin(0, 8, ids, w, x.data(), gu, dn, gu_bytes, limit, err) || !H.finish(sum.data(), err)) break;
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
                if (warm) std::printf("bench: the helper's round trip for 8 experts %.1f us (input, 3 kernels, answer)\n", us);
            }
            for (int warm = 0; warm < 2; ++warm) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) ref.run(0, 8, ids, w, x.data(), gu, dn, gu_bytes, limit);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
                if (warm) std::printf("bench: the same on the model's GPU with blocking copies %.1f us\n", us);
            }
            must(cudaSetDevice(primary), "select the model's GPU");
        }
        H.report("test");
        H.disable();
        expect(!H.owns(NE - 1) && H.failed.load(), "disable: nothing owned, the helper marked failed");
    }
    // what the engine does with a pool that cannot fit: open says so, nothing is left allocated
    {
        must(cudaSetDevice(primary), "select the model's GPU");
        size_t free0 = 0, total = 0, free1 = 0;
        must(cudaSetDevice(helper), "select the helper");
        must(cudaMemGetInfo(&free0, &total), "memory");
        must(cudaSetDevice(primary), "select the model's GPU");
        std::string err;
        {
            GlmExpertHelper big(helper, total + ((size_t) 1 << 30));
            expect(!big.open(primary, EMB, FF, L, NE, err) && !err.empty(), "a pool larger than the card: open refuses");
        }
        {
            GlmExpertHelper none(1000, (size_t) 1 << 28);
            expect(!none.open(primary, EMB, FF, L, NE, err), "a GPU that is not there: open refuses");
        }
        must(cudaSetDevice(helper), "select the helper");
        must(cudaMemGetInfo(&free1, &total), "memory");
        must(cudaSetDevice(primary), "select the model's GPU");
        // (another process may take or free memory meanwhile: a pool's worth missing is the leak this looks for)
        expect(free1 + ((size_t) 64 << 20) >= free0 || free0 - free1 < (size_t) L * SLOTS * blob / 2,
               "the helper's memory is released");
    }
    for (uint8_t* p : pinned) if (p) cudaFreeHost(p);
    return failures == before;
}
}  // namespace

int main(int argc, char** argv) {
    int primary = 0, helper = -1;
    bool bench = false;
    std::vector<std::pair<int, int>> pairs;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") bench = true;
        else if (a == "--helper" && i + 1 < argc) helper = std::atoi(argv[++i]);
        else if (a == "--primary" && i + 1 < argc) primary = std::atoi(argv[++i]);
        else if (a == "--shape" && i + 1 < argc && std::sscanf(argv[i + 1], "%dx%d", &EMB, &FF) == 2) ++i;
        else if (a == "--pair" && i + 1 < argc) {
            int g = 0, d = 0;
            if (std::sscanf(argv[++i], "%d,%d", &g, &d) != 2) { std::fprintf(stderr, "--pair G,D\n"); return 2; }
            pairs.emplace_back(g, d);
        } else {
            std::fprintf(stderr, "usage: hip_expert_helper [--primary N] [--helper N] [--bench] [--shape EMBxFF] [--pair G,D]..\n");
            return 2;
        }
    }
    if (EMB % 256 || FF % 256 || EMB <= 0 || FF <= 0) { std::fprintf(stderr, "--shape: multiples of 256\n"); return 2; }
    if (pairs.empty()) pairs = {{16, 16}, {19, 19}, {17, 18}, {22, 22}};
    int count = 0;
    must(cudaGetDeviceCount(&count), "device count");
    if (count < 1 || primary < 0 || primary >= count) { std::fprintf(stderr, "no such GPU %d (%d visible)\n", primary, count); return 2; }
    if (helper < 0) {
        for (int d = 0; d < count && helper < 0; ++d) {   // the first other discrete card
            int integ = 0;
            if (d != primary && cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, d) == cudaSuccess && !integ) helper = d;
        }
        cudaGetLastError();
        if (helper < 0) helper = primary;
    }
    if (helper >= count) { std::fprintf(stderr, "no such GPU %d (%d visible)\n", helper, count); return 2; }
    if (helper == primary) {
        setenv("STRATA_GLM_EXPERT_HELPER_SAME_GPU", "1", 1);
        std::printf("one GPU: the helper on the model's GPU itself (STRATA_GLM_EXPERT_HELPER_SAME_GPU) - this checks the "
                    "code path, not two cards\n");
    }
    std::printf("the model's GPU %d: %s\nthe helper GPU  %d: %s\n", primary, arch_of(primary).c_str(), helper,
                arch_of(helper).c_str());
    bool ok = true;
    for (const auto& [g, d] : pairs) ok = run_pair(primary, helper, g, d, bench) && ok;
    std::printf("\n%s (%d failed)\n", ok && failures == 0 ? "expert helper: all checks passed" : "expert helper: FAILED", failures);
    return ok && failures == 0 ? 0 : 1;
}
