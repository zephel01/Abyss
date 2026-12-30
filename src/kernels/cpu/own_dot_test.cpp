// src/kernels/cpu/own_dot_test.cpp - Strata's own GGUF arithmetic against ggml's, bit for bit:
//   * fp32 -> fp16 for every one of the 2^32 float bit patterns, fp16 -> fp32 for all 65536 halves;
//   * every type's row dequantizer (qtypes.cpp) on random blocks, and the Q8_0 reference quantizer;
//   * the CPU experts' activation quantizers (Q8_0, Q8_1, Q8_K) and dot products (own_dot.cpp: the portable and the
//     AVX2 build) for every expert type, on random rows and several lengths (odd block counts too).
// Without ggml in the build (STRATA_GGML=OFF) it still runs the independent known-answer vectors below,
// then checks the AVX2 build against the portable one.
//   own_dot_test [--bench]   --bench: one-row dot timings (L2-resident rows), own vs ggml-cpu, per type
#include "strata/kernels/cpu/own_dot.hpp"
#include "strata/qtypes.hpp"
#include "ggml_cpu_oracle.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace kc = strata::kernels::cpu;
namespace qt = strata::qt;

namespace {
uint64_t st = 0x9E3779B97F4A7C15ull;
uint64_t rnd() {
    st ^= st << 13;
    st ^= st >> 7;
    st ^= st << 17;
    return st;
}
void put16(uint8_t* p, float v) {
    const uint16_t h = qt::fp32_to_fp16(v);
    std::memcpy(p, &h, 2);
}
float small() { return 0.002f + 0.001f * (float) (rnd() % 16); }

// random blocks of a type with every fp16 scale a small normal value (no NaN / infinity to compare)
std::vector<uint8_t> blocks(int t, int64_t n) {
    const size_t bs = qt::type_size(t), nb = (size_t) (n / qt::blck_size(t));
    std::vector<uint8_t> w(bs * nb);
    for (auto& b : w) b = (uint8_t) rnd();
    for (size_t i = 0; i < nb; ++i) {
        uint8_t* b = w.data() + i * bs;
        switch (t) {
            case qt::F16: for (size_t k = 0; k < bs; k += 2) put16(b + k, ((float) (rnd() % 2001) - 1000.f) * 1e-3f); break;
            case qt::BF16: case qt::F32: break;
            case qt::Q4_1: case qt::Q5_1: case qt::Q4_K: case qt::Q5_K: put16(b, small()); put16(b + 2, small() * 0.5f); break;
            case qt::Q2_K: put16(b + 80, small()); put16(b + 82, small() * 0.5f); break;
            case qt::Q3_K: put16(b + 108, small()); break;
            case qt::Q6_K: put16(b + 208, small()); break;
            case qt::IQ1_M: b[55] = (uint8_t) ((b[55] & 0x0F) | 0x10); break;   // the scale's top bits: a small value
            case qt::MXFP4: b[0] = (uint8_t) (110 + rnd() % 20); break;
            case qt::NVFP4: case qt::TQ2_0: break;
            case qt::Q8_K: { float d = small(); std::memcpy(b, &d, 4); break; }
            default: put16(b, small()); break;
        }
        if (t == qt::TQ2_0) put16(b + bs - 2, small());
    }
    if (t == qt::BF16)
        for (size_t k = 0; k < w.size(); k += 2) { const uint16_t h = qt::fp32_to_bf16(((float) (rnd() % 2001) - 1000.f) * 1e-3f); std::memcpy(&w[k], &h, 2); }
    if (t == qt::F32)
        for (size_t k = 0; k < w.size(); k += 4) { const float f = ((float) (rnd() % 2001) - 1000.f) * 1e-3f; std::memcpy(&w[k], &f, 4); }
    return w;
}

#if defined(__x86_64__) || defined(_M_X64)
constexpr bool kOracleExact = true;    // the own x86 builds follow ggml-cpu's x86 order: bit for bit
#else
constexpr bool kOracleExact = false;   // elsewhere ggml-cpu uses its own SIMD order (NEON): compare values
#endif

int fails = 0;
int known_checks = 0;
int negative_controls = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}
void known_check(bool ok, const std::string& what) {
    ++known_checks;
    check(ok, "known-answer " + what);
}
void negative_check(bool ok, const std::string& what) {
    ++negative_controls;
    check(ok, "negative-control " + what);
}

uint32_t float_bits(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}
float float_from_bits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
void put16h(uint8_t* p, uint16_t h) { std::memcpy(p, &h, 2); }

// Serialize only the independently specified scale and integer codes of an expected Q8_0 block.
std::vector<uint8_t> q8_expected(uint16_t d, const std::vector<int>& q) {
    std::vector<uint8_t> b(34, 0);
    put16h(b.data(), d);
    for (size_t i = 0; i < q.size() && i < 32; ++i) b[i + 2] = (uint8_t) (int8_t) q[i];
    return b;
}

void known_dequant(int type, const std::vector<uint8_t>& in, const std::vector<uint32_t>& expected_bits,
                   const std::string& name, bool g) {
    const qt::Traits* tr = qt::traits(type);
    known_check(tr != nullptr && tr->to_float != nullptr, name + " dequantizer present");
    if (tr == nullptr || tr->to_float == nullptr) return;
    std::vector<float> got(expected_bits.size()), want(expected_bits.size()), gg(expected_bits.size());
    for (size_t i = 0; i < expected_bits.size(); ++i) want[i] = float_from_bits(expected_bits[i]);
    tr->to_float(in.data(), got.data(), (int64_t) got.size());
    known_check(std::memcmp(got.data(), want.data(), got.size() * 4) == 0, name + " values");
    if (g) {
        const bool have = kc::ggml_base_to_float(type, in.data(), gg.data(), (int64_t) gg.size());
        known_check(have && std::memcmp(gg.data(), want.data(), gg.size() * 4) == 0, name + " pinned ggml");
    }
}

void known_dot(int type, int n, const std::vector<uint8_t>& w, const std::vector<uint8_t>& a, float want,
               const std::string& name, bool g) {
    const uint32_t wb = float_bits(want);
    const float portable = kc::own_dot(type, n, w.data(), a.data());
    const float fast = kc::own_dot_fast(type, n, w.data(), a.data());
    known_check(float_bits(portable) == wb, name + " portable");
    known_check(float_bits(fast) == wb, name + " fast");
    if (g) {
        const float gg = kc::ggml_cpu_dot(type, n, w.data(), a.data());
        known_check(float_bits(gg) == wb, name + " pinned ggml");
    }
}

// These are deliberately small, hand-derived vectors, not another random comparison between two Strata paths.
// They run with or without ggml; the pinned library is an additional oracle when it is configured.
void run_known_answers(bool g) {
    struct F32ToF16 { uint32_t f; uint16_t h; };
    const F32ToF16 f32_cases[] = {
        {0x00000000u, 0x0000}, {0x80000000u, 0x8000},             // signed zeros
        {0x3F800000u, 0x3C00}, {0xBF800000u, 0xBC00},             // one and minus one
        {0x33800000u, 0x0001},                                     // smallest half subnormal
        {0x33000000u, 0x0000}, {0x33000001u, 0x0001},             // subnormal tie and next float
        {0xB3000000u, 0x8000}, {0xB3000001u, 0x8001},
        {0x3F801000u, 0x3C00}, {0x3F801001u, 0x3C01},             // normal tie, then above it
        {0x3F803000u, 0x3C02}, {0xBF801000u, 0xBC00},             // odd/even and negative ties
        {0x477FE000u, 0x7BFF}, {0x477FEFFEu, 0x7BFF},             // maximum finite and below overflow
        {0x477FF000u, 0x7C00}, {0x7F800000u, 0x7C00}, {0xFF800000u, 0xFC00},
        {0x7FC00001u, 0x7E00}, {0xFFC00001u, 0xFE00}              // quiet NaNs keep their sign
    };
    for (const auto& c : f32_cases) {
        const float f = float_from_bits(c.f);
        known_check(qt::fp32_to_fp16(f) == c.h, "fp32_to_fp16 bits " + std::to_string(c.f));
        if (g) known_check(kc::ggml_base_fp32_to_fp16(f) == c.h, "fp32_to_fp16 pinned ggml " + std::to_string(c.f));
    }

    struct F16ToF32 { uint16_t h; uint32_t f; };
    const F16ToF32 f16_cases[] = {
        {0x0000, 0x00000000u}, {0x8000, 0x80000000u}, {0x0001, 0x33800000u}, {0x0002, 0x34000000u},
        {0x03FF, 0x387FC000u}, {0x0400, 0x38800000u}, {0x3C00, 0x3F800000u}, {0xBC00, 0xBF800000u},
        {0x7BFF, 0x477FE000u}, {0x7C00, 0x7F800000u}, {0x7E00, 0x7FC00000u}, {0xFE00, 0xFFC00000u}
    };
    for (const auto& c : f16_cases) {
        known_check(float_bits(qt::fp16_to_fp32(c.h)) == c.f, "fp16_to_fp32 bits " + std::to_string(c.h));
        if (g) {
            float gg = 0.f;
            const bool have = kc::ggml_base_to_float(qt::F16, &c.h, &gg, 1);
            known_check(have && float_bits(gg) == c.f, "fp16_to_fp32 pinned ggml " + std::to_string(c.h));
        }
    }

    struct Geometry { int type; const char* name; int64_t block; size_t size; };
    const Geometry geometry[] = {
        {qt::F32, "f32", 1, 4}, {qt::F16, "f16", 1, 2}, {qt::BF16, "bf16", 1, 2},
        {qt::Q4_0, "q4_0", 32, 18}, {qt::Q4_1, "q4_1", 32, 20},
        {qt::Q8_0, "q8_0", 32, 34}, {qt::Q8_1, "q8_1", 32, 36},
        {qt::Q1_0, "q1_0", 128, 18}, {qt::Q2_0, "q2_0", 64, 18},
        {qt::PTQ1_0, "ptq1_0", 128, 28}
    };
    for (const auto& c : geometry) {
        const std::string name = "geometry " + std::string(c.name);
        known_check(qt::blck_size(c.type) == c.block, name + " block size");
        known_check(qt::type_size(c.type) == c.size, name + " bytes");
        known_check(std::string(qt::type_name(c.type)) == c.name, name + " name");
        known_check(qt::row_size(c.type, c.block * 3) == c.size * 3, name + " three-block row");
        if (g && c.type != qt::PTQ1_0) {
            int64_t b = 0;
            size_t sz = 0;
            const char* nm = nullptr;
            const bool have = kc::ggml_base_type_info(c.type, &b, &sz, &nm);
            known_check(have && b == c.block && sz == c.size && nm != nullptr && std::string(nm) == c.name,
                        name + " pinned ggml");
        }
    }
    // Three blocks are supported ragged rows; a partial block is rejected by the chunk quantizer.
    known_check(qt::row_size(qt::Q8_0, 96) == 102, "Q8_0 ragged supported row");
    known_check(qt::row_size(qt::Q2_0, 192) == 54, "Q2_0 ragged supported row");
    float ragged[31] = {};
    uint8_t ragged_out[34] = {};
    known_check(qt::quantize_chunk(qt::Q8_0, ragged, ragged_out, 0, 1, 31) == 0,
                "Q8_0 partial block rejected");

    // max=127 makes the scale exactly one.  The reference rounds ties away from zero; the activation path uses RNE.
    std::vector<float> x(32, 0.f);
    x[0] = 127.f; x[1] = -127.f; x[2] = 1.5f; x[3] = -1.5f; x[4] = 2.5f;
    x[5] = -2.5f; x[6] = 0.5f; x[7] = -0.5f; x[8] = 3.5f; x[9] = -3.5f;
    std::vector<int> ref_q(32, 0), own_q(32, 0);
    ref_q[0] = own_q[0] = 127; ref_q[1] = own_q[1] = -127;
    ref_q[2] = own_q[2] = 2; ref_q[3] = own_q[3] = -2;
    ref_q[4] = 3; ref_q[5] = -3; own_q[4] = 2; own_q[5] = -2;
    ref_q[6] = 1; ref_q[7] = -1; own_q[6] = own_q[7] = 0;
    ref_q[8] = own_q[8] = 4; ref_q[9] = own_q[9] = -4;
    std::vector<uint8_t> ref(34), own(34), gg(34);
    const qt::Traits* q8_traits = qt::traits(qt::Q8_0);
    known_check(q8_traits != nullptr && q8_traits->from_float_ref != nullptr, "Q8_0 reference quantizer present");
    if (q8_traits == nullptr || q8_traits->from_float_ref == nullptr) return;
    q8_traits->from_float_ref(x.data(), ref.data(), 32);
    known_check(kc::own_quant_act(qt::Q8_0, x.data(), own.data(), 32), "Q8_0 activation quantizer present");
    known_check(ref == q8_expected(0x3C00, ref_q), "Q8_0 reference ties away from zero");
    known_check(own == q8_expected(0x3C00, own_q), "Q8_0 activation ties to even");
    if (g) {
        known_check(kc::ggml_base_q8_0_ref(x.data(), gg.data(), 32) && gg == ref, "Q8_0 reference pinned ggml ties");
        known_check(kc::ggml_cpu_quant(qt::Q8_0, x.data(), gg.data(), 32) && gg == own,
                    "Q8_0 activation pinned ggml ties");
    }

    // A block whose largest magnitude is negative exercises signed codes and the same
    // away-from-zero/RNE tie rules without any positive maximum.
    std::fill(x.begin(), x.end(), 0.f);
    x[0] = -127.f; x[1] = -63.5f; x[2] = -2.5f; x[3] = -0.5f; x[4] = -1.5f;
    std::vector<int> neg_ref(32, 0), neg_own(32, 0);
    neg_ref[0] = neg_own[0] = -127;
    neg_ref[1] = neg_own[1] = -64;
    neg_ref[2] = -3; neg_own[2] = -2;
    neg_ref[3] = -1; neg_own[3] = 0;
    neg_ref[4] = neg_own[4] = -2;
    std::fill(ref.begin(), ref.end(), 0);
    std::fill(own.begin(), own.end(), 0);
    q8_traits->from_float_ref(x.data(), ref.data(), 32);
    kc::own_quant_act(qt::Q8_0, x.data(), own.data(), 32);
    known_check(ref == q8_expected(0x3C00, neg_ref), "Q8_0 negative-max reference ties away from zero");
    known_check(own == q8_expected(0x3C00, neg_own), "Q8_0 negative-max activation ties to even");
    if (g) {
        known_check(kc::ggml_base_q8_0_ref(x.data(), gg.data(), 32) &&
                    gg == q8_expected(0x3C00, neg_ref), "Q8_0 negative-max reference pinned ggml");
        known_check(kc::ggml_cpu_quant(qt::Q8_0, x.data(), gg.data(), 32) &&
                    gg == q8_expected(0x3C00, neg_own), "Q8_0 negative-max activation pinned ggml");
    }

    std::fill(x.begin(), x.end(), 0.f);
    x[1] = -0.f;
    std::fill(ref.begin(), ref.end(), 0);
    std::fill(own.begin(), own.end(), 0);
    q8_traits->from_float_ref(x.data(), ref.data(), 32);
    kc::own_quant_act(qt::Q8_0, x.data(), own.data(), 32);
    const std::vector<uint8_t> zero_q8(34, 0);
    known_check(ref == zero_q8, "Q8_0 reference all-zero block");
    known_check(own == zero_q8, "Q8_0 activation all-zero block");

    // The smallest half-subnormal input scale underflows to zero; the largest finite input scale rounds to 0x6008.
    const float maxima[] = {float_from_bits(0x33800000u), float_from_bits(0x477FE000u)};
    const uint16_t extreme_scales[] = {0x0000, 0x6008};
    for (int k = 0; k < 2; ++k) {
        std::fill(x.begin(), x.end(), 0.f);
        x[0] = maxima[k]; x[1] = -maxima[k]; x[2] = maxima[k] * 0.5f; x[3] = -maxima[k] * 0.5f;
        std::fill(ref.begin(), ref.end(), 0);
        std::fill(own.begin(), own.end(), 0);
        q8_traits->from_float_ref(x.data(), ref.data(), 32);
        kc::own_quant_act(qt::Q8_0, x.data(), own.data(), 32);
        std::vector<int> eq(32, 0);
        eq[0] = 127; eq[1] = -127; eq[2] = 64; eq[3] = -64;
        const std::vector<uint8_t> expected = q8_expected(extreme_scales[k], eq);
        known_check(ref == expected, "Q8_0 reference extreme scale " + std::to_string(k));
        known_check(own == expected, "Q8_0 activation extreme scale " + std::to_string(k));
        if (g) {
            known_check(kc::ggml_base_q8_0_ref(x.data(), gg.data(), 32) && gg == expected,
                        "Q8_0 reference pinned ggml extreme " + std::to_string(k));
            known_check(kc::ggml_cpu_quant(qt::Q8_0, x.data(), gg.data(), 32) && gg == expected,
                        "Q8_0 activation pinned ggml extreme " + std::to_string(k));
        }
    }

    // Q8_0 dequantization: one ordinary block, one minimum-subnormal-scale block, and one negative-zero-scale block.
    std::vector<uint8_t> q8(3 * 34, 0);
    put16h(q8.data(), 0x3C00);
    q8[2] = 1; q8[3] = (uint8_t) (int8_t) -2; q8[4] = 127; q8[5] = (uint8_t) (int8_t) -128;
    put16h(q8.data() + 34, 0x0001);
    q8[36] = 1; q8[37] = 2; q8[38] = (uint8_t) (int8_t) -1;
    put16h(q8.data() + 68, 0x8000);
    q8[70] = 1; q8[71] = (uint8_t) (int8_t) -1;
    std::vector<uint32_t> q8_bits(96, 0);
    q8_bits[0] = 0x3F800000u; q8_bits[1] = 0xC0000000u; q8_bits[2] = 0x42FE0000u; q8_bits[3] = 0xC3000000u;
    q8_bits[32] = 0x33800000u; q8_bits[33] = 0x34000000u; q8_bits[34] = 0xB3800000u;
    for (int i = 64; i < 96; ++i) q8_bits[(size_t) i] = 0x80000000u;
    q8_bits[65] = 0x00000000u;  // -1 times -0 is +0; zero codes times -0 remain -0.
    known_dequant(qt::Q8_0, q8, q8_bits, "Q8_0 three-block dequant", g);

    // Q2_0 codes are two-bit values biased by -1.  Three blocks exercise odd row geometry and scale extremes.
    std::vector<uint8_t> q2(3 * 18, 0);
    put16h(q2.data(), 0x3C00);
    std::fill(q2.begin() + 2, q2.begin() + 18, 0xE4);  // -1, 0, 1, 2 repeated
    put16h(q2.data() + 18, 0x0001);
    std::fill(q2.begin() + 20, q2.begin() + 36, 0x55);  // code 1 = zero
    q2[20] = 0xFF;                                      // four code-3 values = 2
    put16h(q2.data() + 36, 0x7BFF);
    std::fill(q2.begin() + 38, q2.begin() + 54, 0x55);
    q2[38] = 0xAA;                                      // four code-2 values = 1
    std::vector<uint32_t> q2_bits(192, 0);
    for (int i = 0; i < 64; ++i) {
        if ((i & 3) == 0) q2_bits[(size_t) i] = 0xBF800000u;
        else if ((i & 3) == 2) q2_bits[(size_t) i] = 0x3F800000u;
        else if ((i & 3) == 3) q2_bits[(size_t) i] = 0x40000000u;
    }
    for (int i = 64; i < 68; ++i) q2_bits[(size_t) i] = 0x34000000u;
    for (int i = 128; i < 132; ++i) q2_bits[(size_t) i] = 0x477FE000u;
    known_dequant(qt::Q2_0, q2, q2_bits, "Q2_0 three-block dequant", g);

    // Q4_0 stores the first sixteen low nibbles and the second sixteen high nibbles, both biased by -8.
    std::vector<uint8_t> q4(18, 0);
    put16h(q4.data(), 0x3C00);
    std::fill(q4.begin() + 2, q4.end(), 0x88);
    q4[2] = 0x21; q4[3] = 0xF0;
    std::vector<uint32_t> q4_bits(32, 0);
    q4_bits[0] = 0xC0E00000u; q4_bits[16] = 0xC0C00000u;
    q4_bits[1] = 0xC1000000u; q4_bits[17] = 0x40E00000u;
    known_dequant(qt::Q4_0, q4, q4_bits, "Q4_0 nibble dequant", g);

    // Q8_0 dot over three blocks: lane sums are 2, -10, 12, and -6, hence the horizontal sum is -2.
    std::vector<uint8_t> w8(3 * 34, 0), a8(3 * 34, 0);
    const auto code8 = [](std::vector<uint8_t>& b, int block, int pos, int value) {
        b[(size_t) block * 34 + 2 + (size_t) pos] = (uint8_t) (int8_t) value;
    };
    put16h(w8.data(), 0x3C00); put16h(a8.data(), 0x3C00);
    code8(w8, 0, 0, 2); code8(a8, 0, 0, 3); code8(w8, 0, 1, -1); code8(a8, 0, 1, 4);
    code8(w8, 0, 4, 5); code8(a8, 0, 4, -2);
    put16h(w8.data() + 34, 0x3800); put16h(a8.data() + 34, 0x4000);  // scales 1/2 and 2
    code8(w8, 1, 8, 3); code8(a8, 1, 8, 4); code8(w8, 1, 31, -2); code8(a8, 1, 31, 3);
    put16h(w8.data() + 68, 0x0000); put16h(a8.data() + 68, 0x3C00);
    code8(w8, 2, 0, 127); code8(a8, 2, 0, 127);                       // zero scale must erase this product
    known_dot(qt::Q8_0, 96, w8, a8, -2.f, "Q8_0 three-block dot", g);
    std::vector<uint8_t> bad8 = w8;
    put16h(bad8.data() + 34, 0x3C00);                                // wrong scale: 1/2 -> 1, answer -2 -> 4
    const float bad8_dot = kc::own_dot(qt::Q8_0, 96, bad8.data(), a8.data());
    const float bad8_fast = kc::own_dot_fast(qt::Q8_0, 96, bad8.data(), a8.data());
    negative_check(float_bits(bad8_dot) == float_bits(4.f) && float_bits(bad8_dot) != float_bits(-2.f) &&
                   float_bits(bad8_fast) == float_bits(4.f) && float_bits(bad8_fast) != float_bits(-2.f),
                   "wrong Q8_0 scale changes portable and fast known answer");

    // Q2_0 dot over three 64-value blocks (six activation blocks): 72 + 0 + 64 = 136.
    std::vector<uint8_t> w2(3 * 18, 0), a2(6 * 34, 0);
    put16h(w2.data(), 0x3C00); std::fill(w2.begin() + 2, w2.begin() + 18, 0xE4);
    put16h(w2.data() + 18, 0x0000); std::fill(w2.begin() + 20, w2.begin() + 36, 0x00);
    put16h(w2.data() + 36, 0x3800); std::fill(w2.begin() + 38, w2.begin() + 54, 0xFF);
    const auto act2 = [&a2](int block, uint16_t scale, int q) {
        put16h(a2.data() + (size_t) block * 34, scale);
        std::fill(a2.begin() + (size_t) block * 34 + 2, a2.begin() + (size_t) (block + 1) * 34,
                  (uint8_t) (int8_t) q);
    };
    act2(0, 0x3800, 1); act2(1, 0x4000, 2); act2(2, 0x3C00, 127);
    act2(3, 0x3C00, 127); act2(4, 0x3C00, 1); act2(5, 0x3C00, 1);
    known_dot(qt::Q2_0, 192, w2, a2, 136.f, "Q2_0 three-block dot", g);
    std::vector<uint8_t> bad2 = w2;
    put16h(bad2.data() + 36, 0x3C00);                                // wrong scale: 1/2 -> 1, answer 136 -> 200
    const float bad2_dot = kc::own_dot(qt::Q2_0, 192, bad2.data(), a2.data());
    const float bad2_fast = kc::own_dot_fast(qt::Q2_0, 192, bad2.data(), a2.data());
    negative_check(float_bits(bad2_dot) == float_bits(200.f) && float_bits(bad2_dot) != float_bits(136.f) &&
                   float_bits(bad2_fast) == float_bits(200.f) && float_bits(bad2_fast) != float_bits(136.f),
                   "wrong Q2_0 scale changes portable and fast known answer");

    // Q4_0 dot uses the same hand-packed nibbles as the dequant vector: -46 in lane 0 and -32 in lane 4.
    std::vector<uint8_t> a4(34, 0);
    put16h(a4.data(), 0x3C00);
    a4[2] = 2; a4[2 + 16] = 3; a4[2 + 1] = 4; a4[2 + 17] = (uint8_t) (int8_t) -2;
    known_dot(qt::Q4_0, 32, q4, a4, -78.f, "Q4_0 known dot", g);
    std::vector<uint8_t> bad4 = q4;
    put16h(bad4.data(), 0x4000);                                     // wrong scale: 1 -> 2, answer -78 -> -156
    const float bad4_dot = kc::own_dot(qt::Q4_0, 32, bad4.data(), a4.data());
    const float bad4_fast = kc::own_dot_fast(qt::Q4_0, 32, bad4.data(), a4.data());
    negative_check(float_bits(bad4_dot) == float_bits(-156.f) && float_bits(bad4_dot) != float_bits(-78.f) &&
                   float_bits(bad4_fast) == float_bits(-156.f) && float_bits(bad4_fast) != float_bits(-78.f),
                   "wrong Q4_0 scale changes portable and fast known answer");
}

const int kTypes[] = {2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 40, 41, 42};
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    const bool g = kc::ggml_cpu_have();
    std::printf("own_dot_test: oracle %s\n", !g ? "none (known answers + AVX2 build vs portable build)"
                                             : kOracleExact ? "ggml (bit for bit)" : "ggml (values, summation-order bound)");
    if (!bench) run_known_answers(g);
    if (g && !bench) {
        // fp16, both ways, every pattern
        uint64_t bad = 0;
        for (uint64_t u = 0; u <= 0xFFFFFFFFull; ++u) {
            const uint32_t b = (uint32_t) u;
            float f;
            std::memcpy(&f, &b, 4);
            if (qt::fp32_to_fp16(f) != kc::ggml_base_fp32_to_fp16(f)) ++bad;
        }
        check(bad == 0, "fp32_to_fp16 (" + std::to_string(bad) + " patterns differ)");
        {
            std::vector<uint16_t> h(65536);
            for (int i = 0; i < 65536; ++i) h[(size_t) i] = (uint16_t) i;
            std::vector<float> a(65536), b(65536);
            for (int i = 0; i < 65536; ++i) a[(size_t) i] = qt::fp16_to_fp32(h[(size_t) i]);
            kc::ggml_base_to_float(qt::F16, h.data(), b.data(), 65536);
            check(std::memcmp(a.data(), b.data(), a.size() * 4) == 0, "fp16_to_fp32");
        }
        // the type table: ids, block geometry and names equal ggml's (ggml's own count included)
        // ggml's own count: ids at and past it are ours only (PTQ1_0 = 143, PrismML's; the rest unused)
        int ggml_count = 0;
        {
            int64_t b;
            size_t sz;
            const char* nm;
            while (ggml_count < qt::COUNT && kc::ggml_base_type_info(ggml_count, &b, &sz, &nm)) ++ggml_count;
        }
        check(ggml_count == qt::Q2_0 + 1, "ggml's type count " + std::to_string(ggml_count) + " (own ggml ids end at Q2_0)");
        for (int t = ggml_count; t < qt::COUNT; ++t)
            check(t == qt::PTQ1_0 || qt::blck_size(t) == 0, "own type past ggml's " + std::to_string(t));
        for (int t = 0; t < ggml_count; ++t) {
            int64_t b = 0;
            size_t sz = 0;
            const char* nm = nullptr;
            if (!kc::ggml_base_type_info(t, &b, &sz, &nm)) { check(false, "ggml type " + std::to_string(t)); continue; }
            if (b == 0 && qt::blck_size(t) == 0) continue;   // an id neither uses
            check(b == qt::blck_size(t) && sz == qt::type_size(t) && std::string(nm) == qt::type_name(t),
                  "type table " + std::to_string(t) + " (ggml " + nm + " " + std::to_string(b) + "/" + std::to_string(sz) +
                      ", own " + qt::type_name(t) + " " + std::to_string(qt::blck_size(t)) + "/" + std::to_string(qt::type_size(t)) + ")");
        }
        // dequantizers (ggml's types only: ggml has no PTQ1_0 to compare with)
        for (int t = 0; t < ggml_count; ++t) {
            const qt::Traits* tr = qt::traits(t);
            if (tr == nullptr || tr->to_float == nullptr || t == qt::Q8_K || t == qt::F32) continue;
            const int64_t n = qt::blck_size(t) * 64;
            const std::vector<uint8_t> w = blocks(t, n);
            std::vector<float> a((size_t) n), b((size_t) n);
            tr->to_float(w.data(), a.data(), n);
            const bool have = kc::ggml_base_to_float(t, w.data(), b.data(), n);
            check(have && std::memcmp(a.data(), b.data(), a.size() * 4) == 0, std::string("to_float ") + tr->name);
        }
        // the Q8_0 reference quantizer
        {
            std::vector<float> x(4096);
            for (auto& v : x) v = ((float) (rnd() % 20001) - 10000.f) * 1e-4f;
            std::vector<uint8_t> a(qt::row_size(qt::Q8_0, 4096)), b(a.size());
            qt::traits(qt::Q8_0)->from_float_ref(x.data(), a.data(), 4096);
            kc::ggml_base_q8_0_ref(x.data(), b.data(), 4096);
            check(a == b, "q8_0 from_float_ref");
        }
    }
    // activation quantizers and dot products
    int checked = 0;
    const int reps = std::getenv("OWN_DOT_REPS") ? std::atoi(std::getenv("OWN_DOT_REPS")) : 20;
    for (int t : kTypes) {
        const int at = kc::own_vec_dot_type(t);
        if (g) check(at == kc::ggml_cpu_vec_dot_type(t), std::string("vec_dot_type ") + qt::type_name(t));
        const int64_t bl = qt::blck_size(t);
        for (int64_t n : {bl * 1, bl * 3, bl * 8, (int64_t) 4096, (int64_t) 6144}) {
            if (n % bl != 0 || n % qt::blck_size(at) != 0) continue;
            for (int rep = 0; rep < (bench ? 0 : reps); ++rep) {
                const std::vector<uint8_t> w = blocks(t, n);
                std::vector<float> x((size_t) n);
                const float sc = rep % 4 == 0 ? 1e-3f : 1.0f;
                for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.0f) * sc;
                if (rep == 1) x[(size_t) (rnd() % (uint64_t) n)] *= 50.0f;   // one outlier
                std::vector<uint8_t> aq(qt::row_size(at, n)), ag(aq.size());
                kc::own_quant_act(at, x.data(), aq.data(), n);
                const float s1 = kc::own_dot(t, (int) n, w.data(), aq.data());
                const float s2 = kc::own_dot_fast(t, (int) n, w.data(), aq.data());
                if (std::memcmp(&s1, &s2, 4) != 0 && fails < 5) std::printf("  n %lld portable %.9g avx2 %.9g\n", (long long) n, (double) s1, (double) s2);
                check(std::memcmp(&s1, &s2, 4) == 0, std::string("avx2 vs portable ") + qt::type_name(t));
                if (g && !kOracleExact) {
                    // aarch64 (no own SIMD build): ggml-cpu's NEON dots and quantizers sum in another order, so bits
                    // differ by design (and ggml stays the default there, STRATA_CPU_GGML).  Check the value instead:
                    // the same activations into both dots, within a summation-order bound of sum |w x|.
                    const qt::Traits* tw = qt::traits(t);
                    std::vector<float> wf((size_t) n);
                    tw->to_float(w.data(), wf.data(), n);
                    double l1 = 0.0;
                    for (int64_t k = 0; k < n; ++k) l1 += std::fabs((double) wf[(size_t) k] * (double) x[(size_t) k]);
                    const float sg = kc::ggml_cpu_dot(t, (int) n, w.data(), aq.data());
                    const double tol = 2e-4 * l1 + 1e-6;
                    if (std::fabs((double) s1 - (double) sg) > tol && fails < 40)
                        std::printf("  %s n %lld rep %d: own %.9g ggml %.9g (tol %.3g)\n", qt::type_name(t), (long long) n,
                                    rep, (double) s1, (double) sg, tol);
                    check(std::fabs((double) s1 - (double) sg) <= tol,
                          std::string("dot (value) ") + qt::type_name(t) + " n " + std::to_string(n));
                } else if (g) {
                    kc::ggml_cpu_quant(at, x.data(), ag.data(), n);
                    check(aq == ag, std::string("activation ") + qt::type_name(at) + " for " + qt::type_name(t) + " n " +
                                        std::to_string(n));
                    const float sg = kc::ggml_cpu_dot(t, (int) n, w.data(), ag.data());
                    if (std::memcmp(&s1, &sg, 4) != 0 && fails < 40)
                        std::printf("  %s n %lld rep %d: own %.9g ggml %.9g\n", qt::type_name(t), (long long) n, rep,
                                    (double) s1, (double) sg);
                    check(std::memcmp(&s1, &sg, 4) == 0, std::string("dot ") + qt::type_name(t) + " n " + std::to_string(n));
                }
                ++checked;
            }
        }
    }
    if (bench) {
        // one row of 4096 values (6144 for 64- or 256-value types it fits), 64 rows L2-resident, ns a row
        std::printf("%-8s %10s %10s %10s\n", "type", "own ns", "ggml ns", "own/ggml");
        for (int t : kTypes) {
            const int at = kc::own_vec_dot_type(t);
            const int n = 4096, rows = 64;
            std::vector<uint8_t> w;
            for (int r = 0; r < rows; ++r) {
                const std::vector<uint8_t> b = blocks(t, n);
                w.insert(w.end(), b.begin(), b.end());
            }
            const size_t rb = qt::row_size(t, n);
            std::vector<float> x(n);
            for (auto& v : x) v = ((float) (rnd() % 2001) - 1000.0f) * 1e-3f;
            std::vector<uint8_t> a(qt::row_size(at, n));
            kc::own_quant_act(at, x.data(), a.data(), n);
            const auto time = [&](auto&& f) {
                volatile float sink = 0;
                double best = 1e30;
                for (int k = 0; k < 7; ++k) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < 20; ++it)
                        for (int r = 0; r < rows; ++r) sink = sink + f(w.data() + (size_t) r * rb);
                    best = std::min(best, std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (20.0 * rows));
                }
                return best;
            };
            const double to = time([&](const uint8_t* p) { return kc::own_dot_fast(t, n, p, a.data()); });
            const double tg = g ? time([&](const uint8_t* p) { return kc::ggml_cpu_dot(t, n, p, a.data()); }) : 0.0;
            std::printf("%-8s %10.1f %10.1f %10.2f\n", qt::type_name(t), to, tg, tg > 0 ? to / tg : 0.0);
        }
        return 0;
    }
    std::printf("own_dot_test: %d known-answer checks, %d negative controls, %d dot cases, %d failures\n",
                known_checks, negative_controls, checked, fails);
    return fails == 0 ? 0 : 1;
}
