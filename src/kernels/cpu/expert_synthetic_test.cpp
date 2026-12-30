// Pack-free deterministic checks for the VNNI expert kernel and the expert pool.
// The positive checks use generated blobs; the negative controls prove that a wrong scale and a skipped job
// are observable instead of letting two identical code paths agree on bad data.
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "expert_test_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace fx = strata::kernels::cpu::synthetic;

namespace {
int checks = 0;
int failures = 0;
int negative_controls = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}
void negative_check(bool ok, const std::string& what) {
    ++negative_controls;
    check(ok, "negative-control " + what);
}

double rel_l1(const float* a, const float* b, int n) {
    double difference = 0.0, magnitude = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
        difference += std::fabs((double) a[i] - (double) b[i]);
        magnitude += std::fabs((double) a[i]);
    }
    return difference / (magnitude > 1e-30 ? magnitude : 1e-30);
}

struct Audit {
    long long missed = 0;
    long long different = 0;
};

Audit audit_outputs(const std::vector<float>& got, const std::vector<float>& ref, int experts, float sentinel) {
    Audit a;
    for (int e = 0; e < experts; ++e)
        for (int i = 0; i < cpu::H; ++i) {
            const size_t at = (size_t) e * cpu::H + (size_t) i;
            if (std::memcmp(&got[at], &sentinel, 4) == 0) {
                ++a.missed;
                continue;
            }
            if (std::memcmp(&got[at], &ref[at], 4) != 0) ++a.different;
        }
    return a;
}
}  // namespace

int main() {
    std::vector<uint8_t> first, repeated, different;
    fx::make_blob(first, 0x12345678u);
    fx::make_blob(repeated, 0x12345678u);
    fx::make_blob(different, 0x87654321u);
    check(first == repeated, "same seed generates identical bytes");
    check(fx::digest(first) == 0xFBBEB4D066A32252ull, "independent fixture digest");
    check(first != different, "different seed generates different bytes");
    check(first.size() == cpu::BLOB, "fixture uses the complete expert blob");
    check(fx::half_at(first, fx::scale_offset(0)) == 0x0001, "fixture includes a minimum subnormal scale");
    check(fx::half_at(first, fx::scale_offset(131)) == 0x0000, "fixture includes a zero scale");
    check(fx::half_at(first, fx::scale_offset(137)) == 0x8001, "fixture includes a signed subnormal scale");

    if (!cpu::cpu_features().usable()) {
        std::printf("expert_synthetic_test: %d checks, %d negative controls, %d failures, 1 SKIPPED (%s)\n",
                    checks, negative_controls, failures, cpu::cpu_features().reason());
        return failures == 0 ? 77 : 1;
    }

    const int experts = 4;
    const uint32_t seeds[experts] = {0x12345678u, 0x87654321u, 9u, 99u};
    std::vector<std::vector<uint8_t>> blobs((size_t) experts);
    for (int e = 0; e < experts; ++e) fx::make_blob(blobs[(size_t) e], seeds[e]);

    std::vector<float> x;
    fx::make_activation(x, 0x42u);
    cpu::ActQ act;
    cpu::act_quant_q8_1(x.data(), cpu::H, act);
    cpu::ExpertScratch scratch;

    // VNNI and the scalar oracle receive the same quantized activations at both projections.
    std::vector<float> parity_reference, parity_vnni;
    for (int e = 0; e < 2; ++e) {
        std::vector<float> vnni(cpu::H), scalar_q(cpu::H), scalar_fp(cpu::H);
        cpu::s2_expert_vnni_q(blobs[(size_t) e].data(), act, vnni.data(), scratch);
        cpu::s2_expert_scalar(blobs[(size_t) e].data(), x.data(), scalar_q.data(), true);
        cpu::s2_expert_scalar(blobs[(size_t) e].data(), x.data(), scalar_fp.data(), false);
        const double kernel_error = rel_l1(scalar_q.data(), vnni.data(), cpu::H);
        check(kernel_error <= 3e-3, "VNNI/scalar parity expert " + std::to_string(e));
        const double contract_error = rel_l1(scalar_fp.data(), scalar_q.data(), cpu::H);
        check(contract_error > 1e-4, "activation contract is observable expert " + std::to_string(e));
        if (e == 0) { parity_reference = scalar_q; parity_vnni = vnni; }
        std::printf("expert_synthetic_test: expert %d kernel rel %.3e, contract rel %.3e\n", e, kernel_error,
                    contract_error);
    }

    // Corrupt one ordinary down-projection scale and compare against the uncorrupted scalar reference.
    // A down scale affects the final dot directly, so intermediate activation rounding cannot hide the mutation.
    std::vector<uint8_t> wrong_scale = blobs[0];
    const size_t wrong_offset = fx::down_scale_offset(8);
    const uint16_t old_scale = fx::half_at(wrong_scale, wrong_offset);
    fx::put_half(wrong_scale.data() + wrong_offset, 0x4000);  // 2.0, far from the generated small scale
    const uint16_t new_scale = fx::half_at(wrong_scale, wrong_offset);
    std::vector<float> wrong_output(cpu::H);
    cpu::s2_expert_vnni_q(wrong_scale.data(), act, wrong_output.data(), scratch);
    size_t changed_outputs = 0;
    for (int i = 0; i < cpu::H; ++i)
        if (std::memcmp(&wrong_output[(size_t) i], &parity_vnni[(size_t) i], 4) != 0) ++changed_outputs;
    const double wrong_error = rel_l1(parity_reference.data(), wrong_output.data(), cpu::H);
    std::printf("expert_synthetic_test: wrong-scale %04x -> %04x, %zu outputs changed, rel %.3e\n",
                old_scale, new_scale, changed_outputs, wrong_error);
    negative_check(changed_outputs > 0 && std::isfinite(wrong_error) && wrong_error > 3e-3,
                   "wrong expert scale fails parity");

    // Serial references for the pool, followed by a real batch and a real short batch that leaves job 3 untouched.
    std::vector<float> serial((size_t) experts * cpu::H);
    for (int e = 0; e < experts; ++e)
        cpu::s2_expert_vnni_q(blobs[(size_t) e].data(), act, serial.data() + (size_t) e * cpu::H, scratch);

    cpu::ExpertPool pool(2, false, true);
    std::vector<cpu::ExpertJob> jobs((size_t) experts);
    const float sentinel = -1.2345e33f;
    std::vector<float> got((size_t) experts * cpu::H, sentinel);
    for (int e = 0; e < experts; ++e) {
        jobs[(size_t) e].blob = blobs[(size_t) e].data();
        jobs[(size_t) e].act = &act;
        jobs[(size_t) e].out = got.data() + (size_t) e * cpu::H;
        jobs[(size_t) e].weight = 0.1f * (float) (e + 1);
        jobs[(size_t) e].slot = e;
    }
    pool.run(jobs.data(), experts);
    const Audit good = audit_outputs(got, serial, experts, sentinel);
    check(good.missed == 0, "pool executes every synthetic job");
    check(good.different == 0, "pool matches serial synthetic outputs bit for bit");

    std::fill(got.begin(), got.end(), sentinel);
    pool.run(jobs.data(), experts - 1);
    const Audit skipped = audit_outputs(got, serial, experts, sentinel);
    negative_check(skipped.missed == cpu::H, "skipped pool job leaves a detectable sentinel");

    std::printf("expert_synthetic_test: %d checks, %d negative controls, %d failures, 2 parity cases, 4 pool jobs, 0 SKIPPED\n",
                checks, negative_controls, failures);
    return failures == 0 ? 0 : 1;
}
