// include/strata/kernels/cpu/fitq_cpu.hpp - CPU lane primitives for FITQ 2.0 routed experts (fq2p5, rot 128).
#pragma once

#include <cstdint>

namespace strata::kernels::cpu {

struct FitqCpuExpert {
    const uint8_t* w[3] = {nullptr, nullptr, nullptr};   // gate/up/down code-7 payloads
    const float* s[3] = {nullptr, nullptr, nullptr};     // s_row
    const uint32_t* os[3] = {nullptr, nullptr, nullptr}; // out_signs
};

struct FitqAct8 {
    float scale = 0.0f;
    int sum = 0;   // sum of the int8 values over the vector
};

bool fitq_cpu_available();

void fitq_rot_in(const float* x, const uint32_t* sign, float* out, int k);
FitqAct8 fitq_quant_act8(const float* x, int k, int8_t* out);
void fitq_gu_tile8(const FitqCpuExpert& e, const int8_t* x8, FitqAct8 act, float* pg, float* pu, int n_ff, int n_embd,
                   int tile, int half);
void fitq_gu_epilogue_block(const FitqCpuExpert& e, const float* pg, const float* pu, const uint32_t* dn_sign,
                            int n_ff, int block, float unit, float limit, float* act);
void fitq_dn_tile8(const FitqCpuExpert& e, const int8_t* act8, FitqAct8 act, float* pd, int n_embd, int n_ff,
                   int tile, int half);
void fitq_dn_combine_block(const FitqCpuExpert* e, const float* const* pd, const float* weights, int ne,
                           int n_embd, int block, float unit, float* out);

}  // namespace strata::kernels::cpu
