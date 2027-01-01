// include/strata/kernels/ling_fitq2_moe.hpp - FITQ 2.0 routed expert projections for Ling-3.3-flash.
//
// A layer's experts share one blob layout: [gate | up | down], each part [w | s_row | out_signs], pieces
// 16-byte aligned as TensorFold loads them.  The layer's input rotation masks (gate/up and down) are shared
// by the layer and stay in the engine's sign arena.  The kernels are a port of TensorFold's ling_fitq2.cuh /
// ling_fitq2_mma.cuh (cantkow/TensorFold, Apache-2.0), addressed by the engine's route plan (one blob pointer
// per routed entry) instead of TensorFold's ExpertDesc array.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace strata::kernels::fitq {

inline uint64_t moe_payload_bytes(int n, int k, int code) {
    if (code == 15) return (uint64_t) n * (uint64_t) k;
    static constexpr int kTileWords[15] = {4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48};
    if (code < 0 || code >= 15 || n <= 0 || k <= 0 || n % 16 || k % 16) return 0;
    return (uint64_t) (k / 16) * (uint64_t) (n / 16) * (uint64_t) kTileWords[code] * 4u;
}

inline uint64_t moe_sign_bytes(int n) { return 4u * ((uint64_t) (n + 31) / 32u); }

inline size_t moe_align16(size_t v) { return (v + 15u) & ~(size_t) 15u; }

/// Byte layout of one FITQ 2.0 expert blob.  Roles: 0 gate, 1 up, 2 down.
struct ExpertLayout {
    size_t w_off[3] = {0, 0, 0};
    size_t s_off[3] = {0, 0, 0};
    size_t os_off[3] = {0, 0, 0};
    size_t w_bytes[3] = {0, 0, 0};
    size_t s_bytes[3] = {0, 0, 0};
    size_t os_bytes[3] = {0, 0, 0};
    size_t part_off[3] = {0, 0, 0};
    size_t part_bytes[3] = {0, 0, 0};
    size_t blob_bytes = 0;
    int n[3] = {0, 0, 0};
    int k[3] = {0, 0, 0};
    int code[3] = {0, 0, 0};
    float unit[3] = {0.0f, 0.0f, 0.0f};
    int rot_in[3] = {0, 0, 0};
    int rot_out[3] = {0, 0, 0};
};

/// The layout of one layer's experts from the pack descriptor's layer record.  Gate and up share the
/// descriptor's gu fields, down uses dn; the layer carries one input/output rotation pair for all three.
inline ExpertLayout make_expert_layout(int n_gu, int k_gu, int gu_code, float gu_unit, int n_dn, int k_dn,
                                       int dn_code, float dn_unit, int rot_in, int rot_out) {
    ExpertLayout L{};
    const int n[3] = {n_gu, n_gu, n_dn};
    const int k[3] = {k_gu, k_gu, k_dn};
    const int code[3] = {gu_code, gu_code, dn_code};
    const float unit[3] = {gu_unit, gu_unit, dn_unit};
    size_t at = 0;
    for (int r = 0; r < 3; ++r) {
        L.n[r] = n[r];
        L.k[r] = k[r];
        L.code[r] = code[r];
        L.unit[r] = unit[r];
        L.rot_in[r] = rot_in;
        L.rot_out[r] = rot_out;
        at = moe_align16(at);
        L.part_off[r] = at;
        L.w_bytes[r] = (size_t) moe_payload_bytes(n[r], k[r], code[r]);
        L.s_bytes[r] = (size_t) (4ull * (uint64_t) n[r]);
        L.os_bytes[r] = rot_out > 1 ? (size_t) moe_sign_bytes(n[r]) : 0u;
        at = moe_align16(at);
        L.w_off[r] = at;
        at += L.w_bytes[r];
        at = moe_align16(at);
        L.s_off[r] = at;
        at += L.s_bytes[r];
        if (L.os_bytes[r] > 0) {
            at = moe_align16(at);
            L.os_off[r] = at;
            at += L.os_bytes[r];
        } else {
            L.os_off[r] = 0;
        }
        at = moe_align16(at);
        L.part_bytes[r] = at - L.part_off[r];
    }
    L.blob_bytes = at;
    return L;
}

/// One token's routed-expert plan: plan_ptr[i] is the blob address of route entry i (0: entry skipped),
/// plan_w[i] its route weight.  The layer's signs and layout are shared by all entries.
struct MoeArgs {
    const unsigned long long* plan_ptr = nullptr;
    const float* plan_w = nullptr;
    ExpertLayout lay;
    const uint32_t* gu_sign_in = nullptr;
    const uint32_t* dn_sign_in = nullptr;
    int k = 8;
    int n_embd = 4096;
    int n_ff = 1280;
    float limit = 0.0f;   // positive SwiGLU clamp; <= 0: none
};

/// Allocates the per-device decode scratch for the MoE kernels (call before any graph capture).
bool prepare_moe(int max_k, int max_n_embd, int max_n_ff);

/// Gate/up over the planned experts -> clamped SwiGLU -> down input rotation (internal scratch).
bool moe_gate_up(const MoeArgs& a, const float* x, cudaStream_t s);

/// Down over the planned experts, weighted sum over the route plan + shared expert (when sh_out != nullptr) -> out.
bool moe_down(const MoeArgs& a, const float* sh_out, float* out, cudaStream_t s);

/// One expert's prefill rows (code 7, rot_in = rot_out = 128): gate/up MMA -> epilogue -> down MMA -> epilogue ->
/// BF16-rounded float rows at out + r * out_ld (r = 0..rows-1, row ids from row_tok[r]).
struct PromptExpert {
    const uint8_t* w[3] = {nullptr, nullptr, nullptr};
    const float* s[3] = {nullptr, nullptr, nullptr};
    const uint32_t* os[3] = {nullptr, nullptr, nullptr};
    const uint32_t* gu_sign_in = nullptr;
    const uint32_t* dn_sign_in = nullptr;
    float unit[3] = {0.0f, 0.0f, 0.0f};
    float limit = 0.0f;
    int n_embd = 0;
    int n_ff = 0;
};
bool prompt_expert(const float* x_tokens, int x_stride, const int* row_tok, int rows, const PromptExpert& e, float* out,
                   int out_ld, cudaStream_t s);

}  // namespace strata::kernels::fitq
