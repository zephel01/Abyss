// include/strata/kernels/cpu/native_expert.hpp - plan v0.3 P6: one routed expert in its GGUF form on the CPU.
//
// The IQ2_XS / IQ3_XXS model files keep their experts in i-quant formats (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
// IQ3_S gate/up; Q2_0 or IQ4_NL down) whose values cannot be re-expressed in the Q2_0 pack form.  A native expert
// blob is the three GGUF slices back to back, [gate rows | up rows | down rows], and the arithmetic is ggml-cpu's
// own (`ggml_get_type_traits_cpu`): the activation is quantized with the weight type's `vec_dot_type` and each row
// is one `vec_dot`, exactly what llama.cpp's CPU backend computes for the same tensor.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace strata::kernels::cpu {

/// Bytes of the largest quantized activation any native layer uses.  qwen4exp: 2560 values as
/// Q8_K (10 x 292 = 2604); glm5-next: 4096 values as Q8_K (16 x 260 = 4164).
inline constexpr size_t kNativeActBytes = 8192;
/// Bytes of the largest quantized down activation.  qwen4exp: 640 values as Q8_0/Q8_K (1024);
/// glm5-next: 2048 values as Q8_K (8 x 260 = 2084).  (NemoChonk's 4096 values do not fit: native_fmt's device_only)
inline constexpr size_t kNativeHBytes = 4096;

/// One layer's native expert geometry.
struct NativeFmt {
    int gu_type = -1, d_type = -1;      ///< ggml types of gate (and of up when up_type is the same) and of down
    int up_type = -1;                   ///< up's ggml type: gu_type except in a mixed layer (unsloth's UD-IQ1_S
                                        ///< Qwen3.8: IQ2_S gate + IQ2_XXS up) - both share one activation format
    int gu_act = -1, d_act = -1;        ///< their vec_dot_type (the activation formats)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       ///< bytes per weight row (gu_row: gate's)
    size_t up_row = 0;                  ///< bytes per up row (gu_row unless mixed)
    size_t up_off = 0, down_off = 0;    ///< inside the blob
    size_t bytes = 0;                   ///< the whole blob
    size_t act_bytes = 0, h_bytes = 0;  ///< quantized activation sizes (n_embd of gu_act, n_ff of d_act)
    /// gate and up of different types: every gate/up kernel takes each role at its own type
    bool mixed() const { return up_type >= 0 && up_type != gu_type; }
};

/// native_experts.txt's gate/up field: "T" (gate and up both T) or "G,U" (a mixed layer, tools/iq_pack.py).
/// false when the field is neither.
bool parse_gu_field(const std::string& field, int& gate_type, int& up_type);

/// Whether this build has the ggml-cpu path.
bool native_experts_available() noexcept;
/// Fills `f` for a layer; false (with a reason) when ggml-cpu has no dot product for a type.
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err);
/// ... with up at its own type (up_type == gu_type: the same as above).  Gate and up must share the activation
/// format (vec_dot_type), so one quantized activation serves both.
/// device_only: the layout alone - neither the pool's buffer limits (kNativeActBytes / kNativeHBytes) nor one
/// activation format for gate and up - are not checked.  For a
/// layer whose caller holds the activations in buffers of its own size (NemoChonk: n_ff 4096's down activation is
/// past kNativeHBytes in every format - Q8_0 4352 B, Q8_K 4672; the decode's CPU lane sizes its h buffers from
/// h_bytes, FastState::cpu_hb) or that the CPU never computes.
bool native_fmt(int gu_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                bool device_only = false);

/// A layer with NO up role (NemoChonk: ReLU^2 experts, the blob is [gate rows | down rows] - the "gate" rows are the
/// model's up rows): up_row 0, down right after the gate rows.  The gate/up kernels read no up row under the ReLU^2
/// limit (-3), so nothing lies between the two parts.
void native_fmt_no_up(NativeFmt& f);
/// x (n_embd floats) -> the gate/up activation (act_bytes).
void native_quant_act(const NativeFmt& f, const float* x, void* dst);
/// The gate/up activation's blocks (n_embd / its block size), and blocks [b0, b1) of it alone - the same bytes
/// native_quant_act writes there (every block is quantized on its own)
int64_t native_act_blocks(const NativeFmt& f);
void native_quant_act_blocks(const NativeFmt& f, const float* x, void* dst, int64_t b0, int64_t b1);
/// ... and the same for the down activation (n_ff values of d_act)
int64_t native_h_blocks(const NativeFmt& f);
void native_quant_h_blocks(const NativeFmt& f, const float* h, void* dst, int64_t b0, int64_t b1);
/// h (n_ff floats) -> the down activation (h_bytes).
void native_quant_h(const NativeFmt& f, const float* h, void* dst);

/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]) for rows r in [r0, r1), `nt` tokens.
void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1);
/// Split-base variants for files whose gate/up/down tensors are NOT adjacent (the unsloth
/// GLM-5.3-FF shards interleave other tensors between them).  One token: ggml-cpu's dot per row.
/// Several tokens (a verify window's tokens sharing an expert, a prompt's CPU rows): the
/// multi-token kernels (iq_avx512 / iq_avx2: IQ2_*, IQ3_*, IQ4_XS, Q4_K, Q5_K) when they give
/// ggml's results bit for bit - checked once per type (native_multi_rows_exact) - so a window
/// computes exactly what its tokens one at a time would; STRATA_GLM_CPU_MT=0 keeps ggml's
/// dots.  swiglu_limit is GLM's swiglu clamp (gate clamped above, up both sides; +infinity =
/// qwen4exp's plain path) - the same semantics as the device grouped path, so the two agree.
void native_gu_rows_split(const NativeFmt& f, const uint8_t* gate_base, const uint8_t* up_base,
                          const void* const* act, int nt, float* const* ff, int r0, int r1,
                          float swiglu_limit = std::numeric_limits<float>::infinity(), float scale = 1.0f);
void native_down_rows_split(const NativeFmt& f, const uint8_t* down_base, const void* const* hq,
                            int nt, float* const* out, int r0, int r1);
/// Whether the split variants take the multi-token kernels for this weight type here (the CPU has
/// them, they are not switched off, and they matched ggml-cpu's dot bit for bit on synthetic rows).
bool native_multi_rows_exact(int ggml_type);
/// out[t][r] = down_r . hq[t] for rows r in [r0, r1).
void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1);

}  // namespace strata::kernels::cpu
