// src/core/glm_model.cpp - the glm5-next runner.  See glm_model.hpp for the contract.
//
// Everything below is the parity test's PROVEN arithmetic (glm_layer_parity) promoted into a
// persistent-state runner, plus the small glue kernels the test did on the host:
//
//   gemv_bias   one thread per (out, token), an optional bias and an alpha (the indexer weights'
//               1/sqrt(key_dim * heads) prescale rides here)
//   rms/layer   one block per token for the reduction, then the weighted write
//   l2_heads    the GDN l2 norm, per (head, token) - q and k only, v is NOT normalized
//   sigmoid     in place, for beta
//   axpy/add    the MoE accumulate and the moe+shared sum
//   mean        the head's plain mean over the hc streams
//   q_absorb    q_h through wk_b into the latent space, one thread per (c, h, t)
//
// The streaming shape: ONE TOKEN AT A TIME through every layer, state carried in the state arena.
// The DSA caches are append-only (latent column per token; a pool's key when its last member
// lands), so a batched call is literally the same per-token steps as single-token calls - which
// is what glm_model_test's batched-vs-streamed equivalence pins.
#include "glm_fast_state.hpp"
#include "glm_fitq_table.hpp"
#include "shard_io.hpp"
#include "strata/core/knobs.hpp"

#include "strata/kernels/glm_dsa.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/token_ban.hpp"
#include "strata/kernels/qwen35_fast.hpp"
#include "strata/kernels/laguna_fast.hpp"
#include "strata/kernels/inkling_fast.hpp"
#include "strata/kernels/glm_ffn.hpp"
#include "strata/kernels/glm_hc.hpp"
#include "strata/kernels/glm_kda.hpp"
#include "strata/kernels/router_sigmoid.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include "strata/qtypes.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <filesystem>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <tuple>
#include <thread>
#include <map>
#include <atomic>
#include <functional>
#include <sstream>
#include <memory>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <sys/stat.h>
#include <cstdlib>
#include <cstring>
#include <numeric>

// the GGUF shards a pack serves from, in order: native_experts.txt's header names shard 1 (they sit NEXT TO the pack;
// the siblings follow its -NNNNN-of-MMMMM pattern)
bool pack_shard_names(const std::string& pack_dir, std::vector<std::string>& shard_names, std::string& err) {
    shard_names.clear();
    std::ifstream ne(pack_dir + "/native_experts.txt");
    if (!ne) {
        err = "pack: cannot open " + pack_dir + "/native_experts.txt";
        return false;
    }
    std::string line;
    while (std::getline(ne, line)) {
        if (line.rfind("#", 0) == 0 && line.find("absolute offsets in ") != std::string::npos) {
            const std::string key = "absolute offsets in ";
            const size_t a = line.find(key) + key.size();
            const size_t b = line.find(',', a);
            shard_names.push_back(line.substr(a, b == std::string::npos ? line.size() : b - a));
        }
    }
    if (shard_names.empty()) {
        err = "pack: native_experts.txt names no source shards";
        return false;
    }
    // the header names only shard 1; the siblings follow the -NNNNN-of-MMMMM pattern
    const std::string first = shard_names[0];
    const size_t of = first.find("-of-");
    if (of != std::string::npos) {
        const size_t sdash = first.rfind("-", of - 1);   // the dash that starts this shard's number
        const std::string stem = first.substr(0, sdash);
        const int total = std::atoi(first.c_str() + of + 4);
        shard_names.clear();
        // (V4.1: a shard holding only the Engram table may be left undownloaded when engram.txt reads the table from
        // another GGUF - iq_pack.py --engram, e.g. orcarouter's Mix-256G 00002 = unsloth's IQ4_NL table)
        // (Qwen4: ple_table.txt - shard 2 holds only the PLE table, read from unsloth's engram/ file instead)
        const bool engram_elsewhere = std::ifstream(pack_dir + "/engram.txt").good() ||
                                      std::ifstream(pack_dir + "/ple_table.txt").good();
        for (int i = 1; i <= total; ++i) {
            char buf[512];
            std::snprintf(buf, sizeof(buf), "%s-%05d-of-%05d.gguf", stem.c_str(), i, total);
            if (i > 1 && engram_elsewhere && !std::ifstream(pack_dir + "/../" + buf).good()) {
                std::fprintf(stderr, "pack: %s is not there - the Engram table is read from engram.txt's file\n", buf);
                continue;
            }
            shard_names.push_back(buf);
        }
    }
    return true;
}
// (q4x_drafter.cu: Qwen4's MTP block from the model's own shards)
namespace strata::core {
bool glm_pack_shard_names(const std::string& pack_dir, std::vector<std::string>& shard_names, std::string& err) {
    return pack_shard_names(pack_dir, shard_names, err);
}
}  // namespace strata::core

// tools/exl3_pack.py's exl3.txt (an EXL3 pack; absent for a GGUF pack): the safetensors files, the EXL3 matrices
// (index rows of kind x) and every routed expert's nine pieces.  false + empty err: no such file.
namespace {
struct Exl3Table {
    std::vector<std::string> files;
    struct Mat {
        int file = 0;
        uint64_t tr = 0, suh = 0, svh = 0;
        int k = 0, n = 0, K = 0, cb = 2;
        uint64_t vram() const {   // as load_pack uploads it: each piece 256-aligned
            const auto up = [](uint64_t b) { return (b + 255u) & ~(uint64_t) 255u; };
            return up((uint64_t) k * n * K / 8) + up(2 * (uint64_t) k) + up(2 * (uint64_t) n);
        }
    };
    std::map<std::string, Mat> mats;
    struct Layer {
        int cb = -1, K[3] = {0, 0, 0}, k[3] = {0, 0, 0}, n[3] = {0, 0, 0};
        std::vector<int> file;        // [9 e + 3 r + j]
        std::vector<uint64_t> off;
        uint64_t part(int r) const { return (uint64_t) k[r] * n[r] * K[r] / 8 + 2 * (uint64_t) k[r] + 2 * (uint64_t) n[r]; }
        uint64_t blob() const { return 2 * part(0) + part(2); }
    };
    std::map<int, Layer> layers;
};
}  // namespace

static bool exl3_table(const std::string& pack_dir, Exl3Table& t, std::string& err, int n_expert = 0) {
    err.clear();
    std::ifstream f(pack_dir + "/exl3.txt");
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string what;
        ss >> what;
        if (what == "file") {
            int i = -1;
            std::string nm;
            if (!(ss >> i >> nm) || i != (int) t.files.size()) {
                err = "exl3.txt: bad file line: " + line;
                return false;
            }
            t.files.push_back(nm);
        } else if (what == "mat") {
            std::string nm;
            Exl3Table::Mat m;
            if (!(ss >> nm >> m.file >> m.tr >> m.suh >> m.svh >> m.k >> m.n >> m.K >> m.cb) || m.file < 0 ||
                m.file >= (int) t.files.size()) {
                err = "exl3.txt: bad mat line: " + line;
                return false;
            }
            t.mats[nm] = m;
        } else if (what == "layer") {
            int il = -1;
            Exl3Table::Layer L;
            uint64_t gu = 0, dn = 0;
            if (!(ss >> il >> L.cb >> L.K[0] >> L.K[1] >> L.K[2] >> L.k[0] >> L.n[0] >> L.k[2] >> L.n[2] >> gu >> dn)) {
                err = "exl3.txt: bad layer line: " + line;
                return false;
            }
            L.k[1] = L.k[0];
            L.n[1] = L.n[0];
            if (L.part(0) != gu || L.part(2) != dn) {
                err = "exl3.txt: layer " + std::to_string(il) + "'s part sizes disagree with its shapes";
                return false;
            }
            if (n_expert > 0) {
                L.file.assign((size_t) n_expert * 9, -1);
                L.off.assign((size_t) n_expert * 9, 0);
            }
            t.layers[il] = std::move(L);
        } else if (what == "e") {
            if (n_expert <= 0) continue;   // the sizing passes need the layers only
            int il = -1, e = -1;
            ss >> il >> e;
            auto it = t.layers.find(il);
            if (it == t.layers.end() || e < 0 || e >= n_expert) {
                err = "exl3.txt: expert line for an unknown layer / expert: " + line;
                return false;
            }
            for (int j = 0; j < 9; ++j) {
                int fi = -1;
                uint64_t off = 0;
                if (!(ss >> fi >> off) || fi < 0 || fi >= (int) t.files.size()) {
                    err = "exl3.txt: bad expert line: " + line;
                    return false;
                }
                it->second.file[(size_t) e * 9 + (size_t) j] = fi;
                it->second.off[(size_t) e * 9 + (size_t) j] = off;
            }
        }
    }
    for (const auto& kv : t.layers)
        for (size_t i = 0; i < kv.second.file.size(); ++i)
            if (kv.second.file[i] < 0) {
                err = "exl3.txt: layer " + std::to_string(kv.first) + " lacks expert " + std::to_string(i / 9);
                return false;
            }
    return true;
}

// a dense row's VRAM bytes as load_pack uploads it (0: not uploaded), and how: the fast path keeps the pack's big BF16
// rows (kind 4) BF16 and the natively served rows (kind 0) quantized, dequantizes the rest to F32, and leaves
// token_embd on the host (the embedding row is dequantized there from the shard mapping)
// a natively served tensor's rows: every dimension past the first (ISTA-DASLab's GSQ-RCO V4.1 GGUFs keep the grouped
// output LoRA as [4096, 1024, 8] where unsloth's is [4096, 8192] - the same bytes; reading shape[1] alone uploaded a
// group of eight and the answers came out as noise)
static int native_rows(const strata::TensorInfo* t) {
    int64_t n = 1;
    for (size_t i = 1; i < t->shape.size(); ++i) n *= (int64_t) t->shape[i];
    return (int) n;
}

// STRATA_GLM_DENSE_Q8 (default on; =0: the BF16 rows as before): glm5's pack rows that dense.bin carries as BF16 but
// the GGUF stores as Q8_0 - the mHC mixes, KDA's f/g/beta projections, the indexer's k / gate / q_b, MLA's absorbed
// k_b / v_b - go to the device as the GGUF's own Q8_0 blocks: half the bytes every token reads (GLM-5.3-Flash: 0.79 ->
// 0.42 GB), and exactly llama.cpp's weights (the BF16 expansion rounded each d * q).  The NextN block keeps BF16.
static bool dense_q8_env() {
    static const bool on = [] {
        const char* v = getenv("STRATA_GLM_DENSE_Q8");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}
static bool dense_q8_row(const std::string& name, const std::string& kind, const strata::TensorInfo* t, bool fast,
                         bool glm5) {
    if (!fast || !glm5 || kind != "4" || t == nullptr || t->type != 8 || t->shape.empty() || t->shape[0] % 32 != 0 ||
        name.rfind("blk.", 0) != 0 || !dense_q8_env())
        return false;
    static const char* const kNames[] = {".hc_attn_fn.weight", ".hc_ffn_fn.weight", ".ssm_f_a.weight", ".ssm_g_a.weight",
                                         ".ssm_f_b.weight", ".ssm_g_b.weight", ".ssm_beta.weight",
                                         ".indexer.attn_k.weight", ".indexer_compressor_gate.weight",
                                         ".indexer.attn_q_b.weight", ".attn_k_b.weight", ".attn_v_b.weight"};
    for (const char* n : kNames) {
        const size_t l = std::strlen(n);
        if (name.size() > l && name.compare(name.size() - l, l, n) == 0) return true;
    }
    return false;
}

// MemT-1.0-Flash's quantized memory matrices (tools/memt_flash.py: Q8_0, natively served): they stay in the pack's
// mapping - memt_path.cu's memt4_take copies the read ones into the expert pool while the memory is on and the write
// ones while a replay runs - so a MemT pack with the memory off has the plain backbone's VRAM.  (Nano's are BF16 rows)
static bool memt_host_row(const std::string& name, const std::string& kind) {
    return kind == "0" && name.rfind("blk.", 0) == 0 && name.find(".memt_") != std::string::npos;
}

static uint64_t pack_row_vram(const std::string& name, const std::string& kind, const strata::TensorInfo* t, bool fast,
                              std::string* how = nullptr, bool glm5 = false) {
    if (fast && name == "token_embd.weight") return 0;
    if (fast && memt_host_row(name, kind)) return 0;
    if (dense_q8_row(name, kind, t, fast, glm5)) {
        if (how) *how = " q8";
        return ((uint64_t) t->elements() / 32 * 34 + 255u) & ~(uint64_t) 255u;
    }
    if (t->type == 26) {   // I32 (deepseek4's hash-routing tables): uploaded as they are
        if (how) *how = " i32";
        return ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
    }
    if (fast && kind == "4" && t->elements() >= 65536) {
        if (how) *how = " bf16";
        return ((uint64_t) t->elements() * 2 + 255u) & ~(uint64_t) 255u;
    }
    if (kind != "0" || name == "attn_k_b.weight" || name == "attn_v_b.weight") {
        if (how) *how = " f32";
        return ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
    }
    if (how) *how = " q" + std::to_string((int) t->type);
    return (strata::kernels::native_mmvq_weight_bytes(t->type, (int) t->shape[0], native_rows(t)) + 255u) &
           ~(uint64_t) 255u;
}

// the NextN draft block's dense tensors (blk.<n_layers>.*) as load_mtp keeps them: natively served, BF16, F32
static const char* const kMtpRaw[] = {"attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight",
                                      "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                                      "ffn_down_shexp.weight", "nextn.eh_proj.weight"};
static const char* const kMtpB16[] = {"indexer.attn_k.weight", "indexer_compressor_gate.weight",
                                      "indexer.attn_q_b.weight", "indexer.proj.weight", "ffn_gate_inp.weight",
                                      "attn_k_b.weight", "attn_v_b.weight"};
static const char* const kMtpF32[] = {"attn_norm.weight", "ffn_norm.weight", "attn_q_a_norm.weight",
                                      "attn_kv_a_norm.weight", "indexer.k_norm.weight", "indexer.k_norm.bias",
                                      "indexer_compressor_ape.weight", "exp_probs_b.bias", "nextn.enorm.weight",
                                      "nextn.hnorm.weight", "nextn.shared_head_norm.weight"};
// qwen35moe's NextN block: a full-attention layer and its MoE behind eh_proj (natively served Q8_0), the router, the
// gates and the norms F32; no BF16 projections, no shared head norm (the trunk's output_norm and head)
static const char* const kMtpRawQ35[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                         "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                                         "nextn.eh_proj.weight"};
static const char* const kMtpF32Q35[] = {"attn_norm.weight", "post_attention_norm.weight", "attn_q_norm.weight",
                                         "attn_k_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
                                         "nextn.enorm.weight", "nextn.hnorm.weight"};
// the dense qwen35's (Qwen3.8-27B): the same attention layer with a dense FFN - no router, no experts
static const char* const kMtpRawQ35D[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                          "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "nextn.eh_proj.weight"};
static const char* const kMtpF32Q35D[] = {"attn_norm.weight", "post_attention_norm.weight", "attn_q_norm.weight",
                                          "attn_k_norm.weight", "nextn.enorm.weight", "nextn.hnorm.weight"};
// ling's NextN block (bailingmoe3, STRATA_LING_MTP): an MLA layer and its MoE behind eh_proj, served as stored; the
// router, the norms and the absorbed k_b / v_b as F32 (ling_bind decodes k_b / v_b to F32 rows anyway);
// layer_output_norm is the block's final norm (HF's final_layernorm), the head the trunk's
static const char* const kMtpRawLing[] = {"attn_q.weight", "attn_kv_a_mqa.weight", "attn_gate.weight",
                                          "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                                          "ffn_down_shexp.weight", "nextn.eh_proj.weight"};
static const char* const kMtpF32Ling[] = {"attn_norm.weight", "ffn_norm.weight", "attn_kv_a_norm.weight",
                                          "attn_k_b.weight", "attn_v_b.weight", "ffn_gate_inp.weight",
                                          "exp_probs_b.bias", "nextn.enorm.weight", "nextn.hnorm.weight",
                                          "layer_output_norm.weight"};
// the block's name lists for kind 0 (glm5-next), 1 (qwen35moe), 2 (the dense qwen35), 3 (ling)
static void mtp_names(int kind, std::vector<const char*>& raw, std::vector<const char*>& b16, std::vector<const char*>& f32) {
    if (kind == 3) {
        raw.assign(std::begin(kMtpRawLing), std::end(kMtpRawLing));
        b16.clear();
        f32.assign(std::begin(kMtpF32Ling), std::end(kMtpF32Ling));
    } else if (kind == 2) {
        raw.assign(std::begin(kMtpRawQ35D), std::end(kMtpRawQ35D));
        b16.clear();
        f32.assign(std::begin(kMtpF32Q35D), std::end(kMtpF32Q35D));
    } else if (kind == 1) {
        raw.assign(std::begin(kMtpRawQ35), std::end(kMtpRawQ35));
        b16.clear();
        f32.assign(std::begin(kMtpF32Q35), std::end(kMtpF32Q35));
    } else {
        raw.assign(std::begin(kMtpRaw), std::end(kMtpRaw));
        b16.assign(std::begin(kMtpB16), std::end(kMtpB16));
        f32.assign(std::begin(kMtpF32), std::end(kMtpF32));
    }
}

// nemochonk's MTP block (STRATA_NC_MTP=1, opt-in): loaded, it drafts for the verify window; off, every token goes the
// token path.  Off by default: on our file (BF16 + MXFP4, 47.9 GB of experts on an RTX 5090 + the RAM tier) the windows
// cost more than they save - 256 greedy tokens, the same text on and off: code 41.6 -> 29.3 tok/s, prose 41.3 -> 33.5,
// Japanese 52.5 -> 43.9 (57-61% of the drafts kept; a window's columns each pull their own RAM-tier experts, the
// dropped columns' too: 28 -> 52 fetches a token on code, and a column costs what a token does)
static bool nc_mtp_env() {
    static const bool on = [] {
        const char* v = getenv("STRATA_NC_MTP");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// ... and the VRAM they take
static bool mtp_dense_vram(const std::function<const strata::TensorInfo*(const std::string&)>& find, int il,
                           int kind, uint64_t& bytes, std::string& err) {
    const std::string P = "blk." + std::to_string(il) + ".";
    bytes = 0;
    std::vector<const char*> raw, b16, f32;
    mtp_names(kind, raw, b16, f32);
    for (const char* n : raw) {
        const strata::TensorInfo* t = find(P + n);
        if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
        bytes += (strata::kernels::native_mmvq_weight_bytes(t->type, (int) t->shape[0], native_rows(t)) + 255u) &
                 ~(uint64_t) 255u;
    }
    for (const char* n : b16) {
        const strata::TensorInfo* t = find(P + n);
        if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
        bytes += ((uint64_t) t->elements() * 2 + 255u) & ~(uint64_t) 255u;
    }
    for (const char* n : f32) {
        const strata::TensorInfo* t = find(P + n);
        if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
        bytes += ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
    }
    return true;
}

namespace strata::core {
namespace {

constexpr int GM_THREADS = 256;

/// gemv_bias_kernel is warp-per-output (one warp per row): the grid must cover `out` WARPS.
constexpr int gm_blocks(int64_t out) { return (int) ((out * 32 + GM_THREADS - 1) / GM_THREADS); }

#define GM_CHECK(call, err)                                                                  \
    do {                                                                                     \
        if ((call) != cudaSuccess) {                                                         \
            (err) = std::string("cuda: ") + #call + ": " + cudaGetErrorString(cudaGetLastError()); \
            return false;                                                                    \
        }                                                                                    \
    } while (0)

__global__ void gemv_bias_kernel(const float* __restrict__ w, const float* __restrict__ x,
                                 const float* __restrict__ bias, float alpha, float* __restrict__ y, int out,
                                 int in, int T) {
    // One WARP per output row (per column), coalesced over k.  The first version put one thread on a
    // whole row: a serial `in`-element dot with a stride-`in` access pattern, ~3 G-MAC/s - measured
    // as 89 ms/token of the GLM decode (the F32-preserved rows: router, KDA gates, indexer).
    const int wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= out * T) return;
    const int t = wid % T;
    const int e = wid / T;
    const float* wr = w + (size_t) e * in;
    const float* xr = x + (size_t) in * t;
    float acc = 0.0f;
    for (int k = lane; k < in; k += 32) acc += wr[k] * xr[k];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[e + (size_t) out * t] = alpha * acc + (bias ? bias[e] : 0.0f);
}

__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                float* __restrict__ y, int dim, int T, float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float acc[GM_THREADS];
    const int tid = threadIdx.x;
    float local = 0.0f;
    for (int e = tid; e < dim; e += blockDim.x) local += x[e + (size_t) dim * t] * x[e + (size_t) dim * t];
    acc[tid] = local;
    __syncthreads();
    for (int span = blockDim.x / 2; span > 0; span >>= 1) {
        if (tid < span) acc[tid] += acc[tid + span];
        __syncthreads();
    }
    const float inv = rsqrtf(acc[0] / (float) dim + eps);
    for (int e = tid; e < dim; e += blockDim.x)
        y[e + (size_t) dim * t] = x[e + (size_t) dim * t] * inv * (w ? w[e] : 1.0f);
}

__global__ void layer_norm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                  const float* __restrict__ b, float* __restrict__ y, int dim, int T,
                                  float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float acc[2 * GM_THREADS];
    float* s_acc = acc;
    float* s_sq = acc + GM_THREADS;
    const int tid = threadIdx.x;
    float local = 0.0f, sq = 0.0f;
    for (int e = tid; e < dim; e += blockDim.x) {
        const float v = x[e + (size_t) dim * t];
        local += v;
        sq += v * v;
    }
    s_acc[tid] = local;
    s_sq[tid] = sq;
    __syncthreads();
    for (int span = blockDim.x / 2; span > 0; span >>= 1) {
        if (tid < span) {
            s_acc[tid] += s_acc[tid + span];
            s_sq[tid] += s_sq[tid + span];
        }
        __syncthreads();
    }
    const float mu = s_acc[0] / (float) dim;
    const float inv = rsqrtf(s_sq[0] / (float) dim - mu * mu + eps);
    for (int e = tid; e < dim; e += blockDim.x)
        y[e + (size_t) dim * t] = (x[e + (size_t) dim * t] - mu) * inv * w[e] + b[e];
}

__global__ void l2_heads_kernel(const float* __restrict__ x, float* __restrict__ y, int dk, int n_head, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_head * T) return;
    const int h = idx % n_head;
    const int t = idx / n_head;
    const float* xt = x + ((size_t) t * n_head + h) * dk;
    float ss = 0.0f;
    for (int e = 0; e < dk; ++e) ss += xt[e] * xt[e];
    const float inv = rsqrtf(ss + 1e-6f);
    float* yt = y + ((size_t) t * n_head + h) * dk;
    for (int e = 0; e < dk; ++e) yt[e] = xt[e] * inv;
}

__global__ void sigmoid_kernel(float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = 1.0f / (1.0f + expf(-x[i]));
}

__global__ void axpy_kernel(float* __restrict__ acc, float alpha, const float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] += alpha * v[i];
}

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = a[i] + b[i];
}

__global__ void mean_streams_kernel(const float* __restrict__ R, float* __restrict__ y, int n_embd, int hc, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_embd * T) return;
    const int t = idx / n_embd;
    const int e = idx % n_embd;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) acc += R[e + (size_t) n_embd * s + (size_t) n_embd * hc * t];
    y[e + (size_t) n_embd * t] = acc / (float) hc;
}

__global__ void q_absorb_kernel(const float* __restrict__ wk_b, const float* __restrict__ q,
                                float* __restrict__ y, int qk_nope, int kv_lora, int n_head, int T) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kv_lora * n_head * T) return;
    const int t = idx / (kv_lora * n_head);
    const int h = (idx / kv_lora) % n_head;
    const int c = idx % kv_lora;
    const float* w = wk_b + (size_t) qk_nope * kv_lora * h;           // (e, c) at e + qk_nope*c
    const float* qh = q + (size_t) qk_nope * h + (size_t) qk_nope * n_head * t;
    float acc = 0.0f;
    for (int e = 0; e < qk_nope; ++e) acc += w[(size_t) e + (size_t) qk_nope * c] * qh[e];
    y[c + (size_t) kv_lora * h + (size_t) kv_lora * n_head * t] = acc;
}

int blocks(int n) { return (n + GM_THREADS - 1) / GM_THREADS; }

__global__ void bias_apply_kernel(float* __restrict__ y, const float* __restrict__ bias, float alpha,
                                  int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = alpha * y[i] + (bias ? bias[i] : 0.0f);
}

float* q8_scratch(size_t bytes) {
    // PER DEVICE: the layer split runs two instances on two devices, and a single shared buffer
    // made the second device's kernels write into the first device's allocation (an out-of-bounds
    // illegal access that compute-sanitizer pinned to quantize_q8_1_kernel)
    static float* buf[64] = {};
    static size_t have[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return nullptr;
    if (have[dev] < bytes) {
        if (buf[dev]) cudaFree(buf[dev]);
        if (cudaMalloc(&buf[dev], bytes) != cudaSuccess) return nullptr;
        have[dev] = bytes;
    }
    return buf[dev];
}

cudaError_t gm_gemv(const strata::core::WSlot& w, const float* x, const float* bias, float alpha, float* y,
                    int out, int in) {
    if (w.type == 0) {
        // warp-per-row: `out` warps of work, not `out` threads
        gemv_bias_kernel<<<gm_blocks(out), GM_THREADS>>>(w.f32, x, bias, alpha, y, out, in, 1);
        return cudaGetLastError();
    }
    if (in % 32) return cudaErrorInvalidConfiguration;
    float* scratch = q8_scratch((size_t)(in / 32) * 64);
    if (!scratch) return cudaErrorMemoryAllocation;
    strata::kernels::quantize_q8_1_rows(x, 1, in, scratch, 0);
    strata::kernels::native_mmvq(w.type, w.q, scratch, y, in, out, 1, cudaStreamLegacy);
    bias_apply_kernel<<<blocks(out), GM_THREADS>>>(y, bias, alpha, out);
    return cudaGetLastError();
}

// dequantize one quantized row tensor to F32 using ggml's trait table
static bool pack_dequant_tensor(const strata::TensorInfo& t, const uint8_t* src, std::vector<float>& dst,
                                std::string& err) {
    const strata::qt::Type ty = (strata::qt::Type) t.type;
    const strata::qt::Traits* tt = strata::qt::traits(ty);
    if (tt == nullptr || tt->to_float == nullptr) {
        err = "pack: no dequantizer for tensor type " + std::to_string(t.type) + " (" + t.name + ")";
        return false;
    }
    // ONE call for the whole tensor: a GGUF tensor's data is contiguous and to_float dequantizes
    // a run of k elements.  (A per-block loop striding by a full tensor ROW per block was the
    // first attempt - every block past the first read from the wrong offset, which showed up as
    // "token 0 works, token 1 is zeros".)
    dst.resize((size_t) t.elements());
    tt->to_float(src, dst.data(), (int64_t) t.elements());
    return true;
}

}  // namespace

std::string expert_counts_path(const std::string& pack_dir) {
    const std::string p = pack_dir + "/expert_counts.txt";
    if (!pack_dir.empty() && std::ifstream(p).good()) return p;
    const char* v = getenv("STRATA_GLM_PRIOR");
    return v != nullptr && v[0] ? std::string(v) : p;
}

// ================================ geometry ================================

// arch 2's end tokens from the tokenizer metadata (Glm5Geometry::eog): eot first (the turn end), then eos, eom
static bool eog_from_gguf(const strata::GgufFile& g, Glm5Geometry& out) {
    out.eog.clear();
    for (const char* k : {"tokenizer.ggml.eot_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eom_token_id"}) {
        const auto* v = g.get(k);
        if (v == nullptr || !v->is_num()) continue;
        const int64_t id = (int64_t) v->num();
        if (id >= 0 && id < out.n_vocab && std::find(out.eog.begin(), out.eog.end(), id) == out.eog.end())
            out.eog.push_back(id);
    }
    return true;
}

bool Glm5Geometry::from_gguf(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    if (g.get("deepseek4.block_count")) return from_gguf_dsv4(g, out, err);
    if (g.get("ernie5_5.block_count")) return from_gguf_dsv4(g, out, err, "ernie5_5.");   // (Xylolabs' ERNIE-5.5 GGUFs)
    if (g.get("deepseek41.num_hidden_layers") || g.get("deepseek41.block_count")) return from_gguf_dsv41(g, out, err);
    if (g.get("qwen35moe.block_count") || g.get("qwen35.block_count") || g.get("sensenova_loop.block_count"))
        return from_gguf_qwen35(g, out, err) && eog_from_gguf(g, out);
    if (g.get("qwen4exp.block_count")) return from_gguf_qwen4exp(g, out, err) && eog_from_gguf(g, out);
    if (g.get("laguna.block_count") || g.get("hy_v3.block_count")) return from_gguf_laguna(g, out, err) && eog_from_gguf(g, out);
    if (g.get("llama.block_count")) return from_gguf_llama(g, out, err) && eog_from_gguf(g, out);
    if (g.get("muse-glimmer.block_count")) return from_gguf_muse(g, out, err) && eog_from_gguf(g, out);
    if (g.get("hy_v4_flash.block_count")) return from_gguf_hy4(g, out, err) && eog_from_gguf(g, out);
    if (g.get("inkling2_loop.block_count") || g.get("inkling2.block_count"))
        return from_gguf_inkling(g, out, err) && eog_from_gguf(g, out);
    if (g.get("bailingmoe3.block_count")) return from_gguf_ling(g, out, err) && eog_from_gguf(g, out);
    if (g.get("raon1.block_count")) return from_gguf_raon(g, out, err) && eog_from_gguf(g, out);
    if (g.get("gigachat4.block_count")) return from_gguf_giga(g, out, err) && eog_from_gguf(g, out);
    if (g.get("glm-loop.block_count")) return from_gguf_ds32(g, out, err) && eog_from_gguf(g, out);
    if (g.get("deepseek32.block_count")) return from_gguf_ds32(g, out, err) && eog_from_gguf(g, out);
    if (g.get("gemma4.block_count")) return from_gguf_gemma4(g, out, err) && eog_from_gguf(g, out);
    if (g.get("nemochonk.block_count")) return from_gguf_nemochonk(g, out, err) && eog_from_gguf(g, out);
    if (g.get("nemotron_h_moe.block_count")) return from_gguf_nemotron_h(g, out, err) && eog_from_gguf(g, out);
    // two spellings in the wild: llama.cpp's canonical "glm5-next" and unsloth's "glm5next" -
    // the KV PREFIX follows the file's own arch string, so it is detected once here
    const std::string p = g.get("glm5next.block_count") ? "glm5next." : "glm5-next.";
    const auto num = [&](const std::string& key, double def, bool& ok) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) {
            if (v->items.empty() || !v->items[0].is_num()) return def;
            return v->items[0].num();
        }
        if (!v->is_num()) return def;
        (void) ok;
        return v->num();
    };
    const auto arr_i = [&](const std::string& key, std::vector<int>& dst, int n_layers) {
        const auto* v = g.get(p + key);
        if (v && v->type == strata::MetaType::ARRAY && v->items.size() >= (size_t) n_layers)
            // the per-layer arrays count ALL blocks (the NextN layer included); the trunk uses
            // the first n_layers entries
            for (int i = 0; i < n_layers; ++i) dst[(size_t) i] = (int) v->items[(size_t) i].u;
        else if (v && v->is_num())
            std::fill(dst.begin(), dst.end(), (int) v->u);
    };
    bool ok = true;
    out.n_embd = (int) num("embedding_length", out.n_embd, ok);
    const int block_count = (int) num("block_count", out.n_layers, ok);
    // the trunk vs the NextN/MTP block: some converters (antirez's) emit an explicit
    // trunk_block_count; others (llama.cpp's, unsloth's) count the MTP layer INSIDE block_count
    // (46 with nextn_predict_layers 1).  Prefer the explicit key, derive otherwise.
    const int trunk_explicit = (int) num("trunk_block_count", 0, ok);
    const int nextn = (int) num("nextn_predict_layers", 0, ok);
    out.nextn = nextn;
    out.n_layers = trunk_explicit > 0 ? trunk_explicit : block_count - nextn;
    out.n_head = (int) num("attention.head_count", out.n_head, ok);
    out.q_lora = (int) num("attention.q_lora_rank", out.q_lora, ok);
    out.kv_lora = (int) num("attention.kv_lora_rank", out.kv_lora, ok);
    out.qk_nope = (int) num("attention.key_length_mla", out.qk_nope, ok);
    out.v_head = (int) num("attention.value_length_mla", out.v_head, ok);
    out.kda_head_dim = (int) num("kda.head_dim", out.kda_head_dim, ok);
    out.d_conv = (int) num("ssm.conv_kernel", out.d_conv, ok);
    out.kda_lb = (float) num("kda.gate_lower_bound", out.kda_lb, ok);
    out.idx_heads = (int) num("attention.indexer.head_count", out.idx_heads, ok);
    out.idx_key = (int) num("attention.indexer.key_length", out.idx_key, ok);
    out.idx_top_k = (int) num("attention.indexer.top_k", out.idx_top_k, ok);
    out.idx_kpool = (int) num("attention.indexer.kpool", out.idx_kpool, ok);
    out.idx_select_tail = (int) num("attention.indexer.kpool_select_tail", out.idx_select_tail, ok);
    out.hc = (int) num("hyper_connection.count", out.hc, ok);
    out.sinkhorn_iters = (int) num("hyper_connection.sinkhorn_iterations", out.sinkhorn_iters, ok);
    out.hc_eps = (float) num("hyper_connection.epsilon", out.hc_eps, ok);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", out.norm_eps, ok);
    out.n_expert = (int) num("expert_count", out.n_expert, ok);
    out.n_exp_used = (int) num("expert_used_count", out.n_exp_used, ok);
    out.n_ff_exp = (int) num("expert_feed_forward_length", out.n_ff_exp, ok);
    out.n_shared = (int) num("expert_shared_count", out.n_shared, ok);
    out.n_ff_dense = (int) num("feed_forward_length", out.n_ff_dense, ok);
    out.dense_lead = (int) num("leading_dense_block_count", out.dense_lead, ok);
    out.w_scale = (float) num("expert_weights_scale", 1.0, ok);
    out.norm_w = (int) num("expert_weights_norm", 1, ok);
    out.swiglu_exp = (float) num("swiglu_clamp_exp", out.swiglu_exp, ok);
    out.swiglu_shexp = (float) num("swiglu_clamp_shexp", out.swiglu_shexp, ok);
    if (const auto* v = g.get(p + "vocab_size")) out.n_vocab = (int) v->u;

    // the layer-type array: 0 marks a KDA (recurrent) layer
    out.n_head_kv.assign((size_t) out.n_layers, 0);
    arr_i("attention.head_count_kv", out.n_head_kv, out.n_layers);

    // the per-layer indexer type (glm5-next.cpp L46-47: optional array, absent means every layer
    // is full; a non-full DSA layer carries no indexer tensors and reuses the previous full
    // layer's selection).  The released GLM-5.3-Flash config is "full" for all 45 layers and this
    // runner implements the full indexer only - a shared-indexer model must be refused, not
    // silently mis-served.  (The llama.cpp loader also asserts these two invariants.)
    out.indexer_full.assign((size_t) out.n_layers, 1);
    arr_i("attention.indexer.types", out.indexer_full, out.n_layers);
    for (int il = 0; il < out.n_layers; ++il) {
        if (!out.is_recr(il) && !out.indexer_full[(size_t) il]) {
            err = "glm5_model: layer " + std::to_string(il) +
                  " uses a shared (non-full) k-pool indexer; this runner implements the full "
                  "indexer only (the released GLM-5.3-Flash is full on every layer)";
            return false;
        }
    }
    if (out.idx_kpool <= 1 || out.idx_top_k % out.idx_kpool != 0) {
        err = "glm5_model: the k-pool indexer requires kpool > 1 and top_k % kpool == 0";
        return false;
    }
    if (!out.idx_select_tail) {
        err = "glm5_model: kpool_select_tail=false is not exercised by any fixture; refuse until "
              "that path is tested (the released config selects the tail)";
        return false;
    }
    // the MLA cache row width follows attention.key_length (the FULL head dim); this runner's
    // latent cache holds exactly kv_lora floats per cell, so a disagreeing key_length means the
    // GGUF's metadata contract is off (deepseek2 convention: key_length = kv_lora + rope)
    if (const auto* v = g.get(p + "attention.key_length")) {
        const double key_length = v->is_num() ? v->num() : (v->items.empty() ? -1 : v->items[0].num());
        if (key_length != (double) out.kv_lora) {
            err = "glm5_model: attention.key_length " + std::to_string(key_length) +
                  " != kv_lora_rank " + std::to_string(out.kv_lora) +
                  " (nope-only MLA holds the bare latent; a rope tail is not supported)";
            return false;
        }
    }
    if (out.qk_nope != out.v_head) {
        err = "glm5_model: this runner assumes the released nope-MLA (qk_nope == v_head)";
        return false;
    }
    if (out.hc != 4) {
        err = "glm5_model: hc != 4 is not supported (the mHC kernels pin 4 streams)";
        return false;
    }
    return true;
}

// qwen35moe: the hparams llama.cpp's loader reads (src/models/qwen35moe.cpp load_arch_hparams) with Ornith-1.5-122B's
// values as defaults.  The fields the shared code reads mean: n_head_kv[il] 0 = a gated delta-net layer, else the
// attention layers' KV heads; n_ff_exp * n_shared = the shared expert's width (n_ff_shexp must equal n_ff_exp);
// gating 2 = softmax top-k; swiglu clamps off (+inf); hc 1 (plain residuals); dense_lead 0
bool Glm5Geometry::from_gguf_qwen35(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    // (the dense qwen35 - Qwen3.8-27B: the same hparams without the experts, feed_forward_length the FFN's width)
    const bool dense = g.get("qwen35moe.block_count") == nullptr;
    const bool loop = g.get("sensenova_loop.block_count") != nullptr;
    const std::string p = loop ? "sensenova_loop." : dense ? "qwen35." : "qwen35moe.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    out.arch = 2;
    out.hc = 1;
    out.n_embd = (int) num("embedding_length", 3072);
    const int block_count = (int) num("block_count", 49);
    out.nextn = (int) num("nextn_predict_layers", 0);
    out.n_layers = block_count - out.nextn;
    out.n_head = (int) num("attention.head_count", 32);
    out.attn_head_kv = (int) num("attention.head_count_kv", 2);
    out.head_dim = (int) num("attention.key_length", 256);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    out.n_rot = (int) num("rope.dimension_count", 64);
    out.rope_base = (float) num("rope.freq_base", 10000000.0);
    if (dense) {
        // every block a dense FFN: dense_lead past the last one (the NextN block included), no experts
        out.n_expert = out.n_exp_used = out.n_ff_exp = out.n_ff_shexp = out.n_shared = 0;
        out.n_ff_dense = (int) num("feed_forward_length", 17408);
        out.dense_lead = block_count + 1;
    } else {
        out.n_expert = (int) num("expert_count", 256);
        out.n_exp_used = (int) num("expert_used_count", 8);
        out.n_ff_exp = (int) num("expert_feed_forward_length", 1024);
        out.n_ff_shexp = (int) num("expert_shared_feed_forward_length", out.n_ff_exp);
        out.n_shared = out.n_ff_shexp > 0 ? 1 : 0;
        out.n_ff_dense = 0;
        out.dense_lead = 0;
    }
    out.d_conv = (int) num("ssm.conv_kernel", 4);
    out.ssm_k_heads = (int) num("ssm.group_count", 16);
    out.ssm_inner = (int) num("ssm.inner_size", 8192);
    out.ssm_state = (int) num("ssm.state_size", 128);
    out.ssm_v_heads = (int) num("ssm.time_step_rank", 64);
    out.gating = 2;
    out.w_scale = (float) num("expert_weights_scale", 1.0);
    out.norm_w = 1;
    out.swiglu_exp = out.swiglu_shexp = INFINITY;
    out.kda_head_dim = out.ssm_state;   // (d_inner() = kda_head_dim * n_head sizes a few generic buffers)
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;   // (the reader keeps only the first items of a long array)
    else
        out.n_vocab = 248320;
    if (dense && (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_ff_dense <= 0 ||
                  out.n_ff_dense % 256 != 0)) {
        err = "qwen35: block_count / embedding_length / feed_forward_length are off (multiples of 256 expected)";
        return false;
    }
    if (!dense && (out.n_layers < 1 || out.n_embd <= 0 || out.n_expert <= 0 || out.n_exp_used < 1 || out.n_exp_used > strata::kernels::glmf::kMaxK)) {
        err = "qwen35moe: block_count / embedding_length / expert_count / expert_used_count are off";
        return false;
    }
    if (out.n_shared != 0 && out.n_ff_shexp != out.n_ff_exp) {
        err = "qwen35moe: the shared expert's width " + std::to_string(out.n_ff_shexp) + " differs from the experts' " +
              std::to_string(out.n_ff_exp) + " (not supported)";
        return false;
    }
    if (out.ssm_v_heads % out.ssm_k_heads != 0 || out.ssm_inner != out.ssm_v_heads * out.ssm_state || out.ssm_state > 128) {
        err = "qwen35moe: ssm.time_step_rank / group_count / inner_size / state_size do not fit the GDN kernels";
        return false;
    }
    if (out.head_dim != 256 || out.n_head % out.attn_head_kv != 0 || out.n_rot <= 0 || out.n_rot > out.head_dim ||
        out.n_rot % 2 != 0) {
        err = "qwen35moe: the attention kernels take head_dim 256, n_head a multiple of head_count_kv, an even n_rot";
        return false;
    }
    // the layer types: attention.recurrent_layers (per block, the NextN block included), else every
    // full_attention_interval-th layer is attention (llama.cpp's rule)
    out.n_head_kv.assign((size_t) out.n_layers, 0);
    if (const auto* v = g.get(p + "attention.recurrent_layers"); v && v->type == strata::MetaType::ARRAY &&
                                                              v->items.size() >= (size_t) out.n_layers) {
        for (int il = 0; il < out.n_layers; ++il) out.n_head_kv[(size_t) il] = v->items[(size_t) il].u != 0 ? 0 : out.attn_head_kv;
    } else {
        const int every = (int) num("full_attention_interval", 4);
        for (int il = 0; il < out.n_layers; ++il) out.n_head_kv[(size_t) il] = (il + 1) % every == 0 ? out.attn_head_kv : 0;
    }
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    {   // YaRN on the attention's RoPE (SenseNova-Loop: factor 2 over 262,144); the plain qwen35 files carry none
        const auto* st = g.get(p + "rope.scaling.type");
        const double f = num("rope.scaling.factor", 1.0);
        if (st != nullptr && st->type == strata::MetaType::STRING && st->s == "yarn" && f > 1.0) {
            out.q35_yarn = true;
            out.yarn_factor = (float) f;
            out.yarn_orig_ctx = (int) num("rope.scaling.original_context_length", 262144);
            out.yarn_beta_fast = (float) num("rope.scaling.yarn_beta_fast", 32.0);
            out.yarn_beta_slow = (float) num("rope.scaling.yarn_beta_slow", 1.0);
        }
    }
    if (const auto* mh = g.get(p + "memt.head_count"); mh != nullptr && mh->is_num()) {   // MemT-1.0-Nano
        out.memt = true;
        out.memt_heads = (int) mh->num();
        out.memt_softcap = (float) num("memt.softcap", 2.0);
        out.memt_eps = (float) num("memt.norm_eps", out.norm_eps);
        out.memt_chunk = (int) num("memt.chunk_tokens", 2048);
        if (out.memt_heads != out.n_head || out.head_dim != 256) {
            err = "memt: the memory takes one head a query head of 256 dims";
            return false;
        }
    }
    // PrismML's Ternary Bonsai (prism.hadamard.*): rotated weights and the activations' transform (Glm5Geometry::prism_*).
    // Fail-closed as PrismML's loader is: a key this engine does not apply refuses the file rather than running wrong math
    if (const auto* hb = g.get("prism.hadamard.block_size"); hb != nullptr) {
        const auto str = [&](const char* k) -> std::string {
            const auto* v = g.get(k);
            return v != nullptr && v->type == strata::MetaType::STRING ? v->s : std::string();
        };
        const int B = hb->is_num() ? (int) hb->num() : 0;
        const std::string sm = str("prism.hadamard.sign_mode");
        if (!dense || loop || B < 32 || B > 1024 || (B & (B - 1)) != 0 ||
            str("prism.hadamard.transform") != "normalized-sylvester-walsh-hadamard" ||
            str("prism.hadamard.axis") != "input-last-dimension" ||
            (sm != "explicit" && sm != "explicit-post" && sm != "identity")) {
            err = "prism: the prism.hadamard keys ask for a transform this engine does not apply (a dense qwen35 file, "
                  "block 32-1024, normalized Sylvester-Walsh-Hadamard over the input dimension)";
            return false;
        }
        out.prism_block = B;
        // explicit-post (LoyalAI's Loyal 6GB): W' = W H S, so the signs multiply after the butterflies (llama.cpp's
        // runtime/llama-cpp-explicit-post.patch in the model's repo: W x = W' (S (H x)))
        out.prism_post = sm == "explicit-post";
        const auto* wn = g.get("prism.hadamard.weight_names");
        if (wn == nullptr || wn->type != strata::MetaType::ARRAY || wn->items.size() != wn->count || wn->count == 0) {
            err = "prism: prism.hadamard.weight_names is missing";
            return false;
        }
        for (const auto& it : wn->items) out.prism_rot.push_back(it.s);
        if (sm == "explicit" || sm == "explicit-post") {
            const auto* sw = g.get("prism.hadamard.sign_widths");
            const auto* sv = g.get("prism.hadamard.sign_values");
            if (sw == nullptr || sv == nullptr || sw->type != strata::MetaType::ARRAY || sv->type != strata::MetaType::ARRAY ||
                sw->items.size() != sw->count || sv->items.size() != sv->count || sw->count == 0) {
                err = "prism: explicit signs without prism.hadamard.sign_widths / sign_values";
                return false;
            }
            size_t off = 0;
            for (const auto& wv : sw->items) {
                const int w = (int) (int64_t) wv.u;
                if (w <= 0 || w % B != 0 || off + (size_t) w > sv->items.size()) {
                    err = "prism: a sign width is off";
                    return false;
                }
                auto& v = out.prism_signs[w];
                v.resize((size_t) w);
                for (int i = 0; i < w; ++i) {
                    const int64_t x = (int64_t) sv->items[off + (size_t) i].u;
                    if (x != 1 && x != -1) { err = "prism: sign values must be +1 / -1"; return false; }
                    v[(size_t) i] = (float) x;
                }
                off += (size_t) w;
            }
            if (off != sv->items.size()) { err = "prism: sign_values length mismatch"; return false; }
        }
        if (const auto* iv = g.get("prism.hadamard.inverse_weight_names"); iv != nullptr) {
            if (iv->type != strata::MetaType::ARRAY || iv->items.size() != iv->count) { err = "prism: inverse_weight_names"; return false; }
            for (const auto& it : iv->items) {
                if (it.s != "token_embd.weight") {
                    err = "prism: " + it.s + " is not an inverse-after-lookup table this engine restores";
                    return false;
                }
                out.prism_inv_embd = true;
            }
        }
        if (const auto* gv = g.get("prism.hadamard.gdn_v_grouped"); gv != nullptr && gv->is_num()) out.prism_gdn_grouped = gv->u != 0;
        // every rotated weight must be one this engine feeds through the transform (prism_* sites); the rest refuse
        static const char* const kKinds[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight",
                                              "attn_gate.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight",
                                              "ffn_down.weight", "ssm_out.weight"};
        for (const auto& n : out.prism_rot) {
            bool ok = n == "output.weight";
            if (!ok && n.rfind("blk.", 0) == 0) {
                const size_t d = n.find('.', 4);
                const int il = d == std::string::npos ? -1 : std::atoi(n.c_str() + 4);
                if (il >= 0 && il < out.n_layers)
                    for (const char* k : kKinds) ok = ok || n.compare(d + 1, std::string::npos, k) == 0;
            }
            if (!ok) { err = "prism: " + n + " is rotated, but this engine does not rotate its input"; return false; }
        }
        // and every trunk layer rotates all of them (the sites rotate a whole input: its consumers must agree); the head
        // may be rotated or plain (Ternary Bonsai: rotated; Loyal 6GB: plain - prism_head); the NextN block none
        std::string miss;
        for (int il = 0; il < out.n_layers; ++il) {
            const std::string P = "blk." + std::to_string(il) + ".";
            const bool rec = out.n_head_kv[(size_t) il] == 0;
            const char* const rk[] = {"attn_qkv.weight", "attn_gate.weight", "ssm_out.weight"};
            const char* const ak[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"};
            const char* const fk[] = {"ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"};
            for (const char* k : rec ? std::vector<const char*>(rk, rk + 3) : std::vector<const char*>(ak, ak + 4))
                if (!out.prism_has(P + k)) miss += P + k + " ";
            for (const char* k : fk)
                if (!out.prism_has(P + k)) miss += P + k + " ";
        }
        out.prism_head = out.prism_has("output.weight");
        // TQ1_0 (Loyal 6GB's ternary weights): the same trits as PTQ1_0 in another order - this engine's kernels read
        // PTQ1_0, so the file is rewritten once (tools/tq1_repack.py, lossless; the setup does it)
        for (const auto& t : g.tensors())
            if (t.type == 34) {
                err = "prism: " + t.name + " is TQ1_0 - rewrite the file with tools/tq1_repack.py (TQ1_0 -> PTQ1_0, the "
                      "same ternary values; ./setup-deepseek.sh --model loyal6gb does it) and pack that file";
                return false;
            }
        if (!miss.empty()) {
            err = "prism: not every trunk weight is rotated (" + miss.substr(0, 300) + ") - this engine rotates whole sites";
            return false;
        }
    }
    if (loop) {   // the looped block: the mHC layer kinds, the second visit's weights the first's
        const auto* ks = g.get(p + "mhc.layer_kinds");
        if ((int) num("mhc.streams", 0) != 2 || ks == nullptr || ks->type != strata::MetaType::ARRAY ||
            ks->items.size() < (size_t) out.n_layers) {
            err = "sensenova_loop: mhc.streams 2 and mhc.layer_kinds (one per layer visit) expected";
            return false;
        }
        out.loop = true;
        out.mhc_kind.assign((size_t) out.n_layers, 0);
        std::vector<int> enters;
        for (int il = 0; il < out.n_layers; ++il) {
            const int k = (int) ks->items[(size_t) il].u;
            if (k != 0 && k != 1 && k != 2 && k != 4) {
                err = "sensenova_loop: mhc layer kind " + std::to_string(k) + " at layer " + std::to_string(il) + " (0 / 1 / 2 / 4 known)";
                return false;
            }
            out.mhc_kind[(size_t) il] = k;
            if (k == 1) enters.push_back(il);
        }
        // two visits of one block: kinds 1, 4.., 2 twice back to back (layer kinds the same per visit)
        bool ok = enters.size() == 2 && enters[1] > enters[0];
        const int sh = ok ? enters[1] - enters[0] : 0;
        for (int il = enters.empty() ? 0 : enters[0]; ok && il < enters[0] + sh; ++il)
            ok = il + sh < out.n_layers && out.mhc_kind[(size_t) il] == out.mhc_kind[(size_t) (il + sh)] &&
                 out.mhc_kind[(size_t) il] != 0 && out.is_recr(il) == out.is_recr(il + sh) &&
                 (out.mhc_kind[(size_t) il] == 2) == (il == enters[0] + sh - 1);
        if (!ok) {
            err = "sensenova_loop: mhc.layer_kinds is not one block visited twice (the layout this runner takes)";
            return false;
        }
        out.loop_lo = enters[1];
        out.loop_shift = sh;
    }
    // QSA (Qwen3.8-27B-QSA): the indexer's geometry, and compress_ratios 4 on the attention layers
    if (dense && g.get(p + "attention.indexer.head_count") != nullptr) {
        const char* qe = getenv("STRATA_Q35_QSA");
        const bool off = qe != nullptr && std::atoi(qe) == 0;
        // compress_ratios 4 on the attention layers that carry an indexer; 0 on a recurrent layer, and 0 on an
        // attention layer kept dense (no indexer tensors). STRATA_Q35_QSA_DENSE_LAYERS=3,31 keeps those attention
        // layers dense too (a test switch: the same file, those layers' indexers unused)
        std::vector<int> keep_dense;
        if (const char* dl = getenv("STRATA_Q35_QSA_DENSE_LAYERS"))
            for (const char* c = dl; *c;) {
                char* e = nullptr;
                const long v = std::strtol(c, &e, 10);
                if (e == c) { ++c; continue; }
                keep_dense.push_back((int) v);
                c = e;
            }
        bool ratios = false;
        std::vector<int> cr((size_t) out.n_layers, 0);
        if (const auto* v = g.get(p + "attention.compress_ratios"); v && v->type == strata::MetaType::ARRAY &&
                                                                    v->items.size() >= (size_t) out.n_layers) {
            ratios = true;
            int n_qsa = 0;
            for (int il = 0; il < out.n_layers; ++il) {
                const bool r = v->items[(size_t) il].is_num() && v->items[(size_t) il].num() != 0;
                if (r && out.n_head_kv[(size_t) il] == 0) ratios = false;   // (an indexer on a recurrent layer)
                const bool q = r && std::find(keep_dense.begin(), keep_dense.end(), il) == keep_dense.end();
                cr[(size_t) il] = q ? 4 : 0;
                n_qsa += q;
            }
            if (n_qsa == 0) ratios = false;
        }
        const int ih = (int) num("attention.indexer.head_count", 4), ik = (int) num("attention.indexer.key_length", 128),
                  it = (int) num("attention.indexer.top_k", 2048);
        static bool said = false;   // (the geometry is read more than once at load)
        if (!ratios || ih != 4 || ik != 128 || it <= 0 || it % 4 != 0) {
            if (!said) std::fprintf(stderr, "qwen35: QSA indexers in the GGUF but not the geometry the kernels take (heads %d, key "
                                 "%d, top_k %d, ratios on the attention layers: %s) - running dense\n", ih, ik, it,
                         ratios ? "yes" : "no");
        } else if (off) {
            if (!said) std::fprintf(stderr, "qwen35: QSA indexers in the GGUF, off by STRATA_Q35_QSA=0 - dense attention\n");
        } else {
            out.qsa27 = true;
            out.comp_ratio = cr;
            out.idx_heads = ih;
            out.idx_key = ik;
            out.idx_top_k = it;
            out.idx_kpool = 4;
        }
        said = true;
    }
    return true;
}

// laguna: the hparams llama.cpp's loader reads (src/models/laguna.cpp load_arch_hparams) with Laguna-S-2.1's values as
// defaults.  On the qwen35moe path (arch 2) with laguna set: n_head_kv[il] the KV heads of every layer (no delta-net),
// lag_heads the q heads per layer (attention.head_count may be an array), the window layers by
// attention.sliding_window_pattern (an array, or a period: a layer is full when il % period == 0), gating 0 (sigmoid
// with exp_probs_b), the dense lead layers' FFN feed_forward_length wide
// hy_v3 (Tencent Hy-MT3-30B-A3B, llama.cpp src/models/hy-v3.cpp, checked against the HF config): read here too, with
// hyv3 set - laguna's layers without the per-head output gate, every layer full attention (no window) of
// attention.head_count heads, RoPE over the whole head (no rope.dimension_count in the GGUF), the dense lead layers told
// by their missing router (no leading_dense_block_count), the sigmoid router's bias stored as blk.N.exp_probs_b
bool Glm5Geometry::from_gguf_laguna(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const bool hyv3 = g.get("hy_v3.block_count") != nullptr;
    const std::string p = hyv3 ? "hy_v3." : "laguna.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    out.arch = 2;
    out.laguna = true;
    out.hc = 1;
    out.n_embd = (int) num("embedding_length", 3072);
    const int block_count = (int) num("block_count", 48);
    out.nextn = 0;
    out.n_layers = block_count;
    out.attn_head_kv = (int) num("attention.head_count_kv", 8);
    out.head_dim = (int) num("attention.key_length", 128);
    const int v_len = (int) num("attention.value_length", 128);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    out.n_rot = (int) num("rope.dimension_count", hyv3 ? out.head_dim : 64);
    out.n_rot_swa = (int) num("rope.dimension_count_swa", out.head_dim);
    out.rope_base = (float) num("rope.freq_base", 500000.0);
    out.rope_base_swa = (float) num("rope.freq_base_swa", out.rope_base);
    out.n_swa = (int) num("attention.sliding_window", 0);
    // YaRN (rope.scaling.type yarn): the full layers only
    const auto* st = g.get(p + "rope.scaling.type");
    const bool yarn = st != nullptr && st->type == strata::MetaType::STRING && st->s == "yarn";
    out.yarn_factor = yarn ? (float) num("rope.scaling.factor", 1.0) : 1.0f;
    out.yarn_orig_ctx = (int) num("rope.scaling.original_context_length", 8192);
    out.yarn_beta_fast = (float) num("rope.scaling.yarn_beta_fast", 32.0);
    out.yarn_beta_slow = (float) num("rope.scaling.yarn_beta_slow", 1.0);
    out.n_expert = (int) num("expert_count", 256);
    out.n_exp_used = (int) num("expert_used_count", 10);
    out.n_ff_exp = (int) num("expert_feed_forward_length", 1024);
    out.n_ff_shexp = (int) num("expert_shared_feed_forward_length", out.n_ff_exp);
    out.n_shared = out.n_ff_shexp > 0 ? 1 : 0;
    out.n_ff_dense = (int) num("feed_forward_length", 12288);
    out.dense_lead = (int) num("leading_dense_block_count", 1);
    if (hyv3) {   // (first_k_dense_replace: the layers before the first router)
        out.hyv3 = true;
        out.dense_lead = 0;
        while (out.dense_lead < out.n_layers && g.find("blk." + std::to_string(out.dense_lead) + ".ffn_gate_inp.weight") == nullptr)
            ++out.dense_lead;
        if (num("nextn_predict_layers", 0) != 0) {
            err = "hy_v3: a NextN block in the GGUF (not served yet: Hy-MT3's GGUFs carry none)";
            return false;
        }
        if (out.n_swa != 0 || g.get(p + "rope.scaling.type") != nullptr) {
            err = "hy_v3: a sliding window or RoPE scaling in the GGUF (Hy-MT3 has neither; not supported)";
            return false;
        }
    }
    out.gating = (int) num("expert_gating_func", 2) == 2 ? 0 : -1;   // (llama.cpp's 2 = sigmoid)
    out.w_scale = (float) num("expert_weights_scale", 1.0);
    out.norm_w = (int) num("expert_weights_norm", 1) != 0 ? 1 : 0;
    out.swiglu_exp = out.swiglu_shexp = INFINITY;
    // no delta-net layers: the GDN scratch at its smallest (qwen35_alloc sizes a few buffers by it)
    out.ssm_state = 32;
    out.ssm_k_heads = out.ssm_v_heads = 1;
    out.ssm_inner = 32;
    out.d_conv = 4;
    out.kda_head_dim = out.head_dim;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = 100352;
    // the q heads per layer
    out.lag_heads.assign((size_t) out.n_layers, (int) num("attention.head_count", 48));
    if (const auto* v = g.get(p + "attention.head_count"); v && v->type == strata::MetaType::ARRAY) {
        if (v->items.size() < (size_t) out.n_layers) {
            err = "laguna: attention.head_count lists fewer heads than layers";
            return false;
        }
        for (int il = 0; il < out.n_layers; ++il) out.lag_heads[(size_t) il] = (int) v->items[(size_t) il].num();
    }
    out.n_head = *std::max_element(out.lag_heads.begin(), out.lag_heads.end());
    // the window layers
    out.lag_swa.assign((size_t) out.n_layers, 0);
    if (out.n_swa > 0) {
        const auto* v = g.get(p + "attention.sliding_window_pattern");
        if (v != nullptr && v->type == strata::MetaType::ARRAY) {
            if (v->items.size() < (size_t) out.n_layers) {
                err = "laguna: attention.sliding_window_pattern lists fewer entries than layers";
                return false;
            }
            for (int il = 0; il < out.n_layers; ++il) out.lag_swa[(size_t) il] = v->items[(size_t) il].u != 0;
        } else {
            const int period = std::max(1, (int) num("attention.sliding_window_pattern", 4));
            for (int il = 0; il < out.n_layers; ++il) out.lag_swa[(size_t) il] = il % period != 0;
        }
    }
    if (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_expert <= 0 || out.n_expert > 512 ||
        out.n_exp_used < 1 || out.n_exp_used > strata::kernels::glmf::kMaxK || out.gating != 0) {
        err = "laguna: block_count / embedding_length / expert_count / expert_used_count / expert_gating_func are off";
        return false;
    }
    if (out.n_shared != 0 && out.n_ff_shexp != out.n_ff_exp) {
        err = "laguna: the shared expert's width differs from the experts' (not supported)";
        return false;
    }
    if (out.head_dim != 128 || v_len != 128 || out.n_rot <= 0 || out.n_rot > 128 || out.n_rot % 2 != 0 ||
        out.n_rot_swa <= 0 || out.n_rot_swa > 128 || out.n_rot_swa % 2 != 0) {
        err = "laguna: the attention kernels take head_dim 128 and even n_rot <= 128";
        return false;
    }
    for (int il = 0; il < out.n_layers; ++il)
        if (out.lag_heads[(size_t) il] <= 0 || out.lag_heads[(size_t) il] % out.attn_head_kv != 0) {
            err = "laguna: a layer's head_count is not a multiple of head_count_kv";
            return false;
        }
    out.n_head_kv.assign((size_t) out.n_layers, out.attn_head_kv);
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// llama (llama.cpp src/models/llama.cpp, a dense file: llm-jp-4.2-8b-thinking).  What the layers do not compute is
// refused: experts, RoPE scaling (its keys or a rope_freqs tensor), biases, other head widths
bool Glm5Geometry::from_gguf_llama(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "llama.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        return v != nullptr && v->is_num() ? v->num() : def;
    };
    out.arch = 2;
    out.laguna = out.hyv3 = out.llama = true;
    out.hc = 1;
    out.n_embd = (int) num("embedding_length", 0);
    out.n_layers = (int) num("block_count", 0);
    out.nextn = 0;
    const int n_head = (int) num("attention.head_count", 0);
    out.attn_head_kv = (int) num("attention.head_count_kv", n_head);
    out.head_dim = (int) num("attention.key_length", n_head > 0 ? out.n_embd / n_head : 0);
    const int v_len = (int) num("attention.value_length", out.head_dim);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-5);
    out.n_rot = out.n_rot_swa = (int) num("rope.dimension_count", out.head_dim);
    out.rope_base = out.rope_base_swa = (float) num("rope.freq_base", 10000.0);
    out.n_swa = 0;
    out.yarn_factor = 1.0f;
    out.n_expert = out.n_exp_used = out.n_ff_exp = out.n_ff_shexp = out.n_shared = 0;
    out.n_ff_dense = (int) num("feed_forward_length", 0);
    out.dense_lead = out.n_layers + 1;   // (every layer dense)
    out.swiglu_exp = out.swiglu_shexp = INFINITY;
    // no delta-net layers: the GDN scratch at its smallest (as muse's)
    out.ssm_state = 32;
    out.ssm_k_heads = out.ssm_v_heads = 1;
    out.ssm_inner = 32;
    out.d_conv = 4;
    out.kda_head_dim = out.head_dim;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY) out.n_vocab = (int) v->count;
    else out.n_vocab = (int) num("vocab_size", 0);
    const auto* st = g.get(p + "rope.scaling.type");
    if (num("expert_count", 0) != 0 || g.find("rope_freqs.weight") != nullptr || g.find("blk.0.rope_freqs.weight") != nullptr ||
        num("rope.scaling.factor", 1.0) != 1.0 || num("rope.scale_linear", 1.0) != 1.0 ||
        (st != nullptr && st->type == strata::MetaType::STRING && st->s != "none") ||
        g.find("blk.0.attn_q.bias") != nullptr || g.find("blk.0.ffn_down.bias") != nullptr) {
        err = "llama: experts, RoPE scaling or biases in the GGUF (only the plain dense layers are implemented)";
        return false;
    }
    if (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_ff_dense <= 0 || out.n_ff_dense % 256 != 0 ||
        out.n_vocab <= 0) {
        err = "llama: block_count / embedding_length / feed_forward_length are off (the kernels take widths of 256s)";
        return false;
    }
    if (out.head_dim != 128 || v_len != 128 || out.n_rot != 128 || n_head <= 0 || out.attn_head_kv <= 0 ||
        n_head % out.attn_head_kv != 0) {
        err = "llama: the attention kernels take head_dim 128, RoPE over the whole head and q heads a multiple of the KV heads";
        return false;
    }
    out.n_head = n_head;
    out.lag_heads.assign((size_t) out.n_layers, n_head);
    out.lag_swa.assign((size_t) out.n_layers, 0);
    out.n_head_kv.assign((size_t) out.n_layers, out.attn_head_kv);
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// muse (Muse-Glimmer-1.5-30B): the hparams llama.cpp's loader reads (src/models/muse-glimmer.cpp load_arch_hparams).
// A dense model on the laguna attention (Glm5Geometry::muse): no experts (n_expert 0, every layer a dense FFN), every
// layer attention; the window layers by attention.sliding_window_pattern (an array, or a period as load_swa_pattern(ml,
// 4): a layer is a window layer when il % period < period - 1); RoPE on the window layers only (rope_pattern =
// is_swa), NORM pairs over the whole head of rope.freq_base_swa (default rope.freq_base)
bool Glm5Geometry::from_gguf_muse(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "muse-glimmer.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    out.arch = 2;
    out.laguna = true;
    out.muse = true;
    out.hc = 1;
    out.n_embd = (int) num("embedding_length", 6656);
    out.n_layers = (int) num("block_count", 52);
    out.nextn = 0;
    out.attn_head_kv = (int) num("attention.head_count_kv", 2);
    out.head_dim = (int) num("attention.key_length", 128);
    const int v_len = (int) num("attention.value_length", 128);
    const int n_head = (int) num("attention.head_count", 32);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-5);
    out.muse_post_eps = 1e-8f;   // (the post norms' eps: a constant in llama.cpp, not a key)
    out.rope_base = (float) num("rope.freq_base", 500000.0);
    out.rope_base_swa = (float) num("rope.freq_base_swa", out.rope_base);
    out.n_rot = 0;                 // (the full layers: no RoPE)
    out.n_rot_swa = out.head_dim;  // (the window layers: the whole head)
    out.n_swa = (int) num("attention.sliding_window", 2048);
    out.yarn_factor = 1.0f;
    out.ink_softcap = (float) num("final_logit_softcapping", 0.0);
    out.muse_logit_scale = (float) num("logit_scale", 1.0);
    out.n_expert = out.n_exp_used = out.n_ff_exp = out.n_ff_shexp = out.n_shared = 0;
    out.n_ff_dense = (int) num("feed_forward_length", 19968);
    out.dense_lead = out.n_layers + 1;   // (every layer dense)
    out.swiglu_exp = out.swiglu_shexp = INFINITY;
    // no delta-net layers: the GDN scratch at its smallest (qwen35_alloc sizes a few buffers by it)
    out.ssm_state = 32;
    out.ssm_k_heads = out.ssm_v_heads = 1;
    out.ssm_inner = 32;
    out.d_conv = 4;
    out.kda_head_dim = out.head_dim;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = 202048;
    out.lag_heads.assign((size_t) std::max(out.n_layers, 0), n_head);
    out.n_head = n_head;
    out.lag_swa.assign((size_t) std::max(out.n_layers, 0), 0);
    if (out.n_swa > 0) {
        const auto* v = g.get(p + "attention.sliding_window_pattern");
        if (v != nullptr && v->type == strata::MetaType::ARRAY) {
            if (v->items.size() < (size_t) out.n_layers) {
                err = "muse-glimmer: attention.sliding_window_pattern lists fewer entries than layers";
                return false;
            }
            for (int il = 0; il < out.n_layers; ++il) out.lag_swa[(size_t) il] = v->items[(size_t) il].u != 0;
        } else {
            const int period = (int) num("attention.sliding_window_pattern", 4);
            for (int il = 0; il < out.n_layers; ++il)
                out.lag_swa[(size_t) il] = period == 0 || il % period < period - 1;
        }
    }
    if (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_ff_dense <= 0 || out.n_ff_dense % 256 != 0) {
        err = "muse-glimmer: block_count / embedding_length / feed_forward_length are off (the kernels take widths of 256s)";
        return false;
    }
    if (out.head_dim != 128 || v_len != 128 || n_head <= 0 || out.attn_head_kv <= 0 || n_head % out.attn_head_kv != 0) {
        err = "muse-glimmer: the attention kernels take head_dim 128 and q heads a multiple of the KV heads";
        return false;
    }
    if (!(out.ink_softcap > 0.0f) || !(out.muse_logit_scale > 0.0f)) {
        err = "muse-glimmer: final_logit_softcapping / logit_scale are missing";
        return false;
    }
    out.n_head_kv.assign((size_t) out.n_layers, out.attn_head_kv);
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// hy4: Tencent Hy4-flash's hparams (config.json's names under the GGUF's hy_v4_flash.* keys); the defaults are
// Hy4-flash's own.  n_embd is set to the experts' latent width (expert_latent_length) - see Glm5Geometry::hy4
bool Glm5Geometry::from_gguf_hy4(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "hy_v4_flash.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    const auto per_layer = [&](const std::string& key, std::vector<int>& dst, int n, int def) -> bool {
        dst.assign((size_t) n, def);
        const auto* v = g.get(p + key);
        if (v == nullptr) return true;
        if (v->type != strata::MetaType::ARRAY) {
            if (v->is_num()) std::fill(dst.begin(), dst.end(), (int) v->num());
            return true;
        }
        if (v->items.size() < (size_t) n) return false;
        for (int i = 0; i < n; ++i) dst[(size_t) i] = (int) v->items[(size_t) i].num();
        return true;
    };
    out.arch = 3;
    out.hy4 = true;
    out.hc = (int) num("hyper_connection.count", 4);
    out.hc_eps = (float) num("hyper_connection.epsilon", 1e-6);
    out.hc_mag = (float) num("hyper_connection.magnitude", 2.0);
    out.hy_dim = (int) num("embedding_length", 3072);
    out.n_embd = (int) num("expert_latent_length", 1536);
    out.n_layers = (int) num("block_count", 42);
    out.nextn = 0;
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-5);
    out.q_lora = (int) num("attention.q_lora_rank", 1024);
    out.kv_lora = (int) num("attention.kv_lora_rank", 512);
    out.n_rot = out.n_rot_swa = (int) num("rope.dimension_count", 64);
    out.qk_nope = (int) num("attention.key_length_mla", 256) - out.n_rot;
    out.v_head = (int) num("attention.value_length_mla", 256);
    out.head_dim = out.qk_nope + out.n_rot;
    out.rope_base = (float) num("rope.freq_base", 1e7);
    out.rope_base_swa = (float) num("rope.freq_base_swa", 1e4);
    out.n_swa = (int) num("attention.sliding_window", 512);
    out.idx_heads = (int) num("attention.indexer.head_count", 16);
    out.idx_key = (int) num("attention.indexer.key_length", 128);
    out.idx_top_k = (int) num("attention.indexer.top_k", 2048);
    out.idx_kpool = (int) num("attention.indexer.kpool", 4);
    out.idx_select_tail = 1;
    out.n_expert = (int) num("expert_count", 512);
    out.n_exp_used = (int) num("expert_used_count", 16);
    out.n_ff_exp = (int) num("expert_feed_forward_length", 1536);
    out.n_shared = (int) num("expert_shared_count", 1) > 0 ? 1 : 0;
    out.n_ff_shexp = out.n_ff_exp;
    out.n_ff_dense = (int) num("feed_forward_length", 13824);
    out.dense_lead = (int) num("leading_dense_block_count", 1);
    out.gating = (int) num("expert_gating_func", 2) == 2 ? 0 : -1;   // (2 = sigmoid)
    out.w_scale = (float) num("expert_weights_scale", 3.998);
    out.norm_w = (int) num("expert_weights_norm", 1) != 0 ? 1 : 0;
    out.swiglu_exp = (float) num("swiglu_clamp_exp", 10.0);   // (the routed experts'; the shared one has none)
    if (!(out.swiglu_exp > 0.0f)) out.swiglu_exp = INFINITY;
    out.swiglu_shexp = INFINITY;
    out.n_vocab = 120832;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY) out.n_vocab = (int) v->count;
    if (const auto* v = g.get(p + "vocab_size"); v && v->is_num()) out.n_vocab = std::max(out.n_vocab, (int) v->num());
    std::vector<int> swa;
    if (!per_layer("attention.head_count", out.lag_heads, out.n_layers, 64) ||
        !per_layer("attention.sliding_window_pattern", swa, out.n_layers, 0)) {
        err = "hy4: attention.head_count / sliding_window_pattern list fewer entries than layers";
        return false;
    }
    out.lag_swa.assign((size_t) out.n_layers, 0);
    for (int il = 0; il < out.n_layers; ++il) out.lag_swa[(size_t) il] = swa[(size_t) il] != 0;
    out.n_head = *std::max_element(out.lag_heads.begin(), out.lag_heads.end());
    std::vector<int> sw;   // the per-layer clamp: one value is supported
    if (per_layer("swiglu_clamp_exp", sw, out.n_layers, 10))
        for (int il = out.dense_lead; il < out.n_layers; ++il)
            if (std::fabs((float) sw[(size_t) il] - out.swiglu_exp) > 1e-6f && out.swiglu_exp != INFINITY) {
                err = "hy4: swiglu_clamp_exp differs between the MoE layers (one value is supported)";
                return false;
            }
    out.hy_eng.clear();
    if (const auto* v = g.get(p + "ple.layers"); v && v->type == strata::MetaType::ARRAY)
        for (const auto& it : v->items) out.hy_eng.push_back((int) it.num());
    if (out.hc != 4 || out.hy_dim % 256 != 0 || out.n_embd % 256 != 0 || out.n_layers < 1 || out.n_expert <= 0 ||
        out.n_expert > 512 || out.n_exp_used < 1 || out.n_exp_used > strata::kernels::glmf::kMaxK || out.gating != 0 ||
        out.kv_lora != 512 || out.n_rot != 64 || out.qk_nope != 192 || out.v_head != 256 || out.q_lora % 256 != 0 ||
        out.idx_key != 128 || out.idx_kpool != 4 || out.idx_heads > 32 || out.n_head > 64 || out.n_swa > 1024 ||
        out.n_ff_exp != out.n_embd || out.n_ff_dense % 256 != 0) {
        err = "hy4: a geometry the hy4 kernels do not take (hc 4, kv_lora 512, rope 64, nope 192, v 256, indexer 128 x "
              "kpool 4, <= 64 heads, the experts n_ff = latent width)";
        return false;
    }
    out.n_head_kv.assign((size_t) out.n_layers, 1);   // (no delta-net layers)
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    // (a small delta-net scratch: load_pack's shared scratch sizes a few buffers by it)
    out.kda_head_dim = 128;
    out.d_conv = 4;
    return true;
}

// inkling (Inkling 2 Mini): the GGUF's inkling2_loop.* (or inkling2.*, no loop) keys.  On the qwen35moe path (arch 2)
// with ink set: every layer attention (no delta-net), 128 experts top 8 with a sigmoid router and exp_probs_b (gating 0,
// normalised, x expert_weights_scale), no shared expert, no dense lead layer; the SwiGLU clamp off (the SITU kernels'
// inputs pass the clamp unchanged)
bool Glm5Geometry::from_gguf_inkling(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = g.get("inkling2_loop.block_count") ? "inkling2_loop." : "inkling2.";
    const auto num1 = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    // llama.cpp PR #32187's names for the same keys (Inkling-2-Small's peasantsmith GGUF): read when master's is absent
    const auto num = [&](const std::string& key, double def) -> double {
        static const char* const pr[][2] = {
            {"attention.relative_length", "d_rel"}, {"attention.relative_extent", "rel_extent"},
            {"attention.qk_clip", "qk_clip_threshold"}, {"attention.relative_clip", "rel_clip_threshold"},
            {"attention.log_scale_floor", "log_scaling_n_floor"}, {"attention.log_scale_alpha", "log_scaling_alpha"},
            {"shortconv.l_cache", "shortconv_kernel"}, {"activation.situ_beta", "mlp_gate_softcap"},
            {"activation.situ_linear_beta", "mlp_up_softcap"}, {"vocab_size_unpadded", "unpadded_vocab_size"}};
        if (g.get(p + key) == nullptr)
            for (const auto& kv : pr)
                if (key == kv[0] && g.get(p + kv[1]) != nullptr) return num1(kv[1], def);
        return num1(key, def);
    };
    out.arch = 2;
    out.ink = true;
    out.hc = 1;
    out.n_embd = (int) num("embedding_length", 2304);
    out.n_layers = (int) num("block_count", 24);
    out.nextn = 0;
    out.n_head = (int) num("attention.head_count", 24);
    out.attn_head_kv = (int) num("attention.head_count_kv", 8);
    out.head_dim = (int) num("attention.key_length", 128);
    const int v_len = (int) num("attention.value_length", 128);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    out.n_rot = 0;
    out.n_swa = (int) num("attention.sliding_window", 1024);
    out.n_expert = (int) num("expert_count", 128);
    out.n_exp_used = (int) num("expert_used_count", 8);
    out.n_ff_exp = (int) num("expert_feed_forward_length", 1152);
    out.n_ff_shexp = 0;
    out.n_shared = 0;
    out.n_ff_dense = out.n_ff_exp;
    out.dense_lead = 0;
    out.gating = 0;
    out.w_scale = (float) num("expert_weights_scale", 1.0);
    out.norm_w = 1;
    // (the experts' activation is SITU, not a clamped SwiGLU: a negative clamp selects it in every expert kernel -
    // glm_fast.cu's situ_act, the CPU lane's)
    out.swiglu_exp = -1.0f;
    out.swiglu_shexp = INFINITY;
    out.ink_rel = (int) num("attention.relative_length", 16);
    out.ink_extent = (int) num("attention.relative_extent", 1024);
    out.ink_qk_clip = (float) num("attention.qk_clip", 22.627416610717773);
    out.ink_rel_clip = (float) num("attention.relative_clip", 8.0);
    out.ink_log_floor = (float) num("attention.log_scale_floor", 8192.0);
    out.ink_log_alpha = (float) num("attention.log_scale_alpha", 0.1);
    out.ink_conv = (int) num("shortconv.l_cache", 4);
    out.ink_block = (int) num("attn_res.block_size", 6);
    out.ink_situ_b = (float) num("activation.situ_beta", 4.0);
    out.ink_situ_lb = (float) num("activation.situ_linear_beta", 0.0);
    out.ink_softcap = (float) num("final_logit_softcapping", 0.0);
    out.ink_vocab_pad = (int) num("vocab_size", 0);
    bool varying = false;
    if (p == "inkling2_loop.") {
        out.ink_lo = (int) num("loop.start", 6);
        out.ink_hi = (int) num("loop.end", 18);
        out.ink_passes = (int) num("loop.count", 3);
        out.ink_rank = (int) num("loop.gate_rank", 64);
        // loop.varying (Thinking Machines' TML-d24-varloop-research): trained for a varying number of passes - the
        // same layers, controllers and messages, only the count differs (transformers' loop_num_passes)
        const auto* vr = g.get(p + "loop.varying");
        varying = vr != nullptr && vr->is_num() && vr->num() != 0;
    } else if (num("num_loops", 1) > 1) {
        // (unsloth's own looped layout: block_count counts the layer applications - 6 + 3 x 12 + 6 = 48 - over the
        // same 24 layers; tools/iq_pack.py gives its loop tensors the inkling2_loop names)
        out.ink_lo = (int) num("loop.core_start", 6);
        out.ink_hi = (int) num("loop.core_end", 18);
        out.ink_passes = (int) num("num_loops", 3);
        out.ink_rank = (int) num("loop.gate_rank", 64);
        out.n_layers -= (out.ink_passes - 1) * (out.ink_hi - out.ink_lo);
    } else {   // (inkling2: no loop - one pass)
        out.ink_lo = out.ink_hi = 0;
        out.ink_passes = 1;
    }
    // STRATA_INK_PASSES (--ink-passes): run the loop core N times instead of the file's count - a file trained for a
    // varying count only (loop.varying), 1 .. max(loop.count, 3); unset or the file's count: as stored
    if (const char* ev = getenv("STRATA_INK_PASSES"); ev != nullptr && *ev != 0) {
        const int file_n = out.ink_passes, want = std::atoi(ev), top = std::max(file_n, 3);
        if (want != file_n) {
            if (!varying) {
                err = "inkling: STRATA_INK_PASSES=" + std::string(ev) + ": this file is trained for exactly " +
                      std::to_string(file_n) + " pass(es) (no loop.varying)";
                return false;
            }
            if (want < 1 || want > top) {
                err = "inkling: STRATA_INK_PASSES=" + std::string(ev) + ": takes 1 .. " + std::to_string(top);
                return false;
            }
            out.ink_passes = want;
        }
        std::fprintf(stderr, "inkling: the loop core runs %d time(s) a token (STRATA_INK_PASSES; the file says %d)\n",
                     out.ink_passes, file_n);
    }
    // no delta-net layers: the GDN scratch at its smallest (qwen35_alloc's shared buffers are sized by it)
    out.ssm_state = 32;
    out.ssm_k_heads = out.ssm_v_heads = 1;
    out.ssm_inner = 32;
    out.d_conv = 4;
    out.kda_head_dim = out.head_dim;
    const auto* tv = g.get("tokenizer.ggml.tokens");
    out.n_vocab = tv != nullptr && tv->type == strata::MetaType::ARRAY ? (int) tv->count
                                                                        : (int) num("vocab_size_unpadded", 200058);
    // (PR #32187's files list the padded vocabulary - [PAD200058] .. - in the tokens: the head's real rows are the
    // unpadded count)
    const int unpadded = (int) num("vocab_size_unpadded", 0);
    if (unpadded > 0 && unpadded < out.n_vocab) out.n_vocab = unpadded;
    if (out.ink_vocab_pad < out.n_vocab) out.ink_vocab_pad = out.n_vocab;
    // (PR #32187 states the sliding layers' relative extent and the value / residual norms; the kernels take a sliding
    // extent equal to the window and both norms on)
    const auto* vn = g.get(p + "value_norm");
    const auto* rn = g.get(p + "attn_res_normalize_values");
    if ((int) num("rel_extent_swa", out.n_swa) != out.n_swa || (vn != nullptr && vn->is_num() && vn->num() == 0) ||
        (rn != nullptr && rn->is_num() && rn->num() == 0)) {
        err = "inkling: rel_extent_swa other than the window, or value_norm / attn_res_normalize_values off (not supported)";
        return false;
    }
    out.ink_swa.assign((size_t) out.n_layers, 0);
    const auto* sp = g.get(p + "attention.sliding_window_pattern");
    if (sp == nullptr || sp->type != strata::MetaType::ARRAY || sp->items.size() < (size_t) out.n_layers) {
        err = "inkling: attention.sliding_window_pattern is missing or shorter than the layers";
        return false;
    }
    for (int il = 0; il < out.n_layers; ++il) out.ink_swa[(size_t) il] = sp->items[(size_t) il].u != 0;
    const auto per_layer_same = [&](const char* key, int want) {
        const auto* v = g.get(p + key);
        if (v == nullptr || v->type != strata::MetaType::ARRAY) return true;
        for (const auto& it : v->items)
            if (!it.is_num() || (int) it.num() != want) return false;
        return true;
    };
    if (!per_layer_same("attention.head_count", out.n_head) || !per_layer_same("attention.head_count_kv", out.attn_head_kv)) {
        err = "inkling: per-layer head counts differ (not supported)";
        return false;
    }
    if (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_expert <= 0 || out.n_expert > 512 ||
        out.n_exp_used < 1 || out.n_exp_used > strata::kernels::glmf::kMaxK || out.n_ff_exp % 128 != 0) {
        err = "inkling: block_count / embedding_length / expert_count / expert_used_count / expert_feed_forward_length "
              "are off";
        return false;
    }
    if (out.head_dim != 128 || v_len != 128 || out.n_head % out.attn_head_kv != 0 || out.n_head > 64 ||
        out.ink_rel != 16 || out.ink_conv != 4 || out.ink_extent <= 0 || out.n_swa <= 0 || out.ink_block <= 0 ||
        out.ink_situ_b != 4.0f || out.ink_situ_lb != 25.0f) {
        err = "inkling: the kernels take head_dim 128, relative_length 16, l_cache 4 and SITU betas 4 / 25";
        return false;
    }
    if (out.ink_passes < 1 ||
        (out.ink_passes > 1 && (out.ink_lo <= 0 || out.ink_hi > out.n_layers || out.ink_lo >= out.ink_hi ||
                                out.ink_lo % out.ink_block != 0 || out.ink_hi % out.ink_block != 0))) {
        err = "inkling: the loop core [loop.start, loop.end) is off for the block size";
        return false;
    }
    out.n_head_kv.assign((size_t) out.n_layers, out.attn_head_kv);
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// ling (inclusionAI Ling-3.x, GGUF arch bailingmoe3): the hparams llama.cpp's loader reads (src/models/bailingmoe3.cpp
// load_arch_hparams), Ling-3.2-air's values as defaults.  On the qwen35moe path (arch 2) with ling set - see
// Glm5Geometry::ling.  The NextN block (nextn_predict_layers) is counted in block_count; the trunk is the rest
bool Glm5Geometry::from_gguf_ling(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "bailingmoe3.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    const int block_count = (int) num("block_count", 43);
    const int nextn = (int) num("nextn_predict_layers", 0);
    out.arch = 2;
    out.ling = true;
    out.hc = 1;
    out.n_embd = (int) num("embedding_length", 2560);
    out.n_layers = block_count - nextn;
    out.nextn = 0;   // (the NextN block: not served yet - the pack drops it)
    out.n_head = (int) num("attention.head_count", 32);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    out.kv_lora = (int) num("attention.kv_lora_rank", 512);
    out.q_lora = (int) num("attention.q_lora_rank", 0);
    const int k_mla = (int) num("attention.key_length_mla", 192);
    out.ling_v = (int) num("attention.value_length_mla", 128);
    out.ling_rope = (int) num("rope.dimension_count", 64);
    out.ling_qk_nope = k_mla - out.ling_rope;
    out.n_rot = out.ling_rope;
    out.rope_base = (float) num("rope.freq_base", 6000000.0);
    out.kda_head_dim = (int) num("kda.head_dim", 128);
    out.d_conv = (int) num("ssm.conv_kernel", 4);
    out.kda_lb = (float) num("kda.gate_lower_bound", -5.0);
    out.n_expert = (int) num("expert_count", 512);
    out.n_exp_used = (int) num("expert_used_count", 8);
    out.ling_group = (int) num("expert_group_count", 1);
    out.ling_topk_group = (int) num("expert_group_used_count", out.ling_group);
    out.n_ff_exp = (int) num("expert_feed_forward_length", 768);
    out.n_ff_shexp = (int) num("expert_shared_feed_forward_length", out.n_ff_exp);
    out.n_shared = (int) num("expert_shared_count", 1) > 0 && out.n_ff_shexp > 0 ? 1 : 0;
    out.n_ff_dense = (int) num("feed_forward_length", 6144);
    out.dense_lead = (int) num("leading_dense_block_count", 2);
    out.gating = (int) num("expert_gating_func", 2) == 2 ? 0 : -1;   // (llama.cpp's 2 = sigmoid = Abyss's gating 0)
    out.w_scale = (float) num("expert_weights_scale", 1.0);
    out.norm_w = (int) num("expert_weights_norm", 1) != 0 ? 1 : 0;
    out.swiglu_exp = out.swiglu_shexp = INFINITY;   // (the dense lead layers: none; the MoE layers' per layer below)
    const auto lims = [&](const char* key, std::vector<float>& dst) {
        dst.assign((size_t) block_count, 0.0f);
        const auto* v = g.get(p + key);
        if (v == nullptr) return;
        if (v->type == strata::MetaType::ARRAY) {
            for (size_t i = 0; i < v->items.size() && i < dst.size(); ++i)
                if (v->items[i].is_num()) dst[i] = (float) v->items[i].num();
        } else if (v->is_num()) {
            std::fill(dst.begin(), dst.end(), (float) v->num());
        }
    };
    lims("swiglu_clamp_exp", out.lim_e);
    lims("swiglu_clamp_shexp", out.lim_s);
    // the per-layer KV head counts: 0 = a KDA layer, else an MLA layer
    out.n_head_kv.assign((size_t) block_count, 1);
    if (const auto* v = g.get(p + "attention.head_count_kv"); v && v->type == strata::MetaType::ARRAY) {
        if (v->items.size() < (size_t) out.n_layers) {
            err = "ling: attention.head_count_kv lists fewer entries than layers";
            return false;
        }
        for (int il = 0; il < block_count && il < (int) v->items.size(); ++il)
            out.n_head_kv[(size_t) il] = (int) v->items[(size_t) il].num();
    }
    out.n_head_kv.resize((size_t) out.n_layers);
    // the qwen35 path's shared state (qwen35_alloc): the delta-net state = the KDA state (n_head heads of S x S), the
    // conv rows = the three KDA convs (2 h_k S + h_v S = 3 d_inner), the KV rows = the MLA cache (kv_lora + rope, one
    // KV head)
    out.ssm_state = out.kda_head_dim;
    out.ssm_k_heads = out.ssm_v_heads = out.n_head;
    out.ssm_inner = out.n_head * out.kda_head_dim;
    out.attn_head_kv = 1;
    out.head_dim = out.kv_lora + out.ling_rope;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = (int) num("vocab_size", 157184);
    if (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_expert <= 0 || out.n_expert > 512 ||
        out.n_exp_used < 1 || out.n_exp_used > strata::kernels::glmf::kMaxK || out.gating != 0) {
        err = "ling: block_count / embedding_length / expert_count / expert_used_count / expert_gating_func are off";
        return false;
    }
    if (out.ling_group < 1 || out.n_expert % out.ling_group != 0 || out.ling_topk_group < 1 ||
        out.ling_topk_group > out.ling_group || out.n_expert / out.ling_group < 2 || out.ling_group > 32) {
        err = "ling: expert_group_count / expert_group_used_count are off";
        return false;
    }
    if (out.n_shared != 0 && out.n_ff_shexp != out.n_ff_exp) {
        err = "ling: the shared expert's width differs from the experts' (not supported)";
        return false;
    }
    // Ling-3.3: the MLA layers' CSA indexer (and q's LoRA; the one does not come without the other)
    out.ling_csa = (int) num("attention.indexer.head_count", 0) > 0;
    if (out.ling_csa) {
        out.idx_heads = (int) num("attention.indexer.head_count", 32);
        out.idx_key = (int) num("attention.indexer.key_length", 128);
        out.idx_top_k = (int) num("attention.indexer.top_k", 2048);
        // (a check: the choice on short prompts, against llama.cpp with the same --override-kv)
        if (const char* e = getenv("STRATA_LING_TOPK"); e != nullptr && std::atoi(e) > 0) out.idx_top_k = std::atoi(e);
        out.idx_kpool = (int) num("attention.indexer.kpool", 4);
        out.ling_idx_eps = (float) num("attention.layer_norm_epsilon", 1e-6);
        out.ling_halves = g.get(p + "rope.dimension_sections") != nullptr;
        // (kpool_select_tail is a bool)
        if (const auto* v = g.get(p + "attention.indexer.kpool_select_tail"); v != nullptr && v->u == 0) {
            err = "ling: the indexer without kpool_select_tail is not supported";
            return false;
        }
        if (out.idx_heads > 64 || out.idx_key != 128 || out.idx_kpool != 4 || out.idx_top_k < 4 || out.idx_top_k % 4 != 0 ||
            out.q_lora <= 0 || out.q_lora % 32 != 0 || out.n_head % 32 != 0) {
            err = "ling: the CSA kernels take <= 64 indexer heads of 128, pools of 4, a q LoRA rank that is a multiple of 32 "
                  "and 32 or 64 heads";
            return false;
        }
    }
    if ((out.q_lora != 0) != out.ling_csa) {
        err = "ling: a q LoRA (attention.q_lora_rank) without the CSA indexer, or the indexer without it, is not supported";
        return false;
    }
    if (out.kda_head_dim != 128 || out.d_conv != 4 || out.kv_lora != 512 || out.ling_rope != 64 ||
        out.ling_qk_nope != 128 || out.ling_v != 128 || out.n_head > 64 || out.kda_lb >= 0.0f) {
        err = "ling: the kernels take kda.head_dim 128, conv 4, kv_lora 512, rope 64, qk_nope 128, v 128, <= 64 heads";
        return false;
    }
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// raon1 (KRAFTON Raon-1): the GGUF's raon1.* keys, Raon-1-mini's values as defaults; the qwen35moe path (arch 2) with
// raon set, the qwen35 state sizes as ling's (the RDA state / conv rows, the MLA cache rows of 576)
bool Glm5Geometry::from_gguf_raon(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "raon1.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    const int block_count = (int) num("block_count", 25);
    out.arch = 2;
    out.raon = true;
    out.hc = (int) num("hyper_connection.count", 4);
    out.raon_hc_eps = (float) num("hyper_connection.epsilon", 1e-5);
    out.raon_hc_post = (float) num("hyper_connection.magnitude", 2.0);
    out.n_embd = (int) num("embedding_length", 2560);
    out.n_layers = block_count;
    out.nextn = 0;
    out.n_head = (int) num("attention.head_count", 40);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-5);
    out.raon_lat_eps = (float) num("attention.latent_norm_rms_epsilon", 1e-6);
    out.kv_lora = (int) num("attention.kv_lora_rank", 512);
    out.q_lora = (int) num("attention.q_lora_rank", 576);
    const int k_mla = (int) num("attention.key_length_mla", 192);
    out.ling_v = (int) num("attention.value_length_mla", 128);
    out.ling_rope = (int) num("rope.dimension_count", 64);
    out.ling_qk_nope = k_mla - out.ling_rope;
    out.n_rot = out.ling_rope;   // (NoPE: the 64 dims are never rotated)
    out.kda_head_dim = (int) num("kda.head_dim", 128);
    out.d_conv = (int) num("ssm.conv_kernel", 4);
    out.kda_lb = (float) num("kda.gate_lower_bound", -5.0);
    out.n_expert = (int) num("expert_count", 128);
    out.n_exp_used = (int) num("expert_used_count", 6);
    out.n_ff_exp = (int) num("expert_feed_forward_length", 1088);
    out.n_ff_shexp = out.n_ff_exp;
    out.n_shared = (int) num("expert_shared_count", 1) > 0 ? 1 : 0;
    out.n_ff_dense = (int) num("feed_forward_length", 12032);
    out.dense_lead = (int) num("leading_dense_block_count", 1);
    out.gating = (int) num("expert_gating_func", 2) == 2 ? 0 : -1;   // (llama.cpp's 2 = sigmoid = Abyss's gating 0)
    out.w_scale = (float) num("expert_weights_scale", 1.0);
    out.norm_w = (int) num("expert_weights_norm", 1) != 0 ? 1 : 0;
    out.swiglu_exp = out.swiglu_shexp = -1.0f;   // (SITU everywhere: glm_fast's negative limit)
    const double sb = num("activation.situ_beta", 4.0), slb = num("activation.situ_linear_beta", 25.0);
    out.n_head_kv.assign((size_t) block_count, 1);
    if (const auto* v = g.get(p + "attention.head_count_kv"); v && v->type == strata::MetaType::ARRAY) {
        if (v->items.size() < (size_t) block_count) {
            err = "raon: attention.head_count_kv lists fewer entries than layers";
            return false;
        }
        for (int il = 0; il < block_count; ++il) out.n_head_kv[(size_t) il] = (int) v->items[(size_t) il].num();
    }
    out.raon_steer.assign((size_t) block_count, 0);
    if (const auto* v = g.get(p + "reasoning_effort.layers"); v && v->type == strata::MetaType::ARRAY)
        for (const auto& it : v->items)
            if (it.is_num() && it.num() >= 0 && it.num() < block_count) out.raon_steer[(size_t) it.num()] = 1;
    out.raon_effort_names.clear();
    out.raon_effort_alpha.clear();
    if (const auto* v = g.get(p + "reasoning_effort.names"); v && v->type == strata::MetaType::ARRAY)
        for (const auto& it : v->items) out.raon_effort_names.push_back(it.s);
    if (const auto* v = g.get(p + "reasoning_effort.alpha"); v && v->type == strata::MetaType::ARRAY)
        for (const auto& it : v->items) out.raon_effort_alpha.push_back(it.is_num() ? (float) it.num() : 0.0f);
    if (const auto* v = g.get(p + "reasoning_effort.default"); v && v->type == strata::MetaType::STRING)
        out.raon_effort_default = v->s;
    out.raon_alpha = 0.05f;
    for (size_t i = 0; i < out.raon_effort_names.size() && i < out.raon_effort_alpha.size(); ++i)
        if (out.raon_effort_names[i] == out.raon_effort_default) out.raon_alpha = out.raon_effort_alpha[i];
    out.ssm_state = out.kda_head_dim;
    out.ssm_k_heads = out.ssm_v_heads = out.n_head;
    out.ssm_inner = out.n_head * out.kda_head_dim;
    out.attn_head_kv = 1;
    out.head_dim = out.kv_lora + out.ling_rope;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = (int) num("vocab_size", 259840);
    if (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_expert <= 0 || out.n_expert > 512 ||
        out.n_exp_used < 1 || out.n_exp_used > strata::kernels::glmf::kMaxK || out.gating != 0 || out.hc != 4 ||
        out.n_shared != 1 || out.dense_lead < 1) {
        err = "raon: block_count / embedding_length / expert_* / expert_gating_func / hyper_connection.count are off";
        return false;
    }
    if (out.kda_head_dim != 128 || out.d_conv != 4 || out.kv_lora != 512 || out.ling_rope != 64 || out.q_lora <= 0 ||
        out.ling_qk_nope != 128 || out.ling_v != 128 || out.n_head > 64 || out.kda_lb >= 0.0f ||
        std::fabs(sb - 4.0) > 1e-6 || std::fabs(slb - 25.0) > 1e-6) {
        err = "raon: the kernels take kda.head_dim 128, conv 4, kv_lora 512, rope 64, qk_nope 128, v 128, <= 64 heads, "
              "SITU betas 4 / 25";
        return false;
    }
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// gigachat4 (ai-sage GigaChat4-37B-A4B): the GGUF's gigachat4.* keys, GigaChat4-37B-A4B's values as defaults; the
// qwen35moe path (arch 2) with giga set - the delta-net state / conv rows the GDN layers' (qwen35's own shapes), the KV
// rows the MLA cache rows (576 FP16, one KV head).  The NextN block (nextn_predict_layers) counts in block_count
bool Glm5Geometry::from_gguf_giga(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "gigachat4.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    const int block_count = (int) num("block_count", 33);
    const int nextn = (int) num("nextn_predict_layers", 0);
    out.arch = 2;
    out.giga = true;
    out.hc = 1;
    out.n_embd = (int) num("embedding_length", 2560);
    out.n_layers = block_count - nextn;
    out.nextn = 0;   // (the NextN block: not served yet - the pack drops it)
    out.n_head = (int) num("attention.head_count", 32);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    out.giga_rank = (int) num("norm_gate_rank", 16);
    out.kv_lora = (int) num("attention.kv_lora_rank", 512);
    out.q_lora = (int) num("attention.q_lora_rank", 1536);
    const int k_mla = (int) num("attention.key_length_mla", 192);
    out.ling_v = (int) num("attention.value_length_mla", 128);
    out.ling_rope = (int) num("rope.dimension_count", 64);
    out.ling_qk_nope = k_mla - out.ling_rope;
    out.n_rot = out.ling_rope;
    out.rope_base = (float) num("rope.freq_base", 100000.0);
    out.yarn_factor = (float) num("rope.scaling.factor", 1.0);
    out.yarn_orig_ctx = (int) num("rope.scaling.original_context_length", 32768);
    out.yarn_beta_fast = (float) num("rope.scaling.yarn_beta_fast", 32.0);
    out.yarn_beta_slow = (float) num("rope.scaling.yarn_beta_slow", 1.0);
    out.yarn_log_mul = (float) num("rope.scaling.yarn_log_multiplier", 0.1);
    out.idx_heads = (int) num("attention.indexer.head_count", 64);
    out.idx_key = (int) num("attention.indexer.key_length", 128);
    out.idx_top_k = (int) num("attention.indexer.top_k", 2048);
    out.ssm_state = (int) num("ssm.state_size", 128);
    out.ssm_k_heads = (int) num("ssm.group_count", 16);
    out.ssm_v_heads = (int) num("ssm.time_step_rank", 32);
    out.ssm_inner = (int) num("ssm.inner_size", 4096);
    out.d_conv = (int) num("ssm.conv_kernel", 4);
    out.kda_head_dim = out.ssm_state;
    out.n_expert = (int) num("expert_count", 192);
    out.n_exp_used = (int) num("expert_used_count", 8);
    out.n_ff_exp = (int) num("expert_feed_forward_length", 768);
    out.n_ff_shexp = (int) num("expert_shared_feed_forward_length", out.n_ff_exp);
    out.n_shared = (int) num("expert_shared_count", 1) > 0 && out.n_ff_shexp > 0 ? 1 : 0;
    out.n_ff_dense = (int) num("feed_forward_length", 8192);
    out.dense_lead = (int) num("leading_dense_block_count", 1);
    out.gating = (int) num("expert_gating_func", 2) == 2 ? 0 : -1;   // (llama.cpp's 2 = sigmoid = Abyss's gating 0)
    out.w_scale = (float) num("expert_weights_scale", 1.0);
    out.norm_w = (int) num("expert_weights_norm", 1) != 0 ? 1 : 0;
    const int n_group = (int) num("expert_group_count", 1), n_group_used = (int) num("expert_group_used_count", 1);
    out.ink_softcap = (float) num("final_logit_softcapping", 0.0);
    // (the SwiGLU limits: one value for every layer in the GigaChat4 files - swiglu_clamp_exp / _shexp)
    out.swiglu_exp = (float) num("swiglu_clamp_exp", 10.0);
    out.swiglu_shexp = (float) num("swiglu_clamp_shexp", 10.0);
    bool lim_same = true;
    for (const char* key : {"swiglu_clamp_exp", "swiglu_clamp_shexp"})
        if (const auto* v = g.get(p + key); v && v->type == strata::MetaType::ARRAY)
            for (size_t i = 0; i < v->items.size() && i < (size_t) out.n_layers; ++i)
                if (!v->items[i].is_num() || std::fabs(v->items[i].num() - v->items[0].num()) > 1e-6) lim_same = false;
    out.attn_head_kv = 1;
    out.head_dim = out.kv_lora + out.ling_rope;
    // the layer types: attention.recurrent_layers (true = a delta-net layer), the NextN block's entry too
    out.n_head_kv.assign((size_t) out.n_layers, 1);
    if (const auto* v = g.get(p + "attention.recurrent_layers"); v && v->type == strata::MetaType::ARRAY &&
                                                              v->items.size() >= (size_t) out.n_layers) {
        for (int il = 0; il < out.n_layers; ++il) out.n_head_kv[(size_t) il] = v->items[(size_t) il].u != 0 ? 0 : 1;
    } else {
        err = "giga: attention.recurrent_layers is missing";
        return false;
    }
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = (int) num("vocab_size", 128256);
    if (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_expert <= 0 || out.n_expert > 512 ||
        out.n_exp_used < 1 || out.n_exp_used > strata::kernels::glmf::kMaxK || out.gating != 0 || out.n_shared != 1 ||
        out.dense_lead < 1 || n_group != 1 || n_group_used != 1 || !lim_same) {
        err = "giga: block_count / embedding_length / expert_* / expert_gating_func / expert_group_count / the SwiGLU "
              "limits are off";
        return false;
    }
    if (out.n_ff_shexp != out.n_ff_exp) {
        err = "giga: the shared expert's width differs from the experts' (not supported)";
        return false;
    }
    if (out.ssm_state != 128 || out.d_conv != 4 || out.ssm_k_heads <= 0 || out.ssm_v_heads % out.ssm_k_heads != 0 ||
        out.ssm_inner != out.ssm_v_heads * out.ssm_state || out.kv_lora != 512 || out.ling_rope != 64 ||
        out.ling_qk_nope != 128 || out.ling_v != 128 || out.n_head > 64 || out.q_lora % 32 != 0 || out.giga_rank != 16) {
        err = "giga: the kernels take ssm state 128, conv 4, kv_lora 512, rope 64, qk_nope 128, v 128, <= 64 heads, "
              "q_lora a multiple of 32, norm gate rank 16";
        return false;
    }
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// deepseek32 (XingChen-AGI Xing4.1-Preview, DeepseekV32ForCausalLM; tools/xing41_convert.py): the GGUF's deepseek32.*
// keys, Xing4.1-Preview's values as defaults; the qwen35moe path (arch 2) with ds32 set - every layer MLA, the KV rows
// the MLA cache rows (576 FP16, one KV head), no delta-net layers.  The NextN block (nextn_predict_layers) counts in
// block_count and is not served
bool Glm5Geometry::from_gguf_ds32(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const bool wide = g.get("glm-loop.block_count") != nullptr;   // (GLM-5.4)
    const std::string p = wide ? "glm-loop." : "deepseek32.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    const int block_count = (int) num("block_count", 46);
    const int nextn = (int) num("nextn_predict_layers", 0);
    out.arch = 2;
    out.ds32 = true;
    out.hc = 1;
    out.n_embd = (int) num("embedding_length", 4096);
    out.n_layers = block_count - nextn;
    out.nextn = 0;   // (the NextN block: not served yet - the pack drops it)
    out.n_head = (int) num("attention.head_count", 128);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-5);
    out.kv_lora = (int) num("attention.kv_lora_rank", 512);
    out.q_lora = (int) num("attention.q_lora_rank", 1536);
    const int k_mla = (int) num("attention.key_length_mla", 192);
    out.ling_v = (int) num("attention.value_length_mla", 128);
    out.ling_rope = (int) num("rope.dimension_count", 64);
    out.ling_qk_nope = k_mla - out.ling_rope;
    out.n_rot = out.ling_rope;
    out.rope_base = (float) num("rope.freq_base", 100000.0);
    out.yarn_factor = (float) num("rope.scaling.factor", 1.0);
    out.yarn_orig_ctx = (int) num("rope.scaling.original_context_length", 32768);
    out.yarn_beta_fast = (float) num("rope.scaling.yarn_beta_fast", 32.0);
    out.yarn_beta_slow = (float) num("rope.scaling.yarn_beta_slow", 1.0);
    out.yarn_log_mul = (float) num("rope.scaling.yarn_log_multiplier", 0.1);
    out.idx_heads = (int) num("attention.indexer.head_count", 64);
    out.idx_key = (int) num("attention.indexer.key_length", 128);
    out.idx_top_k = (int) num("attention.indexer.top_k", 2048);
    out.n_expert = (int) num("expert_count", 256);
    out.n_exp_used = (int) num("expert_used_count", 8);
    out.n_ff_exp = (int) num("expert_feed_forward_length", 2048);
    out.n_ff_shexp = (int) num("expert_shared_feed_forward_length", out.n_ff_exp);
    out.n_shared = (int) num("expert_shared_count", 1) > 0 && out.n_ff_shexp > 0 ? 1 : 0;
    out.n_ff_dense = (int) num("feed_forward_length", 18432);
    out.dense_lead = (int) num("leading_dense_block_count", 3);
    out.gating = (int) num("expert_gating_func", 2) == 2 ? 0 : -1;   // (llama.cpp's 2 = sigmoid = Abyss's gating 0)
    out.w_scale = (float) num("expert_weights_scale", 1.0);
    out.norm_w = (int) num("expert_weights_norm", 1) != 0 ? 1 : 0;
    const int n_group = (int) num("expert_group_count", 1), n_group_used = (int) num("expert_group_used_count", 1);
    out.swiglu_exp = out.swiglu_shexp = INFINITY;   // (no SwiGLU limit)
    // the qwen35 path's shared state (qwen35_alloc): no delta-net layer; its scratch rows sized as one MLA layer's
    // output (n_head x v), the KV rows the MLA cache (kv_lora + rope, one KV head)
    out.ssm_state = 128;
    out.ssm_k_heads = out.ssm_v_heads = out.n_head;
    out.ssm_inner = out.n_head * out.ling_v;
    out.kda_head_dim = out.ssm_state;
    out.attn_head_kv = 1;
    out.head_dim = out.kv_lora + out.ling_rope;
    out.n_head_kv.assign((size_t) out.n_layers, 1);
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = (int) num("vocab_size", 131072);
    if (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_expert <= 0 || out.n_expert > 512 ||
        out.n_exp_used < 1 || out.n_exp_used > strata::kernels::glmf::kMaxK || out.gating != 0 || out.n_shared != 1 ||
        out.dense_lead < 1 || out.dense_lead >= out.n_layers || n_group != 1 || n_group_used != 1) {
        err = "deepseek32: block_count / embedding_length / expert_* / expert_gating_func / expert_group_count are off "
              "(the router takes one expert group)";
        return false;
    }
    if (out.n_ff_shexp != out.n_ff_exp) {
        err = "deepseek32: the shared expert's width differs from the experts' (not supported)";
        return false;
    }
    if (wide) {
        out.ds32_wide = true;
        out.ds32_lat_eps = out.norm_eps;   // (llama.cpp's build_norm: every RMS norm at layer_norm_rms_epsilon)
        out.gl_lo = (int) num("loop.start", 0);
        out.gl_hi = (int) num("loop.end", 0);
        out.gl_win = (int) num("attention.sliding_window", 0);
        out.comp_ratio.assign((size_t) out.n_layers, 0);
        out.indexer_full.assign((size_t) out.n_layers, 1);
        const auto* v = g.get(p + "attention.indexer.types");
        if (v == nullptr || v->type != strata::MetaType::ARRAY || (int) v->items.size() < out.n_layers) {
            err = "glm-loop: attention.indexer.types is missing";
            return false;
        }
        for (int i = 0; i < out.n_layers; ++i) out.indexer_full[(size_t) i] = v->items[(size_t) i].num() != 0 ? 1 : 0;
        if (out.kv_lora != 512 || out.ling_rope != 64 || out.ling_qk_nope != 192 || out.ling_v != 256 ||
            out.q_lora % 32 != 0 || out.q_lora > 4096 || out.idx_key != 128 || out.idx_heads != 32 || out.idx_top_k < 1 ||
            out.n_head % 32 != 0 || out.yarn_factor > 1.0f || (int) num("loop.count", 0) != 2 || out.gl_lo < 1 ||
            out.gl_lo >= out.gl_hi || out.gl_hi >= out.n_layers || out.gl_win < 1 || out.gl_win > 128 ||
            out.indexer_full[0] == 0 || out.indexer_full[(size_t) out.gl_lo] == 0 || out.indexer_full[(size_t) out.gl_hi] == 0) {
            err = "glm-loop: the kernels take kv_lora 512, rope 64, qk_nope 192, v 256, 32 indexer heads of 128, a loop of two "
                  "passes that starts and is left at a layer with an indexer, a window of at most 128";
            return false;
        }
        return true;
    }
    if (out.kv_lora != 512 || out.ling_rope != 64 || out.ling_qk_nope != 128 || out.ling_v != 128 || out.q_lora % 32 != 0 ||
        out.q_lora > 4096 || out.idx_key != 128 || out.idx_heads != 64 || out.idx_top_k < 1 || out.n_head % 8 != 0) {
        err = "deepseek32: the kernels take kv_lora 512, rope 64, qk_nope 128, v 128, q_lora a multiple of 32, a head "
              "count a multiple of 8, 64 indexer heads of 128";
        return false;
    }
    // (Xing4.1-Preview: an indexer on every layer, no key; Xing4.1-Flash: one 1 / 0 a trunk layer)
    out.indexer_full.assign((size_t) out.n_layers, 1);
    if (const auto* v = g.get(p + "attention.indexer.types"); v != nullptr) {
        if (v->type != strata::MetaType::ARRAY || (int) v->items.size() < out.n_layers) {
            err = "deepseek32: attention.indexer.types is not an array of one value a layer";
            return false;
        }
        for (int i = 0; i < out.n_layers; ++i) {
            out.indexer_full[(size_t) i] = v->items[(size_t) i].num() != 0 ? 1 : 0;
            if (out.indexer_full[(size_t) i] == 0) out.ds32_share = true;
        }
        if (out.indexer_full[0] == 0) {
            err = "deepseek32: attention.indexer.types: the first layer has no indexer";
            return false;
        }
    }
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// nemochonk (Mistral NemoChonk-Nano / Mistral 5 Nano): the hparams llama.cpp's loader reads (src/models/nemochonk.cpp
// load_arch_hparams), NemoChonk-Nano's values as defaults; the qwen35moe path (arch 2) with nc set.  The layer kinds:
// attention.head_count_kv (0 = a GDP layer), feed_forward_length / expert_feed_forward_length per layer (0 / 0 = no
// FFN).  The NextN (MTP) block counts in block_count and is not served (the pack drops it)
bool Glm5Geometry::from_gguf_nemochonk(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "nemochonk.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    // a per-layer array (or one number for every layer)
    const auto per_layer = [&](const std::string& key, int n, std::vector<int>& dst, int def) {
        dst.assign((size_t) n, def);
        const auto* v = g.get(p + key);
        if (v == nullptr) return true;
        if (v->type != strata::MetaType::ARRAY) {
            if (v->is_num()) dst.assign((size_t) n, (int) v->num());
            return true;
        }
        if (v->items.size() < (size_t) n) return false;
        for (int i = 0; i < n; ++i) dst[(size_t) i] = (int) v->items[(size_t) i].num();
        return true;
    };
    const int block_count = (int) num("block_count", 41);
    const int nextn = (int) num("nextn_predict_layers", 0);
    out.arch = 2;
    out.nc = true;
    out.hc = (int) num("hyper_connection.count", 3);
    out.n_embd = (int) num("embedding_length", 3072);
    out.n_layers = block_count - nextn;
    // the MTP block (blk.<n_layers>: eh_proj, an MQA layer, the latent MoE, shared_head_norm) drafts for the verify
    // window - load_mtp reads it from the GGUF (the pack carries the trunk only); a file without it: nextn 0
    out.nextn = nextn == 1 ? 1 : 0;
    out.n_head = (int) num("attention.head_count", 16);
    out.head_dim = (int) num("attention.key_length", 256);
    const int v_len = (int) num("attention.value_length", out.head_dim);
    out.attn_head_kv = 1;
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-5);
    out.n_rot = 0;   // (no RoPE)
    out.idx_heads = (int) num("attention.indexer.head_count", 4);
    out.idx_key = (int) num("attention.indexer.key_length", 128);
    out.idx_top_k = (int) num("attention.indexer.top_k", 2048);
    out.d_conv = (int) num("ssm.conv_kernel", 4);
    out.nc_gdp_heads = (int) num("ssm.group_count", 24);
    const int dt_rank = (int) num("ssm.time_step_rank", out.nc_gdp_heads);
    const int inner = (int) num("ssm.inner_size", 1536);
    out.ssm_state = (int) num("ssm.state_size", 128);
    out.nc_gdp_steps = 3;   // (llama.cpp: hparams.ssm_householder_count = 3, not a key)
    out.nc_gdp_v = out.nc_gdp_heads > 0 ? inner / out.nc_gdp_heads : 0;
    out.nc_decay_min = (float) num("ssm.decay_min", 0.0);
    out.nc_ln_eps = (float) num("attention.layer_norm_epsilon", 1e-6);
    out.n_expert = (int) num("expert_count", 512);
    out.n_exp_used = (int) num("expert_used_count", 10);
    out.x_exp = (int) num("moe_latent_size", 768);
    out.gating = (int) num("expert_gating_func", 2) == 2 ? 0 : -1;   // (llama.cpp's 2 = sigmoid = Abyss's gating 0)
    out.w_scale = (float) num("expert_weights_scale", 1.0);
    out.norm_w = (int) num("expert_weights_norm", 1) != 0 ? 1 : 0;
    const int n_shared_file = (int) num("expert_shared_count", 1);
    std::string bias_space = "score";
    if (const auto* v = g.get(p + "router_bias_space"); v && v->type == strata::MetaType::STRING) bias_space = v->s;
    std::vector<int> ff, ffe, hkv;
    if (!per_layer("feed_forward_length", block_count, ff, 0) ||
        !per_layer("expert_feed_forward_length", block_count, ffe, 0) ||
        !per_layer("attention.head_count_kv", block_count, hkv, 0) || out.n_layers < 1) {
        err = "nemochonk: feed_forward_length / expert_feed_forward_length / attention.head_count_kv list fewer entries "
              "than layers";
        return false;
    }
    out.n_head_kv.assign((size_t) out.n_layers, 0);
    out.nc_ffn.assign((size_t) out.n_layers, 0);
    out.n_ff_dense = 0;
    out.n_ff_exp = 0;
    out.dense_lead = out.n_layers;   // (the first MoE layer: the layers before it hold no experts)
    bool same = true;
    for (int il = 0; il < out.n_layers; ++il) {
        out.n_head_kv[(size_t) il] = hkv[(size_t) il];
        if (hkv[(size_t) il] != 0 && hkv[(size_t) il] != 1) same = false;
        if (ffe[(size_t) il] > 0) {
            out.nc_ffn[(size_t) il] = 2;
            if (out.n_ff_exp != 0 && out.n_ff_exp != ffe[(size_t) il]) same = false;
            out.n_ff_exp = ffe[(size_t) il];
            out.dense_lead = std::min(out.dense_lead, il);
            if (ff[(size_t) il] > 0) same = false;   // (a dense FFN beside the MoE: not this arch)
        } else if (ff[(size_t) il] > 0) {
            out.nc_ffn[(size_t) il] = 1;
            if (out.n_ff_dense != 0 && out.n_ff_dense != ff[(size_t) il]) same = false;
            out.n_ff_dense = ff[(size_t) il];
        }
    }
    // the MTP block's slot: an attention layer with the MoE of the trunk's width, or no drafter
    if (out.nextn == 1) {
        const size_t m = (size_t) out.n_layers;
        if (hkv[m] == 1 && ffe[m] > 0 && ffe[m] == out.n_ff_exp && ff[m] == 0) out.nc_ffn.push_back(2);
        else out.nextn = 0;
    }
    if (out.n_ff_dense == 0) out.n_ff_dense = 32;   // (no dense layer: the scratch at its smallest)
    out.n_ff_shexp = out.n_ff_exp;
    // (the shared expert is nemochonk_fast_path.cu's: fast_moe's shared-expert slots - a gate / up / down trio of
    // n_shared x n_ff_exp - are not used)
    out.n_shared = 0;
    out.swiglu_exp = out.swiglu_shexp = kRelu2Limit;   // (ReLU^2 everywhere: glm_fast's negative limit)
    // the qwen35 path's shared state (qwen35_alloc): the delta-net state rows hold heads x v x 128 floats (ssm_state x
    // ssm_v_heads x ssm_state: twice that), the conv rows the conv's channels - ssm_conv_dim() = 2 ssm_k_heads
    // ssm_state + ssm_inner = heads (128 + steps (128 + v)) with ssm_inner the GDP's inner width
    out.ssm_v_heads = out.nc_gdp_heads;
    out.ssm_inner = inner;
    out.ssm_k_heads = out.ssm_state > 0 ? (out.nc_conv_ch() - inner) / (2 * out.ssm_state) : 0;
    out.kda_head_dim = out.ssm_state;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = (int) num("vocab_size", 262144);
    if (out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_expert <= 0 || out.n_expert > 512 || out.n_exp_used < 1 ||
        out.n_exp_used > strata::kernels::glmf::kMaxK || out.gating != 0 || out.hc != 3 || n_shared_file != 1 || !same ||
        out.n_ff_exp <= 0 || out.n_ff_exp % 256 != 0 || out.n_ff_dense % 32 != 0 || out.x_exp <= 0 ||
        out.x_exp % 256 != 0 || out.x_exp > out.n_embd || (bias_space != "score" && bias_space != "logit")) {
        err = "nemochonk: embedding_length / expert_* / moe_latent_size / expert_gating_func / router_bias_space / "
              "hyper_connection.count are off (3 streams, a sigmoid router with a score- or logit-space bias, one shared expert, "
              "one expert width, one KV head)";
        return false;
    }
    if (bias_space == "logit") out.gating = 4;   // (Flash: the experts chosen by logit + bias, weighted by their sigmoids)
    if (out.ssm_state != 128 || out.d_conv != 4 || dt_rank != out.nc_gdp_heads || out.nc_gdp_heads <= 0 ||
        out.nc_gdp_heads > 64 || inner != 64 * out.nc_gdp_heads || out.head_dim != 256 || v_len != out.head_dim ||
        out.n_head <= 0 || out.n_head > 64 || 2 * out.ssm_k_heads * out.ssm_state + inner != out.nc_conv_ch()) {
        err = "nemochonk: the kernels take ssm state 128, conv 4, 64-wide GDP values, <= 64 GDP heads, <= 64 attention "
              "heads of 256 (k = v)";
        return false;
    }
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// nemotron_h_moe (NVIDIA Nemotron-H MoE: Nemotron-Labs Cascade-3-30B-A3B): the hparams llama.cpp's loader reads
// (src/models/nemotron-h.cpp load_arch_hparams), Cascade-3's values as defaults; the qwen35moe path (arch 2) with nc
// and nh set.  The layer kinds: attention.head_count_kv (> 0: attention), feed_forward_length per layer (> 0: the
// MoE), both 0: Mamba-2.  The router is a sigmoid with exp_probs_b (llama.cpp fixes it: no expert_gating_func key)
bool Glm5Geometry::from_gguf_nemotron_h(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "nemotron_h_moe.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    const auto per_layer = [&](const std::string& key, int n, std::vector<int>& dst, int def) {
        dst.assign((size_t) n, def);
        const auto* v = g.get(p + key);
        if (v == nullptr) return true;
        if (v->type != strata::MetaType::ARRAY) {
            if (v->is_num()) dst.assign((size_t) n, (int) v->num());
            return true;
        }
        if (v->items.size() < (size_t) n) return false;
        for (int i = 0; i < n; ++i) dst[(size_t) i] = (int) v->items[(size_t) i].num();
        return true;
    };
    const int block_count = (int) num("block_count", 52);
    const int nextn = (int) num("nextn_predict_layers", 0);
    out.arch = 2;
    out.nc = true;
    out.nh = true;
    out.hc = 1;
    out.n_embd = (int) num("embedding_length", 2688);
    out.n_layers = block_count - nextn;
    out.nextn = 0;   // (a NextN block, where a file has one, is not served)
    out.n_head = (int) num("attention.head_count", 32);
    out.head_dim = (int) num("attention.key_length", 128);
    const int v_len = (int) num("attention.value_length", out.head_dim);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-5);
    out.n_rot = 0;   // (no RoPE: llama.cpp's build_attn without a rope step)
    out.d_conv = (int) num("ssm.conv_kernel", 4);
    out.ssm_state = (int) num("ssm.state_size", 128);
    out.nh_inner = (int) num("ssm.inner_size", 4096);
    out.nh_heads = (int) num("ssm.time_step_rank", 64);
    out.nh_groups = (int) num("ssm.group_count", 8);
    out.n_expert = (int) num("expert_count", 128);
    out.n_exp_used = (int) num("expert_used_count", 6);
    out.x_exp = 0;    // (no latent: the experts read the layer's normed input)
    out.gating = 0;   // (sigmoid)
    out.w_scale = (float) num("expert_weights_scale", 1.0);
    if (out.w_scale == 0.0f) out.w_scale = 1.0f;   // (llama.cpp: 0 = no scale)
    out.norm_w = (int) num("expert_weights_norm", 0) != 0 ? 1 : 0;
    const int n_shared_file = (int) num("expert_shared_count", 1);
    const int latent = (int) num("moe_latent_size", 0);
    std::vector<int> ff, ffe, hkv, used;
    if (!per_layer("feed_forward_length", block_count, ff, 0) ||
        !per_layer("expert_feed_forward_length", block_count, ffe, 0) ||
        !per_layer("attention.head_count_kv", block_count, hkv, 0) ||
        !per_layer("expert_used_count", block_count, used, out.n_exp_used) || out.n_layers < 1) {
        err = "nemotron_h_moe: feed_forward_length / expert_feed_forward_length / attention.head_count_kv / "
              "expert_used_count list fewer entries than layers";
        return false;
    }
    out.n_head_kv.assign((size_t) out.n_layers, 0);
    out.nc_ffn.assign((size_t) out.n_layers, 0);
    out.nh_kind.assign((size_t) out.n_layers, 0);
    out.n_ff_dense = 32;   // (no dense FFN: the scratch at its smallest)
    out.n_ff_exp = 0;
    out.attn_head_kv = 0;
    out.dense_lead = out.n_layers;
    bool same = true;
    for (int il = 0; il < out.n_layers; ++il) {
        const size_t i = (size_t) il;
        if (hkv[i] > 0) {   // (attention; llama.cpp: n_ff 0 on it)
            out.nh_kind[i] = 1;
            out.n_head_kv[i] = hkv[i];
            if (out.attn_head_kv != 0 && out.attn_head_kv != hkv[i]) same = false;
            out.attn_head_kv = hkv[i];
            if (ff[i] != 0) same = false;
        } else if (ff[i] > 0) {   // (the MoE: llama.cpp's width is expert_feed_forward_length, or n_ff / n_expert_used)
            out.nh_kind[i] = 2;
            out.nc_ffn[i] = 2;
            const int w = ffe[i] > 0 ? ffe[i] : ff[i] / std::max(1, used[i]);
            if (out.n_ff_exp != 0 && out.n_ff_exp != w) same = false;   // (the Puzzle models: a width a layer - not served)
            if (used[i] != out.n_exp_used) same = false;
            out.n_ff_exp = w;
            out.dense_lead = std::min(out.dense_lead, il);
        }
    }
    if (out.attn_head_kv == 0) out.attn_head_kv = 1;   // (no attention layer: the scratch's size)
    out.n_ff_shexp = (int) num("expert_shared_feed_forward_length", out.n_ff_exp);
    out.n_shared = 0;   // (the shared expert is nemotron_fast_path.cu's, as nemochonk's)
    out.swiglu_exp = out.swiglu_shexp = kRelu2PlainLimit;
    // qwen35_alloc's rows: a recurrent layer's state ssm_state x ssm_v_heads x ssm_state floats = nh_inner x ssm_state,
    // its conv rows ssm_conv_dim() = nh_inner + 2 nh_groups ssm_state channels
    out.ssm_inner = out.nh_inner;
    out.ssm_k_heads = out.nh_groups;
    out.ssm_v_heads = out.ssm_state > 0 ? out.nh_inner / out.ssm_state : 0;
    out.kda_head_dim = out.ssm_state;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = (int) num("vocab_size", 131072);
    if (nextn != 0 || latent != 0 || out.n_embd <= 0 || out.n_embd % 32 != 0 || out.n_embd > 4096 || out.n_expert <= 0 ||
        out.n_expert > 512 || out.n_exp_used < 1 || out.n_exp_used > strata::kernels::glmf::kMaxK || n_shared_file != 1 ||
        !same || out.n_ff_exp <= 0 || out.n_ff_exp % 32 != 0 || out.n_ff_shexp <= 0 || out.n_ff_shexp % 32 != 0) {
        err = "nemotron_h_moe: embedding_length / expert_* / moe_latent_size / nextn_predict_layers are off (one "
              "shared expert, one expert width and count a layer, no latent, no NextN block, widths in 32s)";
        return false;
    }
    if (out.ssm_state != 128 || out.d_conv < 2 || out.d_conv > 8 || out.nh_groups <= 0 || out.nh_heads <= 0 ||
        out.nh_heads % out.nh_groups != 0 || out.nh_inner % out.nh_heads != 0 || out.nh_inner % out.ssm_state != 0 ||
        (out.nh_inner / out.nh_groups) % 32 != 0 || out.nh_inner / out.nh_groups > 1024 || out.head_dim != 128 ||
        v_len != out.head_dim ||
        out.n_head <= 0 || out.n_head % out.attn_head_kv != 0) {
        err = "nemotron_h_moe: the kernels take ssm state 128, heads in whole groups of at most 1024 values (in 32s), "
              "attention heads of 128 (k = v)";
        return false;
    }
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// gemma4 (Google Gemma 4 26B-A4B): the GGUF's gemma4.* keys (llama.cpp's convert names; the meaning checked against
// the HF config / modeling_gemma4.py), Gemma-4-26B-A4B's values as defaults; the qwen35moe path (arch 2) with gem4 set.
// Every layer is attention: n_head_kv per layer (head_count_kv: an array), the window layers by
// attention.sliding_window_pattern (1 = sliding).  The dense model (no expert_count) and the per-layer embeddings
// (embedding_length_per_layer_input) / shared KV layers of the E2B / E4B models are refused
bool Glm5Geometry::from_gguf_gemma4(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "gemma4.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    out.arch = 2;
    out.gem4 = true;
    out.hc = 1;
    out.n_embd = (int) num("embedding_length", 2816);
    out.n_layers = (int) num("block_count", 30);
    out.nextn = 0;
    out.n_head = (int) num("attention.head_count", 16);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    out.head_dim = (int) num("attention.key_length", 512);
    out.gem_hd_swa = (int) num("attention.key_length_swa", 256);
    const int v_len = (int) num("attention.value_length", out.head_dim);
    const int v_len_swa = (int) num("attention.value_length_swa", out.gem_hd_swa);
    out.n_rot = (int) num("rope.dimension_count", out.head_dim);
    out.n_rot_swa = (int) num("rope.dimension_count_swa", out.gem_hd_swa);
    out.rope_base = (float) num("rope.freq_base", 1000000.0);
    out.rope_base_swa = (float) num("rope.freq_base_swa", 10000.0);
    out.n_swa = (int) num("attention.sliding_window", 1024);
    out.ink_softcap = (float) num("final_logit_softcapping", 0.0);
    out.n_expert = (int) num("expert_count", 0);
    out.n_exp_used = (int) num("expert_used_count", 8);
    out.n_ff_exp = (int) num("expert_feed_forward_length", 704);
    out.n_ff_dense = (int) num("feed_forward_length", 2112);
    out.n_ff_shexp = 0;
    out.n_shared = 0;
    out.dense_lead = 0;
    out.gating = 2;   // (a softmax over every expert, the top-k renormalised - qwen35moe's)
    out.w_scale = 1.0f;
    out.norm_w = 1;
    out.swiglu_exp = out.swiglu_shexp = kGeluLimit;   // (GELU-tanh GLUs: the experts' and the dense FFN's)
    out.gem_emb_scale = std::sqrt((float) out.n_embd);
    // no delta-net layers: the GDN scratch at its smallest (qwen35_alloc is not reached for gem4, a few sizes read it)
    out.ssm_state = 32;
    out.ssm_k_heads = out.ssm_v_heads = 1;
    out.ssm_inner = 32;
    out.d_conv = 4;
    out.kda_head_dim = out.head_dim;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = 262144;
    // the KV heads per layer and the window layers
    out.n_head_kv.assign((size_t) out.n_layers, (int) num("attention.head_count_kv", 8));
    if (const auto* v = g.get(p + "attention.head_count_kv"); v && v->type == strata::MetaType::ARRAY) {
        if (v->items.size() < (size_t) out.n_layers) {
            err = "gemma4: attention.head_count_kv lists fewer entries than layers";
            return false;
        }
        for (int il = 0; il < out.n_layers; ++il) out.n_head_kv[(size_t) il] = (int) v->items[(size_t) il].num();
    }
    out.gem_swa.assign((size_t) out.n_layers, 0);
    {
        const auto* v = g.get(p + "attention.sliding_window_pattern");
        if (v == nullptr || v->type != strata::MetaType::ARRAY || v->items.size() < (size_t) out.n_layers) {
            err = "gemma4: attention.sliding_window_pattern (an array a layer) is missing";
            return false;
        }
        for (int il = 0; il < out.n_layers; ++il) out.gem_swa[(size_t) il] = v->items[(size_t) il].u != 0;
    }
    out.attn_head_kv = 0;
    out.gem_kv_swa = 0;
    for (int il = 0; il < out.n_layers; ++il) {
        int& kv = out.gem_swa[(size_t) il] ? out.gem_kv_swa : out.attn_head_kv;
        const int n = out.n_head_kv[(size_t) il];
        if (kv != 0 && kv != n) {
            err = "gemma4: the layers of one kind differ in their KV heads (not supported)";
            return false;
        }
        kv = n;
    }
    if (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.n_expert <= 0 || out.n_expert > 512 ||
        out.n_exp_used < 1 || out.n_exp_used > strata::kernels::glmf::kMaxK || out.n_ff_exp % 32 != 0 ||
        out.n_ff_dense % 32 != 0) {
        err = "gemma4: block_count / embedding_length / expert_count / expert_used_count / the FFN widths are off (the "
              "dense Gemma 4 models are not supported)";
        return false;
    }
    if ((int) num("embedding_length_per_layer_input", 0) != 0 || (int) num("attention.shared_kv_layers", 0) != 0) {
        err = "gemma4: per-layer embeddings / shared KV layers (Gemma 4 E2B / E4B) are not supported";
        return false;
    }
    if (out.head_dim != v_len || out.gem_hd_swa != v_len_swa || (out.head_dim != 256 && out.head_dim != 512) ||
        (out.gem_hd_swa != 256 && out.gem_hd_swa != 512) || out.n_rot != out.head_dim || out.n_rot_swa != out.gem_hd_swa ||
        out.attn_head_kv <= 0 || out.gem_kv_swa <= 0 || out.n_head % out.attn_head_kv != 0 ||
        out.n_head % out.gem_kv_swa != 0 || out.n_head / out.attn_head_kv > 16 || out.n_head / out.gem_kv_swa > 16 ||
        out.n_head > 64 || out.n_swa < 1) {
        err = "gemma4: the attention kernels take head_dim 256 / 512 (k = v), RoPE over the whole head, <= 64 q heads "
              "in groups of <= 16 a KV head";
        return false;
    }
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// qwen4exp: the hparams llama.cpp's loader reads (src/models/qwen4exp.cpp load_arch_hparams), Qwen3.8-Flash-Next's
// values as defaults; on the qwen35moe path (arch 2) with q4x set: hc streams, no NextN block, top-k <= glmf::kMaxK
bool Glm5Geometry::from_gguf_qwen4exp(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "qwen4exp.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    out.arch = 2;
    out.q4x = true;
    out.hc = (int) num("hyper_connection.count", 4);
    out.hc_lr = (int) num("hyper_connection.low_rank", 320);
    out.n_embd = (int) num("embedding_length", 2560);
    out.nextn = 0;
    // (unsloth's Qwen4 files count the MTP block into block_count, nextn_predict_layers 1: the trunk is the rest; the
    // block is not run from the shards - the q4x drafter reads its own files)
    out.n_layers = (int) num("block_count", 48) - (int) num("nextn_predict_layers", 0);
    out.n_head = (int) num("attention.head_count", 24);
    out.attn_head_kv = (int) num("attention.head_count_kv", 2);
    out.head_dim = (int) num("attention.key_length", 256);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    out.n_rot = (int) num("rope.dimension_count", 64);
    out.rope_base = (float) num("rope.freq_base", 10000000.0);
    // Qwen4 dense: llama.cpp writes it under qwen4exp without expert_count (n_expert 0 in its loader), with
    // feed_forward_length and blk.N.ffn_gate / ffn_up / ffn_down - every layer dense, as the dense qwen35's
    const bool dense = g.get(p + "expert_count") == nullptr;
    if (dense) {
        out.n_expert = out.n_exp_used = out.n_ff_exp = out.n_ff_shexp = out.n_shared = 0;
        out.n_ff_dense = (int) num("feed_forward_length", 12288);
        out.dense_lead = out.n_layers + 1;
    } else {
        out.n_expert = (int) num("expert_count", 512);
        out.n_exp_used = (int) num("expert_used_count", 10);
        out.n_ff_exp = (int) num("expert_feed_forward_length", 640);
        out.n_ff_shexp = (int) num("expert_shared_feed_forward_length", out.n_ff_exp);
        out.n_shared = out.n_ff_shexp > 0 ? 1 : 0;
        out.n_ff_dense = 0;
        out.dense_lead = 0;
    }
    // the PLE layer (ple.layers: Flash-Next's [1]); no key - no PLE (llama.cpp writes none when ple_layer_ids is empty)
    out.q4x_ple = -1;
    if (const auto* v = g.get(p + "ple.layers"); v != nullptr) {
        if (v->type != strata::MetaType::ARRAY || v->items.size() != 1 || !v->items[0].is_num()) {
            err = "qwen4exp: ple.layers is not one layer (the PLE kernels take one)";
            return false;
        }
        out.q4x_ple = (int) v->items[0].num();
    }
    if (out.q4x_ple >= 0) {   // the hash's shape is fixed (trigrams, 8 heads an n-gram, 4 taps); its constants are the file's
        if (num("ple.ngram_size", 3) != 3 || num("ple.heads_per_ngram", 8) != 8 || num("ple.conv_kernel", 4) != 4) {
            err = "qwen4exp: ple.ngram_size / heads_per_ngram / conv_kernel other than 3 / 8 / 4 (not supported)";
            return false;
        }
        out.ple_eos = (int) num("ple.eos_token_id", 248044);
        out.ple_hd = (int) num("embedding_length_per_layer_input", 160);
        const auto arr = [&](const char* k, uint64_t* dst, size_t n) {
            const auto* a = g.get(p + k);
            if (a == nullptr || a->type != strata::MetaType::ARRAY || a->items.size() != n) return false;
            for (size_t i = 0; i < n; ++i) {
                if (!a->items[i].is_num()) return false;
                dst[i] = a->items[i].u;
            }
            return true;
        };
        const int got = (int) arr("ple.layer_multipliers", out.ple_mult, 3) + (int) arr("ple.head_vocab_sizes", out.ple_vocab, 16) +
                        (int) arr("ple.head_offsets", out.ple_off, 16);
        if (got != 0 && got != 3) {
            err = "qwen4exp: the ple.layer_multipliers / head_vocab_sizes / head_offsets keys are incomplete";
            return false;
        }
        out.ple_hash = got == 3;
        for (int h = 1; out.ple_hash && h < 16; ++h)
            if (out.ple_off[h] != out.ple_off[h - 1] + out.ple_vocab[h - 1]) {
                err = "qwen4exp: ple.head_offsets is not the running sum of head_vocab_sizes";
                return false;
            }
    }
    out.d_conv = (int) num("ssm.conv_kernel", 4);
    out.ssm_k_heads = (int) num("ssm.group_count", 16);
    out.ssm_inner = (int) num("ssm.inner_size", 6144);
    out.ssm_state = (int) num("ssm.state_size", 128);
    out.ssm_v_heads = (int) num("ssm.time_step_rank", 48);
    out.idx_heads = (int) num("attention.indexer.head_count", 4);
    out.idx_key = (int) num("attention.indexer.key_length", 128);
    out.idx_top_k = (int) num("attention.indexer.top_k", 2048);
    out.idx_kpool = 4;
    out.gating = 2;
    out.w_scale = 1.0f;
    out.norm_w = 1;
    out.swiglu_exp = out.swiglu_shexp = INFINITY;
    out.kda_head_dim = out.ssm_state;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = 248320;
    if (out.n_layers < 1 || out.n_embd <= 0 || out.n_embd % 256 != 0 || out.hc != 4 || out.hc_lr % 32 != 0 ||
        (!dense && (out.n_expert <= 0 || out.n_expert > 512 || out.n_exp_used < 1 || out.n_exp_used > 16)) ||
        (dense && (out.n_ff_dense <= 0 || out.n_ff_dense % 256 != 0))) {
        err = "qwen4exp: block_count / embedding_length / expert_count / expert_used_count / feed_forward_length / "
              "hyper_connection are off";
        return false;
    }
    if (out.q4x_ple >= out.n_layers) {
        err = "qwen4exp: ple.layers names a layer past block_count";
        return false;
    }
    if (out.n_shared != 0 && out.n_ff_shexp != out.n_ff_exp) {
        err = "qwen4exp: the shared expert's width differs from the experts' (not supported)";
        return false;
    }
    if (out.ssm_v_heads % out.ssm_k_heads != 0 || out.ssm_inner != out.ssm_v_heads * out.ssm_state || out.ssm_state > 128) {
        err = "qwen4exp: ssm.time_step_rank / group_count / inner_size / state_size do not fit the GDN kernels";
        return false;
    }
    if (out.head_dim != 256 || out.n_head % out.attn_head_kv != 0 || out.n_rot <= 0 || out.n_rot > out.head_dim ||
        out.n_rot % 2 != 0) {
        err = "qwen4exp: the attention kernels take head_dim 256, n_head a multiple of head_count_kv, an even n_rot";
        return false;
    }
    // attention.recurrent_layers when the file has it (llama.cpp reads it first: the converter writes it from
    // layer_types), else full_attention_interval: every interval-th layer is attention (compress_ratios 4 the same)
    const int every = (int) num("full_attention_interval", 4);
    out.n_head_kv.assign((size_t) out.n_layers, 0);
    for (int il = 0; il < out.n_layers; ++il) out.n_head_kv[(size_t) il] = (il + 1) % every == 0 ? out.attn_head_kv : 0;
    const auto* rl = g.get(p + "attention.recurrent_layers");
    if (rl != nullptr && rl->type == strata::MetaType::ARRAY) {
        if (rl->count < (uint64_t) out.n_layers) {
            err = "qwen4exp: attention.recurrent_layers has fewer entries than block_count";
            return false;
        }
        // (the reader keeps the first 64 items of an array: past them the interval's rule stands, and the kept items
        // must agree with it)
        for (size_t il = 0; il < rl->items.size() && il < (size_t) out.n_layers; ++il)
            out.n_head_kv[il] = rl->items[il].num() != 0.0 ? 0 : out.attn_head_kv;
        if (rl->items.size() < (size_t) out.n_layers)
            for (size_t i = 0; i < rl->items.size(); ++i)
                if ((rl->items[i].num() != 0.0) != (((int) i + 1) % every != 0)) {
                    err = "qwen4exp: attention.recurrent_layers (more than 64 layers) differs from full_attention_interval";
                    return false;
                }
    }
    // the QSA blocks pool 4 cells (idx_kpool): a file whose attention layers say another ratio is refused
    if (const auto* cr = g.get(p + "attention.compress_ratios"); cr != nullptr && cr->type == strata::MetaType::ARRAY)
        for (const auto& v : cr->items)
            if (v.num() != 0.0 && v.num() != (double) out.idx_kpool) {
                err = "qwen4exp: attention.compress_ratios other than " + std::to_string(out.idx_kpool) + " (not supported)";
                return false;
            }
    if (out.q4x_ple >= 0 && out.n_head_kv[(size_t) out.q4x_ple] != 0) {
        err = "qwen4exp: the PLE layer is not a linear-attention layer";
        return false;
    }
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    return true;
}

// deepseek4: the hparams llama.cpp's loader reads (src/models/deepseek4.cpp load_arch_hparams), with the released
// DeepSeek-V4-Flash values as defaults.  The glm5-next fields the shared kernels read are set to what they mean here:
// every layer is an attention + MoE layer (no KDA, no dense lead), the MoE shapes are the model's.
bool Glm5Geometry::from_gguf_dsv4(const strata::GgufFile& g, Glm5Geometry& out, std::string& err,
                                  const std::string& prefix) {
    const std::string p = prefix;
    const bool x5 = p == "ernie5_5.";   // (ernie5_5: key_length is the MLA layers' 576, the HCA head key_length_swa)
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(p + key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    out = Glm5Geometry{};
    out.arch = 1;
    out.n_embd = (int) num("embedding_length", 4096);
    const int block_count = (int) num("block_count", 43);
    out.nextn = (int) num("nextn_predict_layers", 0);
    // antirez's deepseek-v4-gguf (and huihui-ai's copies) say nextn_predict_layers 1 but ship no draft block: their
    // last block is a trunk layer (it has the hyper-connections a NextN block lacks), so it counts as one
    if (out.nextn > 0 && g.find("blk." + std::to_string(block_count - 1) + ".hc_attn_fn.weight") != nullptr) out.nextn = 0;
    out.n_layers = block_count - out.nextn;
    out.n_head = (int) num("attention.head_count", 64);
    out.head_dim = (int) num(x5 ? "attention.key_length_swa" : "attention.key_length", 512);
    out.n_rot = (int) num("rope.dimension_count", 64);
    out.q_lora = (int) num("attention.q_lora_rank", 1024);
    out.kv_lora = out.head_dim;   // the one K=V row
    out.n_swa = (int) num("attention.sliding_window", 128);
    out.rope_base = (float) num("rope.freq_base", 10000.0);
    out.comp_rope_base = (float) num("attention.compress_rope_freq_base", 160000.0);
    out.yarn_factor = (float) num("rope.scaling.factor", 16.0);
    out.yarn_orig_ctx = (int) num("rope.scaling.original_context_length", 65536);
    // llama.cpp's loader keeps its hparams defaults (32 / 1) for the betas; the files carry the same values
    out.yarn_beta_fast = 32.0f;
    out.yarn_beta_slow = 1.0f;
    out.o_groups = (int) num("attention.output_group_count", 8);
    out.o_lora = (int) num("attention.output_lora_rank", 1024);
    out.idx_heads = (int) num("attention.indexer.head_count", 64);
    out.idx_key = (int) num("attention.indexer.key_length", 128);
    out.idx_top_k = (int) num("attention.indexer.top_k", 512);
    out.hc = (int) num("hyper_connection.count", 4);
    out.sinkhorn_iters = (int) num("hyper_connection.sinkhorn_iterations", 20);
    out.hc_eps = (float) num("hyper_connection.epsilon", 1e-6);
    out.norm_eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    out.n_expert = (int) num("expert_count", 256);
    out.n_exp_used = (int) num("expert_used_count", 6);
    out.n_ff_exp = (int) num("expert_feed_forward_length", 2048);
    out.n_shared = (int) num("expert_shared_count", 1);
    out.n_ff_dense = out.n_ff_exp;
    out.dense_lead = 0;
    out.w_scale = (float) num("expert_weights_scale", 1.0);
    out.norm_w = (int) num("expert_weights_norm", 1);
    out.swiglu_exp = (float) num("swiglu_clamp_exp", 10.0);
    out.swiglu_shexp = (float) num("swiglu_clamp_shexp", out.swiglu_exp);
    out.hash_layers = (int) num("hash_layer_count", 3);
    const int gfn = (int) num("expert_gating_func", 4);
    // ERNIE-5.5 (deepseek4.ernie.*, tools/ernie55_convert.py): sigmoid routers (2), summed over two - an engine without
    // the ernie path refuses the file here
    const bool ernie = x5 || g.get(p + "ernie.version") != nullptr;
    if (x5 && gfn != 2) {
        err = "ernie5_5: expert_gating_func " + std::to_string(gfn) + " (2, sigmoid, is implemented)";
        return false;
    }
    if (ernie && !x5 && (gfn != 2 || (int) num("ernie.version", 0) != 1)) {
        err = "ernie: deepseek4.ernie.version " + std::to_string((int) num("ernie.version", 0)) + " / expert_gating_func " +
              std::to_string(gfn) + " (version 1 with gating 2 is implemented)";
        return false;
    }
    if (!ernie && gfn != 4) {
        err = "deepseek4: expert_gating_func " + std::to_string(gfn) + " (only sqrt(softplus), 4, is implemented)";
        return false;
    }
    out.gating = ernie ? 3 : 1;
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;   // (the reader keeps only the first items of a long array)
    else
        out.n_vocab = 129280;
    out.comp_ratio.assign((size_t) out.n_layers, 0);
    if (const auto* v = g.get(p + "attention.compress_ratios"); v && v->type == strata::MetaType::ARRAY) {
        if (v->items.size() < (size_t) out.n_layers) {
            err = "deepseek4: attention.compress_ratios has fewer entries than layers";
            return false;
        }
        for (int il = 0; il < out.n_layers; ++il) out.comp_ratio[(size_t) il] = (int) v->items[(size_t) il].u;
    }
    for (int il = 0; il < out.n_layers; ++il) {
        const int r = out.comp_ratio[(size_t) il];
        if (r != 0 && r != 4 && r != 128) {
            err = "deepseek4: layer " + std::to_string(il) + " compress ratio " + std::to_string(r) + " (0, 4, 128 only)";
            return false;
        }
    }
    out.n_head_kv.assign((size_t) out.n_layers, 1);   // no KDA layer
    if (const auto* ml = g.get(p + "memt.layers"); ml != nullptr && ml->type == strata::MetaType::ARRAY) {
        // MemT-1.0-Flash (tools/memt_flash.py): the memory blocks of the listed layers
        out.memt = true;
        out.memt_heads = (int) num("memt.head_count", 64);
        out.memt_dim = (int) num("memt.key_length", 512);
        out.memt_qrank = (int) num("memt.q_rank", 1024);
        out.memt_groups = (int) num("memt.kv_groups", 8);
        out.memt_kvrank = (int) num("memt.kv_rank", 512);
        out.memt_grank = (int) num("memt.gate_rank", 512);
        out.memt_chunk = (int) num("memt.chunk_tokens", 2048);
        out.memt_softcap = (float) num("memt.softcap", 2.0);
        out.memt_eps = (float) num("memt.norm_eps", 1e-6);
        out.memt_layer.assign((size_t) out.n_layers, -1);
        int n = 0;
        for (const auto& it : ml->items) {
            const int il = (int) it.u;
            if (il < 0 || il >= out.n_layers || out.memt_layer[(size_t) il] >= 0) {
                err = "memt: deepseek4.memt.layers names layer " + std::to_string(il);
                return false;
            }
            out.memt_layer[(size_t) il] = n++;
        }
        if (out.memt_dim != 512 || out.memt_heads != out.n_head || out.memt_heads * out.memt_dim != out.n_head * out.head_dim ||
            out.memt_groups <= 0 || out.memt_heads % out.memt_groups != 0 || out.memt_qrank % 32 != 0 ||
            out.memt_kvrank % 32 != 0 || out.memt_grank % 32 != 0 || out.memt_groups > 8) {
            err = "memt: deepseek4 memory geometry (heads = attention heads of 512, <= 8 groups) is not implemented";
            return false;
        }
    }
    out.indexer_full.assign((size_t) out.n_layers, 1);
    out.idx_kpool = 4;          // (glm's k-pool fields: unused by the deepseek4 path, kept valid for shared sizing)
    out.qk_nope = out.v_head = out.head_dim;
    out.kda_head_dim = 32;      // (no KDA: the KDA scratch the shared arena carves stays tiny)
    if (ernie && !from_gguf_ernie(g, out, err)) return false;
    if (out.hc != 4 || out.head_dim != 512 || out.n_rot != 64 || out.idx_key != 128 || out.n_head % out.o_groups != 0 ||
        out.n_exp_used > (ernie ? 16 : 8) || out.n_expert > 512 || out.n_embd > 4096) {
        err = "deepseek4: unsupported geometry (hc 4, head_dim 512, rope 64, indexer key 128, <= 8 of <= 512 experts, "
              "n_embd <= 4096 are implemented)";
        return false;
    }
    return true;
}

// ERNIE-5.5-Flash-Preview's additions to the deepseek4 geometry (deepseek4.ernie.*, tools/ernie55_convert.py): the MLA
// layers, the latent MoE, the dense lead layer, SiTU.  Anything this engine does not run is refused here.
// ernie5_5 (Xylolabs' GGUFs, llama.cpp PR #31925's keys): the same values under ernie5_5.*, the MLA layers being the
// compress-ratio-0 ones, the VHA folded, MultiMax in ernie5_5.logit_multimax (r0..r3, t0..t3) - worklog
// 2026-11-28_ernie55-xylolabs.md checks each against our MX GGUF's tensors
bool Glm5Geometry::from_gguf_ernie(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const bool x5 = g.get("ernie5_5.block_count") != nullptr;
    const std::string p = x5 ? "ernie5_5." : "deepseek4.", e = p + "ernie.";
    const auto num = [&](const std::string& key, double def) -> double {
        const auto* v = g.get(key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    const auto flag = [&](const std::string& key, bool def) -> bool {
        const auto* v = g.get(key);
        return v == nullptr ? def : v->is_num() ? v->num() != 0.0 : def;
    };
    out.ernie = true;
    out.er_x5 = x5;
    out.er_mla.assign((size_t) out.n_layers, 0);
    if (x5) {
        for (int il = 0; il < out.n_layers; ++il) out.er_mla[(size_t) il] = out.comp_ratio[(size_t) il] == 0 ? 1 : 0;
    } else if (const auto* v = g.get(e + "mla_layers"); v && v->type == strata::MetaType::ARRAY) {
        for (const auto& it : v->items) {
            const int il = (int) it.num();
            if (il < 0 || il >= out.n_layers || out.comp_ratio[(size_t) il] != 0) {
                err = "ernie: deepseek4.ernie.mla_layers names layer " + std::to_string(il) +
                      " (a layer of the trunk with compress ratio 0)";
                return false;
            }
            out.er_mla[(size_t) il] = 1;
        }
    }
    for (int il = 0; il < out.n_layers; ++il)
        if (!out.er_mla[(size_t) il] && out.comp_ratio[(size_t) il] != 128) {
            err = "ernie: layer " + std::to_string(il) + " is neither an MLA layer nor HCA (ratio 128): not implemented";
            return false;
        }
    const int heads = (int) num(x5 ? p + "attention.head_count" : e + "mla.head_count", 64);
    out.er_mla_qlora = (int) num(x5 ? p + "attention.q_lora_rank" : e + "mla.q_lora_rank", 1024);
    out.er_mla_kvlora = (int) num(x5 ? p + "attention.kv_lora_rank" : e + "mla.kv_lora_rank", 512);
    out.er_mla_rope = (int) num(x5 ? p + "rope.dimension_count" : e + "mla.qk_rope_head_dim", 64);
    // (ernie5_5: key_length_mla is nope + rope, 256)
    out.er_mla_nope = x5 ? (int) num(p + "attention.key_length_mla", 256) - out.er_mla_rope
                         : (int) num(e + "mla.qk_nope_head_dim", 192);
    out.er_mla_v = (int) num(x5 ? p + "attention.value_length_mla" : e + "mla.v_head_dim", 256);
    // (ernie5_5: rope.freq_base is the plain RoPE's 8e6 - the HCA layers take compress_rope_freq_base, as ours)
    out.er_mla_rope_base = (float) num(x5 ? p + "rope.freq_base" : e + "mla.rope_freq_base", 8.0e6);
    out.er_vha_rank = x5 ? 0 : (int) num(e + "vha_rank", 16);   // (0: the folded M = I + V U^T stored as attn_vha)
    out.er_idx_top_k = (int) num(p + "attention.indexer.top_k", 2048);
    out.x_exp = (int) num(x5 ? p + "expert_latent_length" : e + "latent_size", 2048);
    out.er_hc_eps_out = x5 ? true : flag(e + "hc_rms_eps_outside_sqrt", true);
    out.er_multimax = x5 ? false : flag(e + "multimax", true);
    if (x5) {
        if (const auto* v = g.get(p + "logit_multimax"); v && v->type == strata::MetaType::ARRAY) {
            if (v->items.size() != 8) {
                err = "ernie5_5: logit_multimax has " + std::to_string(v->items.size()) + " values (8: r0..r3, t0..t3)";
                return false;
            }
            for (int i = 0; i < 8; ++i) out.er_mm[i] = (float) v->items[(size_t) i].num();
            out.er_multimax = out.er_mm_meta = true;
        }
    }
    // (ernie5_5 has no key: both reference stacks round the gate's sigmoid to BF16 - survey section 1.3)
    out.er_gate_bf16 = x5 ? true : flag(e + "attn_gate_sigmoid_bf16", true);
    const float sb = (float) num(x5 ? p + "activation.situ_beta" : e + "situ_beta", 4.0);
    const float slb = (float) num(x5 ? p + "activation.situ_linear_beta" : e + "situ_linear_beta", 25.0);
    const int routers = x5 ? 2 : (int) num(e + "router_count", 2);   // (ernie5_5: one [2 x 512] tensor, split by the pack)
    const bool lnorm = x5 ? true : flag(e + "latent_norm", true);
    out.dense_lead = (int) num(p + "leading_dense_block_count", 0);
    out.n_ff_dense = (int) num(p + "feed_forward_length", 14336);
    out.hash_layers = 0;
    // SiTU (4 tanh(g / 4) sigmoid(g) * 25 tanh(u / 25)): the expert kernels' negative limit (glm_fast.cu situ_act)
    out.swiglu_exp = out.swiglu_shexp = -1.0f;
    if (heads != out.n_head || out.er_mla_kvlora != 512 || out.er_mla_rope != 64 || out.er_mla_nope + out.er_mla_rope > 512 ||
        out.er_mla_v > 512 || out.er_mla_qlora % 32 != 0 || (x5 ? out.er_vha_rank != 0 : out.er_vha_rank < 1) || sb != 4.0f || slb != 25.0f ||
        routers != 2 || !lnorm || out.x_exp % 256 != 0 || out.x_exp > out.n_embd || out.n_ff_exp % 256 != 0 ||
        out.dense_lead < 0 || out.dense_lead >= out.n_layers || out.n_ff_dense % 32 != 0 || out.nextn != 0) {
        err = "ernie: unsupported geometry (MLA 64 heads of 192 + 64 / v <= 512 on a 512 latent, SiTU 4 / 25, two routers, "
              "a normed latent MoE, no NextN are implemented)";
        return false;
    }
    return true;
}

// DeepSeek V4.1 Flash (antirez/kyuz0's GGUF: HF config names under deepseek41.*; worklog 2026-10-18_deepseek41-spec.md
// sections 1 and 9).  The values ds4 checks against its fixed table (ds4.c config_validate_deepseek41_model) are read
// here and the layer roles derived from the source-layer lists.
bool Glm5Geometry::from_gguf_dsv41(const strata::GgufFile& g, Glm5Geometry& out, std::string& err) {
    const std::string p = "deepseek41.";
    // two layouts: antirez's / kyuz0's (ds4: HF config names, the layer roles as lists) and llama.cpp's converter
    // (mrfakename's 1017 GGUFs: deepseek4's key names, the roles implied by which tensors a layer has - the default
    // lists below are ds4's fixed ones, and dsv41_bind checks the tensors agree)
    const bool llama = g.get(p + "block_count") != nullptr;
    const auto num2 = [&](const std::string& ds4_key, const std::string& llama_key, double def) -> double {
        const auto* v = g.get(p + (llama ? llama_key : ds4_key));
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY) return v->items.empty() || !v->items[0].is_num() ? def : v->items[0].num();
        return v->is_num() ? v->num() : def;
    };
    const auto ids = [&](const std::string& key, std::vector<int>& o) {
        o.clear();
        const auto* v = g.get(p + key);
        if (!v || v->type != strata::MetaType::ARRAY) return false;
        for (const auto& it : v->items) o.push_back((int) it.u);
        return !o.empty();
    };
    out = Glm5Geometry{};
    out.arch = 1;
    out.v41 = true;
    out.n_embd = (int) num2("hidden_size", "embedding_length", 5120);
    out.n_layers = (int) num2("num_hidden_layers", "block_count", 40);
    out.nextn = 0;   // (neither layout ships the MTP block in the trunk file)
    out.n_head = (int) num2("num_attention_heads", "attention.head_count", 64);
    out.head_dim = (int) num2("head_dim", "attention.key_length", 512);
    out.n_rot = (int) num2("qk_rope_head_dim", "rope.dimension_count", 64);
    out.q_lora = (int) num2("q_lora_rank", "attention.q_lora_rank", 1280);
    out.kv_lora = out.head_dim;
    out.n_swa = (int) num2("sliding_window", "attention.sliding_window", 128);
    out.rope_base = (float) num2("rope_theta", "rope.freq_base", 10000.0);
    out.comp_rope_base = (float) num2("compress_rope_theta", "attention.compress_rope_freq_base", 160000.0);
    out.yarn_factor = (float) num2("rope_scaling.factor", "rope.scaling.factor", 16.0);
    out.yarn_orig_ctx = (int) num2("rope_scaling.original_max_position_embeddings", "rope.scaling.original_context_length", 65536);
    out.yarn_beta_fast = (float) num2("rope_scaling.beta_fast", "rope.scaling.yarn_beta_fast", 32.0);
    out.yarn_beta_slow = (float) num2("rope_scaling.beta_slow", "rope.scaling.yarn_beta_slow", 1.0);
    out.o_groups = (int) num2("o_groups", "attention.output_group_count", 8);
    out.o_lora = (int) num2("o_lora_rank", "attention.output_lora_rank", 1024);
    out.idx_heads = (int) num2("index_n_heads", "attention.indexer.head_count", 32);
    out.idx_key = (int) num2("index_head_dim", "attention.indexer.key_length", 128);
    out.idx_top_k = (int) num2("index_topk", "attention.indexer.top_k", 512);
    out.hc = (int) num2("hc_mult", "hyper_connection.count", 4);
    out.sinkhorn_iters = (int) num2("hc_sinkhorn_iters", "hyper_connection.sinkhorn_iterations", 20);
    out.hc_eps = (float) num2("hc_eps", "hyper_connection.epsilon", 1e-6);
    out.norm_eps = (float) num2("rms_norm_eps", "attention.layer_norm_rms_epsilon", 1e-20);
    out.n_expert = (int) num2("n_routed_experts", "expert_count", 384);
    out.n_exp_used = (int) num2("num_experts_per_tok", "expert_used_count", 6);
    out.n_ff_exp = (int) num2("moe_intermediate_size", "expert_feed_forward_length", 2304);
    out.n_shared = (int) num2("n_shared_experts", "expert_shared_count", 1);
    out.n_ff_dense = out.n_ff_exp;
    out.dense_lead = 0;
    out.w_scale = (float) num2("routed_scaling_factor", "expert_weights_scale", 1.5);
    out.norm_w = 1;
    out.swiglu_exp = (float) num2("swiglu_limit", "swiglu_clamp_exp", 10.0);
    out.swiglu_shexp = (float) num2("swiglu_limit", "swiglu_clamp_shexp", 10.0);
    out.hash_layers = (int) num2("hash_layer_count", "hash_layer_count", 0);
    out.gating = 1;
    // (llama.cpp PR 30817 - unsloth's 1017 GGUFs - writes the candidate keys and the source lists under attention.*)
    const bool pr = llama && g.get(p + "attention.kv_source_layers") != nullptr;
    out.cand_layer = (int) num2("candidate_source_layer_id", pr ? "attention.indexer.candidate_source_layer" : "candidate_source_layer_id", 20);
    out.cand_blocks = (int) num2("candidate_topk_blocks", pr ? "attention.indexer.candidate_top_k_blocks" : "candidate_topk_blocks", 2048);
    out.cand_bs = (int) num2("candidate_block_size", pr ? "attention.indexer.candidate_block_size" : "candidate_block_size", 8);
    if (out.hash_layers != 0) { err = "deepseek41: hash-routed layers (V4.1 has none)"; return false; }
    if (llama) {
        if ((int) num2("", "expert_gating_func", 4) != 4) { err = "deepseek41: expert_gating_func is not 4"; return false; }
    } else {
        const auto str = [&](const char* key) -> std::string {
            const auto* v = g.get(p + key);
            return v && v->type == strata::MetaType::STRING ? v->s : std::string();
        };
        if (str("scoring_func") != "sqrtsoftplus" || str("topk_method") != "noaux_tc" || str("hidden_act") != "silu") {
            err = "deepseek41: scoring_func / topk_method / hidden_act are not sqrtsoftplus / noaux_tc / silu";
            return false;
        }
    }
    if (const auto* v = g.get("tokenizer.ggml.tokens"); v && v->type == strata::MetaType::ARRAY)
        out.n_vocab = (int) v->count;
    else
        out.n_vocab = 129280;
    std::vector<int> ratios, kv_ids, idx_ids, eng_ids;
    if (!ids(llama ? "attention.compress_ratios" : "compress_ratios", ratios) || ratios.size() < (size_t) out.n_layers ||
        !(ids("engram.layer_ids", eng_ids) || ids("ple.layers", eng_ids) || ids("engram.layers", eng_ids))) {
        err = "deepseek41: compress_ratios / engram.layer_ids missing";
        return false;
    }
    if (pr) {
        if (!ids("attention.kv_source_layers", kv_ids) || !ids("attention.indexer.source_layers", idx_ids)) {
            err = "deepseek41: attention.kv_source_layers / attention.indexer.source_layers missing";
            return false;
        }
    } else if (llama) {
        kv_ids = {2, 8, 14, 20};
        idx_ids = {2, 8, 14, 20, 24, 28, 32, 36};
    } else if (!ids("kv_source_layer_ids", kv_ids) || !ids("index_source_layer_ids", idx_ids)) {
        err = "deepseek41: kv_source_layer_ids / index_source_layer_ids missing";
        return false;
    }
    const size_t L = (size_t) out.n_layers;
    out.comp_ratio.assign(L, 0);
    out.kv_slot.assign(L, -1);
    out.kv_src.assign(L, 0);
    out.idx_src.assign(L, 0);
    out.eng_slot.assign(L, -1);
    for (int il = 0; il < out.n_layers; ++il) {
        const int r = ratios[(size_t) il];
        if (r != 0 && r != 1 && r != 2) {
            err = "deepseek41: layer " + std::to_string(il) + " compress ratio " + std::to_string(r) + " (0, 1, 2 only)";
            return false;
        }
        out.comp_ratio[(size_t) il] = r;
    }
    for (size_t k = 0; k < kv_ids.size(); ++k) {
        const int s = kv_ids[k];
        if (s < 0 || s >= out.n_layers || out.comp_ratio[(size_t) s] == 0) {
            err = "deepseek41: kv source layer " + std::to_string(s) + " is not a compressed layer";
            return false;
        }
        out.kv_src[(size_t) s] = 1;
    }
    // a compressed layer reads the last KV source at or before it (llama.cpp's rule; ds4 hard-codes the same 0/1/2/3)
    int slot = -1, last_src = -1;
    for (int il = 0; il < out.n_layers; ++il) {
        if (out.kv_src[(size_t) il]) { ++slot; last_src = il; }
        if (out.comp_ratio[(size_t) il] == 0) continue;
        if (slot < 0 || out.comp_ratio[(size_t) last_src] != out.comp_ratio[(size_t) il]) {
            err = "deepseek41: layer " + std::to_string(il) + " has no KV source of its ratio before it";
            return false;
        }
        out.kv_slot[(size_t) il] = slot;
    }
    for (int s : idx_ids) {
        if (s < 0 || s >= out.n_layers || out.kv_slot[(size_t) s] < 0) {
            err = "deepseek41: index source layer " + std::to_string(s) + " is not a compressed layer";
            return false;
        }
        out.idx_src[(size_t) s] = 1;
    }
    for (int il = 0; il < out.n_layers; ++il)
        if (out.kv_slot[(size_t) il] >= 0 && !out.idx_src[(size_t) il]) {
            bool before = false;   // a reader needs an index source of its slot before it
            for (int j = il - 1; j >= 0 && out.kv_slot[(size_t) j] >= 0; --j) before |= out.idx_src[(size_t) j] != 0;
            if (!before) {
                err = "deepseek41: layer " + std::to_string(il) + " reads a top-k no index source made";
                return false;
            }
        }
    for (size_t k = 0; k < eng_ids.size(); ++k) {
        const int e = eng_ids[k];
        if (e < 0 || e >= out.n_layers || k > 1) { err = "deepseek41: engram.layer_ids"; return false; }
        out.eng_slot[(size_t) e] = (int) k;
    }
    if (out.cand_layer < 0 || out.cand_layer >= out.n_layers || !out.idx_src[(size_t) out.cand_layer]) {
        err = "deepseek41: candidate_source_layer_id is not an index source";
        return false;
    }
    out.n_head_kv.assign(L, 1);
    out.indexer_full.assign(L, 1);
    out.idx_kpool = 4;
    out.qk_nope = out.v_head = out.head_dim;
    out.kda_head_dim = 32;
    if (out.hc != 4 || out.head_dim != 512 || out.n_rot != 64 || out.idx_key != 128 || out.n_head % out.o_groups != 0 ||
        out.n_exp_used > 8 || out.n_expert > 512 || out.n_embd > 5120 || out.n_embd % 512 != 0) {
        err = "deepseek41: unsupported geometry (hc 4, head_dim 512, rope 64, indexer key 128, <= 8 of <= 512 experts, "
              "n_embd <= 5120 are implemented)";
        return false;
    }
    return true;
}

// ================================ the model ================================

Glm5Model::~Glm5Model() {
    next_port_.reset();
    hop_link_.reset();   // (its buffers and events are on both parts' devices: before either goes)
    if (split_next_) split_next_.reset();   // the tail half first (its service thread, its device)
    cudaSetDevice(dev_);   // every free below belongs to this half's device
    if (mrope_d_ != nullptr) {
        if (strata::kernels::mrope_table() == mrope_d_) strata::kernels::mrope_table_set(nullptr);
        cudaFree(mrope_d_);
        mrope_d_ = nullptr;
    }
    fast_destroy();
    ling_free();      // (ling: the k_b / v_b rows and the attention scratch it allocated)
    raon_free();      // (raon: the same, its scratch)
    nc_free();        // (nemochonk: the same)
    nh_free();        // (nemotron_h: the same)
    giga_free();      // (giga: its device copies and scratch)
    ds32_free();      // (ds32: its device copies and scratch)
    memt_free();      // (memt: the memory states and scratch)
    prism_free();     // (prism: the sign vectors and scratch)
    q35d_destroy();   // (load_pack's record when fast_setup never ran)
    if (!stage_workers_.empty()) {
        // stop the staging pool: without this the workers block in stage_cv_ forever and the
        // process hangs at exit (their std::thread destructors must see joined threads)
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_quit_ = true;
        }
        stage_cv_.notify_all();
        for (auto& w : stage_workers_) w.join();
        stage_workers_.clear();
    }
    if (stream_hop_) {
        cudaStreamDestroy((cudaStream_t) stream_hop_);
        cudaEventDestroy((cudaEvent_t) ev_a_pipe_);
        cudaEventDestroy((cudaEvent_t) ev_h_pipe_);
    }
    for (void* ev : ev_h2d_)
        if (ev) cudaEventDestroy((cudaEvent_t) ev);
    if (hop_side_) cudaFree(hop_side_);
    if (timing_ && t_tokens_ > 0) {
        const double n = (double) t_tokens_;
        std::fprintf(stderr,
                     "glm timing: %lld tokens | dense %.1f ms/tok | expert tail %.1f ms/tok (pool host %.1f) "
                     "| rest %.1f ms/tok | pool hits %llu misses %llu\n",
                     (long long) t_tokens_, t_dense_ / n, t_tail_ / n, t_pool_host_ / n, t_rest_ / n,
                     (unsigned long long) pool_hits_, (unsigned long long) pool_misses_);
    }
    for (void* ev : {tev_a_, tev_b_, tev_c_, tev_d_})
        if (ev) cudaEventDestroy((cudaEvent_t) ev);
    if (d_tok_) cudaFree(d_tok_);
    if (w_arena_) cudaFree(w_arena_);
    if (fitq_signs_arena_ != nullptr) cudaFree(fitq_signs_arena_);
    if (mtp_arena_) cudaFree(mtp_arena_);
    if (state_) cudaFree(state_);
    if (sc_) cudaFree(sc_);
    if (d_pos_) cudaFree(d_pos_);
    if (pool_) cudaFree(pool_);
    if (dev_xq_) cudaFree(dev_xq_);
    if (dev_scratch_) cudaFree(dev_scratch_);
    if (dev_hit_out_) cudaFree(dev_hit_out_);
    if (bounce_) cudaFreeHost(bounce_);
    if (plan_host_) cudaFreeHost(plan_host_);
}

bool Glm5Model::load(const std::string& gguf_path, int64_t max_ctx, std::string& err) {
    strata::GgufFile gguf(gguf_path);
    if (!Glm5Geometry::from_gguf(gguf, g_, err)) return false;
    max_ctx_ = max_ctx;
    dev_ = 0;
    l0_ = 0;
    l1_ = g_.n_layers;

    // every tensor must be F32: quantized weights are the pack-integration step, not this runner's
    // (the NextN/MTP tensors are skipped entirely - they would waste ~2.5 GB of arena)
    auto is_nextn = [&](const std::string& name) {
        if (name.rfind("blk.", 0) != 0) return false;
        const std::string il = name.substr(4, name.find('.', 4) - 4);
        return std::all_of(il.begin(), il.end(), ::isdigit) && std::stoi(il) >= g_.n_layers;
    };
    uint64_t bytes = 0;
    for (const auto& t : gguf.tensors()) {
        if (is_nextn(t.name)) continue;
        if (t.type != 0) {
            err = "glm5_model: tensor " + t.name + " is not F32 - quantized glm5-next GGUFs need the packer "
                  "(docs/maya/GLM5-FLASH.md Phase 3)";
            return false;
        }
        bytes += ((uint64_t) t.elements() * sizeof(float) + 255u) & ~(uint64_t) 255u;
    }
    GM_CHECK(cudaMalloc(&w_arena_, bytes), err);
    uint64_t at = 0;
    for (const auto& t : gguf.tensors()) {
        if (is_nextn(t.name)) continue;
        const uint64_t n = (uint64_t) t.elements() * sizeof(float);
        GM_CHECK(cudaMemcpy((uint8_t*) w_arena_ + at, gguf.tensor_data(t), n, cudaMemcpyHostToDevice), err);
        w_[t.name] = (const float*) ((uint8_t*) w_arena_ + at);
        ws_map_[t.name] = strata::core::WSlot{(const float*) ((uint8_t*) w_arena_ + at), 0, nullptr, 0, 0};
        at += (n + 255u) & ~(uint64_t) 255u;
    }

    // ---- the state arena
    const int64_t hc_dim = (int64_t) g_.hc * g_.n_embd;
    const int64_t max_pools = max_ctx / g_.idx_kpool;
    int64_t floats = 2 * hc_dim;   // R and its hc_post ping-pong
    kda_S_.assign(g_.n_layers, 0);
    kda_conv_.assign(g_.n_layers, 0);
    dsa_lat_.assign(g_.n_layers, 0);
    dsa_ik_.assign(g_.n_layers, 0);
    dsa_ig_.assign(g_.n_layers, 0);
    dsa_pool_.assign(g_.n_layers, 0);
    ik_ring_ = (int) max_ctx;   // the reference path keeps every position's indexer key / gate
    for (int il = 0; il < g_.n_layers; ++il) {
        if (il < l0_ || il >= l1_) continue;   // the other half's caches stay on the other device
        if (g_.is_recr(il)) {
            kda_S_[(size_t) il] = floats;
            floats += (int64_t) g_.d_inner() * g_.kda_head_dim;
            kda_conv_[(size_t) il] = floats;
            floats += (int64_t) 3 * g_.d_inner() * (g_.d_conv - 1);
        } else {
            dsa_lat_[(size_t) il] = floats;
            floats += (int64_t) g_.kv_lora * max_ctx;
            dsa_ik_[(size_t) il] = floats;
            floats += (int64_t) g_.idx_key * max_ctx;
            dsa_ig_[(size_t) il] = floats;
            floats += (int64_t) g_.idx_key * max_ctx;
            dsa_pool_[(size_t) il] = floats;
            floats += (int64_t) g_.idx_key * max_pools;
        }
    }
    state_bytes_ = (uint64_t) floats * sizeof(float);
    GM_CHECK(cudaMalloc(&state_, state_bytes_), err);

    // ---- the scratch arena (one token's activations; every region reused per token)
    const int64_t ff_max = std::max<long long>({g_.n_ff_dense, (int64_t) g_.n_ff_exp * g_.n_shared});
    int64_t s = 0;
    auto take = [&](int64_t n) {
        const int64_t at2 = s;
        s += n;
        return at2;
    };
    sc_mixed = take(g_.n_embd);
    sc_emb = take(g_.n_embd);
    sc_x = take(g_.n_embd);
    sc_pre = take(g_.hc);
    sc_post = take(g_.hc);
    sc_comb = take((int64_t) g_.hc * g_.hc);
    sc_inv = take(1);
    sc_proj = take(g_.d_inner());
    sc_conv[0] = take(g_.d_inner());
    sc_conv[1] = take(g_.d_inner());
    sc_conv[2] = take(g_.d_inner());
    sc_g = take(g_.d_inner());
    sc_g1 = take(g_.d_inner());
    sc_beta = take(g_.n_head);
    sc_tmp = take(std::max<long long>({g_.kda_head_dim, g_.q_lora, g_.idx_key, (int64_t) g_.n_expert}));
    sc_scan = take(g_.d_inner());
    sc_g2 = take(g_.d_inner());
    sc_gated = take(g_.d_inner());
    sc_qr = take(g_.q_lora);
    sc_kv = take(g_.kv_lora);
    sc_q = take((int64_t) g_.n_head * g_.qk_nope);
    sc_qabs = take((int64_t) g_.kv_lora * g_.n_head);
    sc_iq = take((int64_t) g_.idx_heads * g_.idx_key);
    sc_iw = take(g_.idx_heads);
    sc_score = take(max_pools);
    sc_cells = take(g_.n_sel_max());
    sc_attn = take((int64_t) g_.v_head * g_.n_head);
    sc_gate = take(ff_max);
    sc_up = take(ff_max);
    sc_h = take(ff_max);
    sc_dn = take(g_.n_embd);
    sc_moe = take(g_.n_embd);
    sc_sh = take(g_.n_embd);
    sc_ffn = take(g_.n_embd);
    sc_mixer = take(g_.n_embd);
    sc_head = take(g_.n_embd);
    sc_logits = take(g_.n_vocab);
    sc_ids = take(g_.n_exp_used);   // int32
    sc_rw = take(g_.n_exp_used);
    sc_bytes_ = (uint64_t) s * sizeof(float);
    GM_CHECK(cudaMalloc(&sc_, sc_bytes_), err);
    GM_CHECK(cudaMalloc(&d_pos_, sizeof(int)), err);
    loaded_ = true;
    reset();
    return true;
}

void Glm5Model::reset() {
    if (!loaded_) return;
    cudaSetDevice(dev_);
    expert_helper_decode_end();
    // The state zeroed on the stream that reads it next, and waited for: the fast path's streams are non-blocking, so
    // nothing orders a legacy-stream memset before them. Windows' HIP runtime submits queued work only when the host
    // waits on it - the next conversation's prompt read the previous one's state, and the memset landed in the middle
    // of it (#133: a conversation taken back from a slot answered the other one's question, then looped).
    if (fast_ != nullptr) {
        cudaMemsetAsync(state_, 0, state_bytes_, fast_->cs);
        if (fast_->md.route_error_d != nullptr) cudaMemsetAsync(fast_->md.route_error_d, 0, sizeof(int), fast_->cs);
        if (cudaStreamSynchronize(fast_->cs) == cudaSuccess && fast_->route_error_h)
            *fast_->route_error_h = 0;   // a failed route belongs to the previous request
    } else {
        cudaMemset(state_, 0, state_bytes_);
        cudaStreamSynchronize(0);
    }
    pos_ = 0;
    ekv_reset_mark();   // (elastic KV: the next prompt may give the KV's unused room back to the weights)
    if (g_.qwen35()) qwen35_reset();
    if (g_.is_hy4()) hy4_reset();
    if (g_.arch == 0) q35_pend_pos_ = q35_row_done_ = -1;   // (glm5-next's NextN drafter on one part)
    dspark_reset();
    if (split_next_) {
        split_next_->reset();
        cudaSetDevice(dev_);
    }
}

bool Glm5Model::forward(const std::vector<int32_t>& tokens, std::vector<float>& logits_out,
                        std::string& err) {
    if (!loaded_) {
        err = "glm5_model: not loaded";
        return false;
    }
    if (pos_ + (int64_t) tokens.size() > max_ctx_) {
        err = "glm5_model: the sequence exceeds max_ctx";
        return false;
    }
    if (fast_ != nullptr) return forward_fast(tokens, logits_out, err);
    // more than one token at a time + a split = the teacher-forced pipeline (STRATA_GLM_PIPE=0
    // forces the serial per-token path, for A/B and as a fallback)
    if (split_next_ && !split_next_->split_next_ && tokens.size() > 1 && strata::core::env_on("STRATA_GLM_PIPE", true)) {
        return forward_pipeline(tokens, logits_out, err);
    }
    for (int32_t t : tokens)
        if (!step(t, err)) return false;
    // the logits live on the LAST half's device (with a split, reading them from device 0 would
    // need peer access, which is closed on this driver)
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    cudaSetDevice(tail->dev_);
    logits_out.resize((size_t) g_.n_vocab);
    GM_CHECK(cudaMemcpy(logits_out.data(), tail->sc_ + tail->sc_logits, (size_t) g_.n_vocab * sizeof(float),
                        cudaMemcpyDeviceToHost), err);
    cudaSetDevice(dev_);
    return true;
}

// the end-of-turn guard (end_guard): `sampled` ends the turn where it should not - the reasoning's </think> instead,
// or the position's most likely token that does not end it.  The sampler's last row (every sampled pick copies its
// row there; a greedy verify column does not) is read back once: when the end token is not among its 64 most likely,
// the row is another position's and the pick stands.
int32_t Glm5Model::end_guard_pick(int32_t sampled) {
    const std::vector<int64_t>& ids = *guard_ids_;
    if (std::find(ids.begin(), ids.end(), (int64_t) sampled) == ids.end()) return sampled;
    guard_ids_ = nullptr;
    if (guard_tok_ >= 0) {
        std::fprintf(stderr, "glm end guard: the turn ended inside the reasoning: closed it instead\n");
        guard_fired_ = true;
        return guard_tok_;
    }
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    std::vector<float> row((size_t) g_.n_vocab);
    cudaSetDevice(tail->dev_);
    const bool ok = cudaMemcpy(row.data(), tail->sc_ + tail->sc_logits, row.size() * sizeof(float),
                               cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaSetDevice(dev_);
    if (!ok) return sampled;
    const float ls = row[(size_t) sampled];
    int above = 0;
    for (const float v : row) above += v > ls;
    if (above >= 64) return sampled;
    int32_t best = -1;
    for (int64_t t = 0; t < g_.n_vocab; ++t) {
        if (std::find(ids.begin(), ids.end(), t) != ids.end()) continue;
        if (best < 0 || row[(size_t) t] > row[(size_t) best]) best = (int32_t) t;
    }
    if (best < 0) return sampled;
    std::fprintf(stderr, "glm end guard: the turn ended with no answer after the reasoning: token %d instead\n", best);
    guard_fired_ = true;
    return best;
}

// end_guard_pick's choice on a given logits row (device: the token path's sampler row, or a batch row - ink_batch_row)
// with the guard's ids and replacement passed in (the batched decode keeps a guard per request); fired: it replaced
int32_t Glm5Model::guard_row_pick(const float* d_row, int32_t sampled, const std::vector<int64_t>& ids, int32_t replace,
                                  bool& fired) {
    fired = false;
    if (std::find(ids.begin(), ids.end(), (int64_t) sampled) == ids.end()) return sampled;
    if (replace >= 0) {
        std::fprintf(stderr, "glm end guard: the turn ended inside the reasoning: closed it instead\n");
        fired = true;
        return replace;
    }
    std::vector<float> row((size_t) g_.n_vocab);
    if (d_row == nullptr || cudaMemcpy(row.data(), d_row, row.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return sampled;
    const float ls = row[(size_t) sampled];
    int above = 0;
    for (const float v : row) above += v > ls;
    if (above >= 64) return sampled;
    int32_t best = -1;
    for (int64_t t = 0; t < g_.n_vocab; ++t) {
        if (std::find(ids.begin(), ids.end(), t) != ids.end()) continue;
        if (best < 0 || row[(size_t) t] > row[(size_t) best]) best = (int32_t) t;
    }
    if (best < 0) return sampled;
    std::fprintf(stderr, "glm end guard: the turn ended with no answer after the reasoning: token %d instead\n", best);
    fired = true;
    return best;
}

int Glm5Model::sample_token(strata::kernels::SamplerParams& sp, std::string& err) {
    // the fast path already ran the greedy argmax on the device at the end of the forward
    if (fast_ != nullptr && sp.greedy && last_tok_ >= 0)   // (re-picked when made before the bias set switched on)
        return strata::kernels::bias_banned(last_tok_) ? bias_repick(last_tok_, nullptr, sp, err) : last_tok_;
    if (next_port_ != nullptr) {   // (qwen4exp's split: sampled on the last part)
        const int tok = next_port_->sample(sp, err);
        cudaSetDevice(dev_);
        return tok;
    }
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    if (tail->d_tok_ == nullptr) {
        err = "glm5_model: no sampler buffer";
        return -1;
    }
    if (tail->fast_ != nullptr) {
        const int tok = tail->fast_sample(sp, err);
        cudaSetDevice(dev_);
        return tok;
    }
    cudaSetDevice(tail->dev_);
    strata::kernels::sample_tokens(tail->sc_ + tail->sc_logits, 1, (int) g_.n_vocab, nullptr, 0, sp,
                                   tail->d_tok_, nullptr);
    int tok = -1;
    if (cudaMemcpy(&tok, tail->d_tok_, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = std::string("glm5_model: sampler copy: ") + cudaGetErrorString(cudaGetLastError());
        cudaSetDevice(dev_);
        return -1;
    }
    cudaSetDevice(dev_);
    return tok;
}

bool Glm5Model::load_pack_split(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& bounds,
                                const std::vector<int>& devs, std::string& err) {
    const int n = (int) devs.size();
    if (n < 2 || n > kMaxParts || (int) bounds.size() != n - 1) {
        err = "glm split: " + std::to_string(n) + " devices need " + std::to_string(std::max(0, n - 1)) +
              " boundaries (2.." + std::to_string(kMaxParts) + " devices)";
        return false;
    }
    Glm5Model* prev = nullptr;
    Glm5Model* m = this;
    std::string where;
    for (int i = 0; i < n; ++i) {
        const int l0 = i == 0 ? 0 : bounds[(size_t) i - 1], l1 = i + 1 < n ? bounds[(size_t) i] : 0;
        if (prev != nullptr) {
            prev->split_next_.reset(new Glm5Model());
            m = prev->split_next_.get();
        }
        m->n_parts_ = n;
        m->part_ = i;
        m->split_devs_ = devs;
        for (int j = 0; j < i; ++j)
            if (devs[(size_t) j] == devs[(size_t) i]) {   // (a shared device: what the earlier parts hold is theirs)
                size_t fb = 0, tb = 0;
                cudaSetDevice(devs[(size_t) i]);
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) m->vram_base_ = tb - fb;
                break;
            }
        if (!m->load_pack(pack_dir, max_ctx, err, devs[(size_t) i], l0, l1)) {
            if (prev != nullptr) prev->split_next_.reset();
            return false;
        }
        where += (i ? ", [" : "[") + std::to_string(l0) + ", " + std::to_string(i + 1 < n ? l1 : g_.n_layers) +
                 ") on CUDA" + std::to_string(devs[(size_t) i]);
        prev = m;
    }
    // the chunks are the smallest part's (as Strata's split): the others keep their pinned staging to that, and a
    // later card that holds the first one's chunk down is named (Strata #448: a small card in a split caps every
    // stage's chunk - prompts read slower than on the first card alone)
    int tmin = 0;
    for (Glm5Model* p = this; p != nullptr; p = p->split_next_.get())
        if (p->prefill_chunk() > 0) tmin = tmin == 0 ? p->prefill_chunk() : std::min(tmin, p->prefill_chunk());
    if (tmin > 0) {
        const int alone = prefill_chunk();
        for (Glm5Model* p = split_next_.get(); p != nullptr; p = p->split_next_.get())
            if (alone > tmin && p->prefill_chunk() == tmin) {
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, p->dev_) != cudaSuccess) {
                    cudaGetLastError();
                    prop.name[0] = 0;
                }
                std::fprintf(stderr, "glm prefill: WARNING: prompt chunk %d tokens, not %d: CUDA%d (%s) can lend only "
                                     "that much of its expert pool - prompts read slower than on CUDA%d alone\n",
                             tmin, alone, p->dev_, prop.name, dev_);
            }
        for (Glm5Model* p = this; p != nullptr; p = p->split_next_.get()) p->prefill_cap(tmin, "the split's smallest");
    }
    std::string how;
    for (Glm5Model* p = this; p->split_next_ != nullptr; p = p->split_next_.get()) {
        p->hop_link_ = HopLink::make(p->dev_, p->split_next_->dev_);
        if (g_.q4x) p->next_port_ = PartPort::local(p->split_next_.get(), p->hop_link_.get());
        how += (how.empty() ? "" : ", ") + std::string(p->hop_link_->name());
    }
    cudaSetDevice(dev_);
    std::fprintf(stderr, "glm split: layers %s (a hop per boundary per token: %s)\n", where.c_str(), how.c_str());
    return true;
}

// "auto" across more than two devices: each later part starts where the layers before it - weighed by their
// experts' bytes (native_experts.txt) plus an even share of the dense weights - reach the devices before it's share
// of the free VRAM, so each device's expert pool holds about the same fraction of its own layers' experts
static std::vector<int> glm_auto_bounds(const std::string& pack_dir, int n_layers, const std::vector<int>& devs) {
    std::vector<double> cost((size_t) n_layers, 0.2e9);   // ~8.6 GB of dense weights over 45 layers
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        double n_expert = 0;
        while (std::getline(ne, line)) {
            if (line.rfind("#", 0) == 0) {
                const size_t k = line.find("n_expert ");
                if (k != std::string::npos) n_expert = std::atof(line.c_str() + k + 9);
                continue;
            }
            std::istringstream ss(line);
            long long layer = -1, dt = 0, off = 0, blob = 0;
            std::string gu;   // "T" or "G,U" (a mixed layer)
            if (ss >> layer >> gu >> dt >> off >> blob && layer >= 0 && layer < n_layers)
                cost[(size_t) layer] += (double) blob * n_expert;
        }
        Exl3Table xt;   // an EXL3 pack keeps its experts in exl3.txt
        std::string xe;
        if (exl3_table(pack_dir, xt, xe))
            for (const auto& kv : xt.layers)
                if (kv.first >= 0 && kv.first < n_layers) cost[(size_t) kv.first] += (double) kv.second.blob() * n_expert;
    }
    int cur = 0;
    cudaGetDevice(&cur);
    std::vector<double> cap;
    for (int d : devs) {
        size_t fr = 0, tot = 0;
        cudaSetDevice(d);
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) cudaGetLastError();
        cap.push_back(std::max(1.0e9, (double) fr - 2.0e9));   // less what a part needs besides its layers' weights
    }
    cudaSetDevice(cur);
    const int n = (int) devs.size();
    std::vector<double> cum((size_t) n_layers + 1, 0.0);
    for (int l = 0; l < n_layers; ++l) cum[(size_t) l + 1] = cum[(size_t) l] + cost[(size_t) l];
    const double cap_sum = std::accumulate(cap.begin(), cap.end(), 0.0);
    std::vector<int> bounds;
    double cap_before = 0;
    for (int i = 0; i + 1 < n; ++i) {
        cap_before += cap[(size_t) i];
        const double target = cum[(size_t) n_layers] * cap_before / cap_sum;
        const int lo = bounds.empty() ? 1 : bounds.back() + 1, hi = n_layers - (n - 1 - i);
        int best = lo;
        for (int l = lo; l <= hi; ++l)
            if (std::fabs(cum[(size_t) l] - target) < std::fabs(cum[(size_t) best] - target)) best = l;
        bounds.push_back(best);
    }
    return bounds;
}

// the host's RAM read speed with every CPU reading at once (bytes/s), each thread's slice first touched by that
// thread: what the CPU lanes compute the experts VRAM does not hold from - the split search's price of a miss
static double host_read_bps() {
    const int T = (int) std::max(1u, std::thread::hardware_concurrency());
    const size_t words = ((size_t) 512 << 20) / sizeof(uint64_t);
    std::unique_ptr<uint64_t[]> buf(new (std::nothrow) uint64_t[words]);
    if (!buf) return 0.0;
    constexpr int kReps = 4;   // the first pass touches the pages, the rest are timed
    std::atomic<int> phase{0}, arrived{0};
    std::atomic<uint64_t> sink{0};
    std::vector<std::thread> th;
    for (int i = 0; i < T; ++i)
        th.emplace_back([&, i] {
            const size_t a = words * (size_t) i / (size_t) T, b = words * (size_t) (i + 1) / (size_t) T;
            for (int ph = 1; ph <= kReps; ++ph) {
                while (phase.load(std::memory_order_acquire) < ph) std::this_thread::yield();
                uint64_t sum = 0;
                if (ph == 1)
                    for (size_t j = a; j < b; ++j) buf[j] = j;
                else
                    for (size_t j = a; j < b; ++j) sum += buf[j];
                sink.fetch_add(sum, std::memory_order_relaxed);
                arrived.fetch_add(1, std::memory_order_acq_rel);
            }
        });
    double best = 0.0;
    for (int ph = 1; ph <= kReps; ++ph) {
        arrived.store(0);
        const auto t0 = std::chrono::steady_clock::now();
        phase.store(ph, std::memory_order_release);
        while (arrived.load(std::memory_order_acquire) < T) std::this_thread::yield();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (ph > 1 && sec > 0) best = std::max(best, (double) (words * sizeof(uint64_t)) / sec);
    }
    for (auto& t : th) t.join();
    return sink.load() == 1 ? best + 1.0 : best;   // (the sum keeps the reads)
}

// ---------------------------------------------------------------- --layer-split auto: Strata's split search
// Every placement of the layers on the GPUs is priced by the decode time it predicts, and the cheapest one that can
// start is taken - Strata's `--layer-split auto` (src/program/generate.cpp), with this engine's own measured terms
// where Strata's are fits to its model:
//   - a part's room for experts: its free VRAM less its layers' dense weights and state at the context (index.txt and
//     the GGUF directory, as load_pack sizes them), the head and the draft block on the last part, its scratch, and
//     the reserve fast_setup keeps (pool_avail); the pool gives every layer the same number of slots;
//   - the experts those slots hold: each layer's most routed, their share of its routes read off this machine's usage
//     counts (expert_usage.txt; the pack's expert_counts.txt without them; Strata's coverage curve 1 - (1 - f)^3,
//     STRATA_SPLIT_COVER_B, without either - that is what Strata has to assume, its profile carries only a ranking);
//   - a layer's time on its card: the bytes it reads (its dense weights and its VRAM experts' share of the routed
//     ones) over the card's memory bandwidth - Strata scales a fitted per-layer time by SMs x clock; and each miss:
//     the expert's bytes over the parts' share of the host's RAM read speed, measured here - the CPU lane computes
//     the experts VRAM does not hold (Strata prices a fitted miss over the PCIe link);
//   - a token: the parts' times added (Strata), the slowest part breaking a tie - except the pipelined decode of a
//     two-part split with the draft block, where the GPUs work on consecutive tokens: there a token costs the slower
//     part (the draft on the last one), and the sum breaks the tie;
//   - the startability gate (Strata #1094): every part keeps its pool's floor and can lend a 512-token prompt chunk.
// Two to four GPUs try every placement (memoised per part and range, as Strata's four-way search); more keep the
// proportional split (glm_auto_bounds).  STRATA_GLM_SPLIT_LOG=1 prints every placement's prediction.
// The pack's own geometry (layer count, qwen4exp), read before loading: g_ still holds the default GLM shape
// (45 layers) until load_pack, so a hand split of a 48-layer Qwen3.8 at 46 was refused (#35).
static bool glm_pack_geometry(const std::string& pack_dir, Glm5Geometry& g) {
    std::string err;
    std::vector<std::string> names;
    if (!pack_shard_names(pack_dir, names, err) || names.empty()) return false;
    try {
        strata::GgufFile gf(pack_dir + "/../" + names[0]);
        return Glm5Geometry::from_gguf(gf, g, err);
    } catch (const std::exception&) {
        return false;
    }
}

static std::vector<int> glm_search_bounds(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& devs,
                                          int* one_dev = nullptr) {
    std::string err;
    std::vector<std::string> names;
    if (!pack_shard_names(pack_dir, names, err)) return {};
    std::vector<std::unique_ptr<strata::GgufFile>> gfs;
    Glm5Geometry g;
    try {
        for (const auto& nm : names) gfs.emplace_back(new strata::GgufFile(pack_dir + "/../" + nm));
        if (!Glm5Geometry::from_gguf(*gfs[0], g, err)) return {};
    } catch (const std::exception& e) {
        std::fprintf(stderr, "glm split auto: %s - the split by free VRAM instead\n", e.what());
        return {};
    }
    const int L = g.n_layers, n = (int) devs.size();
    if (n < 2 || L < n) return {};
    const bool fast = getenv("STRATA_GLM_SLOW") == nullptr;
    const auto find = [&](const std::string& nm) -> const strata::TensorInfo* {
        for (const auto& gf : gfs)
            if (const strata::TensorInfo* t = gf->find(nm)) return t;
        return nullptr;
    };
    const auto tensor_bytes = [](const strata::TensorInfo* t) {
        return (double) strata::qt::row_size((strata::qt::Type) t->type, t->shape[0]) * (double) (t->elements() / t->shape[0]);
    };
    Exl3Table xtab;   // an EXL3 pack: its matrices (index kind x) and experts
    {
        std::string xe;
        exl3_table(pack_dir, xtab, xe);
    }
    // the dense weights: per layer, the rows every part loads, the head's (the last part) and token_embd (the first,
    // off the fast path)
    std::vector<double> dense((size_t) L + 1, 0.0);
    double common = 0, head = 0, embd = 0;
    {
        std::ifstream ix(pack_dir + "/index.txt");
        std::string line;
        while (std::getline(ix, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string nm, served, kind;
            ss >> nm >> served >> kind;
            const strata::TensorInfo* t = find(nm);
            const auto xm = xtab.mats.find(nm);
            if (t == nullptr && (kind != "x" || xm == xtab.mats.end())) continue;
            const double b = kind == "x" ? (double) xm->second.vram()
                                         : (double) pack_row_vram(nm, kind, t, fast, nullptr, !g.dsv4() && !g.qwen35());
            if (nm.rfind("blk.", 0) == 0) {
                const int il = std::atoi(nm.c_str() + 4);
                if (il >= 0 && il < L) dense[(size_t) il] += b;
            } else if (nm == "output.weight" || nm == "output_norm.weight" || nm.rfind("output_hc_", 0) == 0) {
                head += b;   // (qwen4exp: the output hyper-connection, on the last part with the head)
            } else if (nm == "token_embd.weight") {
                embd += b;
            } else {
                common += b;
            }
        }
    }
    // the state at the context, as load_pack lays it out
    const double max_pools = (double) (max_ctx / g.idx_kpool);
    const double lat = fast ? (double) g.kv_lora * (double) max_ctx / 2 : (double) g.kv_lora * (double) max_ctx;
    const double dsa_state = 4.0 * (lat + 2.0 * g.idx_key * (double) max_ctx + (double) g.idx_key * max_pools);
    const double kda_state = 4.0 * ((double) g.d_inner() * g.kda_head_dim + 3.0 * g.d_inner() * (g.d_conv - 1));
    // qwen35moe / qwen4exp (qwen35_fast_setup's layout): a delta-net layer's state and conv rows; an attention
    // layer's BF16 K / V caches at the context, and qwen4exp's QSA block keys (one pooled key per 4 cells)
    const double gdn_state = 4.0 * ((double) g.ssm_state * g.ssm_v_heads * g.ssm_state +
                                    (double) g.ssm_conv_dim() * (g.d_conv - 1));
    const int q35_kv = getenv("STRATA_GLM_KV_Q35") == nullptr ? 0 : std::max(0, std::min(3, std::atoi(getenv("STRATA_GLM_KV_Q35"))));
    const double q35_attn_state =
        (double) max_ctx * g.attn_head_kv *
            (g.ds32 ? 2.0 * g.head_dim + 2.0 * g.idx_key   // (ds32: the latent rows alone, the indexer's FP16 keys)
             : g.laguna ? (q35_kv == 2 ? 2.0 * (double) strata::kernels::lag::kv_row_bytes(2) : 4.0 * g.head_dim)   // (laguna: int8 only)
             : q35_kv != 0 ? (double) (strata::kernels::q35::kv_row_bytes(q35_kv, false) + strata::kernels::q35::kv_row_bytes(q35_kv, true)) : 4.0 * g.head_dim) +
        (g.q4x ? 4.0 * 128.0 * ((double) max_ctx / 4.0 + 2.0 + 3.0) : 0.0);
#if defined(STRATA_USE_HIP)
    constexpr bool kInkKv8 = false;   // (inkling's --kv int8: CUDA only for now - ink_alloc)
#else
    constexpr bool kInkKv8 = true;
#endif
    const auto layer_state = [&](int l) {
        if (g.gem4) {   // (gemma4: FP16 K and V rows - a window layer's ring of n_swa rows, a full layer's context)
            const bool w = g.gem_is_swa(l);
            const double rows = w ? std::min<double>((double) max_ctx, (double) g.n_swa) : (double) max_ctx;
            return 4.0 * rows * (w ? (double) g.gem_kv_swa * g.gem_hd_swa : (double) g.attn_head_kv * g.head_dim);
        }
        if (g.ink) {   // (inkling: a slot a pass - a window layer's ring of n_swa + kLagSlice rows - and its conv rows)
            const double passes = l >= g.ink_lo && l < g.ink_hi ? (double) g.ink_passes : 1.0;
            const double rows = g.ink_swa[(size_t) l] ? std::min<double>((double) max_ctx, (double) g.n_swa + Glm5Geometry::kLagSlice)
                                                      : (double) max_ctx;
            // (--kv int8: a full layer's K and V rows int8 - inkling_fast_path.cu's ink_alloc; CUDA, head_dim 128)
            const double row = !g.ink_swa[(size_t) l] && q35_kv == 2 && kInkKv8 && g.head_dim == strata::kernels::ink::kHeadDim
                                   ? 2.0 * (double) strata::kernels::ink::kv_row_bytes(2) : 4.0 * g.head_dim;
            return passes * (rows * g.attn_head_kv * row +
                             4.0 * 3.0 * (2.0 * g.attn_head_kv * g.head_dim + 2.0 * g.n_embd));
        }
        if (g.qwen35()) return g.is_recr(l) ? gdn_state : q35_attn_state;
        return g.is_recr(l) ? kda_state : dsa_state;
    };
    // the experts: a layer's blob and its VRAM slot's stride (native_experts.txt)
    std::vector<double> blob((size_t) L + 1, 0.0), stride((size_t) L + 1, 0.0);
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        while (std::getline(ne, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            long long il = -1, dt = 0, off = 0, b = 0;
            std::string guf;
            int gu = 0, ut = 0;
            if (!(ss >> il >> guf >> dt >> off >> b) || il < 0 || il >= L ||
                !strata::kernels::cpu::parse_gu_field(guf, gu, ut)) continue;
            blob[(size_t) il] = (double) b;
            stride[(size_t) il] = (double) glmfast::expert_stride((size_t) b, gu, (int) dt, g.n_ff_exp, ut);
        }
        for (const auto& kv : xtab.layers)
            if (kv.first >= 0 && kv.first < L) {
                blob[(size_t) kv.first] = (double) kv.second.blob();
                stride[(size_t) kv.first] = (double) glmfast::expert_stride(
                    (size_t) kv.second.blob(), strata::kernels::exl3::kTypeEXL3, strata::kernels::exl3::kTypeEXL3, 0);
            }
    }
    // the NextN draft block: the last part of a two-part split carries it (load_pack), from the model's GGUF or
    // STRATA_GLM_MTP_GGUF's; the pipelined decode drafts with it once a token (qwen35moe: not on a split - #55)
    bool mtp = false;
    double mtp_dense = 0;
    std::unique_ptr<strata::GgufFile> extra;
    if (fast && n == 2 && !strata::core::env_on("STRATA_GLM_NO_MTP") && !(g.qwen35() && !g.q4x)) {
        const std::string P = "blk." + std::to_string(L) + ".";
        const char* mg = getenv("STRATA_GLM_MTP_GGUF");
        if (find(P + "nextn.eh_proj.weight") == nullptr && mg != nullptr && mg[0] != '\0') try {
                extra.reset(new strata::GgufFile(mg));
            } catch (const std::exception&) {
                extra.reset();
            }
        const auto findm = [&](const std::string& nm) -> const strata::TensorInfo* {
            if (const strata::TensorInfo* t = find(nm)) return t;
            return extra ? extra->find(nm) : nullptr;
        };
        uint64_t b = 0;
        std::string e2;
        const strata::TensorInfo* tg = findm(P + "ffn_gate_exps.weight");
        const strata::TensorInfo* tu = findm(P + "ffn_up_exps.weight");
        const strata::TensorInfo* td = findm(P + "ffn_down_exps.weight");
        if ((g.nextn > 0 || extra) && findm(P + "nextn.eh_proj.weight") != nullptr && tg && tu && td &&
            mtp_dense_vram(findm, L, g.qwen35() ? 1 : 0, b, e2)) {
            blob[(size_t) L] = (tensor_bytes(tg) + tensor_bytes(tu) + tensor_bytes(td)) / g.n_expert;
            stride[(size_t) L] = (double) glmfast::expert_stride((size_t) blob[(size_t) L], (int) tg->type, (int) td->type, g.n_ff_exp,
                                                                  (int) tu->type);
            mtp_dense = (double) b;
            mtp = true;
        } else if (g.nextn > 0 && (xtab.mats.count(P + "nextn.eh_proj.weight") || find(P + "nextn.eh_proj.weight")) &&
                   xtab.layers.count(L)) {
            // an EXL3 pack: the block's matrices and experts from exl3.txt, its floats from the GGUF (as load_mtp;
            // exlr8's FP8 projections Q8_0 there)
            double d = 0;
            for (const char* nm : kMtpRaw)
                if (const auto it = xtab.mats.find(P + nm); it != xtab.mats.end()) d += (double) it->second.vram();
                else if (const strata::TensorInfo* t = find(P + nm)) d += (double) tensor_bytes(t);
            for (const char* nm : kMtpB16) {
                if (const auto it = xtab.mats.find(P + nm); it != xtab.mats.end()) d += (double) it->second.vram();
                else if (const strata::TensorInfo* t = find(P + nm)) d += (double) t->elements() * 2;
            }
            for (const char* nm : kMtpF32)
                if (const strata::TensorInfo* t = find(P + nm)) d += (double) t->elements() * 4;
            blob[(size_t) L] = (double) xtab.layers.at(L).blob();
            stride[(size_t) L] = (double) glmfast::expert_stride((size_t) xtab.layers.at(L).blob(),
                                                                 strata::kernels::exl3::kTypeEXL3,
                                                                 strata::kernels::exl3::kTypeEXL3, 0);
            mtp_dense = d;
            mtp = true;
        }
    }
    const bool pipelined = n == 2 && mtp && !strata::core::env_on("STRATA_GLM_NO_SPEC");
    // qwen4exp's MTP draft layer (STRATA_Q4X_MTP, q4x_mtp_load): on the last part, resident - its dense weights and
    // 512 experts (the runtime files), the head's draft-vocabulary rows, its K / V cache at the context and its
    // scratch.  (Its steps go through the windowed decode, not the pipelined one: the parts still add up.)
    double q4_draft = 0;
    if (g.q4x && fast && !strata::core::env_on("STRATA_GLM_NO_MTP"))
        if (const char* q4m = getenv("STRATA_Q4X_MTP"); q4m != nullptr && q4m[0] != '\0') {
            const auto fsize = [](const std::string& f) {
                std::ifstream in(f, std::ios::binary | std::ios::ate);
                return in ? (double) in.tellg() : 0.0;
            };
            const std::string d(q4m);
            const double dn = fsize(d + "/dense.bin"), ex = fsize(d + "/experts.bin"), dv = fsize(d + "/draft_vocab.bin");
            // (or the MTP block as GGUF tensors: "1" / "own" / "auto" the model's blk.<n_layers>, else a GGUF file's;
            // the head every token's rows - the trunk's, nothing new - or STRATA_Q4X_MTP_VOCAB's)
            const bool own = d == "1" || d == "own" || d == "auto";
            if (dn <= 0 && (own || (d.size() > 5 && d.compare(d.size() - 5, 5, ".gguf") == 0))) {
                const std::string pre = "blk." + std::to_string(g.n_layers) + ".";
                double blk = 0;
                const auto add = [&](const strata::GgufFile& f) {
                    for (const auto& t : f.tensors())
                        if (t.name.rfind(pre, 0) == 0 && !t.shape.empty() && t.name.find("indexer") == std::string::npos)
                            blk += tensor_bytes(&t);
                };
                try {
                    if (own) {
                        for (const auto& gf : gfs) add(*gf);
                    } else {
                        add(strata::GgufFile(d));
                    }
                } catch (...) {
                    blk = 0;
                }
                const strata::TensorInfo* ow = find("output.weight");
                const double row = ow != nullptr ? (double) strata::qt::row_size((strata::qt::Type) ow->type, g.n_embd) : 0.0;
                const char* vp = getenv("STRATA_Q4X_MTP_VOCAB");
                const double dv2 = vp != nullptr && vp[0] != '\0' ? fsize(vp) : 0.0;
                if (blk > 0)
                    q4_draft = blk + dv2 / 4.0 * (row + 4.0) + 2.0 * 2.0 * (double) max_ctx * g.attn_head_kv * g.head_dim +
                               4.0 * g.n_vocab + (double) (64u << 20);
            }
            if (dn > 0 && ex > 0) {
                const strata::TensorInfo* ow = find("output.weight");
                const double row = ow != nullptr ? (double) strata::qt::row_size((strata::qt::Type) ow->type, g.n_embd) : 0.0;
                q4_draft = dn + ex + (dv > 0 ? dv / 4.0 * (row + 4.0) : 0.0) +
                           2.0 * 2.0 * (double) max_ctx * g.attn_head_kv * g.head_dim + 4.0 * g.n_vocab +
                           (double) (64u << 20);
            }
        }
    // each layer's routes per expert: this machine's usage, else the pack's routing profile
    std::vector<std::vector<double>> cnt((size_t) L + 1);
    {
        const char* u = getenv("STRATA_GLM_USAGE");
        const std::string up = u != nullptr ? (std::string(u) == "0" ? std::string() : std::string(u))
                                            : pack_dir + "/expert_usage.txt";
        std::ifstream uf(up);
        std::string line;
        while (!up.empty() && std::getline(uf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int il = -1;
            ss >> il;
            if (il < 0 || il > L) continue;
            std::string kv;
            cnt[(size_t) il].assign((size_t) g.n_expert, 0.0);
            while (ss >> kv) {
                const size_t c = kv.find(':');
                const int e = c == std::string::npos ? -1 : std::atoi(kv.c_str());
                if (e >= 0 && e < g.n_expert) cnt[(size_t) il][(size_t) e] = std::atof(kv.c_str() + c + 1);
            }
        }
        std::ifstream cf(expert_counts_path(pack_dir));
        while (std::getline(cf, line)) {
            std::istringstream ss(line);
            int il = -1;
            ss >> il;
            if (il < 0 || il > L || !cnt[(size_t) il].empty()) continue;
            double c = 0;
            while (ss >> c) cnt[(size_t) il].push_back(c);
        }
    }
    // cover[l][s]: the share of layer l's routes its s most routed experts take
    std::vector<std::vector<double>> cover((size_t) L + 1);
    for (int l = 0; l <= L; ++l) {
        std::vector<double> c = cnt[(size_t) l];
        const double tot = std::accumulate(c.begin(), c.end(), 0.0);
        if (tot <= 0) continue;
        std::sort(c.rbegin(), c.rend());
        cover[(size_t) l].assign(c.size() + 1, 0.0);
        for (size_t i = 0; i < c.size(); ++i) cover[(size_t) l][i + 1] = cover[(size_t) l][i] + c[i] / tot;
    }
    const double cover_b = getenv("STRATA_SPLIT_COVER_B") ? std::atof(getenv("STRATA_SPLIT_COVER_B")) : 3.0;
    const auto held_share = [&](int l, int64_t s) -> double {
        s = std::clamp<int64_t>(s, 0, g.n_expert);
        const auto& cv = cover[(size_t) l];
        if (!cv.empty()) return cv[(size_t) std::min<int64_t>(s, (int64_t) cv.size() - 1)];
        return 1.0 - std::pow(1.0 - (double) s / g.n_expert, cover_b);
    };
    // the cards: free VRAM, memory bandwidth (the bus: 2 x memory clock x width); the host's RAM read speed
    struct Card {
        int dev;
        double free, total, bw;
        std::string name;
    };
    std::vector<Card> cards;
    int cur = 0;
    cudaGetDevice(&cur);
    for (int d : devs) {
        Card c{d, 0, 0, 0, ""};
        size_t fr = 0, tot = 0;
        cudaSetDevice(d);
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) cudaGetLastError();
        int khz = 0, bits = 0;
        if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, d) != cudaSuccess) khz = 0;
        if (cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, d) != cudaSuccess) bits = 0;
        cudaGetLastError();
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) == cudaSuccess) c.name = prop.name;
        cudaGetLastError();
        c.free = (double) fr;
        c.total = (double) tot;
        {   // (the cap fast_setup keeps: Glm5Model::vram_cap - the part's own of STRATA_GLM_VRAM_GB_PARTS, else
            //  STRATA_GLM_VRAM_GB; a cap below the card's size leaves cap - in use)
            double cap_gb = 0;
            if (const char* pp = getenv("STRATA_GLM_VRAM_GB_PARTS"); pp != nullptr && pp[0]) {
                std::stringstream ps(pp);
                std::string t;
                for (int k = 0; std::getline(ps, t, ','); ++k)
                    if (k == (int) cards.size()) cap_gb = std::atof(t.c_str());
            }
            if (cap_gb <= 0)
                if (const char* vg = getenv("STRATA_GLM_VRAM_GB"); vg != nullptr && vg[0]) cap_gb = std::atof(vg);
            if (cap_gb > 0) c.free = std::max(0.0, std::min(c.free, cap_gb * 1073741824.0 - (c.total - (double) fr)));
        }
        c.bw = 2.0 * (double) khz * 1e3 * (double) bits / 8.0;
        cards.push_back(c);
    }
    cudaSetDevice(cur);
    for (auto& c : cards)
        if (c.bw <= 0) c.bw = 1e11;   // (no reading: every card the same, and the misses decide)
    const double host_bps = host_read_bps();
    // the terms of a decode token, fitted by least squares on an RTX 5090 + RTX 3090 with the Radeon 8060S lane (DSV4
    // Flash Q2_K_XL, 2026-10-16: splits 22 / 26 / 30 / 36 and each card alone, 10.9 - 18.1 ms, every one within 0.35
    // ms; STRATA_SPLIT_DUMP=1 prints the parts' bytes for a refit): a card reads at 56% of its bus's peak (the small
    // kernels' latency included - a clock term did not separate from it), a miss costs 57% of its bytes' read from RAM
    // (the rest the lane hides behind the GPU's own work), and each boundary 0.39 ms (the hop and the cross-device
    // waits).  A serial decode's parts never run their lanes at once (the pipelined one's do: each its share).
    const auto envd = [](const char* nm, double d) {
        const char* v = getenv(nm);
        return v != nullptr && v[0] ? std::atof(v) : d;
    };
    const double bw_eff = envd("STRATA_SPLIT_BW_EFF", 0.56);
    const double miss_hide = envd("STRATA_SPLIT_MISS_SHARE", 0.57);
    const double hop_ms = envd("STRATA_SPLIT_HOP_MS", 0.39);
    const double host_lane = host_bps > 0 ? host_bps : 2e10;
    double max_stride = 0;
    for (double st : stride) max_stride = std::max(max_stride, st);
    const double fixed = 8.0 * max_stride + (double) (256u << 20);   // the scratch slots and the activations
    constexpr int kSparesHere = 3;   // gf::kSpares: slots that hold no resident expert
    const int64_t keep = g.n_exp_used + kSparesHere + 2;
    const auto moe_layer = [&](int l) { return g.is_moe(l) && blob[(size_t) l] > 0; };
    struct Eval {
        double ms = 0, routes = 0, hits = 0;
        int64_t per = 0;
        bool ok = false;
    };
    // part i running layers [lb, le), memoised (a part's fill and time depend on its own range and card only);
    // `alone`: card i runs every layer by itself (the first and the last part at once, no draft block)
    std::map<std::tuple<int, int, int, bool>, Eval> memo;
    const auto stage = [&](int i, int lb, int le, bool alone = false) -> Eval {
        const auto key = std::make_tuple(i, lb, le, alone);
        if (const auto it = memo.find(key); it != memo.end()) return it->second;
        const bool last = alone || i == n - 1;
        const bool with_mtp = mtp && !alone;
        const double miss_bps = std::max(1e9, pipelined && !alone ? host_lane / n : host_lane) / miss_hide;
        const Card& c = cards[(size_t) i];
        double used = common + fixed + 4.0 * 2 * g.hc * g.n_embd + (i == 0 || alone ? embd : 0.0);
        double bsum = 0, ssum = 0, smax = 0;
        bool kda = false, dsa = false, dense_ffn = false, moe = false;
        for (int l = lb; l < le; ++l) {
            used += dense[(size_t) l] + layer_state(l);
            (g.is_recr(l) ? kda : dsa) = true;
            if (moe_layer(l)) {
                bsum += blob[(size_t) l];
                ssum += stride[(size_t) l];
                smax = std::max(smax, stride[(size_t) l]);
                moe = true;
            } else {
                dense_ffn = true;
            }
        }
        if (last) {
            used += head + q4_draft;
            if (with_mtp) {
                used += mtp_dense + dsa_state;
                bsum += blob[(size_t) L];
                ssum += stride[(size_t) L];
                smax = std::max(smax, stride[(size_t) L]);
                dsa = true;
            }
        }
        const double room =
            c.free > used ? (double) Glm5Model::pool_avail((size_t) (c.free - used), (size_t) c.total, g.q4x, g.dsv4() && !g.v41 && !g.ernie) : 0.0;
        Eval ev;
        ev.per = bsum > 0 ? std::min<int64_t>(g.n_expert, (int64_t) (room / bsum)) : 0;
        while (ev.per > 0 && (double) ev.per * ssum > room) --ev.per;
        // startable: the pool's floor, and a 512-token prompt chunk lent at --prefill auto's cap
        ev.ok = ssum == 0 || ev.per >= keep;
        if (ev.ok && ssum > 0) {
            const double need = (double) glm_prefill_lend_bytes(g, 512, kda, dsa, dense_ffn, moe, last && with_mtp, max_ctx,
                                                                (size_t) smax);
            const int64_t k = (int64_t) std::ceil(need / ssum);
            ev.ok = k + keep <= ev.per && k * 100 <= 90 * ev.per;
        }
        // a token on this part: each layer's reads over the card's bandwidth, its misses over the lane's share
        const int64_t held = std::max<int64_t>(0, ev.per - kSparesHere);
        const auto layer_ms = [&](int l, double dense_b) {
            double gpu = dense_b, cpu = 0;
            if (l == L || moe_layer(l)) {
                const double h = g.n_exp_used * held_share(l, held);
                gpu += h * blob[(size_t) l];
                cpu = (g.n_exp_used - h) * blob[(size_t) l];
                ev.hits += h;
                ev.routes += g.n_exp_used;
            }
            return 1e3 * (gpu / (c.bw * bw_eff) + cpu / miss_bps);
        };
        for (int l = lb; l < le; ++l) ev.ms += layer_ms(l, dense[(size_t) l]);
        static const bool dump = getenv("STRATA_SPLIT_DUMP") != nullptr;
        if (dump) {   // (calibration: the terms of the part's time)
            double gb = 0, cb = 0;
            for (int l = lb; l < le; ++l) {
                gb += dense[(size_t) l];
                if (moe_layer(l)) {
                    const double h = g.n_exp_used * held_share(l, held);
                    gb += h * blob[(size_t) l];
                    cb += (g.n_exp_used - h) * blob[(size_t) l];
                }
            }
            if (last) gb += head;
            std::fprintf(stderr, "glm split dump: %d %d %d %d %.6e %.6e %.6e\n", i, lb, le, (int) alone, gb, cb, c.bw);
        }
        if (last) {
            ev.ms += 1e3 * head / (c.bw * bw_eff);
            if (pipelined && !alone) ev.ms += layer_ms(L, mtp_dense);   // the draft, once a token
        }
        memo[key] = ev;
        return ev;
    };
    // a placement: {objective, tie-break, startable}; parts' times in `ms`
    const auto price = [&](const std::vector<int>& b, std::vector<Eval>& ev, double& obj, double& tie) -> bool {
        ev.clear();
        double sum = 0, slow = 0;
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            const int lb = i == 0 ? 0 : b[(size_t) i - 1], le = i + 1 < n ? b[(size_t) i] : L;
            ev.push_back(stage(i, lb, le));
            sum += ev.back().ms;
            slow = std::max(slow, ev.back().ms);
            ok = ok && ev.back().ok;
        }
        sum += (n - 1) * hop_ms;
        obj = pipelined ? slow : sum;
        tie = pipelined ? sum : slow;
        return ok;
    };
    static const bool split_log = getenv("STRATA_GLM_SPLIT_LOG") != nullptr;
    std::vector<int> best, best_any, b((size_t) n - 1);
    double best_obj = 1e30, best_tie = 1e30, any_obj = 1e30, any_tie = 1e30;
    const double eps = 1e-6;
    std::vector<Eval> ev;
    const auto consider = [&]() {
        double obj = 0, tie = 0;
        const bool ok = price(b, ev, obj, tie);
        if (split_log) {
            std::string s;
            for (int k : b) s += (s.empty() ? "" : ",") + std::to_string(k);
            std::fprintf(stderr, "glm split auto: %s -> %.2f ms%s\n", s.c_str(), obj, ok ? "" : " (cannot start)");
        }
        const auto better = [&](double o, double t, double bo, double bt) {
            return o < bo - eps || (o <= bo + eps && t < bt - eps);
        };
        if (better(obj, tie, any_obj, any_tie)) { best_any = b; any_obj = obj; any_tie = tie; }
        if (ok && better(obj, tie, best_obj, best_tie)) { best = b; best_obj = obj; best_tie = tie; }
    };
    const int k_lo = g.q4x ? 2 : 1;   // (qwen4exp: the first part keeps layers 0 and 1 - load_pack_env)
    if (n == 2) {
        for (int k = k_lo; k < L; ++k) { b = {k}; consider(); }
    } else if (n == 3) {
        for (int k1 = k_lo; k1 + 1 < L; ++k1)
            for (int k2 = k1 + 1; k2 < L; ++k2) { b = {k1, k2}; consider(); }
    } else if (n == 4) {
        for (int k1 = k_lo; k1 + 2 < L; ++k1)
            for (int k2 = k1 + 1; k2 + 1 < L; ++k2)
                for (int k3 = k2 + 1; k3 < L; ++k3) { b = {k1, k2, k3}; consider(); }
    } else {
        return {};
    }
    for (const auto& c : cards)
        std::fprintf(stderr, "glm split auto: CUDA%d (%s) memory %.0f GB/s, %.2f GB free\n", c.dev, c.name.c_str(),
                     c.bw / 1e9, c.free / 1073741824.0);
    std::fprintf(stderr, "glm split auto: the host reads RAM at %.0f GB/s (a part's CPU lane: %.0f, %.0f%% of a miss "
                         "not hidden, %.2f ms a boundary); the routes from %s; %s\n", host_bps / 1e9,
                 (pipelined ? host_lane / n : host_lane) / 1e9, 100.0 * miss_hide, hop_ms,
                 cover[3].empty() ? "the default coverage curve (no usage counts)" : "the usage counts",
                 pipelined ? "the pipelined decode: a token costs the slower part" : "a token costs the parts added");
    if (best.empty()) {
        if (best_any.empty()) return {};
        std::fprintf(stderr, "glm split auto: WARNING no placement leaves every part its pool's floor and a 512-token "
                             "prompt chunk - the fastest one anyway (a smaller --max-context leaves more room)\n");
        best = best_any;
    }
    double obj = 0, tie = 0;
    price(best, ev, obj, tie);
    // one card by itself: a decode's parts run one after another, so a slower second card's layers can cost more
    // than its VRAM saves in misses (RTX 5090 + RTX 3090, the n-gram drafts on: the best split 87-90 tok/s, the 5090
    // alone 94-95).  STRATA_GLM_SPLIT_KEEP=1 splits anyway.
    if (one_dev != nullptr && getenv("STRATA_GLM_SPLIT_KEEP") == nullptr) {
        int bi = -1;
        double bms = obj;
        for (int i = 0; i < n; ++i) {
            const Eval e = stage(i, 0, L, true);
            if (split_log)
                std::fprintf(stderr, "glm split auto: CUDA%d alone -> %.2f ms%s\n", cards[(size_t) i].dev, e.ms,
                             e.ok ? "" : " (cannot start)");
            if (e.ok && e.ms < bms) { bi = i; bms = e.ms; }
        }
        if (bi >= 0) {
            std::fprintf(stderr, "glm split auto: CUDA%d alone - a token %.1f ms predicted against %.1f for the best "
                                 "split; one GPU (STRATA_GLM_SPLIT_KEEP=1: the split anyway)\n",
                         cards[(size_t) bi].dev, bms, obj);
            *one_dev = cards[(size_t) bi].dev;
            return {};
        }
    }
    std::string where, parts;
    double hits = 0, routes = 0;
    for (int i = 0; i < n; ++i) {
        const int lb = i == 0 ? 0 : best[(size_t) i - 1], le = i + 1 < n ? best[(size_t) i] : L;
        char buf[160];
        std::snprintf(buf, sizeof buf, "%s[%d, %d) on CUDA%d", i ? ", " : "", lb, le, cards[(size_t) i].dev);
        where += buf;
        std::snprintf(buf, sizeof buf, "%sCUDA%d %.1f ms, %lld slots a layer", i ? " | " : "", cards[(size_t) i].dev,
                      ev[(size_t) i].ms, (long long) ev[(size_t) i].per);
        parts += buf;
        hits += ev[(size_t) i].hits;
        routes += ev[(size_t) i].routes;
    }
    std::fprintf(stderr, "glm split auto: layers %s - a token %.1f ms predicted (%s), %.0f%% of the routed experts in "
                         "VRAM\n", where.c_str(), obj, parts.c_str(), routes > 0 ? 100.0 * hits / routes : 0.0);
    return best;
}

// A model GGUF without its NextN draft block (unsloth's Qwen3.8-27B UD-IQ1 / IQ2 quants) next to unsloth's separate
// one (<gguf folder>/MTP/mtp-*.gguf: blk.<n_layers>.* of the same model): STRATA_GLM_MTP_GGUF is set to it, so the
// loads below take the block from there.  An explicit STRATA_GLM_MTP_GGUF (empty: none) or STRATA_GLM_NO_MTP wins.
static void mtp_auto(const std::string& pack_dir) {
    if (getenv("STRATA_GLM_MTP_GGUF") != nullptr || strata::core::env_on("STRATA_GLM_NO_MTP")) return;
    std::string err;
    std::vector<std::string> names;
    if (!pack_shard_names(pack_dir, names, err) || names.empty()) return;
    try {
        Glm5Geometry g;
        std::vector<std::unique_ptr<strata::GgufFile>> gfs;
        for (const auto& n : names) gfs.push_back(std::make_unique<strata::GgufFile>(pack_dir + "/../" + n));
        if (!Glm5Geometry::from_gguf(*gfs[0], g, err) || !g.qwen35()) return;
        if (g.nc && !nc_mtp_env()) return;   // (nemochonk: the drafter is opt-in)
        const std::string key = "blk." + std::to_string(g.n_layers) + ".nextn.eh_proj.weight";
        for (const auto& f : gfs)
            if (f->find(key) != nullptr) return;   // (the model's own block)
        namespace fs = std::filesystem;
        // (beside the GGUF as the pack names it, and beside the file a symlink points to)
        const fs::path named = fs::path(pack_dir + "/../" + names[0]);
        std::error_code ec;
        std::vector<fs::path> cand;
        // (unsloth's folder: MTP for Qwen3.8; mtp for NemoChonk, beside the quant's own folder in the repo's layout)
        const fs::path real = fs::weakly_canonical(named, ec).parent_path();
        for (const fs::path& dir : {named.parent_path() / "MTP", real / "MTP", named.parent_path() / "mtp", real / "mtp",
                                    real.parent_path() / "mtp"}) {
            if (!fs::is_directory(dir, ec)) continue;
            for (const auto& e : fs::directory_iterator(dir, ec))
                if (e.path().extension() == ".gguf") cand.push_back(e.path());
            if (!cand.empty()) break;
        }
        std::sort(cand.begin(), cand.end());
        for (const auto& c : cand) {
            strata::GgufFile m(c.string());
            Glm5Geometry mg;
            std::string e2;
            if (m.find(key) == nullptr || !Glm5Geometry::from_gguf(m, mg, e2) || mg.n_embd != g.n_embd ||
                mg.n_layers != g.n_layers || (mg.n_vocab != g.n_vocab && !g.nc))
                continue;
#if defined(_WIN32)
            _putenv_s("STRATA_GLM_MTP_GGUF", c.string().c_str());
#else
            setenv("STRATA_GLM_MTP_GGUF", c.string().c_str(), 1);
#endif
            std::fprintf(stderr, "glm mtp: the model's GGUF has no draft block - %s found beside it\n", c.string().c_str());
            return;
        }
    } catch (const std::exception&) {
    }
}

bool Glm5Model::load_pack_env(const std::string& pack_dir, int64_t max_ctx, std::string& err,
                              const std::string& layer_split) {
    mtp_auto(pack_dir);
    // the layer split is the DEFAULT on multi-GPU hosts (measured at steady state, 640-token GEN on
    // real text: 182 vs 840 MB/tok device bytes, decode 195 vs 506 ms/tok, hit 87-90 vs 64.4% - the
    // pools are per-part, so 2x capacity halves the demand reads).  STRATA_GLM_SPLIT=0 forces one
    // device; =<layer>[,<layer>..] pins the boundaries; STRATA_GLM_DEV1 picks the second device of a
    // two-part split (default 1), STRATA_GLM_DEVS the devices of any split.
    const char* sp = getenv("STRATA_GLM_SPLIT");
    const std::string spec = sp != nullptr ? std::string(sp) : layer_split;
    const auto ints = [](const std::string& s, std::vector<int>& out) {
        out.clear();
        std::stringstream ss(s);
        std::string t;
        while (std::getline(ss, t, ','))
            if (t.empty() || t.find_first_not_of("0123456789 ") != std::string::npos) return false;
            else out.push_back(std::atoi(t.c_str()));
        return !out.empty();
    };
    if (spec == "0" || (sp != nullptr && spec != "auto" && spec.find(',') == std::string::npos && std::atoi(sp) == 0))
        return load_pack(pack_dir, max_ctx, err);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess) n_dev = 0;
    cudaGetLastError();
    std::vector<int> bounds, devs;
    Glm5Geometry pg = g_;
    if (!glm_pack_geometry(pack_dir, pg)) pg = g_;
    if (pg.loop) {   // sensenova_loop: the two mHC streams do not cross a part boundary yet - one device (9B)
        if (n_dev > 1 && !spec.empty() && spec != "auto")
            std::fprintf(stderr, "sensenova_loop: a layer split is not supported - running on one device\n");
        int d0 = 0;
        if (const char* dv = getenv("STRATA_GLM_DEVS"); dv != nullptr && ints(dv, devs) && !devs.empty()) d0 = devs[0];
        return load_pack(pack_dir, max_ctx, err, d0);
    }
    if (const char* dv = getenv("STRATA_GLM_DEVS"); dv != nullptr && !ints(dv, devs)) {
        err = std::string("STRATA_GLM_DEVS: not a device list: ") + dv;
        return false;
    }
    if (!spec.empty() && spec != "auto") {
        if (!ints(spec, bounds)) {
            err = "glm split: not a layer list (K or K1,K2,..): " + spec;
            return false;
        }
        if (devs.empty())
            for (int i = 0; i <= (int) bounds.size(); ++i) devs.push_back(i);
    } else {
        // (an integrated GPU after the first device is the iGPU lane's - a HIP engine on a discrete Radeon sees it
        // too: GLM-5.3-Flash split onto the 8060S ran swe at 11.7 tok/s against 28.2 on the R9700 alone)
        const bool fill = devs.empty();
        for (int d = 0; fill && d < n_dev && (int) devs.size() < (int) kMaxParts; ++d) {
            cudaDeviceProp p{};
            if (d > 0 && cudaGetDeviceProperties(&p, d) == cudaSuccess && p.integrated) continue;
            devs.push_back(d);
        }
        if (devs.size() < 2) return load_pack(pack_dir, max_ctx, err, devs.empty() ? 0 : devs[0]);
        if (devs.size() == 2 && getenv("STRATA_GLM_DEVS") == nullptr)
            if (const char* d1 = getenv("STRATA_GLM_DEV1")) devs[1] = std::atoi(d1);
        // --layer-split auto: Strata's split search over two to four GPUs; more (or a pack it cannot read) share the
        // layers by free VRAM - two GPUs at the midpoint, plus two layers for the head half when the tail also runs
        // the NextN draft block (2x V100, split 22 / 23 / 24 / 25 / 26 -> 36.3 / 36.7 / 40.0 / 37.3 / 39.4 tok/s)
        int one = -1;
        if (devs.size() <= 4) bounds = glm_search_bounds(pack_dir, max_ctx, devs, &one);
        if (one >= 0) {   // one card alone: it keeps the VRAM_GB_PARTS budget of its place in the list (#35)
            for (size_t i = 0; i < devs.size(); ++i)
                if (devs[i] == one) cap_index_ = (int) i;
            return load_pack(pack_dir, max_ctx, err, one);
        }
        if (bounds.empty() && devs.size() == 2)
            bounds = {pg.n_layers / 2 +
                      (!strata::core::env_on("STRATA_GLM_NO_MTP") && !strata::core::env_on("STRATA_GLM_NO_SPEC") ? 2 : 0)};
        if (bounds.empty()) bounds = glm_auto_bounds(pack_dir, pg.n_layers, devs);
    }
    if (devs.size() == 2 && getenv("STRATA_GLM_DEVS") == nullptr && !spec.empty() && spec != "auto")
        if (const char* d1 = getenv("STRATA_GLM_DEV1")) devs[1] = std::atoi(d1);
    bool ok = devs.size() == bounds.size() + 1;
    for (size_t i = 0; ok && i < bounds.size(); ++i)
        ok = bounds[i] >= 1 && bounds[i] < pg.n_layers && (i == 0 || bounds[i] > bounds[i - 1]);
    if (ok && pg.q4x && !bounds.empty() && bounds[0] < 2) {
        // qwen4exp: the head part issues the PLE rows' reads and layer 1 applies them, so it keeps layers 0 and 1
        err = "glm split: qwen4exp's first boundary must be 2 or more (layer 1 applies the per-layer embeddings)";
        return false;
    }
    // STRATA_GLM_SPLIT_SAME=1 (test): the parts may share a device - a split's code paths on a one-GPU host
    static const bool same_ok = getenv("STRATA_GLM_SPLIT_SAME") != nullptr;
    for (size_t i = 0; ok && i < devs.size(); ++i) {
        ok = devs[i] >= 0 && devs[i] < n_dev;
        for (size_t j = 0; ok && j < i && !same_ok; ++j) ok = devs[i] != devs[j];
    }
    if (!ok) {
        err = "glm split: " + std::to_string(bounds.size()) + " boundaries (rising, 1.." +
              std::to_string(pg.n_layers - 1) + ") need " + std::to_string(bounds.size() + 1) +
              " distinct devices of the " + std::to_string(n_dev) + " visible";
        return false;
    }
    return load_pack_split(pack_dir, max_ctx, bounds, devs, err);
}

// GLM_CB_DIR seam dump: when set, writes <dir>/<name>-<layer>.f32 for the named seams (the same
// nodes llama.cpp's cb_eval dumps) so the python diff can bisect the first divergent component.
// The MoE dumps (glm_moe_*, glm_exp*) name their own seams - see NEXT-STEPS.md for the diff recipe.
static void cb_dump(const std::string& name, const void* dev, int64_t n) {
    static const char* dir = getenv("GLM_CB_DIR");
    if (!dir || !dir[0] || !dev) return;
    static std::vector<float> buf;
    buf.resize((size_t) n);
    cudaMemcpy(buf.data(), dev, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost);
    std::FILE* f = std::fopen((std::string(dir) + "/" + name + ".f32").c_str(), "wb");
    if (f) { std::fwrite(buf.data(), 4, (size_t) n, f); std::fclose(f); }
}

// same, for values that already live on the host (the CPU expert path)
static void cb_dump_h(const std::string& name, const void* host, int64_t n) {
    static const char* dir = getenv("GLM_CB_DIR");
    if (!dir || !dir[0] || !host) return;
    std::FILE* f = std::fopen((std::string(dir) + "/" + name + ".f32").c_str(), "wb");
    if (f) { std::fwrite(host, 4, (size_t) n, f); std::fclose(f); }
}

// STRATA_GLM_TIMING=1: record a phase event and surface a failure AT THE SITE (the error would
// otherwise latch and be blamed on whatever ran next)
static bool tev_rec(void* ev, const char* what) {
    if (cudaEventRecord((cudaEvent_t) ev, 0) == cudaSuccess) return true;
    std::fprintf(stderr, "glm timing: record %s failed: %s\n", what, cudaGetErrorString(cudaGetLastError()));
    return false;
}

bool Glm5Model::step_issue(int32_t token, int64_t& p, std::string& err) {
    cudaSetDevice(dev_);
    const Glm5Geometry& g = g_;
    p = pos_++;
    if (l0_ == 0) {
        // ---- the embedding row -> the hc stream copies (only the first half embeds)
        float* const S = state_;
        float* const A = sc_;
        float* R = S;   // the residual stack lives at the state arena's head
        float* emb = A + sc_emb;
        if (pack_) {
            // the pack keeps token_embd QUANTIZED (2.2 GB of F32 the expert pool gets instead): the
            // one row this token needs is dequantized from the host mapping with ggml's own traits
            static std::vector<float> emb_host;
            emb_host.resize((size_t) g.n_embd);
            const strata::qt::Traits* tt = strata::qt::traits((strata::qt::Type) pack_emb_type_);
            if (tt == nullptr || tt->to_float == nullptr) {
                err = "pack: no dequantizer for the quantized token_embd";
                return false;
            }
            tt->to_float(pack_emb_src_ + (size_t) token * strata::qt::row_size((strata::qt::Type) pack_emb_type_, g.n_embd),
                         emb_host.data(), g.n_embd);
            if (getenv("STRATA_GLM_EMB_PROBE") && token < 3) {
                const size_t rb = strata::qt::row_size((strata::qt::Type) pack_emb_type_, g.n_embd);
                const uint8_t* rp = pack_emb_src_ + (size_t) token * rb;
                std::fprintf(stderr, "emb probe: token %d type %d row_bytes %zu src+0: %02x %02x %02x %02x "
                                     "vals %.6f %.6f %.6f %.6f\n",
                             token, pack_emb_type_, rb, rp[0], rp[1], rp[2], rp[3], emb_host[0], emb_host[1],
                             emb_host[2], emb_host[3]);
            }
            GM_CHECK(cudaMemcpy(emb, emb_host.data(), (size_t) g.n_embd * sizeof(float), cudaMemcpyHostToDevice), err);
        } else {
            GM_CHECK(cudaMemcpy(emb, w_.at("token_embd.weight") + (int64_t) g.n_embd * token,
                                (size_t) g.n_embd * sizeof(float), cudaMemcpyDeviceToDevice), err);
        }
        for (int s = 0; s < g.hc; ++s)
            GM_CHECK(cudaMemcpy(R + (int64_t) g.n_embd * s, emb, (size_t) g.n_embd * sizeof(float),
                                cudaMemcpyDeviceToDevice), err);
    }
    return step_layers(p, err);
}

bool Glm5Model::step(int32_t token, std::string& err) {
    cudaSetDevice(dev_);
    const Glm5Geometry& g = g_;
    int64_t p = 0;
    if (!step_issue(token, p, err)) return false;
    // hand the residual across the devices: one 64 KB host hop per boundary (peer access is closed on
    // this driver, and a single boundary copy per token does not need it)
    const size_t hop_floats = (size_t) g.hc * (size_t) g.n_embd;
    Glm5Model* prev = this;
    for (Glm5Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) {
        hop_.resize(hop_floats);
        cudaSetDevice(prev->dev_);
        GM_CHECK(cudaMemcpy(hop_.data(), prev->state_, hop_floats * sizeof(float), cudaMemcpyDeviceToHost), err);
        cudaSetDevice(m->dev_);
        GM_CHECK(cudaMemcpy(m->state_, hop_.data(), hop_floats * sizeof(float), cudaMemcpyHostToDevice), err);
        if (!m->step_layers(p, err)) return false;
        prev = m;
    }
    cudaSetDevice(dev_);
    return true;
}

bool Glm5Model::forward_pipeline(const std::vector<int32_t>& tokens, std::vector<float>& logits_out,
                                 std::string& err) {
    const Glm5Geometry& g = g_;
    const size_t n = tokens.size();
    if (stream_hop_ == nullptr) {
        cudaSetDevice(dev_);
        cudaStream_t s = nullptr;
        cudaEvent_t ea = nullptr, eh = nullptr;
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ea, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&eh, cudaEventDisableTiming) != cudaSuccess) {
            err = "glm5_model: the pipeline stream/events did not create";
            return false;
        }
        stream_hop_ = s;
        ev_a_pipe_ = ea;
        ev_h_pipe_ = eh;
    }
    const size_t hop_floats = (size_t) g.hc * (size_t) g.n_embd;
    // double-buffered host hops: the H2D into device 1 is ASYNC (a blocking one made the host wait
    // for the whole previous B-half every token and the pipeline degraded to serial), so slot t&1
    // is not reused until device 1 has finished reading it (a cross-device event wait)
    hop_.resize(hop_floats * 2);
    if (ev_h2d_[0] == nullptr) {
        cudaSetDevice(split_next_->dev_);
        for (int i = 0; i < 2; ++i)
            if (cudaEventCreateWithFlags((cudaEvent_t*) &ev_h2d_[i], cudaEventDisableTiming) != cudaSuccess) {
                err = "glm5_model: pipeline H2D events did not create";
                return false;
            }
        cudaSetDevice(dev_);
    }
    // the end-copy side buffer: the hop's D2H must not read state_ while A(t+1) (queued right behind
    // the event) overwrites it - so A(t)'s residual is copied to side[t&1] ON DEV0'S OWN STREAM
    // before the event, and the D2H reads the side buffer; double-buffered so A(t+1)'s end-copy (the
    // other slot) cannot race A(t)'s D2H either
    if (hop_side_ == nullptr) {
        if (cudaMalloc(&hop_side_, hop_floats * 2 * sizeof(float)) != cudaSuccess) {
            err = "glm5_model: the pipeline side buffer did not allocate";
            return false;
        }
    }
    float* side = (float*) hop_side_;
    // A(0) first; then per token: end-copy this token's residual, mark it complete, QUEUE THE NEXT
    // TOKEN'S FIRST HALF BEHIND THAT MARK, and only then wait for this token's residual - so device 0
    // computes token t+1 while device 1 computes token t (and the host's pool work overlaps both)
    int64_t p_cur = 0, p_next = 0;
    if (!step_issue(tokens[0], p_cur, err)) return false;
    for (size_t t = 0; t < n; ++t) {
        const size_t slot = t & 1;
        cudaSetDevice(dev_);
        GM_CHECK(cudaMemcpyAsync(side + slot * hop_floats, state_, hop_floats * sizeof(float),
                                 cudaMemcpyDeviceToDevice, 0), err);
        if (cudaEventRecord((cudaEvent_t) ev_a_pipe_, 0) != cudaSuccess) {
            err = "glm5_model: pipeline event record failed";
            return false;
        }
        if (t + 1 < n && !step_issue(tokens[t + 1], p_next, err)) return false;
        if (t >= 2) cudaStreamWaitEvent((cudaStream_t) stream_hop_, (cudaEvent_t) ev_h2d_[slot], 0);
        cudaStreamWaitEvent((cudaStream_t) stream_hop_, (cudaEvent_t) ev_a_pipe_, 0);
        cudaMemcpyAsync(hop_.data() + slot * hop_floats, side + slot * hop_floats,
                        hop_floats * sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t) stream_hop_);
        cudaEventRecord((cudaEvent_t) ev_h_pipe_, (cudaStream_t) stream_hop_);
        GM_CHECK(cudaEventSynchronize((cudaEvent_t) ev_h_pipe_), err);
        cudaSetDevice(split_next_->dev_);
        GM_CHECK(cudaMemcpyAsync(split_next_->state_, hop_.data() + slot * hop_floats,
                                 hop_floats * sizeof(float), cudaMemcpyHostToDevice, 0), err);
        GM_CHECK(cudaEventRecord((cudaEvent_t) ev_h2d_[slot], 0), err);
        if (!split_next_->step_layers(p_cur, err)) return false;
        cudaSetDevice(dev_);
        p_cur = p_next;
    }
    cudaSetDevice(split_next_->dev_);
    logits_out.resize((size_t) g_.n_vocab);
    GM_CHECK(cudaMemcpy(logits_out.data(), split_next_->sc_ + split_next_->sc_logits,
                        (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost), err);
    cudaSetDevice(dev_);
    return true;
}

bool Glm5Model::step_layers(int64_t p, std::string& err) {
    const Glm5Geometry& g = g_;
    float* const S = state_;
    float* const A = sc_;
    float* R = S;   // the residual stack lives at the state arena's head
    strata::kernels::GlmHcShapes hcs;
    hcs.n_embd = g.n_embd;
    hcs.hc = g.hc;
    hcs.sinkhorn_iters = g.sinkhorn_iters;
    strata::kernels::GlmHcWorkspace hcws;
    strata::kernels::glm_hc_workspace_init(hcs, A + sc_inv, hcws);
    const float prescale = 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads));

    for (int il = l0_; il < l1_; ++il) {
        if (timing_ && !tev_rec(tev_a_, "a")) timing_ = false;
        const std::string L = std::to_string(il);
        const auto W = [&](const char* suffix) { return w_.at("blk." + L + "." + suffix); };
        const auto ws_ = [&](const std::string& suffix) -> WSlot& { return ws_map_.at("blk." + L + "." + suffix); };

        // ---- hc read + norm
        strata::kernels::glm_hc_pre(R, W("hc_attn_fn.weight"), W("hc_attn_scale.weight"),
                                    W("hc_attn_base.weight"), g.norm_eps, g.hc_eps, hcs, hcws, A + sc_mixed,
                                    A + sc_pre, A + sc_post, A + sc_comb, nullptr);
        cb_dump("hc_pre-" + L, A + sc_pre, g.hc);
        cb_dump("hc_comb-" + L, A + sc_comb, g.hc * g.hc);
        cb_dump("hc_post-" + L, A + sc_post, g.hc);
        cb_dump("hc_attn_pre-" + L, A + sc_mixed, g.n_embd);
        rms_norm_kernel<<<1, GM_THREADS>>>(A + sc_mixed, W("attn_norm.weight"), A + sc_x, g.n_embd, 1,
                                           g.norm_eps);
        cb_dump("attn_norm-" + L, A + sc_x, g.n_embd);

        if (g.is_recr(il)) {
            // ---- the KDA mixer
            const char* streams[] = {"q", "k", "v"};
            for (int si = 0; si < 3; ++si) {
                const std::string attn = std::string("attn_") + streams[si] + ".weight";
                const std::string conv = std::string("ssm_conv1d_") + streams[si] + ".weight";
                GM_CHECK(gm_gemv(ws_(attn), A + sc_x, nullptr, 1.0f,
                                 A + sc_proj, g.d_inner(), g.n_embd), err);
                strata::kernels::glm_kda_conv(A + sc_proj, W(conv.c_str()),
                                              S + kda_conv_[(size_t) il] + (int64_t) si * g.d_inner() * (g.d_conv - 1),
                                              g.d_inner(), g.d_conv, 1, A + sc_conv[si], nullptr);
            }
            l2_heads_kernel<<<blocks(g.n_head), GM_THREADS>>>(A + sc_conv[0], A + sc_conv[0], g.kda_head_dim,
                                                              g.n_head, 1);
            l2_heads_kernel<<<blocks(g.n_head), GM_THREADS>>>(A + sc_conv[1], A + sc_conv[1], g.kda_head_dim,
                                                              g.n_head, 1);
            GM_CHECK(gm_gemv(ws_("ssm_f_a.weight"), A + sc_x, nullptr, 1.0f,
                                                                     A + sc_tmp, g.kda_head_dim, g.n_embd), err);
            GM_CHECK(gm_gemv(ws_("ssm_f_b.weight"), A + sc_tmp, nullptr, 1.0f,
                                                                 A + sc_g, g.d_inner(), g.kda_head_dim), err);
            axpy_kernel<<<blocks(g.d_inner()), GM_THREADS>>>(A + sc_g, 1.0f, W("ssm_dt.bias"), g.d_inner());
            strata::kernels::glm_kda_gate(A + sc_g, W("ssm_a"), g.kda_lb, g.kda_head_dim, g.n_head, 1,
                                          A + sc_g1, nullptr);
            GM_CHECK(gm_gemv(ws_("ssm_beta.weight"), A + sc_x, nullptr, 1.0f,
                                                               A + sc_beta, g.n_head, g.n_embd), err);
            sigmoid_kernel<<<blocks(g.n_head), GM_THREADS>>>(A + sc_beta, g.n_head);
            strata::kernels::glm_kda_recurrence(A + sc_conv[0], A + sc_conv[1], A + sc_conv[2], A + sc_g1,
                                                A + sc_beta, S + kda_S_[(size_t) il], g.n_head, g.kda_head_dim, 1,
                                                A + sc_scan, nullptr);
            GM_CHECK(gm_gemv(ws_("ssm_g_a.weight"), A + sc_x, nullptr, 1.0f,
                                                                     A + sc_tmp, g.kda_head_dim, g.n_embd), err);
            GM_CHECK(gm_gemv(ws_("ssm_g_b.weight"), A + sc_tmp, nullptr, 1.0f,
                                                                 A + sc_g2, g.d_inner(), g.kda_head_dim), err);
            strata::kernels::glm_kda_out_gate(A + sc_scan, W("ssm_norm.weight"), A + sc_g2, g.kda_head_dim,
                                              g.n_head, 1, g.norm_eps, A + sc_gated, nullptr);
            GM_CHECK(gm_gemv(ws_("attn_output.weight"), A + sc_gated, nullptr, 1.0f,
                                                               A + sc_mixer, g.n_embd, g.d_inner()), err);
        } else {
            // ---- the DSA mixer
            GM_CHECK(gm_gemv(ws_("attn_q_a.weight"), A + sc_x, nullptr, 1.0f,
                                                               A + sc_qr, g.q_lora, g.n_embd), err);
            rms_norm_kernel<<<1, GM_THREADS>>>(A + sc_qr, W("attn_q_a_norm.weight"), A + sc_qr, g.q_lora, 1,
                                               g.norm_eps);
            GM_CHECK(gm_gemv(ws_("attn_kv_a_mqa.weight"), A + sc_x, nullptr, 1.0f,
                                                                A + sc_kv, g.kv_lora, g.n_embd), err);
            rms_norm_kernel<<<1, GM_THREADS>>>(A + sc_kv, W("attn_kv_a_norm.weight"), A + sc_kv, g.kv_lora, 1,
                                               g.norm_eps);
            float* lat = S + dsa_lat_[(size_t) il];
            GM_CHECK(cudaMemcpy(lat + (int64_t) g.kv_lora * p, A + sc_kv, (size_t) g.kv_lora * sizeof(float),
                                cudaMemcpyDeviceToDevice), err);

            GM_CHECK(gm_gemv(ws_("attn_q_b.weight"), A + sc_qr, nullptr, 1.0f, A + sc_q, g.n_head * g.qk_nope, g.q_lora), err);
            q_absorb_kernel<<<blocks((int64_t) g.kv_lora * g.n_head), GM_THREADS>>>(
                W("attn_k_b.weight"), A + sc_q, A + sc_qabs, g.qk_nope, g.kv_lora, g.n_head, 1);

            // the indexer: per-token key/gate into their buffers; a pool's key when it completes
            GM_CHECK(gm_gemv(ws_("indexer.attn_k.weight"), A + sc_x, nullptr,
                                                                1.0f, A + sc_tmp, g.idx_key, g.n_embd), err);
            layer_norm_kernel<<<1, GM_THREADS>>>(A + sc_tmp, W("indexer.k_norm.weight"), W("indexer.k_norm.bias"),
                                                 A + sc_tmp, g.idx_key, 1, g.norm_eps);
            GM_CHECK(cudaMemcpy(S + dsa_ik_[(size_t) il] + (int64_t) g.idx_key * p, A + sc_tmp,
                                (size_t) g.idx_key * sizeof(float), cudaMemcpyDeviceToDevice), err);
            GM_CHECK(gm_gemv(ws_("indexer_compressor_gate.weight"), A + sc_x, nullptr,
                                                                1.0f, A + sc_tmp, g.idx_key, g.n_embd), err);
            GM_CHECK(cudaMemcpy(S + dsa_ig_[(size_t) il] + (int64_t) g.idx_key * p, A + sc_tmp,
                                (size_t) g.idx_key * sizeof(float), cudaMemcpyDeviceToDevice), err);
            const int64_t pool_done = (p + 1) / g.idx_kpool;   // pools whose last member is <= p
            if ((p + 1) % g.idx_kpool == 0) {
                const int64_t pi = pool_done - 1;
                strata::kernels::glm_dsa_pool(S + dsa_ik_[(size_t) il] + (int64_t) g.idx_key * pi * g.idx_kpool,
                                              S + dsa_ig_[(size_t) il] + (int64_t) g.idx_key * pi * g.idx_kpool,
                                              W("indexer_compressor_ape.weight"), g.idx_key, g.idx_kpool, 1,
                                              S + dsa_pool_[(size_t) il] + (int64_t) g.idx_key * pi, nullptr);
            }
            GM_CHECK(gm_gemv(ws_("indexer.attn_q_b.weight"), A + sc_qr, nullptr, 1.0f, A + sc_iq, g.idx_heads * g.idx_key,
                g.q_lora), err);
            GM_CHECK(gm_gemv(ws_("indexer.proj.weight"), A + sc_x, nullptr,
                                                                  prescale, A + sc_iw, g.idx_heads, g.n_embd), err);
            // the incomplete tail (select_tail) makes the CURRENT token visible before the first
            // pool completes - the oracle attends from t = 0 through the tail cells, so the
            // selection runs whenever pools exist OR the tail is on; only tail-off with no pools
            // has nothing to attend to
            if (pool_done > 0 || g.idx_select_tail) {
                if (pool_done > 0)
                    strata::kernels::glm_dsa_score(A + sc_iq, S + dsa_pool_[(size_t) il], A + sc_iw, g.idx_key,
                                                   g.idx_heads, 1, (int) pool_done, A + sc_score, nullptr);
                const int top_pools = (int) std::min<int64_t>(g.top_pools_max(), pool_done);
                const int n_sel = g.idx_kpool * top_pools + (g.idx_select_tail ? g.idx_kpool - 1 : 0);
                const int p32 = (int) p;
                GM_CHECK(cudaMemcpy(d_pos_, &p32, sizeof(int), cudaMemcpyHostToDevice), err);
                strata::kernels::glm_dsa_select(A + sc_score, (int) pool_done, g.idx_kpool, top_pools,
                                                g.idx_select_tail, 1, n_sel, d_pos_, (int*) (A + sc_cells),
                                                nullptr);
                strata::kernels::glm_mla_attention(A + sc_qabs, lat, (const int*) (A + sc_cells),
                                                   W("attn_v_b.weight"), g.kv_lora, g.n_head, g.v_head,
                                                   g.qk_nope, 1, n_sel, A + sc_attn, nullptr);
            } else {
                GM_CHECK(cudaMemset(A + sc_attn, 0, (size_t) g.v_head * g.n_head * sizeof(float)), err);
            }
            GM_CHECK(gm_gemv(ws_("attn_output.weight"), A + sc_attn, nullptr, 1.0f,
                             A + sc_mixer, g.n_embd, (int64_t) g.n_head * g.v_head), err);
        }

        // ---- hc write (ping-pong), then the FFN half
        strata::kernels::glm_hc_post(A + sc_mixer, R, A + sc_post, A + sc_comb, hcs, S + g.hc * g.n_embd, nullptr);
        R = S + g.hc * g.n_embd;
        cb_dump("hc_attn_post-" + L, R, g.hc * g.n_embd);
        strata::kernels::glm_hc_pre(R, W("hc_ffn_fn.weight"), W("hc_ffn_scale.weight"), W("hc_ffn_base.weight"),
                                    g.norm_eps, g.hc_eps, hcs, hcws, A + sc_mixed, A + sc_pre, A + sc_post,
                                    A + sc_comb, nullptr);
        cb_dump("hc_ffn_pre-" + L, A + sc_mixed, g.n_embd);
        rms_norm_kernel<<<1, GM_THREADS>>>(A + sc_mixed, W("ffn_norm.weight"), A + sc_x, g.n_embd, 1, g.norm_eps);
        cb_dump("ffn_norm-" + L, A + sc_x, g.n_embd);

        if (il < g.dense_lead) {
            GM_CHECK(gm_gemv(ws_("ffn_gate.weight"), A + sc_x, nullptr, 1.0f,
                                                                   A + sc_gate, g.n_ff_dense, g.n_embd), err);
            GM_CHECK(gm_gemv(ws_("ffn_up.weight"), A + sc_x, nullptr, 1.0f,
                                                                   A + sc_up, g.n_ff_dense, g.n_embd), err);
            strata::kernels::glm_swiglu_clamp(A + sc_gate, A + sc_up, g.swiglu_shexp, g.n_ff_dense, A + sc_h,
                                              nullptr);
            GM_CHECK(gm_gemv(ws_("ffn_down.weight"), A + sc_h, nullptr, 1.0f,
                                                               A + sc_ffn, g.n_embd, g.n_ff_dense), err);
        } else {
            GM_CHECK(gm_gemv(ws_("ffn_gate_inp.weight"), A + sc_x, nullptr, 1.0f,
                                                                 A + sc_tmp, g.n_expert, g.n_embd), err);
            cb_dump("glm_moe_logits-" + L, A + sc_tmp, g.n_expert);
            strata::kernels::router_sigmoid(A + sc_tmp, W("exp_probs_b.bias"), 1, g.n_expert, g.n_exp_used,
                                            g.w_scale, g.norm_w != 0, (int*) (A + sc_ids), A + sc_rw, nullptr);
            cb_dump("glm_moe_topk-" + L, A + sc_ids, g.n_exp_used);
            cb_dump("glm_moe_rw-" + L, A + sc_rw, g.n_exp_used);
            std::vector<int> ids((size_t) g.n_exp_used);
            std::vector<float> rw((size_t) g.n_exp_used);
            if (timing_ && !tev_rec(tev_b_, "b")) timing_ = false;   // dense/mixer/router done; the tail
            tail_rec_ = timing_;                                     // includes the D2H sync + the pool
            GM_CHECK(cudaMemcpy(ids.data(), A + sc_ids, ids.size() * sizeof(int), cudaMemcpyDeviceToHost), err);
            GM_CHECK(cudaMemcpy(rw.data(), A + sc_rw, rw.size() * sizeof(float), cudaMemcpyDeviceToHost), err);
            GM_CHECK(cudaMemset(A + sc_moe, 0, (size_t) g.n_embd * sizeof(float)), err);
            const int64_t slab = (int64_t) g.n_embd * g.n_ff_exp;
            if (pack_) {
                // the routed experts ride the native path (quantized blobs, per-token);
                // docs/maya/GLM5-FLASH.md §9 - device pool with LRU (M2b), CPU native fallback
                if (dev_experts_) {
                    if (!pack_moe_tail_device(err, ids, rw, A, il)) return false;
                } else {
                    GM_CHECK(pack_moe_tail(err, ids, rw, A, il), err);
                }
            } else {
                for (int i = 0; i < g.n_exp_used; ++i) {
                    const int e = ids[(size_t) i];
                    gemv_bias_kernel<<<gm_blocks(g.n_ff_exp), GM_THREADS>>>(W("ffn_gate_exps.weight") + slab * e,
                                                                         A + sc_x, nullptr, 1.0f, A + sc_gate,
                                                                         g.n_ff_exp, g.n_embd, 1);
                    gemv_bias_kernel<<<gm_blocks(g.n_ff_exp), GM_THREADS>>>(W("ffn_up_exps.weight") + slab * e,
                                                                         A + sc_x, nullptr, 1.0f, A + sc_up,
                                                                         g.n_ff_exp, g.n_embd, 1);
                    strata::kernels::glm_swiglu_clamp(A + sc_gate, A + sc_up, g.swiglu_exp, g.n_ff_exp, A + sc_h,
                                                      nullptr);
                    gemv_bias_kernel<<<gm_blocks(g.n_embd), GM_THREADS>>>(W("ffn_down_exps.weight") + slab * e,
                                                                       A + sc_h, nullptr, 1.0f, A + sc_dn, g.n_embd,
                                                                       g.n_ff_exp, 1);
                    axpy_kernel<<<blocks(g.n_embd), GM_THREADS>>>(A + sc_moe, rw[(size_t) i], A + sc_dn, g.n_embd);
                }
            }
            if (timing_ && !tev_rec(tev_c_, "c")) timing_ = false;   // the expert tail is done
            GM_CHECK(gm_gemv(ws_("ffn_gate_shexp.weight"), A + sc_x, nullptr, 1.0f, A + sc_gate, g.n_ff_exp * g.n_shared,
                g.n_embd), err);
            GM_CHECK(gm_gemv(ws_("ffn_up_shexp.weight"), A + sc_x, nullptr, 1.0f, A + sc_up, g.n_ff_exp * g.n_shared, g.n_embd), err);
            strata::kernels::glm_swiglu_clamp(A + sc_gate, A + sc_up, g.swiglu_shexp, g.n_ff_exp * g.n_shared,
                                              A + sc_h, nullptr);
            GM_CHECK(gm_gemv(ws_("ffn_down_shexp.weight"), A + sc_h, nullptr,
                                                               1.0f, A + sc_sh, g.n_embd,
                                                               (int64_t) g.n_ff_exp * g.n_shared), err);
            add_kernel<<<blocks(g.n_embd), GM_THREADS>>>(A + sc_moe, A + sc_sh, A + sc_ffn, g.n_embd);
            cb_dump("ffn_moe_weighted-" + L, A + sc_moe, g.n_embd);
            cb_dump("ffn_shexp-" + L, A + sc_sh, g.n_embd);
        }
        cb_dump("ffn_out-" + L, A + sc_ffn, g.n_embd);

        strata::kernels::glm_hc_post(A + sc_ffn, R, A + sc_post, A + sc_comb, hcs, S, nullptr);
        R = S;
        cb_dump("l_out-" + L, R, g.hc * g.n_embd);
        if (timing_) {
            if (!tev_rec(tev_d_, "d")) timing_ = false;
            cudaEventSynchronize((cudaEvent_t) tev_d_);
            bool el_ok = true;
            const auto el = [&](void* p, void* q, double& acc) {
                float m2 = 0.0f;
                if (cudaEventElapsedTime(&m2, (cudaEvent_t) p, (cudaEvent_t) q) == cudaSuccess) acc += m2;
                else el_ok = false;
            };
            if (tail_rec_) {   // an MoE layer: b and c were recorded this layer
                el(tev_a_, tev_b_, t_dense_);
                el(tev_b_, tev_c_, t_tail_);
                el(tev_c_, tev_d_, t_rest_);
            } else {   // a dense lead layer: no tail to separate (b/c were never recorded here)
                el(tev_a_, tev_d_, t_dense_);
            }
            tail_rec_ = false;
            if (!el_ok) {
                std::fprintf(stderr, "glm timing: elapsed failed: %s\n", cudaGetErrorString(cudaGetLastError()));
                timing_ = false;   // never let a broken measurement disturb the engine
            }
        }
    }

    if (timing_) ++t_tokens_;
    if (l1_ == g.n_layers) {
        // ---- the head: mean over streams, norm, logits (the LAST half owns it)
        mean_streams_kernel<<<blocks(g.n_embd), GM_THREADS>>>(R, A + sc_head, g.n_embd, g.hc, 1);
        rms_norm_kernel<<<1, GM_THREADS>>>(A + sc_head, w_.at("output_norm.weight"), A + sc_head, g.n_embd, 1,
                                           g.norm_eps);
        GM_CHECK(gm_gemv(ws_map_.at("output.weight"), A + sc_head, nullptr, 1.0f,
                                     A + sc_logits, g.n_vocab, g.n_embd), err);
    }
    return true;
}

}  // namespace strata::core

// ================================ the pack (docs/maya/GLM5-FLASH.md §9) ================================

// the routed half of one MoE layer, on the CPU: x (device) -> host, the selected experts'
// quantized blobs dotted by native_expert, weighted sum uploaded into A + sc_moe
cudaError_t strata::core::Glm5Model::pack_moe_tail(std::string& err, const std::vector<int>& ids, const std::vector<float>& rw,
                              float* A, int layer) {
    const auto& g = g_;
    const auto& nl = pack_layers_[(size_t) layer];
    if (nl.layer < 0) {
        err = "pack: layer " + std::to_string(layer) + " has no routed experts";
        return cudaErrorUnknown;
    }

    { cudaError_t e_ = cudaMemcpy(host_x_.data(), A + sc_x, (size_t) g.n_embd * sizeof(float),
                        cudaMemcpyDeviceToHost); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return cudaErrorUnknown; } }

    const void* act[1] = {host_act_.data()};
    float* ff1[1] = {host_ff_.data()};
    float* dn1[1] = {host_dn_.data()};
    const void* hq[1] = {host_hq_.data()};
    std::memset(host_moe_.data(), 0, (size_t) g.n_embd * sizeof(float));
    for (size_t i = 0; i < ids.size(); ++i) {
        const int e = ids[i];
        const Shard& gs = pack_shards_[(size_t) nl.gate_shard];
        const Shard& us = pack_shards_[(size_t) nl.up_shard];
        const Shard& ds = pack_shards_[(size_t) nl.down_shard];
        const uint8_t* gb = gs.base + nl.gate_off + (uint64_t) e * nl.fmt.gu_row * (uint64_t) g.n_ff_exp;
        const uint8_t* ub = us.base + nl.up_off + (uint64_t) e * nl.fmt.up_row * (uint64_t) g.n_ff_exp;
        const uint8_t* db = ds.base + nl.down_off + (uint64_t) e * nl.fmt.d_row * (uint64_t) g.n_embd;
        strata::kernels::cpu::native_quant_act(nl.fmt, host_x_.data(), host_act_.data());
        strata::kernels::cpu::native_gu_rows_split(nl.fmt, gb, ub, act, 1, ff1, 0, (int) g.n_ff_exp, g.swiglu_exp);
        cb_dump_h("glm_exp" + std::to_string(e) + "-h-" + std::to_string(layer), host_ff_.data(), g.n_ff_exp);
        strata::kernels::cpu::native_quant_h(nl.fmt, host_ff_.data(), host_hq_.data());
        strata::kernels::cpu::native_down_rows_split(nl.fmt, db, hq, 1, dn1, 0, (int) g.n_embd);
        cb_dump_h("glm_exp" + std::to_string(e) + "-dn-" + std::to_string(layer), host_dn_.data(), g.n_embd);
        const float w = rw[i];
        for (int j = 0; j < g.n_embd; ++j) host_moe_[(size_t) j] += w * host_dn_[(size_t) j];
    }
    { cudaError_t e_ = cudaMemcpy(A + sc_moe, host_moe_.data(), (size_t) g.n_embd * sizeof(float),
                        cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return cudaErrorUnknown; } }
    return cudaSuccess;
}

// ---- M2b: the device expert pool -----------------------------------------------

void strata::core::Glm5Model::stage_worker() {
    for (;;) {
        StageJob job;
        {
            std::unique_lock<std::mutex> lk(stage_mu_);
            stage_cv_.wait(lk, [&] { return stage_quit_ || !stage_q_.empty(); });
            if (stage_q_.empty()) return;   // quit with nothing left
            job = stage_q_.back();
            stage_q_.pop_back();
        }
        uint8_t* dst = job.buf;
        for (int i = 0; i < 3; ++i) {
            if (job.len[i]) std::memcpy(dst, job.src[i], (size_t) job.len[i]);
            dst += job.len[i];
        }
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            if (--stage_pending_ == 0) stage_done_cv_.notify_all();
        }
    }
}

void strata::core::Glm5Model::stage_join() {
    std::unique_lock<std::mutex> lk(stage_mu_);
    stage_done_cv_.wait(lk, [&] { return stage_pending_ == 0; });
}

int32_t strata::core::Glm5Model::pool_evict(int cls) {
    // LFU with aging, not plain LRU: the routing traces show a heavy hitter set that recency
    // churns.  The least-used slot goes first, recency breaks ties; every 4096 evictions all
    // counts halve, so the pool tracks a phase change instead of fossilising the warmup.
    // A class evicts only within its own id range (its slots are size-homogeneous).
    const int64_t lo = class_base_[cls], hi = lo + class_slots_[cls];
    int32_t best = (int32_t) lo;
    uint32_t best_count = UINT32_MAX;
    uint64_t best_tick = ~0ull;
    for (int64_t s2 = lo; s2 < hi; ++s2) {
        const uint32_t c = pool_count_[(size_t) s2];
        if (c < best_count || (c == best_count && pool_tick_[(size_t) s2] < best_tick)) {
            best_count = c;
            best_tick = pool_tick_[(size_t) s2];
            best = (int32_t) s2;
        }
    }
    if (++pool_evictions_ % 4096 == 0)
        for (auto& c : pool_count_) c >>= 1;
    const int64_t key = pool_key_of_[(size_t) best];
    if (key >= 0) pool_slot_of_[(size_t) key] = -1;
    pool_key_of_[(size_t) best] = -1;
    return best;
}

void strata::core::Glm5Model::pool_ensure(int layer, const int* ids, int k) {
    const auto& nl = pack_layers_[(size_t) layer];
    const uint64_t gu_bytes = (uint64_t) nl.fmt.gu_row * (uint64_t) g_.n_ff_exp;   // one role
    const uint64_t dn_bytes = (uint64_t) nl.fmt.d_row * (uint64_t) g_.exp_dim();
    const Shard& gs = pack_shards_[(size_t) nl.gate_shard];
    const Shard& us = pack_shards_[(size_t) nl.up_shard];
    const Shard& ds = pack_shards_[(size_t) nl.down_shard];
    static const bool stats = getenv("STRATA_GLM_POOL_STATS") != nullptr;
    if (bounce_)   // the staging ring is reused every layer: drain queued miss copies first
        cudaStreamSynchronize(0);
    // STRATA_GLM_TRACE=<file>: append "layer expert" per routed expert (the routing distribution
    // study - what a static/staged tier could hold)
    static std::FILE* trace = nullptr;
    static bool trace_init = false;
    if (!trace_init) {
        trace_init = true;
        if (const char* tp = getenv("STRATA_GLM_TRACE")) trace = std::fopen(tp, "w");
    }
    if (trace)
        for (int i = 0; i < k; ++i) std::fprintf(trace, "%d %d\n", layer, ids[i]);
    const int cls = layer_class_[(size_t) layer];
    const size_t cls_stride = class_stride_[cls];
    uint8_t* cls_arena = pool_ + class_off_[cls];
    for (int i = 0; i < k; ++i) {
        const int64_t key = (int64_t) layer * g_.n_expert + ids[i];
        int32_t slot = pool_slot_of_[(size_t) key];
        if (slot < 0) {
            slot = pool_evict(cls);
            pool_slot_of_[(size_t) key] = slot;
            pool_key_of_[(size_t) slot] = key;
            pool_count_[(size_t) slot] = 1;
            uint8_t* dst = cls_arena + (size_t) (slot - class_base_[cls]) * cls_stride;
            if (stage_on_) {
                // stage on a worker in parallel (the NVMe read is the cost; the main thread would
                // serialize it); the DMA is issued after stage_join() at the end of pool_ensure
                StageJob j;
                j.src[0] = gs.base + nl.gate_off + (uint64_t) ids[i] * gu_bytes;
                j.len[0] = gu_bytes;
                j.src[1] = us.base + nl.up_off + (uint64_t) ids[i] * gu_bytes;
                j.len[1] = gu_bytes;
                j.src[2] = ds.base + nl.down_off + (uint64_t) ids[i] * dn_bytes;
                j.len[2] = dn_bytes;
                j.buf = stage_bufs_[(size_t) i];
                {
                    std::lock_guard<std::mutex> lk(stage_mu_);
                    stage_q_.push_back(j);
                    ++stage_pending_;
                    stage_cv_.notify_one();
                }
                staged_dst_[i] = dst;
                staged_len_[i] = 2 * gu_bytes + dn_bytes;
            } else if (bounce_) {
                // pinned staging (STRATA_GLM_BOUNCE=1): CPU into the ring, then one stream-ordered
                // device copy per miss.  Left of the default path after two driver wedges on this
                // host; the ring drains via the sync at the head of every pool_ensure.
                uint8_t* b = bounce_ + (size_t) (bounce_i_++ % 24) * slot_bytes_;
                std::memcpy(b, gs.base + nl.gate_off + (uint64_t) ids[i] * gu_bytes, gu_bytes);
                std::memcpy(b + gu_bytes, us.base + nl.up_off + (uint64_t) ids[i] * gu_bytes, gu_bytes);
                std::memcpy(b + 2 * gu_bytes, ds.base + nl.down_off + (uint64_t) ids[i] * dn_bytes, dn_bytes);
                cudaMemcpyAsync(dst, b, slot_bytes_, cudaMemcpyHostToDevice);
            } else {
                // the verified phase-1 default: three stream-ordered copies out of the mmap'd
                // shards (the roles share a shard but an expert's gate/up rows are not adjacent)
                cudaMemcpyAsync(dst, gs.base + nl.gate_off + (uint64_t) ids[i] * gu_bytes, gu_bytes,
                                cudaMemcpyHostToDevice);
                cudaMemcpyAsync(dst + gu_bytes, us.base + nl.up_off + (uint64_t) ids[i] * gu_bytes, gu_bytes,
                                cudaMemcpyHostToDevice);
                cudaMemcpyAsync(dst + 2 * gu_bytes, ds.base + nl.down_off + (uint64_t) ids[i] * dn_bytes, dn_bytes,
                                cudaMemcpyHostToDevice);
            }
            ++pool_misses_;
        } else {
            ++pool_hits_;
            if (pool_count_[(size_t) slot] < (1u << 20)) ++pool_count_[(size_t) slot];
        }
        pool_tick_[(size_t) slot] = ++pool_clock_;
        plan_host_->ptr[i] = (unsigned long long) (cls_arena + (size_t) (slot - class_base_[cls]) * cls_stride);
        plan_host_->start[i] = i;
        plan_host_->dst[i] = i;
        plan_host_->tok[i] = 0;
    }
    plan_host_->start[k] = k;
    plan_host_->n_groups[0] = k;
    if (stage_on_) {
        // the workers have staged this layer's misses; now one pinned DMA per miss (stream-ordered,
        // so the grouped kernel below reads complete slots)
        stage_join();
        for (int i = 0; i < k; ++i)
            if (staged_len_[(size_t) i]) {
                cudaMemcpyAsync(staged_dst_[(size_t) i], stage_bufs_[(size_t) i], (size_t) staged_len_[(size_t) i],
                                cudaMemcpyHostToDevice);
                staged_len_[(size_t) i] = 0;
            }
    }
    if (stats && (pool_hits_ + pool_misses_) % 420 == 0) {
        std::fprintf(stderr, "pool: hits %llu misses %llu (%.1f%%)\n", (unsigned long long) pool_hits_,
                     (unsigned long long) pool_misses_,
                     100.0 * (double) pool_hits_ / (double) (pool_hits_ + pool_misses_));
    }
}

bool strata::core::Glm5Model::pack_moe_tail_device(std::string& err, const std::vector<int>& ids,
                                                   const std::vector<float>& rw, float* A, int layer) {
    const auto& g = g_;
    const auto& nl = pack_layers_[(size_t) layer];
    const auto tp0 = std::chrono::steady_clock::now();
    pool_ensure(layer, ids.data(), (int) ids.size());
    if (timing_)
        t_pool_host_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
#ifndef _WIN32
    // prefetch the router's NEXT-BEST experts: ranks 8..8+R are what the next token likely routes,
    // so posix_fadvise(WILLNEED) streams their shard pages into the OS cache during this token -
    // fire-and-forget, no buffers, and the demand read of token t+1 then faults from RAM instead
    // of the NVMe (STRATA_GLM_PREFETCH=0 disables, STRATA_GLM_PREFETCH_RANKS=N bounds it)
    {
        // STRATA_GLM_PREFETCH=1 opts IN: measured ~6% SLOWER on Mercury (the demand stream already
        // saturates the 2.2 GB/s drive; extra readahead steals from it), kept for machines with a
        // faster SSD where the idle bandwidth exists
        static const bool pf_on = getenv("STRATA_GLM_PREFETCH") != nullptr &&
                                  std::atoi(getenv("STRATA_GLM_PREFETCH")) != 0;
        static const int pf_ranks = getenv("STRATA_GLM_PREFETCH_RANKS") != nullptr
                                        ? std::atoi(getenv("STRATA_GLM_PREFETCH_RANKS"))
                                        : 3;
        if (pf_on && pf_ranks > 0 && !host_probs_b_.empty() && (int) host_probs_b_.size() >= (layer + 1) * g.n_expert) {
            static std::vector<float> lg_host;
            static std::vector<int> order;
            lg_host.resize((size_t) g.n_expert);
            order.resize((size_t) g.n_expert);
            cudaMemcpy(lg_host.data(), A + sc_tmp, (size_t) g.n_expert * sizeof(float),
                       cudaMemcpyDeviceToHost);
            for (int e2 = 0; e2 < (int) g.n_expert; ++e2) order[(size_t) e2] = e2;
            const float* bias = host_probs_b_.data() + (size_t) layer * g.n_expert;
            const int top = std::min((int) g.n_expert, (int) g.n_exp_used + pf_ranks);
            std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](int a2, int b2) {
                const float va = 1.0f / (1.0f + std::exp(-lg_host[(size_t) a2])) + bias[a2];
                const float vb = 1.0f / (1.0f + std::exp(-lg_host[(size_t) b2])) + bias[b2];
                return va > vb;
            });
            const uint64_t gu_b = (uint64_t) nl.fmt.gu_row * (uint64_t) g.n_ff_exp;
            const uint64_t dn_b = (uint64_t) nl.fmt.d_row * (uint64_t) g.n_embd;
            const Shard& s1 = pack_shards_[(size_t) nl.gate_shard];
            const Shard& s2 = pack_shards_[(size_t) nl.up_shard];
            const Shard& s3 = pack_shards_[(size_t) nl.down_shard];
            for (int r2 = (int) g.n_exp_used; r2 < top; ++r2) {
                const int e2 = order[(size_t) r2];
                if (pool_slot_of_[(size_t) ((int64_t) layer * g.n_expert + e2)] >= 0) continue;  // resident
                if (s1.fd >= 0)
                    posix_fadvise(s1.fd, (off_t) (nl.gate_off + (uint64_t) e2 * gu_b), (off_t) gu_b,
                                  POSIX_FADV_WILLNEED);
                if (s2.fd >= 0)
                    posix_fadvise(s2.fd, (off_t) (nl.up_off + (uint64_t) e2 * gu_b), (off_t) gu_b,
                                  POSIX_FADV_WILLNEED);
                if (s3.fd >= 0)
                    posix_fadvise(s3.fd, (off_t) (nl.down_off + (uint64_t) e2 * dn_b), (off_t) dn_b,
                                  POSIX_FADV_WILLNEED);
            }
        }
    }
#endif
    strata::kernels::quantize_q8_1_rows(A + sc_x, 1, g.n_embd, dev_xq_, nullptr);
    const strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(
        nl.fmt.gu_type, nl.fmt.d_type, g.n_embd, g.n_ff_exp);
    strata::kernels::native_expert_grouped(L, (const unsigned long long*) (plan_dev_ + offsetof(DevPlan, ptr)),
                                           (const int32_t*) (plan_dev_ + offsetof(DevPlan, start)),
                                           (const int32_t*) (plan_dev_ + offsetof(DevPlan, n_groups)),
                                           (const int32_t*) (plan_dev_ + offsetof(DevPlan, dst)),
                                           (const int32_t*) (plan_dev_ + offsetof(DevPlan, tok)),
                                           (int64_t) ids.size(), (int64_t) ids.size(), dev_xq_, dev_scratch_,
                                           dev_hit_out_, nullptr, g.swiglu_exp);
    { cudaError_t e_ = cudaGetLastError(); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
    GM_CHECK(cudaMemset(A + sc_moe, 0, (size_t) g.n_embd * sizeof(float)), err);
    for (int i = 0; i < (int) ids.size(); ++i)
        axpy_kernel<<<blocks(g.n_embd), GM_THREADS>>>(A + sc_moe, rw[(size_t) i],
                                                      dev_hit_out_ + (size_t) i * g.n_embd, g.n_embd);
    { cudaError_t e_ = cudaGetLastError(); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
    return true;
}

// ================================ the pack (docs/maya/GLM5-FLASH.md §9) ================================

static bool pack_shard_mmap(const std::string& path, strata::core::Glm5Model::Shard& s, uint64_t data_start,
                            std::string& err) {
#ifdef _WIN32
    // the same as below with Windows' calls: a read-only view of the whole shard, and a second, unbuffered handle
    // (FILE_FLAG_NO_BUFFERING, Windows' O_DIRECT) for the fast path's expert reads.  That one is OVERLAPPED: Windows
    // runs the reads of a synchronous handle one at a time, and the fast path reads from many threads at once
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "pack: open failed for " + path;
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(h, &sz)) {
        CloseHandle(h);
        err = "pack: the size of " + path + " is unknown";
        return false;
    }
    s.size = (uint64_t) sz.QuadPart;
    HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    void* v = m ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (m) CloseHandle(m);   // the view keeps the mapping
    CloseHandle(h);
    if (v == nullptr) {
        err = "pack: mapping failed for " + path;
        return false;
    }
    s.base = (uint8_t*) v;
    s.path = path;
    s.data_start = data_start;
    HANDLE hd = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    s.h_direct = hd == INVALID_HANDLE_VALUE ? nullptr : (void*) hd;
    return true;
#else
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "pack: open failed for " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close(fd);
        err = "pack: fstat failed for " + path;
        return false;
    }
    s.size = (uint64_t) st.st_size;
    void* m = mmap(nullptr, s.size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) {
        close(fd);
        err = "pack: mmap failed for " + path;
        return false;
    }
    s.base = (uint8_t*) m;
    s.path = path;
    s.data_start = data_start;
    s.fd = fd;   // kept open: the prefetch fadvises its ranges (the mapping itself does not need it)
    // the fast path reads experts with O_DIRECT (no page cache: on a host whose RAM is mostly the pinned
    // expert tier, buffered reads pushed the system into swap); absent where the filesystem refuses it
    // STRATA_GLM_DISK_BUFFERED=1 (a test): buffered preads instead - a page cache warmed with part of the shard then
    // stands in for a faster SSD (the rate a token's expert reads see, against the disk's own)
    static const bool buffered = [] { const char* v = getenv("STRATA_GLM_DISK_BUFFERED"); return v != nullptr && atoi(v) != 0; }();
    s.fd_direct = buffered ? -1 : open(path.c_str(), O_RDONLY | O_DIRECT);
    // STRATA_GLM_MIRROR=<dir>[:<dir>...]: a copy of this shard (same name, same size, the same bytes where sampled) on
    // another SSD - the expert reads then go to both drives, each read worker to one of them (read_slice), so two
    // SSDs add up their speed without a RAID; anything not mirrored is read from here as before
    if (const char* mv = getenv("STRATA_GLM_MIRROR"); mv != nullptr && *mv != 0 && s.fd_direct >= 0) {
        const std::string base_name = path.substr(path.find_last_of('/') + 1);
        // an overlay pack (tools/dense_overlay.py) opens the model's shards through symlinks named overlay-NNNNN-of-
        // NNNNN.gguf: a mirror of the original shards is found by the link target's name too (#48)
        std::string target_name;
        if (char* rp = realpath(path.c_str(), nullptr); rp != nullptr) {
            const std::string t = rp;
            free(rp);
            target_name = t.substr(t.find_last_of('/') + 1);
            if (target_name == base_name) target_name.clear();
        }
        std::string dirs = mv;
        for (size_t a = 0, pass = 0; a <= dirs.size() && s.fd_mirror < 0;) {
            const size_t b = std::min(dirs.find(':', a), dirs.size());
            const std::string& nm = pass == 0 ? base_name : target_name;
            const std::string mp = dirs.substr(a, b - a) + "/" + nm;
            if (pass == 0 && !target_name.empty()) pass = 1;   // the same directory again, by the target's name
            else { pass = 0; a = b + 1; }
            struct stat ms{};
            if (stat(mp.c_str(), &ms) != 0) continue;
            if ((uint64_t) ms.st_size != s.size) {
                fprintf(stderr, "[mirror] %s: size %llu != %llu, not used\n", mp.c_str(),
                        (unsigned long long) ms.st_size, (unsigned long long) s.size);
                continue;
            }
            const int mf = open(mp.c_str(), O_RDONLY);
            if (mf < 0) continue;
            // the same bytes: head, tail and 32 blocks spread over the file (shard_io::same_content) - a copy that
            // stopped part way or a file only fallocated to the size has the right size and head
            std::string why;
            const bool same = strata::core::shard_io::same_content(fd, mf, s.size, why);
            close(mf);
            if (!same) {
                fprintf(stderr, "[mirror] %s: not a copy of %s (%s), not used\n", mp.c_str(), path.c_str(), why.c_str());
                continue;
            }
            s.fd_mirror = open(mp.c_str(), O_RDONLY | O_DIRECT);
            if (s.fd_mirror >= 0) fprintf(stderr, "[mirror] %s also read from %s\n", base_name.c_str(), mp.c_str());
        }
    }
    return true;
#endif
}

// Releases a shard mapped by pack_shard_mmap (the FITQ dense loader maps the model's safetensors only for the load).
static void pack_shard_unmap(strata::core::Glm5Model::Shard& s) {
    if (s.base != nullptr) {
#ifdef _WIN32
        UnmapViewOfFile(s.base);
#else
        munmap(s.base, (size_t) s.size);
#endif
        s.base = nullptr;
    }
#ifdef _WIN32
    if (s.h_direct != nullptr) { CloseHandle((HANDLE) s.h_direct); s.h_direct = nullptr; }
#else
    if (s.fd >= 0) {
        posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
        close(s.fd);
        s.fd = -1;
    }
    if (s.fd_direct >= 0) { close(s.fd_direct); s.fd_direct = -1; }
    if (s.fd_mirror >= 0) { close(s.fd_mirror); s.fd_mirror = -1; }
#endif
}

struct FitqShardMaps {
    std::vector<strata::core::Glm5Model::Shard> v;
    ~FitqShardMaps() {
        for (auto& s : v) pack_shard_unmap(s);
    }
};

// Windows: while a file has a mapped view, every unbuffered read of it takes NTFS's cache-coherency path - the
// decode's expert reads ran 3x as long (an expert in 24 parallel reads: 5.4 ms with the shards mapped, 1.8 ms
// without; RTX 5090 Laptop, Intel RST RAID 0 of two NVMe drives, Maya-S24).  Once the load is done the fast path
// reads the shards through h_direct only, and token_embd through pack_emb_src_: the table moves to the heap
// (~0.7 GB for GLM-5.3-Flash's Q8_0 rows) and the views go.  Kept when a shard has no unbuffered handle (its reads
// fall back to the view), for the dense qwen35 and MemT (below), or with STRATA_GLM_KEEP_MAP=1.
// Linux (DeepSeek V4 / V4.1 and Hy4): the same, then the shards' page cache goes (POSIX_FADV_DONTNEED).  The dense
// weights went to VRAM through the mapping and stayed there as mapped page cache, counted against the engine's memory
// beside the pinned RAM tier that fast_setup allocates next: V4.1 UD-IQ2_XXS at an 89 GB tier on a 123 GB host peaked at
// 30.5 GB of page cache kept, 18.7 released, and with another 12 GB taken the memory pressure (PSI some, avg10) peaked
// at 21-29% kept, 0-4% released (systemd-oomd acts at 50%; it stopped three V4.1 132G server loads at 89 on 11-26).  Every later read takes the shard's fd (O_DIRECT, else a buffered pread).  Kept where
// a model still reads its mapping after the load (the dense qwen35's FFN, MemT's memory rows, ERNIE, GLM), where a
// shard has no fd, and with STRATA_GLM_PREFILL_DENSE_TIER on (its rows come back from the mapping, not a 6.6 GB copy).
void strata::core::Glm5Model::pack_release_views() {
    const char* km = getenv("STRATA_GLM_KEEP_MAP");
    if (km != nullptr && std::atoi(km) != 0) return;
#ifdef _WIN32
    // (#81: the models that read their mapping after the load keep it here too - the dense qwen35's deferred FFN and
    // head, which q35d_place copies from the mapping in fast_setup, and MemT's memory rows; the views went before and
    // q35d_place read unmapped memory: an access violation at the start, STRATA_Q35D_RAM=0 - FFN uploaded at the load -
    // the only way round it)
    if (q35d_ != nullptr || g_.memt) return;
    for (const Shard& s : pack_shards_)
        if (s.base != nullptr && s.h_direct == nullptr) return;
#else
    if (!((g_.dsv4() && !g_.ernie) || g_.is_hy4()) || g_.memt || dt_mode() != 0) {
        // nemochonk keeps its views, but token_embd goes to the heap all the same (BF16 rows, n_vocab x 6144 bytes):
        // a prompt's rows read through the mapping were page faults on the pack's drive - the page cache does not keep
        // a table no one has read, and loses it again under the load's own reads - 1.5-1.6 s of an 8K and of a 32K
        // prompt alike (USB NVMe, the GPU idle).  STRATA_NC_EMB_HEAP=0: the mapping
        static const bool nc_heap = [] { const char* v = getenv("STRATA_NC_EMB_HEAP"); return v == nullptr || std::atoi(v) != 0; }();
        if (g_.nc && nc_heap && pack_emb_src_ != nullptr && pack_emb_copy_.empty())
            for (const Shard& s : pack_shards_)
                if (s.base != nullptr && pack_emb_src_ >= s.base && pack_emb_src_ < s.base + s.size) {
                    size_t bytes = pack_emb_bytes_ > 0 ? pack_emb_bytes_
                                                       : (size_t) g_.n_vocab * strata::qt::row_size((strata::qt::Type) pack_emb_type_, g_.n_embd);
                    bytes = std::min(bytes, (size_t) (s.base + s.size - pack_emb_src_));
                    pack_emb_copy_.assign(pack_emb_src_, pack_emb_src_ + bytes);
                    pack_emb_src_ = pack_emb_copy_.data();
                    break;
                }
        return;
    }
    for (const Shard& s : pack_shards_)
        if (s.base != nullptr && s.fd < 0) return;
#endif
    for (const Shard& s : pack_shards_)
        if (pack_emb_src_ != nullptr && pack_emb_src_ >= s.base && pack_emb_src_ < s.base + s.size) {
            // (the tensor's own bytes: Hy4's rows are hy_dim wide, not n_embd - n_vocab x n_embd cut its table short)
            size_t bytes = pack_emb_bytes_ > 0 ? pack_emb_bytes_
                                               : (size_t) g_.n_vocab * strata::qt::row_size((strata::qt::Type) pack_emb_type_, g_.n_embd);
            bytes = std::min(bytes, (size_t) (s.base + s.size - pack_emb_src_));
            pack_emb_copy_.assign(pack_emb_src_, pack_emb_src_ + bytes);
            pack_emb_src_ = pack_emb_copy_.data();
            break;
        }
    uint64_t released = 0;
    for (Shard& s : pack_shards_)
        if (s.base != nullptr) {
#ifdef _WIN32
            UnmapViewOfFile(s.base);
#else
            munmap(s.base, (size_t) s.size);
            posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            s.base = nullptr;
            released += s.size;
        }
    if (released > 0)
        fprintf(stderr, "pack: the shards' mappings released after the load (%.1f GB of files; STRATA_GLM_KEEP_MAP=1 "
                        "keeps them)\n", (double) released / 1e9);
}

bool strata::core::Glm5Model::load_pack(const std::string& pack_dir, int64_t max_ctx, std::string& err, int dev,
                                        int l0, int l1) {
    dev_ = dev;
    pack_dir_ = pack_dir;
    cudaSetDevice(dev_);
    // 1. the shard names come from native_experts.txt's header; the shards sit NEXT TO the pack
    std::vector<std::string> shard_names;
    if (!pack_shard_names(pack_dir, shard_names, err)) return false;
    const std::string dir2 = pack_dir + "/..";   // the shards live beside the pack directory
    strata::GgufFile gguf(dir2 + "/" + shard_names[0]);
    if (!Glm5Geometry::from_gguf(gguf, g_, err)) return false;
    max_ctx_ = max_ctx;
    l0_ = l0;
    l1_ = l1 > 0 ? l1 : g_.n_layers;
    if (l0_ < 0 || l1_ > g_.n_layers || l1_ <= l0_) {
        err = "pack: bad layer range [" + std::to_string(l0_) + ", " + std::to_string(l1_) + ")";
        return false;
    }
    // the layer split: this instance carries only ITS layers' rows (token_embd lives on the first
    // half, the head's tensors on the last); every per-layer array stays indexed by the ABSOLUTE
    // layer id, so all offsets and kernels are unchanged
    const auto row_in_range = [&](const std::string& n) {
        if (n.rfind("blk.", 0) == 0) {
            const int il = std::atoi(n.c_str() + 4);
            return il >= l0_ && il < l1_;
        }
        if (n == "token_embd.weight") {
            // (qwen4exp's MTP draft layer sits on the last part and reads its next token's embedding there too)
            const char* q4m = getenv("STRATA_Q4X_MTP");
            return l0_ == 0 || (g_.q4x && l1_ == g_.n_layers && q4m != nullptr && q4m[0] != '\0' &&
                                !strata::core::env_on("STRATA_GLM_NO_MTP"));
        }
        if (n == "output.weight" || n == "output_norm.weight") return l1_ == g_.n_layers;
        return true;
    };

    // 2. mmap the shards AND keep their GGUF directories alive: unsloth's shard 1 carries only
    //    metadata - the tensor directories live in shards 2/3, so lookups must scan them all
    std::vector<std::unique_ptr<strata::GgufFile>> gfs;
    for (const auto& n : shard_names) {
        gfs.emplace_back(new strata::GgufFile(dir2 + "/" + n));
        Shard s;
        if (!pack_shard_mmap(dir2 + "/" + n, s, gfs.back()->data_start(), err)) return false;
        pack_shards_.push_back(s);
    }
    const auto find_tensor = [&](const std::string& name) -> const strata::TensorInfo* {
        for (const auto& gf : gfs) {
            const strata::TensorInfo* t = gf->find(name);
            if (t) return t;
        }
        return nullptr;
    };
    const auto find_shard_of = [&](const std::string& name) -> int {
        for (size_t i = 0; i < gfs.size(); ++i)
            if (gfs[i]->find(name)) return (int) i;
        return -1;
    };
    const auto shard_by_name = [&](const std::string& n) -> int {
        for (size_t i = 0; i < shard_names.size(); ++i)
            if (shard_names[i] == n) return (int) i;
        return -1;
    };
    if (g_.q4x) {   // the PLE table stays in its shard (28.8 GB, read row by row: q4x_ple_*); STRATA_Q4X_PLE_GGUF moves it
        const char* pg = getenv("STRATA_Q4X_PLE_GGUF");
        const int si = find_shard_of("per_layer_token_embd.weight");
        ple_gguf_ = pg != nullptr && pg[0] ? std::string(pg) : si >= 0 ? dir2 + "/" + shard_names[(size_t) si] : std::string();
        if ((pg == nullptr || !pg[0]) && si < 0) {   // (tools/iq_pack.py's ple_table.txt: the table's own GGUF, pack-relative)
            std::ifstream pt(pack_dir + "/ple_table.txt");
            std::string rel;
            if (pt && std::getline(pt, rel) && !rel.empty()) ple_gguf_ = rel[0] == '/' ? rel : pack_dir + "/" + rel;
        }
    }

    // 3. native_experts.txt: per MoE layer, the expert types and blob offsets
    pack_layers_.assign((size_t) g_.n_layers, NativeLayer{});
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        while (std::getline(ne, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int layer = -1, gu = -1, ut = -1, dty = -1;
            std::string guf;   // "T", or "G,U": a layer whose gate and up differ in type (unsloth's UD-IQ1_S)
            uint64_t off = 0, blob = 0, go = 0, uo = 0, dof = 0;
            ss >> layer >> guf >> dty >> off >> blob >> go >> uo >> dof;
            std::vector<std::string> names;
            std::string w;
            while (ss >> w) names.push_back(w);
            if (layer < 0 || layer >= g_.n_layers) continue;
            if (!strata::kernels::cpu::parse_gu_field(guf, gu, ut)) {
                err = "pack: native_experts row " + std::to_string(layer) + " has a malformed gate/up type " + guf;
                return false;
            }
            NativeLayer nl;
            nl.layer = layer;
            if (!strata::kernels::cpu::native_fmt(gu, ut, dty, g_.exp_dim(), g_.n_ff_exp, nl.fmt, err, g_.nc)) return false;
            // nemochonk: the experts are up / down only (ReLU^2, no gate) - the row's gate role IS ffn_up_exps (gate_off
            // = up_off) and the blob [up | down] has no second gate/up part
            if (g_.nc) {
                if (go != uo) {
                    err = "pack: native_experts row " + std::to_string(layer) + ": a nemochonk row has gate_off = up_off";
                    return false;
                }
                strata::kernels::cpu::native_fmt_no_up(nl.fmt);
            }
            (void) blob;
            nl.gate_off = go;
            nl.up_off = uo;
            nl.down_off = dof;
            if (names.empty()) {   // v3: a row without a shard lies in shard 1 (the --gguf file)
                nl.gate_shard = nl.up_shard = nl.down_shard = 0;
            } else if (names.size() == 1) {
                const int si = shard_by_name(names[0]);
                if (si < 0) {
                    err = "pack: unknown shard " + names[0];
                    return false;
                }
                nl.gate_shard = nl.up_shard = nl.down_shard = si;
            } else if (names.size() == 3) {   // v4 straddle row
                nl.gate_shard = names[0].empty() ? 0 : shard_by_name(names[0]);
                nl.up_shard = names[1].empty() ? 0 : shard_by_name(names[1]);
                nl.down_shard = names[2].empty() ? 0 : shard_by_name(names[2]);
                if (nl.gate_shard < 0 || nl.up_shard < 0 || nl.down_shard < 0) {
                    err = "pack: unknown shard name in native_experts row " + std::to_string(layer);
                    return false;
                }
            } else {
                err = "pack: native_experts row " + std::to_string(layer) + " has " +
                      std::to_string(names.size()) + " shard fields";
                return false;
            }
            // fail-closed: every row offset must match the shard directories exactly.  (The
            // v4 packer once computed down_off with the gate role's data_start; the 7616-byte
            // drift dequanted layer 25's experts into NaN - silent at load, fatal at run.)
            const char* role_tn[3] = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"};
            if (g_.nc) {   // (the gate role's rows are ffn_up_exps; no up role)
                role_tn[0] = "ffn_up_exps.weight";
                role_tn[1] = nullptr;
            }
            const int role_sh[3] = {nl.gate_shard, nl.up_shard, nl.down_shard};
            const uint64_t role_of[3] = {nl.gate_off, nl.up_off, nl.down_off};
            const int role_ty[3] = {gu, ut, dty};   // (ut == gu unless the layer is mixed)
            // a fused gate_up tensor (Inkling 2's ffn_gate_up_exps: an expert's gate rows then its up rows): the row's
            // gate offset is the tensor's, its up offset the gate rows' bytes past it, both with the fused stride
            {
                const std::string fn = "blk." + std::to_string(layer) + ".ffn_gate_up_exps.weight";
                const strata::TensorInfo* tf = gfs[(size_t) nl.gate_shard]->find(fn);
                if (tf != nullptr && gfs[(size_t) nl.gate_shard]->find("blk." + std::to_string(layer) + ".ffn_gate_exps.weight") == nullptr) {
                    const uint64_t gb = (uint64_t) nl.fmt.gu_row * (uint64_t) g_.n_ff_exp;
                    if ((int) tf->type != gu || gu != ut || nl.up_shard != nl.gate_shard ||
                        (uint64_t) gfs[(size_t) nl.gate_shard]->data_start() + tf->offset != nl.gate_off ||
                        nl.up_off != nl.gate_off + gb) {
                        err = "pack: native_experts row " + std::to_string(layer) + " disagrees with " + fn;
                        return false;
                    }
                    nl.gu_stride = 2 * gb;
                    role_tn[0] = role_tn[1] = nullptr;
                }
            }
            for (int ri = 0; ri < 3; ++ri) {
                if (role_tn[ri] == nullptr) continue;   // (the fused gate_up: checked above)
                const std::string rn = "blk." + std::to_string(layer) + "." + role_tn[ri];
                const strata::TensorInfo* ti = gfs[(size_t) role_sh[ri]]->find(rn);
                if (ti == nullptr || (int) ti->type != role_ty[ri] ||
                    (uint64_t) gfs[(size_t) role_sh[ri]]->data_start() + ti->offset != role_of[ri]) {
                    err = "pack: native_experts row " + std::to_string(layer) +
                          " disagrees with the shard directory (" + rn + "; row " +
                          std::to_string(role_of[ri]) + " type " + std::to_string(role_ty[ri]) + " vs " +
                          (ti ? "dir " + std::to_string((uint64_t) gfs[(size_t) role_sh[ri]]->data_start() +
                                                          ti->offset) + " type " + std::to_string((int) ti->type)
                              : "NOT FOUND") + ")";
                    return false;
                }
            }
            pack_layers_[(size_t) layer] = std::move(nl);
        }
    }

    // 3b. an EXL3 pack (tools/exl3_pack.py's exl3.txt): the model's safetensors join the shards after the GGUF; each
    //     routed expert is nine pieces in them (gate, up, down x trellis, suh, svh), assembled into the usual
    //     [gate | up | down] blob as it is read; the matrices are index rows of kind x, uploaded below
    namespace x3 = strata::kernels::exl3;
    Exl3Table xt;
    {
        std::string xe;
        if (exl3_table(pack_dir, xt, xe, g_.n_expert)) {
            exl3_ = true;
            exl3_shard0_ = (int) pack_shards_.size();
            for (const auto& fn : xt.files) {
                Shard s;
                if (!pack_shard_mmap(dir2 + "/" + fn, s, 0, err)) return false;
                pack_shards_.push_back(s);
            }
            for (auto& kv : xt.layers) {
                const int il = kv.first;
                const Exl3Table::Layer& X = kv.second;
                if (il < 0 || il >= g_.n_layers) continue;
                if (X.k[0] != g_.n_embd || X.n[0] != g_.n_ff_exp || X.k[2] != g_.n_ff_exp || X.n[2] != g_.n_embd) {
                    err = "pack: exl3.txt layer " + std::to_string(il) + "'s expert shapes disagree with the geometry";
                    return false;
                }
                NativeLayer nl;
                nl.layer = il;
                nl.fmt.gu_type = nl.fmt.up_type = nl.fmt.d_type = x3::kTypeEXL3;
                nl.x_cb = X.cb;
                for (int r = 0; r < 3; ++r) {
                    nl.x_K[r] = X.K[r];
                    nl.x_k[r] = X.k[r];
                    nl.x_n[r] = X.n[r];
                }
                nl.x_off = X.off;
                nl.x_shard.resize(X.file.size());
                for (size_t i = 0; i < X.file.size(); ++i) {
                    nl.x_shard[i] = exl3_shard0_ + X.file[i];
                    const int r = (int) (i % 9) / 3, j = (int) (i % 3);
                    if (X.off[i] + nl.x_piece(r, j) > pack_shards_[(size_t) nl.x_shard[i]].size) {
                        err = "pack: exl3.txt layer " + std::to_string(il) + " expert " + std::to_string(i / 9) +
                              " lies past the end of " + xt.files[(size_t) X.file[i]];
                        return false;
                    }
                }
                pack_layers_[(size_t) il] = std::move(nl);
            }
            std::fprintf(stderr, "glm pack: CUDA%d EXL3: %zu safetensors, %zu matrices, %zu expert layers\n", dev_,
                         xt.files.size(), xt.mats.size(), xt.layers.size());
        } else if (!xe.empty()) {
            err = "pack: " + xe;
            return false;
        }
    }

    // 3c. a FITQ 2.0 pack (tools/fitq_pack.py): pack/fitq.txt carries the dense matrices' descriptors and their
    //     payload offsets in the model's safetensors.  The dense weights are uploaded below; sign masks stay in one
    //     device arena and are shared by name (KDA q/k/v/f/g and FFN gate/up reuse their input rotation's mask).
    FitqTable fqt;
    int fitq_shard0 = -1;
    {
        std::string fe;
        if (FitqTable::read(pack_dir, fqt, fe)) {
            if (!fe.empty()) {
                err = "pack: " + fe;
                return false;
            }
            fitq_dense_ = true;
            fitq_mats_.clear();
            fitq_signs_.clear();
            fitq_signs_host_.clear();
            if (fitq_signs_arena_ != nullptr) {
                cudaFree(fitq_signs_arena_);
                fitq_signs_arena_ = nullptr;
            }
            fitq_shard0 = (int) pack_shards_.size();
            for (size_t i = 0; i < fqt.files.size(); ++i) {
                Shard s;
                if (!pack_shard_mmap(dir2 + "/" + fqt.files[i], s, 0, err)) return false;
                pack_shards_.push_back(s);
            }
            uint64_t sign_total = 0;
            for (const auto& kv : fqt.signs) sign_total += ((kv.second.bytes + 255u) & ~(uint64_t) 255u);
            if (sign_total > 0 && cudaMalloc(&fitq_signs_arena_, (size_t) sign_total) != cudaSuccess) {
                err = std::string("pack: FITQ sign masks: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            uint64_t sat = 0;
            for (const auto& kv : fqt.signs) {
                const auto& sg = kv.second;
                const auto& sh = pack_shards_[(size_t) (fitq_shard0 + sg.file)];
                if (sg.off > sh.size || sg.bytes > sh.size - sg.off) {
                    err = "pack: FITQ sign " + sg.name + " lies past the end of " + fqt.files[(size_t) sg.file];
                    return false;
                }
                uint8_t* dst = (uint8_t*) fitq_signs_arena_ + sat;
                if (cudaMemcpy(dst, sh.base + sg.off, (size_t) sg.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = std::string("pack: FITQ sign upload: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                fitq_signs_[kv.first] = (const uint32_t*) dst;
                fitq_signs_host_[kv.first].assign(sh.base + sg.off, sh.base + sg.off + sg.bytes);
                sat += ((sg.bytes + 255u) & ~(uint64_t) 255u);
            }
            int n_layers = 0, n_experts = 0;
            uint64_t blob_sum = 0;
            for (const auto& kv : fqt.layers) {
                const int il = kv.first;
                const FitqTable::Layer& X = kv.second;
                if (il < 0 || il >= (int) pack_layers_.size()) continue;
                if (g_.n_expert <= 0 || X.n_expert != g_.n_expert || X.n_gu != g_.n_ff_exp || X.k_gu != g_.n_embd ||
                    X.n_dn != g_.n_embd || X.k_dn != g_.n_ff_exp) {
                    err = "pack: fitq.txt layer " + std::to_string(il) + "'s expert shapes disagree with the geometry";
                    return false;
                }
                const auto lay = strata::kernels::fitq::make_expert_layout(
                    X.n_gu, X.k_gu, X.gu_code, (float) X.gu_unit, X.n_dn, X.k_dn, X.dn_code, (float) X.dn_unit,
                    X.rot_in, X.rot_out);
                if (lay.blob_bytes == 0 || lay.part_bytes[0] != lay.part_bytes[1] ||
                    lay.part_off[2] != lay.part_bytes[0] + lay.part_bytes[1] ||
                    lay.part_off[1] != lay.part_bytes[0]) {
                    err = "pack: fitq.txt layer " + std::to_string(il) + " has a non-uniform expert blob layout";
                    return false;
                }
                if (X.rot_in > 1 && (fitq_signs_.count(X.gu_sign_in) == 0 || fitq_signs_.count(X.dn_sign_in) == 0)) {
                    err = "pack: fitq.txt layer " + std::to_string(il) + "'s input rotation sign masks are missing";
                    return false;
                }
                NativeLayer nl;
                nl.layer = il;
                nl.fitq = true;
                nl.fq_lay = lay;
                nl.fq_gu_sign = X.gu_sign_in;
                nl.fq_dn_sign = X.dn_sign_in;
                const size_t n_piece = (size_t) 9 * (size_t) X.n_expert;
                nl.fq_shard.resize(n_piece);
                nl.fq_off.resize(n_piece);
                for (int e = 0; e < X.n_expert; ++e) {
                    const FitqTable::Expert& Xe = X.experts[(size_t) e];
                    for (int r = 0; r < 3; ++r) {
                        for (int j = 0; j < 3; ++j) {
                            const int pi = r * 3 + j;
                            const int idx = e * 9 + pi;
                            const size_t psz = X.piece_bytes(pi);
                            const size_t lsz = j == 0 ? lay.w_bytes[r] : j == 1 ? lay.s_bytes[r] : lay.os_bytes[r];
                            if (psz != lsz) {
                                err = "pack: fitq.txt layer " + std::to_string(il) + " expert " + std::to_string(e) +
                                      " piece " + std::to_string(pi) + " has the wrong size";
                                return false;
                            }
                            const int f = Xe.file[pi];
                            const uint64_t off = Xe.off[pi];
                            if (f < 0 || f >= (int) fqt.files.size()) {
                                err = "pack: fitq.txt layer " + std::to_string(il) + " expert " + std::to_string(e) +
                                      " names an unknown file";
                                return false;
                            }
                            const auto& sh = pack_shards_[(size_t) (fitq_shard0 + f)];
                            if (off > sh.size || psz > sh.size - off) {
                                err = "pack: fitq.txt layer " + std::to_string(il) + " expert " + std::to_string(e) +
                                      " piece " + std::to_string(idx) + " lies past the end of " + fqt.files[(size_t) f];
                                return false;
                            }
                            nl.fq_shard[idx] = fitq_shard0 + f;
                            nl.fq_off[idx] = off;
                        }
                    }
                }
                pack_layers_[(size_t) il] = std::move(nl);
                ++n_layers;
                n_experts += X.n_expert;
                blob_sum += (uint64_t) lay.blob_bytes * (uint64_t) X.n_expert;
            }
            if (n_layers > 0)
                std::fprintf(stderr, "glm pack: CUDA%d FITQ experts: %d layers, %d experts, %.2f MB a blob (%.2f GB)\n",
                             dev_, n_layers, n_experts,
                             n_experts > 0 ? (double) blob_sum / (double) n_experts / 1048576.0 : 0.0,
                             (double) blob_sum / 1073741824.0);
        } else if (!fe.empty()) {
            err = "pack: " + fe;
            return false;
        }
    }

    // 4. the dense tensors: dequantize everything into the F32 device arena.  F32 rows come
    //    straight out of dense.bin; every other kind (BF16 rows and the natively-served
    //    quantized rows) is resolved through the GGUF shards and dequantized by ggml's traits.
    struct Row {
        std::string name, kind;
        uint64_t offset = 0, bytes = 0, ne0 = 0, ne1 = 0;
    };
    std::vector<Row> rows;
    {
        std::ifstream ix(pack_dir + "/index.txt");
        std::string line;
        while (std::getline(ix, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            Row r;
            std::string f;
            std::string arena, bytes2;
            ss >> r.name >> f >> r.kind >> r.offset >> r.bytes >> arena >> bytes2 >> r.ne0 >> r.ne1;   // name served kind offset bytes ...
            row_kind_[r.name] = r.kind;
            rows.push_back(r);
        }
    }
    // a float row the pack WROTE (not a GGUF tensor as stored): ernie5_5's router halves and its F32 kv_b joined from
    // k_b / v_b (tools/iq_pack.py ernie5_rewrite).  Its TensorInfo comes from the index row (ne0, ne1, the kind's type)
    // when no shard has the name, or the shard's tensor has another element count; every other pack's rows are GGUF
    // tensors of the same count (they failed here before otherwise), so they keep the shard's TensorInfo
    std::unordered_map<std::string, strata::TensorInfo> synth;
    for (const auto& r : rows) {
        if (r.kind != "2" && r.kind != "4" && r.kind != "5") continue;
        const uint64_t n = r.ne0 * std::max<uint64_t>(r.ne1, 1);
        const int es = r.kind == "2" ? 4 : 2;
        if (n == 0 || n * es != r.bytes) continue;
        const strata::TensorInfo* t = find_tensor(r.name);
        if (t != nullptr && t->elements() == n) continue;
        strata::TensorInfo ti;
        ti.name = r.name;
        ti.shape = r.ne1 > 0 ? std::vector<uint64_t>{r.ne0, r.ne1} : std::vector<uint64_t>{r.ne0};
        ti.type = r.kind == "2" ? 0u : r.kind == "4" ? 30u : 1u;
        synth[r.name] = ti;
    }
    const auto find_row_tensor = [&](const std::string& name) -> const strata::TensorInfo* {
        const auto it = synth.find(name);
        return it != synth.end() ? &it->second : find_tensor(name);
    };
    // dequant-at-load ONLY for the small tensors; everything the device MMVQ serves stays
    // quantized in VRAM (glm5-next's dense side is ~30B params - 129.8 GiB in F32, never fits)
    // token_embd stays QUANTIZED too (Q4_K, 0.36 GB instead of 2.54 GB F32): step() dequantizes
    // the one row it needs per token from the host mapping (pack_emb_*), and the 2.2 GB go to
    // the expert pool instead
    const auto dequant_at_load = [&](const std::string& name) {
        return row_kind_[name] != "0" || name == "attn_k_b.weight" || name == "attn_v_b.weight";
    };
    // the fast path keeps the pack's BIG BF16 rows as BF16 on the device (dense.bin stores them BF16,
    // so this is lossless; F32 expansion doubled their bytes and their read time) and does not upload
    // token_embd at all (the embedding row is dequantized on the host from the shard mapping)
    fast_mode_ = getenv("STRATA_GLM_SLOW") == nullptr;
    if (g_.ernie && !fast_mode_) {
        err = "pack: ERNIE-5.5 runs on the fast path only (unset STRATA_GLM_SLOW)";
        return false;
    }
    if (exl3_ && !fast_mode_) {
        err = "pack: an EXL3 model runs on the fast path only (unset STRATA_GLM_SLOW)";
        return false;
    }
    // gate and up of different types in a layer (unsloth's UD-IQ1_S Qwen3.8): the fast path's kernels take each role at
    // its own type; the slow path's grouped kernels and pool assume one
    if (!fast_mode_)
        for (const auto& nl : pack_layers_)
            if (nl.layer >= 0 && nl.fmt.mixed()) {
                err = "pack: layer " + std::to_string(nl.layer) + "'s gate and up differ in type; such a model runs on "
                      "the fast path only (unset STRATA_GLM_SLOW)";
                return false;
            }
    const auto keep16 = [&](const Row& r, const strata::TensorInfo* t) {
        return fast_mode_ && r.kind == "4" && t->elements() >= 65536;
    };
    const auto skip_upload = [&](const Row& r) { return fast_mode_ && r.name == "token_embd.weight"; };
    // the dense qwen35: the trunk's FFN weights stay in the mapping for q35d_place (VRAM as far as the budget goes, the
    // rest in RAM); role 0 / 1 / 2 = gate / up / down, -1 not one of them
    const bool q35d_on = q35d_defer_on();
    const auto q35d_role = [&](const std::string& n) -> int {
        if (!q35d_on || n.rfind("blk.", 0) != 0) return -1;
        const int il = std::atoi(n.c_str() + 4);
        // (natively served rows, and the BF16 ones of unsloth's BF16 file - the GGUF's bytes as they are, type 30)
        if (il < 0 || il >= g_.n_layers || (row_kind_[n] != "0" && row_kind_[n] != "4")) return -1;
        const std::string t = n.substr(n.find('.', 4) + 1);
        return t == "ffn_gate.weight" ? 0 : t == "ffn_up.weight" ? 1 : t == "ffn_down.weight" ? 2 : -1;
    };
    // ... and its head in an allocation of its own (q35d_place may keep only its first rows in VRAM)
    const auto q35d_head_row = [&](const std::string& n) {
        return q35d_on && n == "output.weight" && (row_kind_[n] == "0" || row_kind_[n] == "4");
    };
    const bool glm5_q8 = !g_.dsv4() && !g_.qwen35();   // (dense_q8_row: glm5 only)
    uint64_t bytes = 0;
    std::map<std::string, uint64_t> by_kind;   // STRATA_GLM_TIMING: the dense weights' VRAM by kind and storage
    const auto kind_of = [](const std::string& n) -> std::string {
        if (n == "output.weight") return "output head";
        if (n.find("_shexp") != std::string::npos) return "shared experts";
        if (n.find("ffn_gate_inp") != std::string::npos) return "routers";
        if (n.find("attn_k_b") != std::string::npos || n.find("attn_v_b") != std::string::npos) return "mla k_b/v_b";
        if (n.find("attn_q_a") != std::string::npos || n.find("attn_q_b") != std::string::npos ||
            n.find("attn_kv_a") != std::string::npos) return "mla q/kv";
        if (n.find("indexer") != std::string::npos || n.find("idx") != std::string::npos) return "dsa indexer";
        if (n.find("attn_q.") != std::string::npos || n.find("attn_k.") != std::string::npos ||
            n.find("attn_v.") != std::string::npos) return "kda q/k/v";
        if (n.find("attn_output") != std::string::npos) return "attn output";
        if (n.find("ssm_") != std::string::npos) return "kda small";
        if (n.find("hc_") != std::string::npos) return "mhc";
        if (n.find("ffn_") != std::string::npos) return "dense ffn";
        if (n.find("norm") != std::string::npos) return "norms";
        return "other";
    };
    for (const auto& r : rows) {
        if (!row_in_range(r.name)) continue;   // the other half's rows live on the other device
        if (r.kind == "x") {   // an EXL3 matrix (exl3.txt)
            const auto xm = xt.mats.find(r.name);
            if (xm == xt.mats.end()) {
                err = "pack: EXL3 row " + r.name + " is not in exl3.txt";
                return false;
            }
            bytes += xm->second.vram();
            by_kind[kind_of(r.name.substr(r.name.find('.', 4) + 1)) + " exl3"] += xm->second.vram();
            continue;
        }
        if (r.kind == "f") {   // a FITQ 2.0 dense projection (fitq.txt)
            const auto fm = fqt.mats.find(r.name);
            if (fm == fqt.mats.end()) {
                err = "pack: FITQ row " + r.name + " is not in fitq.txt";
                return false;
            }
            const FitqTable::Mat& m = fm->second;
            if (r.ne0 != (uint64_t) m.k || r.ne1 != (uint64_t) m.n) {
                err = "pack: FITQ row " + r.name + " shape disagrees with fitq.txt";
                return false;
            }
            uint64_t blob = ((m.w_bytes + 15u) & ~(uint64_t) 15u) + ((m.s_bytes + 15u) & ~(uint64_t) 15u);
            if (m.os_bytes > 0) blob += (m.os_bytes + 15u) & ~(uint64_t) 15u;
            blob = (std::max<uint64_t>(blob, 16u) + 255u) & ~(uint64_t) 255u;
            bytes += blob;
            by_kind[kind_of(r.name.substr(r.name.find('.', 4) + 1)) + " fitq"] += blob;
            continue;
        }
        const strata::TensorInfo* t = find_row_tensor(r.name);
        if (!t) {
            err = "pack: tensor " + r.name + " is in index.txt but in no shard";
            return false;
        }
        if (skip_upload(r) || q35d_role(r.name) >= 0 || q35d_head_row(r.name)) continue;
        std::string how;
        const uint64_t b = pack_row_vram(r.name, r.kind, t, fast_mode_, &how, glm5_q8);
        bytes += b;
        by_kind[kind_of(r.name.substr(r.name.find('.', 4) + 1)) + how] += b;
    }
    if (getenv("STRATA_GLM_TIMING") != nullptr) {
        std::vector<std::pair<uint64_t, std::string>> v;
        for (auto& kv : by_kind) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        std::string s;
        for (auto& e : v) s += " | " + e.second + " " + std::to_string((int) (e.first >> 20)) + " MB";
        std::fprintf(stderr, "glm pack: CUDA%d dense weights %.2f GB:%s\n", dev_, (double) bytes / 1073741824.0, s.c_str());
    }
    { cudaError_t e_ = cudaMalloc(&w_arena_, bytes); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
    w_arena_bytes_ = bytes;
    std::ifstream dense(pack_dir + "/dense.bin", std::ios::binary);
    if (!dense) {
        err = "pack: cannot open dense.bin";
        return false;
    }
    uint64_t at = 0;
    std::vector<float> host;
    std::vector<uint8_t> raw;
    // (the dense tier's record: each row's place in the arena and its bytes in the mapping, glm_model.hpp's DtRow)
    dt_rows_.clear();
    dt_exl3_ = false;
    const auto dt_note = [&](const std::string& name, uint64_t nbytes, int si, uint64_t src) {
        const int il = name.rfind("blk.", 0) == 0 ? std::atoi(name.c_str() + 4) : -1;
        dt_rows_.push_back(DtRow{il, at, nbytes, si, src});
    };
    for (const auto& r : rows) {
        if (!row_in_range(r.name)) continue;   // the other half's rows live on the other device
        if (r.kind == "x") {
            dt_exl3_ = true;
            // the trellis, suh and svh straight from the safetensors mapping, each 256-aligned in the arena
            const Exl3Table::Mat& m = xt.mats.at(r.name);
            const Shard& sh = pack_shards_[(size_t) (exl3_shard0_ + m.file)];
            const uint64_t nb[3] = {(uint64_t) m.k * m.n * m.K / 8, 2 * (uint64_t) m.k, 2 * (uint64_t) m.n};
            const uint64_t src[3] = {m.tr, m.suh, m.svh};
            uint8_t* dst[3] = {nullptr, nullptr, nullptr};
            for (int j = 0; j < 3; ++j) {
                if (src[j] + nb[j] > sh.size) {
                    err = "pack: EXL3 " + r.name + " lies past the end of " + xt.files[(size_t) m.file];
                    return false;
                }
                dst[j] = (uint8_t*) w_arena_ + at;
                { cudaError_t e_ = cudaMemcpy(dst[j], sh.base + src[j], (size_t) nb[j], cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
                at += (nb[j] + 255u) & ~(uint64_t) 255u;
            }
            x3::Mat M;
            M.trellis = (const uint32_t*) dst[0];
            M.suh = (const uint16_t*) dst[1];
            M.svh = (const uint16_t*) dst[2];
            M.k = m.k;
            M.n = m.n;
            M.K = m.K;
            M.cb = m.cb;
            if (!x3::supported(M)) {
                err = "pack: EXL3 " + r.name + " (k " + std::to_string(m.k) + " n " + std::to_string(m.n) + " K " +
                      std::to_string(m.K) + " cb " + std::to_string(m.cb) + ") is not covered by the kernels";
                return false;
            }
            const x3::Mat& slot = exl3_mats_[r.name] = M;
            ws_map_[r.name] = strata::core::WSlot{nullptr, x3::kTypeEXL3, &slot, m.k, m.n};
            // the fused KDA projection: q, k and v are its column thirds (tools/exl3_pack.py keeps llama.cpp's order)
            const std::string fused = "attn_qkv.weight";
            if (r.name.size() > fused.size() && r.name.compare(r.name.size() - fused.size(), fused.size(), fused) == 0) {
                const std::string P = r.name.substr(0, r.name.size() - fused.size());
                const int third = m.n / 3;
                const char* part[3] = {"attn_q.weight", "attn_k.weight", "attn_v.weight"};
                for (int i = 0; i < 3; ++i) {
                    const x3::Mat& v = exl3_mats_[P + part[i]] = x3::view(M, i * third, third);
                    ws_map_[P + part[i]] = strata::core::WSlot{nullptr, x3::kTypeEXL3, &v, m.k, third};
                }
            }
            continue;
        }
        if (r.kind == "f") {   // a FITQ 2.0 dense projection: upload w | s_row | out_signs into the arena
            const auto fm = fqt.mats.find(r.name);
            if (fm == fqt.mats.end()) {
                err = "pack: FITQ row " + r.name + " is not in fitq.txt";
                return false;
            }
            const FitqTable::Mat& m = fm->second;
            if (r.ne0 != (uint64_t) m.k || r.ne1 != (uint64_t) m.n) {
                err = "pack: FITQ row " + r.name + " shape disagrees with fitq.txt";
                return false;
            }
            const auto& sh = pack_shards_[(size_t) (fitq_shard0 + m.file)];
            if (m.w_off > sh.size || m.w_bytes > sh.size - m.w_off || m.s_off > sh.size || m.s_bytes > sh.size - m.s_off ||
                (m.os_bytes > 0 && (m.os_off > sh.size || m.os_bytes > sh.size - m.os_off))) {
                err = "pack: FITQ parts of " + r.name + " lie past the end of " + fqt.files[(size_t) m.file];
                return false;
            }
            const uint64_t wb16 = (m.w_bytes + 15u) & ~(uint64_t) 15u;
            const uint64_t sb16 = (m.s_bytes + 15u) & ~(uint64_t) 15u;
            uint64_t blob = wb16 + sb16;
            if (m.os_bytes > 0) blob += (m.os_bytes + 15u) & ~(uint64_t) 15u;
            blob = (std::max<uint64_t>(blob, 16u) + 255u) & ~(uint64_t) 255u;
            uint8_t* base = (uint8_t*) w_arena_ + at;
            uint8_t* wp = base;
            uint8_t* sp = base + wb16;
            uint8_t* op = base + wb16 + sb16;
            if (cudaMemcpy(wp, sh.base + m.w_off, (size_t) m.w_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(sp, sh.base + m.s_off, (size_t) m.s_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                (m.os_bytes > 0 && cudaMemcpy(op, sh.base + m.os_off, (size_t) m.os_bytes, cudaMemcpyHostToDevice) !=
                                       cudaSuccess)) {
                err = std::string("pack: FITQ upload of ") + r.name + ": " + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            const uint32_t* si = nullptr;
            if (m.rot_in > 1) {
                const auto it = fitq_signs_.find(m.sign_in);
                if (it == fitq_signs_.end()) {
                    err = "pack: FITQ sign_in " + m.sign_in + " for " + r.name + " was not uploaded";
                    return false;
                }
                si = it->second;
            }
            strata::kernels::fitq::DenseWeight dw;
            dw.w = wp;
            dw.s_row = (const float*) sp;
            dw.out_signs = m.os_bytes > 0 ? (const uint32_t*) op : nullptr;
            dw.sign_in = si;
            dw.unit = (float) m.unit;
            dw.code = m.code;
            dw.rot_in = m.rot_in;
            dw.rot_out = m.rot_out;
            dw.n = m.n;
            dw.k = m.k;
            auto& slot = fitq_mats_[r.name] = dw;
            ws_map_[r.name] = strata::core::WSlot{nullptr, strata::kernels::fitq::kTypeFITQ, &slot, m.k, m.n};
            dt_note(r.name, blob, -1, 0);
            at += blob;
            continue;
        }
        const strata::TensorInfo* t = find_row_tensor(r.name);
        if (const int role = q35d_role(r.name); role >= 0) {
            const int si = find_shard_of(r.name);
            const strata::TensorInfo* ti = si >= 0 ? gfs[(size_t) si]->find(r.name) : nullptr;
            if (ti == nullptr) {
                err = "pack: native tensor " + r.name + " not found in any shard";
                return false;
            }
            const size_t nbytes = strata::kernels::native_mmvq_weight_bytes(ti->type, (int) ti->shape[0], native_rows(ti));
            const uint8_t* src = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            // (q: the mapping until q35d_place puts it in VRAM or RAM - the prompt path's setup checks only the type)
            ws_map_[r.name] = strata::core::WSlot{nullptr, (int) ti->type, (const void*) src, (int64_t) ti->shape[0],
                                                  (int64_t) native_rows(ti)};
            q35d_defer(std::atoi(r.name.c_str() + 4), role, src, nbytes, (int) ti->type);
            continue;
        }
        if (q35d_head_row(r.name)) {
            const int si = find_shard_of(r.name);
            const strata::TensorInfo* ti = si >= 0 ? gfs[(size_t) si]->find(r.name) : nullptr;
            if (ti == nullptr) {
                err = "pack: native tensor " + r.name + " not found in any shard";
                return false;
            }
            const size_t nbytes = strata::kernels::native_mmvq_weight_bytes(ti->type, (int) ti->shape[0], native_rows(ti));
            const uint8_t* src = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            void* d = nullptr;
            { cudaError_t e_ = cudaMalloc(&d, nbytes); if (e_ != cudaSuccess) { err = std::string("pack: the head: ") + cudaGetErrorString(e_); return false; } }
            { cudaError_t e_ = cudaMemcpy(d, src, nbytes, cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
            ws_map_[r.name] = strata::core::WSlot{nullptr, (int) ti->type, (const void*) d, (int64_t) ti->shape[0],
                                                  (int64_t) native_rows(ti)};
            q35d_head_set(src, nbytes, (int) ti->type, d);
            continue;
        }
        if (skip_upload(r)) {
            const int si = find_shard_of(r.name);
            const strata::TensorInfo* ti = si >= 0 ? gfs[(size_t) si]->find(r.name) : nullptr;
            if (ti == nullptr) {
                err = "pack: token_embd not found in any shard";
                return false;
            }
            pack_emb_src_ = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            pack_emb_type_ = (int) ti->type;
            pack_emb_bytes_ = strata::qt::row_size((strata::qt::Type) ti->type, (int64_t) ti->shape[0]) * (size_t) (ti->elements() / ti->shape[0]);
            continue;
        }
        if (dense_q8_row(r.name, r.kind, t, fast_mode_, glm5_q8)) {
            // the GGUF's Q8_0 blocks, raw (STRATA_GLM_DENSE_Q8)
            const int si = find_shard_of(r.name);
            const strata::TensorInfo* ti = si >= 0 ? gfs[(size_t) si]->find(r.name) : nullptr;
            if (ti == nullptr || ti->type != 8 || ti->elements() != t->elements()) {
                err = "pack: Q8_0 row " + r.name + " not found in any shard";
                return false;
            }
            const size_t nbytes = (size_t) ti->elements() / 32 * 34;
            const uint8_t* src = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            { cudaError_t e_ = cudaMemcpy((uint8_t*) w_arena_ + at, src, nbytes, cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
            dt_note(r.name, nbytes, si, gfs[(size_t) si]->data_start() + ti->offset);
            w8_[r.name] = (const void*) ((uint8_t*) w_arena_ + at);
            at += (nbytes + 255u) & ~(uint64_t) 255u;
            continue;
        }
        if (keep16(r, t)) {
            if (r.bytes != (uint64_t) t->elements() * 2) {
                err = "pack: BF16 row " + r.name + " has " + std::to_string(r.bytes) + " bytes";
                return false;
            }
            raw.resize((size_t) r.bytes);
            dense.seekg((long long) r.offset);
            dense.read((char*) raw.data(), (long long) r.bytes);
            if (!dense) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
            { cudaError_t e_ = cudaMemcpy((uint8_t*) w_arena_ + at, raw.data(), (size_t) r.bytes, cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
            dt_note(r.name, r.bytes, -1, 0);
            w16_[r.name] = (const uint16_t*) ((uint8_t*) w_arena_ + at);
            // deepseek4: a projection the GEMVs serve (the compressors', the indexer's q_b) that the GGUF stored as F16
            // comes as a BF16 row (iq_pack.py --compat-bf16) and runs on the BF16 GEMV
            // hy4: a projection a GGUF keeps in BF16 (the llama.cpp-fork conversions) runs on the BF16 GEMV too
            // hy_v3: the BF16 shared expert, dense lead FFN and (Q8_0 file) attn_k / attn_v too
            // nemochonk: every projection of the BF16-MXFP4 file (the head's output.weight too)
            if (g_.dsv4() || g_.is_hy4() || g_.hyv3 || g_.nc || (g_.arch == 0 && t->shape.size() == 2))
                ws_map_[r.name] = strata::core::WSlot{nullptr, strata::kernels::glmf::kTypeBF16, (const void*) ((uint8_t*) w_arena_ + at),
                                                      (int64_t) t->shape[0], (int64_t) (t->shape.size() > 1 ? t->shape[1] : 1)};
            at += (r.bytes + 255u) & ~(uint64_t) 255u;
            continue;
        }
        if (t->type == 26) {   // I32: deepseek4's hash-routing table, raw
            const int si = find_shard_of(r.name);
            const strata::TensorInfo* ti = si >= 0 ? gfs[(size_t) si]->find(r.name) : nullptr;
            if (ti == nullptr) {
                err = "pack: I32 tensor " + r.name + " not found in any shard";
                return false;
            }
            const size_t nbytes = (size_t) ti->elements() * 4;
            const uint8_t* src = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            { cudaError_t e_ = cudaMemcpy((uint8_t*) w_arena_ + at, src, nbytes, cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
            dt_note(r.name, nbytes, si, gfs[(size_t) si]->data_start() + ti->offset);
            wi32_[r.name] = (const int*) ((uint8_t*) w_arena_ + at);
            at += (nbytes + 255u) & ~(uint64_t) 255u;
            continue;
        }
        if (fast_mode_ && memt_host_row(r.name, r.kind)) {   // (MemT-1.0-Flash: in the mapping, memt4_take uploads)
            const int si = find_shard_of(r.name);
            const strata::TensorInfo* ti = si >= 0 ? gfs[(size_t) si]->find(r.name) : nullptr;
            if (ti == nullptr) {
                err = "pack: native tensor " + r.name + " not found in any shard";
                return false;
            }
            const uint8_t* src = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            ws_map_[r.name] = strata::core::WSlot{nullptr, (int) ti->type, (const void*) src, (int64_t) ti->shape[0],
                                                  (int64_t) native_rows(ti)};
            continue;
        }
        if (!dequant_at_load(r.name)) {
            // quantized rows: upload the raw GGUF bytes and serve them by device MMVQ
            const int si = find_shard_of(r.name);
            if (si < 0) {
                err = "pack: native tensor " + r.name + " not found in any shard";
                return false;
            }
            const strata::TensorInfo* ti = gfs[(size_t) si]->find(r.name);
            const size_t nbytes = strata::kernels::native_mmvq_weight_bytes(ti->type, (int) ti->shape[0], native_rows(ti));
            const uint8_t* src = pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() + ti->offset;
            { cudaError_t e_ = cudaMemcpy((uint8_t*) w_arena_ + at, src, nbytes, cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
            dt_note(r.name, nbytes, si, gfs[(size_t) si]->data_start() + ti->offset);
            ws_map_[r.name] = strata::core::WSlot{nullptr, (int) ti->type, (const void*) ((uint8_t*) w_arena_ + at),
                                    (int64_t) ti->shape[0], (int64_t) native_rows(ti)};
            if (r.name == "token_embd.weight") {
                pack_emb_src_ = src;
                pack_emb_type_ = (int) ti->type;
                pack_emb_bytes_ = strata::qt::row_size((strata::qt::Type) ti->type, (int64_t) ti->shape[0]) * (size_t) (ti->elements() / ti->shape[0]);
            }
            at += (nbytes + 255u) & ~(uint64_t) 255u;
            continue;
        }
        const uint64_t n_f32 = (uint64_t) t->elements();
        host.resize((size_t) n_f32);
        if (r.kind == "0") {
            // natively served but dequantized at load (the embedding and the 3-D absorbed
            // projections, which the runner indexes by row)
            const int si = find_shard_of(r.name);
            if (si < 0) {
                err = "pack: native tensor " + r.name + " not found in any shard";
                return false;
            }
            const strata::TensorInfo* ti = gfs[(size_t) si]->find(r.name);
            if (!ti) {
                err = "pack: tensor " + r.name + " missing from shard " + std::to_string(si);
                return false;
            }
            if (ti->elements() != t->elements()) {
                err = "pack: element count mismatch for " + r.name + " (dir " +
                      std::to_string(t->elements()) + " vs shard " + std::to_string(ti->elements()) + ")";
                return false;
            }
            if (!pack_dequant_tensor(*ti, pack_shards_[(size_t) si].base + gfs[(size_t) si]->data_start() +
                                               ti->offset, host, err)) {
                return false;
            }
        } else if (r.kind == "4") {
            // BF16 rows in dense.bin: expand in place (bf16 bits << 16 = f32 bits)
            raw.resize((size_t) r.bytes);
            dense.seekg((long long) r.offset);
            dense.read((char*) raw.data(), (long long) r.bytes);
            if (!dense) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
            const uint16_t* src = (const uint16_t*) raw.data();
            uint32_t* dst = (uint32_t*) host.data();
            for (size_t i = 0; i < (size_t) n_f32; ++i) dst[i] = (uint32_t) src[i] << 16;
        } else if (r.kind == "2") {
            dense.seekg((long long) r.offset);
            dense.read((char*) host.data(), (long long) r.bytes);
            if (!dense) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
        } else if (r.kind == "5") {
            // F16 rows in dense.bin (a GGUF that stores them F16): widened to F32
            raw.resize((size_t) r.bytes);
            dense.seekg((long long) r.offset);
            dense.read((char*) raw.data(), (long long) r.bytes);
            if (!dense || r.bytes != n_f32 * 2) {
                err = "pack: short read on dense.bin for " + r.name;
                return false;
            }
            strata::qt::traits(strata::qt::F16)->to_float(raw.data(), host.data(), (int64_t) n_f32);
        } else {
            err = "pack: unsupported dense kind '" + r.kind + "' for " + r.name;
            return false;
        }
        { cudaError_t e_ = cudaMemcpy((uint8_t*) w_arena_ + at, host.data(), (size_t) n_f32 * 4,
                            cudaMemcpyHostToDevice); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
        dt_note(r.name, n_f32 * 4, -1, 0);
        w_[r.name] = (const float*) ((uint8_t*) w_arena_ + at);
        ws_map_[r.name] = strata::core::WSlot{(const float*) ((uint8_t*) w_arena_ + at), 0, nullptr, 0, 0};
        at += (n_f32 * 4 + 255u) & ~(uint64_t) 255u;
    }

    if (fitq_dense_) {
        int fq4 = 0, plain8 = 0, other = 0, exact = 0;
        for (const auto& r : rows) {
            if (!row_in_range(r.name)) continue;
            if (r.kind == "f") {
                const auto fm = fqt.mats.find(r.name);
                if (fm == fqt.mats.end()) continue;
                if (fm->second.code == 10) ++fq4;
                else if (fm->second.code == 15) ++plain8;
                else ++other;
            } else if (r.kind == "0" || r.kind == "2" || r.kind == "4" || r.kind == "5") {
                ++exact;
            }
        }
        if (other > 0)
            std::fprintf(stderr, "fitq2 dense: %d projections (fq4=%d, plain8=%d, exact=%d, other=%d)\n",
                         fq4 + plain8 + other, fq4, plain8, exact, other);
        else
            std::fprintf(stderr, "fitq2 dense: %d projections (fq4=%d, plain8=%d, exact=%d)\n",
                         fq4 + plain8, fq4, plain8, exact);
    }
    // 4a. llama.cpp's merged tensors (its converters since PR #33626, from an unquantized checkpoint): one [a | b]
    //     tensor where the file used to hold two - hc_{attn,ffn}_down_inject, and on the delta-net layers
    //     attn_qkv_gate and ssm_beta_alpha.  Each becomes two views of its bytes (a's rows, then b's) under the pair's
    //     names, so every reader below binds them as before (Qwen4, and newly converted qwen35 / qwen35moe files)
    if (g_.qwen35()) {
        const int64_t E = g_.n_embd, HE = (int64_t) g_.hc * E;
        struct Merge { const char* merged; const char* a; const char* b; int64_t n_in, n_a, n_b; bool hc; };
        const Merge merges[4] = {
            {"attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight", E, g_.ssm_conv_dim(), g_.ssm_inner, false},
            {"ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight", E, g_.ssm_v_heads, g_.ssm_v_heads, false},
            {"hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight", HE, g_.hc_lr, g_.hc, true},
            {"hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight", HE, g_.hc_lr, g_.hc, true},
        };
        int n_split = 0;
        for (int il = l0_; il < l1_; ++il) {
            const std::string P = "blk." + std::to_string(il) + ".";
            for (const Merge& m : merges) {
                if ((m.hc && !g_.q4x) || m.n_a <= 0 || m.n_b <= 0) continue;
                const std::string n = P + m.merged, na = P + m.a, nb = P + m.b;
                const auto f = w_.find(n);
                const auto h = w16_.find(n);
                const auto q = ws_map_.find(n);
                if (f == w_.end() && h == w16_.end() && q == ws_map_.end()) continue;
                if (ws_map_.count(na) != 0 || ws_map_.count(nb) != 0 || w_.count(na) != 0 || w16_.count(na) != 0) {
                    err = "pack: " + n + " and " + na + " / " + nb + " are both in the file";
                    return false;
                }
                if (f != w_.end()) {   // F32 rows (dense.bin, widened at load)
                    w_[na] = f->second;
                    w_[nb] = f->second + m.n_a * m.n_in;
                    ws_map_[na] = strata::core::WSlot{w_[na], 0, nullptr, 0, 0};
                    ws_map_[nb] = strata::core::WSlot{w_[nb], 0, nullptr, 0, 0};
                } else if (h != w16_.end()) {   // BF16 rows (the pack's BF16 arena)
                    w16_[na] = h->second;
                    w16_[nb] = h->second + m.n_a * m.n_in;
                } else {   // served natively: the GGUF's quantized rows
                    const strata::core::WSlot& w = q->second;
                    const size_t rb = strata::qt::row_size(w.type, m.n_in);
                    if (w.q == nullptr || w.n_in != m.n_in || (w.n_out != 0 && w.n_out != m.n_a + m.n_b) || rb == 0) {
                        err = "pack: " + n + " (type " + std::to_string(w.type) + ", " + std::to_string(w.n_in) + " x " +
                              std::to_string(w.n_out) + ") is not " + std::to_string(m.n_in) + " x " +
                              std::to_string(m.n_a + m.n_b);
                        return false;
                    }
                    ws_map_[na] = strata::core::WSlot{nullptr, w.type, w.q, m.n_in, m.n_a};
                    ws_map_[nb] = strata::core::WSlot{nullptr, w.type, (const uint8_t*) w.q + rb * (size_t) m.n_a, m.n_in,
                                                      m.n_b};
                }
                ++n_split;
            }
        }
        if (n_split > 0 && l0_ == 0)
            std::fprintf(stderr, "glm pack: %d merged tensors (llama.cpp's [a | b] layout) read as their two parts\n",
                         n_split);
    }

    // 4b. the NextN (MTP) block on the LAST half of the fast path: its own weights from the shards (the pack never
    //     carried blk.<n_layers>.*), its experts through the tiers like any MoE layer
    lt_ = l1_;
    // (only the tail of a split uses it - the pipelined speculative decode; one device would carry its weights and
    // expert slots for nothing until a batched verify exists; STRATA_GLM_MTP=1 loads it anyway)
    // STRATA_GLM_MTP_GGUF=<a GGUF holding blk.<n_layers>.* of the same model>: the draft block from that file - for a
    // quant published without one (the block reads the trunk's hidden state and the embedding, so any quant's block
    // fits), or a more precise block than the model's own: load_mtp looks there first.
    bool mtp_extra = false;
    const char* mtp_gguf = getenv("STRATA_GLM_MTP_GGUF");
    // ling (STRATA_LING_MTP, opt-in): the NextN block from tools/nextn_pack.py's file (the pack keeps the trunk only;
    // its Q4_0 experts are not served, the tool writes them as Q5_0 - the same values): STRATA_LING_MTP=1 reads
    // <pack>/nextn.gguf, another value names the file
    std::string ling_mtp;
    if (g_.ling) {
        const char* lm = getenv("STRATA_LING_MTP");
        if (lm != nullptr && lm[0] != '\0' && std::strcmp(lm, "0") != 0) {
            ling_mtp = std::strcmp(lm, "1") == 0 ? pack_dir_ + "/nextn.gguf" : std::string(lm);
            if (mtp_gguf == nullptr || mtp_gguf[0] == '\0') mtp_gguf = ling_mtp.c_str();
        } else {
            mtp_gguf = nullptr;   // (ling without STRATA_LING_MTP: no drafter)
        }
    }
    if (fast_mode_ && l1_ == g_.n_layers && mtp_gguf != nullptr && mtp_gguf[0] != '\0') {
        const bool own = find_tensor("blk." + std::to_string(g_.n_layers) + ".nextn.eh_proj.weight") != nullptr;
        auto extra = std::make_unique<strata::GgufFile>(mtp_gguf);
        if (extra->find("blk." + std::to_string(g_.n_layers) + ".nextn.eh_proj.weight") == nullptr) {
            err = std::string("STRATA_GLM_MTP_GGUF: ") + mtp_gguf + " has no blk." + std::to_string(g_.n_layers) +
                  " draft block";
            return false;
        }
        Shard s;
        if (!pack_shard_mmap(mtp_gguf, s, extra->data_start(), err)) return false;
        mtp_src_ = (int) gfs.size();
        gfs.push_back(std::move(extra));   // after the model's own shards: only the draft block is looked up in it
        pack_shards_.push_back(s);
        mtp_extra = true;
        if (g_.nc && g_.nextn == 0) {
            // nemochonk without its own block (block_count = the trunk's): the slot from_gguf_nemochonk gives a file
            // with one - an MQA layer with the trunk's latent MoE - checked on the other file's tensors
            const std::string B = "blk." + std::to_string(g_.n_layers) + ".";
            const strata::GgufFile& x = *gfs.back();
            const strata::TensorInfo* tk = x.find(B + "attn_k.weight");
            const strata::TensorInfo* tu = x.find(B + "ffn_up_exps.weight");
            const strata::TensorInfo* td = x.find(B + "ffn_down_exps.weight");
            const strata::TensorInfo* te = x.find(B + "nextn.eh_proj.weight");
            // (NemoChonk-Flash's MXFP4 block writes every shape with 4 dimensions, 1s at the end)
            const auto dims = [](const strata::TensorInfo* t) {
                size_t n = t->shape.size();
                while (n > 1 && t->shape[n - 1] == 1) --n;
                return n;
            };
            const bool fits = tk != nullptr && tu != nullptr && td != nullptr && dims(tu) == 3 && dims(te) == 2 &&
                              (int64_t) tu->shape[0] == g_.exp_dim() && (int64_t) tu->shape[1] == g_.n_ff_exp &&
                              (int64_t) tu->shape[2] == g_.n_expert && (int64_t) te->shape[0] == 2 * g_.n_embd &&
                              (int64_t) te->shape[1] == g_.n_embd;
            if (!fits) {
                err = std::string("STRATA_GLM_MTP_GGUF: ") + mtp_gguf + ": its draft block is not this model's (eh_proj / "
                      "the experts' sizes)";
                return false;
            }
            g_.nextn = 1;
            if ((int) g_.nc_ffn.size() == g_.n_layers) g_.nc_ffn.push_back(2);
        }
        std::fprintf(stderr, "glm mtp: CUDA%d the draft block from %s%s\n", dev_, mtp_gguf,
                     own ? " (instead of the model's own)" : "");
    }
    // (the pipelined speculative decode is a two-part one: a longer split leaves the block unloaded)
    // (qwen35moe on a split: no reader - its drafts verify in the one-part window and decode_spec is glm5's - #55)
    const bool q35_split = g_.qwen35() && !g_.q4x && n_parts_ > 1;
    // (MemT: no draft block - the verify windows have no memory read)
    // (nemochonk: the block is opt-in, STRATA_NC_MTP=1; one part)
    const bool nc_off = g_.nc && (!nc_mtp_env() || l0_ != 0);
    if (fast_mode_ && l1_ == g_.n_layers && (g_.nextn > 0 || mtp_extra) && !strata::core::env_on("STRATA_GLM_NO_MTP") && !q35_split &&
        !g_.memt && !nc_off &&
        (l0_ > 0 || g_.qwen35() || strata::core::env_on("STRATA_GLM_MTP") || (g_.arch == 0 && l0_ == 0 && glm_window_nextn_env()))) {
        // (glm5-next on one part with STRATA_GLM_WINDOW=1: the block drafts for the verify window, dsv4_verify.cu)   // any split: the speculative decode runs on 2+ parts; qwen35moe: its drafter
        if (!load_mtp(gfs, err)) return false;
        if (mtp_il_ >= 0) lt_ = l1_ + 1;
    }

    // 5. the router bias, host-side: the prefetch ranks the next-best experts per layer, and the
    //    ranking needs sigmoid(logits) + this per-layer bias (device-side it stays as it was)
    host_probs_b_.assign((size_t) g_.n_layers * g_.n_expert, 0.0f);
    for (int il = l0_; il < l1_; ++il) {
        const auto it = w_.find("blk." + std::to_string(il) + ".exp_probs_b.bias");
        if (it != w_.end())
            cudaMemcpy(host_probs_b_.data() + (size_t) il * g_.n_expert, it->second,
                       (size_t) g_.n_expert * sizeof(float), cudaMemcpyDeviceToHost);
    }

    // 6. the state and scratch arenas (identical to load()), then the CPU MoE buffers
    const int64_t hc_dim = (int64_t) g_.hc * (g_.is_hy4() ? g_.hy_dim : g_.n_embd);   // (hy4: the residual's width)
    const int64_t max_pools = max_ctx / g_.idx_kpool;
    int64_t floats = 2 * hc_dim;
    // the fast path keeps the DSA latent cache in FP16 (half the bytes: at 128k context ~0.8 GB more for experts on
    // each card, and the prompt attention reads half as much); the reference path (STRATA_GLM_SLOW) keeps F32
    lat_q8_ = fast_mode_ && g_.kv_lora % 32 == 0 && getenv("STRATA_GLM_KV_INT8") != nullptr &&
              std::atoi(getenv("STRATA_GLM_KV_INT8")) != 0;
    // (INT8: lat8_rec_bytes per position, a multiple of 16 bytes at kv_lora 512)
    const int64_t lat_floats = lat_q8_      ? (int64_t) strata::kernels::glmf::lat8_rec_bytes(g_.kv_lora) / 4 * max_ctx
                               : fast_mode_ ? (int64_t) g_.kv_lora * max_ctx / 2
                                            : (int64_t) g_.kv_lora * max_ctx;
    if (lat_q8_) std::fprintf(stderr, "glm pack: CUDA%d latent cache INT8 (%d bytes a position and layer)\n", dev_,
                              strata::kernels::glmf::lat8_rec_bytes(g_.kv_lora));
    // (one entry past the trunk: the NextN block's DSA caches, when this half carries it)
    kda_S_.assign((size_t) g_.n_layers + 1, 0);
    kda_conv_.assign((size_t) g_.n_layers + 1, 0);
    dsa_lat_.assign((size_t) g_.n_layers + 1, 0);
    dsa_ik_.assign((size_t) g_.n_layers + 1, 0);
    dsa_ig_.assign((size_t) g_.n_layers + 1, 0);
    dsa_pool_.assign((size_t) g_.n_layers + 1, 0);
    // the indexer key / gate caches: a ring on the fast path (the prompt path's largest sub-batch + 64 positions; see
    // ik_ring_), the whole context on the reference path (whose kernels index them by position)
    ik_ring_ = fast_mode_ ? (int) std::min<int64_t>(max_ctx, 8192 + 64) : (int) max_ctx;
    if (mtp_il_ >= 0) {
        dsa_lat_[(size_t) mtp_il_] = floats;
        floats += lat_floats;
        dsa_ik_[(size_t) mtp_il_] = floats;
        floats += (int64_t) g_.idx_key * ik_ring_;
        dsa_ig_[(size_t) mtp_il_] = floats;
        floats += (int64_t) g_.idx_key * ik_ring_;
        dsa_pool_[(size_t) mtp_il_] = floats;
        floats += (int64_t) g_.idx_key * max_pools;
    }
    for (int il = 0; il < g_.n_layers; ++il) {
        if (il < l0_ || il >= l1_) continue;   // the other half's caches stay on the other device
        if (g_.dsv4() || g_.qwen35() || g_.is_hy4()) continue;   // their caches: dsv4_alloc / qwen35_alloc / hy4_setup
        if (g_.is_recr(il)) {
            kda_S_[(size_t) il] = floats;
            floats += (int64_t) g_.d_inner() * g_.kda_head_dim;
            kda_conv_[(size_t) il] = floats;
            floats += (int64_t) 3 * g_.d_inner() * (g_.d_conv - 1);
        } else {
            dsa_lat_[(size_t) il] = floats;
            floats += lat_floats;
            dsa_ik_[(size_t) il] = floats;
            floats += (int64_t) g_.idx_key * ik_ring_;
            dsa_ig_[(size_t) il] = floats;
            floats += (int64_t) g_.idx_key * ik_ring_;
            dsa_pool_[(size_t) il] = floats;
            floats += (int64_t) g_.idx_key * max_pools;
        }
    }
    state_bytes_ = (uint64_t) floats * sizeof(float);
    { cudaError_t e_ = cudaMalloc(&state_, state_bytes_); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }

    const int64_t ff_max = std::max<long long>({g_.n_ff_dense, (int64_t) g_.n_ff_exp * g_.n_shared});
    int64_t s = 0;
    auto take = [&](int64_t n) {
        const int64_t at2 = s;
        s += n;
        return at2;
    };
    sc_mixed = take(g_.n_embd);
    sc_emb = take(g_.n_embd);
    sc_x = take(g_.n_embd);
    sc_pre = take(g_.hc);
    sc_post = take(g_.hc);
    sc_comb = take((int64_t) g_.hc * g_.hc);
    sc_inv = take(1);
    sc_proj = take(g_.d_inner());
    sc_conv[0] = take(g_.d_inner());
    sc_conv[1] = take(g_.d_inner());
    sc_conv[2] = take(g_.d_inner());
    sc_g = take(g_.d_inner());
    sc_g1 = take(g_.d_inner());
    sc_beta = take(g_.n_head);
    sc_tmp = take(std::max<long long>({g_.kda_head_dim, g_.q_lora, g_.idx_key, (int64_t) g_.n_expert}));
    sc_scan = take(g_.d_inner());
    sc_g2 = take(g_.d_inner());
    sc_gated = take(g_.d_inner());
    sc_qr = take(g_.q_lora);
    sc_kv = take(g_.kv_lora);
    sc_q = take((int64_t) g_.n_head * g_.qk_nope);
    sc_qabs = take((int64_t) g_.kv_lora * g_.n_head);
    sc_iq = take((int64_t) g_.idx_heads * g_.idx_key);
    sc_iw = take(g_.idx_heads);
    sc_score = take(max_pools);
    sc_cells = take(g_.n_sel_max());
    sc_attn = take((int64_t) g_.v_head * g_.n_head);
    sc_gate = take(ff_max);
    sc_up = take(ff_max);
    sc_h = take(ff_max);
    sc_dn = take(g_.n_embd);
    sc_moe = take(g_.n_embd);
    sc_sh = take(g_.n_embd);
    sc_ffn = take(g_.n_embd);
    sc_mixer = take(g_.n_embd);
    sc_head = take(g_.n_embd);
    sc_logits = take(g_.n_vocab);
    sc_ids = take(g_.n_exp_used);
    sc_rw = take(g_.n_exp_used);
    sc_bytes_ = (uint64_t) s * sizeof(float);
    { cudaError_t e_ = cudaMalloc(&sc_, sc_bytes_); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }
    { cudaError_t e_ = cudaMalloc(&d_pos_, sizeof(int)); if (e_ != cudaSuccess) { err = std::string("pack: ") + cudaGetErrorString(e_); return false; } }

    // STRATA_GLM_TIMING=1: the phase events (step() records them; ~10 us/token)
    if (getenv("STRATA_GLM_TIMING")) {
        cudaEvent_t a = nullptr, b = nullptr, c = nullptr, d = nullptr;
        if (cudaEventCreate(&a) == cudaSuccess && cudaEventCreate(&b) == cudaSuccess &&
            cudaEventCreate(&c) == cudaSuccess && cudaEventCreate(&d) == cudaSuccess) {
            tev_a_ = a; tev_b_ = b; tev_c_ = c; tev_d_ = d;
            timing_ = true;
        }
    }

    // 6. the device expert pool (M2b): uniform slots sized for the largest per-layer blob, filled
    //    on miss straight from the mmap'd shards, LRU residency.  The grouped kernels read a
    //    host-mapped plan (UVA), so a token needs no plan copies.  STRATA_GLM_CPU_EXPERTS forces
    //    the CPU native path (fallback + A/B).
    dev_experts_ = !fast_mode_ && getenv("STRATA_GLM_CPU_EXPERTS") == nullptr && g_.n_exp_used <= 8;
    if (dev_experts_) {
        size_t gu_row_max = 0, d_row_max = 0;
        for (const auto& nl : pack_layers_) {
            if (nl.layer < 0) continue;
            gu_row_max = std::max(gu_row_max, nl.fmt.gu_row);
            d_row_max = std::max(d_row_max, nl.fmt.d_row);
        }
        slot_bytes_ = 2 * gu_row_max * (size_t) g_.n_ff_exp + d_row_max * (size_t) g_.n_embd;
        // SIZE CLASSES: one class per distinct (gu_row, d_row).  Uniform slots at the largest blob
        // pad ~20% of the arena (8.78 MB max vs 7.03 MB average on this pack); per-class sub-arenas
        // sized by layer-count-weighted demand recover it (~+25% slots).
        std::map<std::pair<size_t, size_t>, int> class_ids;
        layer_class_.assign((size_t) g_.n_layers, -1);
        std::vector<size_t> c_stride, c_weight;
        std::vector<int> c_layers;
        for (const auto& nl : pack_layers_) {
            if (nl.layer < 0) continue;
            const auto key = std::make_pair(nl.fmt.gu_row, nl.fmt.d_row);
            auto it = class_ids.find(key);
            if (it == class_ids.end()) {
                it = class_ids.emplace(key, (int) c_stride.size()).first;
                c_stride.push_back(2 * nl.fmt.gu_row * (size_t) g_.n_ff_exp + nl.fmt.d_row * (size_t) g_.n_embd);
                c_weight.push_back(0);
                c_layers.push_back(0);
            }
            layer_class_[(size_t) nl.layer] = it->second;
            c_weight[(size_t) it->second] += 1;
            c_layers[(size_t) it->second] += 1;
        }
        pool_nclasses_ = (int) c_stride.size();
        double weight_sum = 0;   // the byte demand: layers x stride, summed over the classes
        for (size_t c = 0; c < c_weight.size(); ++c) weight_sum += (double) c_weight[c] * (double) c_stride[c];
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        // context growth + the driver's share; STRATA_GLM_RESERVE_MB (--vram-reserve-mib) as on the fast path
        const size_t reserve = (size_t) strata::core::env_num("STRATA_GLM_RESERVE_MB", 1536.0, 0.0, 1048576.0) << 20;
        const size_t pool_avail = free_b > reserve ? free_b - reserve : 0;
        // STRATA_GLM_POOL_SLOTS0=n caps the pool at n largest-class-equivalent slots (debug/tuning)
        size_t pool_bytes_cap = pool_avail;
        if (const char* ps = getenv("STRATA_GLM_POOL_SLOTS0"))
            pool_bytes_cap = std::min<size_t>(pool_avail, (size_t) std::atoi(ps) * slot_bytes_);
        // per-class bytes proportional to that class's byte demand
        size_t off = 0;
        int64_t base = 0;
        int64_t slots_total = 0;
        for (int c = 0; c < pool_nclasses_; ++c) {
            class_stride_[c] = c_stride[(size_t) c];
            const size_t bytes_c = c_weight[(size_t) c] ? (size_t) ((double) pool_bytes_cap *
                                                ((double) c_weight[(size_t) c] * (double) c_stride[(size_t) c]) /
                                                weight_sum) : 0;
            class_slots_[c] = std::min<int64_t>((int64_t) (bytes_c / class_stride_[c]),
                                                (int64_t) c_layers[(size_t) c] * g_.n_expert);
            class_off_[c] = off;
            class_base_[c] = base;
            off += (size_t) class_slots_[c] * class_stride_[c];
            base += class_slots_[c];
            slots_total += class_slots_[c];
        }
        pool_bytes_ = off;
        dev_experts_ = slots_total >= g_.n_exp_used;
    }
    if (dev_experts_) {
        cudaError_t e_ = cudaMalloc(&pool_, pool_bytes_);
        if (e_ != cudaSuccess) { pool_ = nullptr; pool_bytes_ = 0; dev_experts_ = false; }
    }
    if (dev_experts_) {
        pool_slot_of_.assign((size_t) g_.n_layers * g_.n_expert, -1);
        pool_key_of_.assign((size_t) std::accumulate(class_slots_, class_slots_ + 8, (int64_t) 0), -1);
        pool_tick_.assign(pool_key_of_.size(), 0);
        pool_count_.assign(pool_key_of_.size(), 0);
        if (cudaHostAlloc(&plan_host_, sizeof(DevPlan), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &plan_dev_, plan_host_, 0) != cudaSuccess ||
            cudaMalloc(&dev_xq_, (size_t) g_.n_embd / 32 * 36) != cudaSuccess ||
            cudaMalloc(&dev_scratch_, strata::kernels::native_expert_scratch_bytes(g_.n_exp_used, g_.n_ff_exp)) !=
                cudaSuccess ||
            cudaMalloc(&dev_hit_out_, (size_t) g_.n_exp_used * (size_t) g_.n_embd * sizeof(float)) != cudaSuccess) {
            err = "pack: the device expert pool could not allocate its scratch";
            return false;
        }
        // pinned staging ring (STRATA_GLM_BOUNCE=1): a pageable-src H2D copy whose destination
        // lives on a PEER device deadlocked the driver here (D-state in os_acquire_mutex) - and
        // pinned staging is faster than the driver's pageable bounce even for local slots.  24
        // slots drain every layer.
        constexpr int kBounceSlots = 24;
        if (getenv("STRATA_GLM_BOUNCE") &&
            cudaHostAlloc(&bounce_, (size_t) kBounceSlots * slot_bytes_, cudaHostAllocDefault) != cudaSuccess) {
            err = "pack: the device expert pool could not allocate its pinned staging ring";
            return false;
        }
        // the staging pool: one pinned buffer + one worker per possible miss (n_exp_used <= 8)
        stage_on_ = getenv("STRATA_GLM_NO_STAGE") == nullptr;
        if (stage_on_) {
            stage_bufs_.assign((size_t) g_.n_exp_used, nullptr);
            for (auto& b : stage_bufs_) {
                if (cudaHostAlloc(&b, slot_bytes_, cudaHostAllocDefault) != cudaSuccess) {
                    stage_on_ = false;
                    break;
                }
            }
        }
        if (stage_on_) {
            for (size_t i = 0; i < stage_bufs_.size(); ++i)
                stage_workers_.emplace_back([this] { stage_worker(); });
        }
    }
    // the sampler's output buffer lives on THIS half's device (sample_token switches devices for it)
    if (cudaMalloc(&d_tok_, sizeof(int)) != cudaSuccess) {
        err = "pack: sampler buffer";
        return false;
    }

    host_x_.resize((size_t) g_.n_embd);
    host_moe_.resize((size_t) g_.n_embd);
    host_ff_.resize((size_t) g_.n_ff_exp);
    host_dn_.resize((size_t) g_.n_embd);
    host_act_.resize(strata::kernels::cpu::kNativeActBytes);
    host_hq_.resize(strata::kernels::cpu::kNativeHBytes);
    pack_ = true;
    loaded_ = true;
    if (fast_mode_) pack_release_views();   // before fast_setup: its RAM tier sees the embedding's heap copy
    if (fast_mode_ && !fast_setup(err)) return false;
    reset();
    return true;
}

// ---------------------------------------------------------------- the NextN (MTP) block
// blk.<n_layers>.* is the draft block a speculative decode proposes the token after next with: a DSA + MoE layer
// without hyper-connections, read through eh_proj from [enorm(embedding of the next token), hnorm(final hidden
// state)].  The pack never carried it, so its tensors come straight from the shards: the quantized projections stay
// quantized, the small rows the trunk's kernels expect as BF16 (indexer, router, absorbed k/v) are widened at load,
// and its routed experts join the expert tiers as one more MoE layer (pack_layers_[n_layers]).
bool strata::core::Glm5Model::load_mtp(const std::vector<std::unique_ptr<strata::GgufFile>>& gfs, std::string& err) {
    const int il = g_.n_layers;
    const std::string P = "blk." + std::to_string(il) + ".";
    const auto find = [&](const std::string& n, int& si) -> const strata::TensorInfo* {
        if (mtp_src_ >= 0 && n.compare(0, P.size(), P) == 0)   // the block from STRATA_GLM_MTP_GGUF wins
            if (const strata::TensorInfo* t = gfs[(size_t) mtp_src_]->find(n)) {
                si = mtp_src_;
                return t;
            }
        for (size_t i = 0; i < gfs.size(); ++i)
            if (const strata::TensorInfo* t = gfs[i]->find(n)) {
                si = (int) i;
                return t;
            }
        si = -1;
        return nullptr;
    };
    int si = -1;
    // an EXL3 pack: the block's quantized projections and routed experts are in exl3.txt (its floats in the GGUF)
    Exl3Table xt;
    if (exl3_) {
        std::string xe;
        if (!exl3_table(pack_dir_, xt, xe, g_.n_expert)) {
            err = "mtp: " + (xe.empty() ? std::string("exl3.txt is gone") : xe);
            return false;
        }
        if (xt.mats.count(P + "nextn.eh_proj.weight") == 0 && find(P + "nextn.eh_proj.weight", si) == nullptr)
            return true;   // packed without the draft block
    } else if (find(P + "nextn.eh_proj.weight", si) == nullptr) {
        return true;   // a GGUF without the draft block
    }
    const auto x3 = [&](const std::string& n) { return exl3_ && xt.mats.count(n) != 0; };
    if (g_.nc) {
        // nemochonk's MTP block: an MQA layer (its DSA indexer), the latent MoE and eh_proj - every matrix as the file
        // stores it (BF16 rows, a type the GEMVs serve, or F32), the norms / router / biases as F32 (nc_bind reads
        // them under the trunk's names); the routed experts up / down only, through the tiers like a trunk layer's
        static const char* const mats[] = {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                           "indexer.attn_k.weight", "indexer.attn_q_b.weight", "indexer.proj.weight",
                                           "ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_up_shexp.weight",
                                           "ffn_down_shexp.weight", "nextn.eh_proj.weight"};
        static const char* const rows[] = {"attn_norm.weight", "ffn_norm.weight", "ffn_pre_exp_norm.weight",
                                           "ffn_routed_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias",
                                           "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.q_norm.weight",
                                           "indexer.q_norm.bias", "nextn.enorm.weight", "nextn.hnorm.weight",
                                           "nextn.shared_head_norm.weight"};
        const auto raw_bytes = [](const strata::TensorInfo* t) -> uint64_t {
            if (t->type == strata::kernels::glmf::kTypeBF16) return (uint64_t) t->elements() * 2;
            if (t->type == 0 || t->type == 1) return (uint64_t) t->elements() * 4;   // (F16: widened)
            return strata::kernels::native_mmvq_weight_bytes(t->type, (int) t->shape[0], native_rows(t));
        };
        uint64_t nb_all = 0;
        for (const char* n : mats) {
            const strata::TensorInfo* t = find(P + n, si);
            if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
            if (t->type != strata::kernels::glmf::kTypeBF16 && t->type > 1 && !strata::kernels::glmf::mv_supported((int) t->type)) {
                std::fprintf(stderr, "nemochonk mtp: CUDA%d %s%s is %s, which the GEMVs do not serve - no drafts\n", dev_,
                             P.c_str(), n, strata::qt::type_name((strata::qt::Type) t->type));
                return true;
            }
            nb_all += (raw_bytes(t) + 255u) & ~(uint64_t) 255u;
        }
        for (const char* n : rows) {
            const strata::TensorInfo* t = find(P + n, si);
            if (t == nullptr && std::strcmp(n, "ffn_pre_exp_norm.weight") == 0) continue;   // (Flash's block has none)
            if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
            nb_all += ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
        }
        int su = -1, sd = -1;
        const strata::TensorInfo* tu = find(P + "ffn_up_exps.weight", su);
        const strata::TensorInfo* td = find(P + "ffn_down_exps.weight", sd);
        if (tu == nullptr || td == nullptr) { err = "mtp: the draft block's routed experts are missing"; return false; }
        if (!strata::kernels::glmf::moe_supported((int) tu->type) || !strata::kernels::glmf::moe_supported((int) td->type)) {
            std::fprintf(stderr, "nemochonk mtp: CUDA%d the block's experts are %s / %s, which the expert kernels do not "
                                 "serve - no drafts\n", dev_, strata::qt::type_name((strata::qt::Type) tu->type),
                         strata::qt::type_name((strata::qt::Type) td->type));
            return true;
        }
        NativeLayer nl;
        nl.layer = il;
        if (!strata::kernels::cpu::native_fmt((int) tu->type, (int) tu->type, (int) td->type, g_.exp_dim(), g_.n_ff_exp,
                                              nl.fmt, err, true)) return false;
        strata::kernels::cpu::native_fmt_no_up(nl.fmt);
        nl.gate_shard = nl.up_shard = su;
        nl.down_shard = sd;
        nl.gate_off = nl.up_off = gfs[(size_t) su]->data_start() + tu->offset;
        nl.down_off = gfs[(size_t) sd]->data_start() + td->offset;
        if (cudaMalloc(&mtp_arena_, nb_all) != cudaSuccess) {
            cudaGetLastError();
            mtp_arena_ = nullptr;
            err = "mtp: the draft block's weights (" + std::to_string(nb_all >> 20) + " MB) did not allocate";
            return false;
        }
        uint64_t at = 0;
        uint8_t* base = (uint8_t*) mtp_arena_;
        std::vector<float> host;
        const auto src_of = [&](const strata::TensorInfo* t, int s) {
            return pack_shards_[(size_t) s].base + gfs[(size_t) s]->data_start() + t->offset;
        };
        const auto f32_up = [&](const std::string& name, const strata::TensorInfo* t, int s) -> bool {
            if (t->type == 0) {
                host.resize((size_t) t->elements());
                std::memcpy(host.data(), src_of(t, s), (size_t) t->elements() * 4);
            } else if (!pack_dequant_tensor(*t, src_of(t, s), host, err)) {
                return false;
            }
            if (cudaMemcpy(base + at, host.data(), host.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "mtp: upload"; return false; }
            w_[name] = (const float*) (base + at);
            ws_map_[name] = strata::core::WSlot{(const float*) (base + at), 0, nullptr, 0, 0};
            at += ((uint64_t) host.size() * 4 + 255u) & ~(uint64_t) 255u;
            return true;
        };
        for (const char* n : mats) {
            const strata::TensorInfo* t = find(P + n, si);
            if (t->type == 0 || t->type == 1) {
                if (!f32_up(P + n, t, si)) return false;
                continue;
            }
            const uint64_t nb = raw_bytes(t);
            if (cudaMemcpy(base + at, src_of(t, si), nb, cudaMemcpyHostToDevice) != cudaSuccess) { err = "mtp: upload"; return false; }
            if (t->type == strata::kernels::glmf::kTypeBF16) w16_[P + n] = (const uint16_t*) (base + at);
            ws_map_[P + n] = strata::core::WSlot{nullptr, (int) t->type, (const void*) (base + at), (int64_t) t->shape[0],
                                                 (int64_t) native_rows(t)};
            at += (nb + 255u) & ~(uint64_t) 255u;
        }
        for (const char* n : rows) {
            const strata::TensorInfo* t = find(P + n, si);
            if (t == nullptr) continue;   // (Flash's ffn_pre_exp_norm)
            if (!f32_up(P + n, t, si)) return false;
        }
        if (pack_layers_.size() < (size_t) il + 1) pack_layers_.resize((size_t) il + 1);
        pack_layers_[(size_t) il] = nl;
        if (pack_emb_src_ == nullptr) {
            int se = -1;
            const strata::TensorInfo* te = find("token_embd.weight", se);
            if (te == nullptr) { err = "mtp: token_embd not found"; return false; }
            pack_emb_src_ = src_of(te, se);
            pack_emb_type_ = (int) te->type;
        }
        mtp_il_ = il;
        std::fprintf(stderr, "nemochonk mtp: CUDA%d the MTP block (blk.%d) loaded: %.0f MB dense, experts %s/%s\n", dev_,
                     il, (double) nb_all / 1048576.0, strata::qt::type_name((strata::qt::Type) tu->type),
                     strata::qt::type_name((strata::qt::Type) td->type));
        return true;
    }
    const int mkind = g_.ling ? 3 : g_.q35_dense() ? 2 : g_.qwen35() ? 1 : 0;
    std::vector<const char*> raw_names, b16_names, f32_names;
    mtp_names(mkind, raw_names, b16_names, f32_names);
    uint64_t bytes = 0;
    if (exl3_) {
        for (const char* n : raw_names) {
            if (x3(P + n)) {
                bytes += xt.mats.at(P + n).vram();
                continue;
            }
            // (a matrix the checkpoint kept as floats - exlr8's FP8 ones: Q8_0 in the GGUF, served natively)
            const strata::TensorInfo* t = find(P + n, si);
            if (t == nullptr) { err = "mtp: " + P + n + " is neither in exl3.txt nor in the GGUF"; return false; }
            bytes += (strata::kernels::native_mmvq_weight_bytes(t->type, (int) t->shape[0], native_rows(t)) + 255u) &
                     ~(uint64_t) 255u;
        }
        for (const char* n : b16_names) {
            if (x3(P + n)) { bytes += xt.mats.at(P + n).vram(); continue; }
            const strata::TensorInfo* t = find(P + n, si);
            if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
            bytes += ((uint64_t) t->elements() * 2 + 255u) & ~(uint64_t) 255u;
        }
        for (const char* n : f32_names) {
            const strata::TensorInfo* t = find(P + n, si);
            if (t == nullptr) { err = "mtp: " + P + n + " missing"; return false; }
            bytes += ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
        }
    } else if (!mtp_dense_vram([&](const std::string& n) { return find(n, si); }, il, mkind, bytes, err)) {
        return false;
    }
    if (cudaMalloc(&mtp_arena_, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "mtp: the draft block's weights (" + std::to_string(bytes >> 20) + " MB) did not allocate";
        return false;
    }
    uint64_t at = 0;
    uint8_t* base = (uint8_t*) mtp_arena_;
    std::vector<float> host;
    const auto src_of = [&](const strata::TensorInfo* t, int s) {
        return pack_shards_[(size_t) s].base + gfs[(size_t) s]->data_start() + t->offset;
    };
    const auto to_host = [&](const strata::TensorInfo* t, int s) -> bool {
        if (t->type == 0) {   // F32
            host.resize((size_t) t->elements());
            std::memcpy(host.data(), src_of(t, s), (size_t) t->elements() * 4);
            return true;
        }
        return pack_dequant_tensor(*t, src_of(t, s), host, err);
    };
    // an EXL3 matrix: its trellis, suh and svh from the safetensors, each 256-aligned (as load_pack's)
    const auto up_x3 = [&](const std::string& n) -> bool {
        const Exl3Table::Mat& m = xt.mats.at(n);
        const Shard& sh = pack_shards_[(size_t) (exl3_shard0_ + m.file)];
        const uint64_t nb[3] = {(uint64_t) m.k * m.n * m.K / 8, 2 * (uint64_t) m.k, 2 * (uint64_t) m.n};
        const uint64_t src[3] = {m.tr, m.suh, m.svh};
        uint8_t* dst[3] = {nullptr, nullptr, nullptr};
        for (int j = 0; j < 3; ++j) {
            if (src[j] + nb[j] > sh.size) { err = "mtp: EXL3 " + n + " lies past the end of its file"; return false; }
            dst[j] = base + at;
            if (cudaMemcpy(dst[j], sh.base + src[j], (size_t) nb[j], cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "mtp: upload";
                return false;
            }
            at += (nb[j] + 255u) & ~(uint64_t) 255u;
        }
        strata::kernels::exl3::Mat M;
        M.trellis = (const uint32_t*) dst[0];
        M.suh = (const uint16_t*) dst[1];
        M.svh = (const uint16_t*) dst[2];
        M.k = m.k;
        M.n = m.n;
        M.K = m.K;
        M.cb = m.cb;
        if (!strata::kernels::exl3::supported(M)) { err = "mtp: EXL3 " + n + " is not covered by the kernels"; return false; }
        const strata::kernels::exl3::Mat& slot = exl3_mats_[n] = M;
        ws_map_[n] = strata::core::WSlot{nullptr, strata::kernels::exl3::kTypeEXL3, &slot, m.k, m.n};
        return true;
    };
    for (const char* n : raw_names) {
        if (x3(P + n)) {
            if (!up_x3(P + n)) return false;
            continue;
        }
        const strata::TensorInfo* t = find(P + n, si);
        const size_t nb = strata::kernels::native_mmvq_weight_bytes(t->type, (int) t->shape[0], native_rows(t));
        if (cudaMemcpy(base + at, src_of(t, si), nb, cudaMemcpyHostToDevice) != cudaSuccess) { err = "mtp: upload"; return false; }
        ws_map_[P + n] = strata::core::WSlot{nullptr, (int) t->type, (const void*) (base + at), (int64_t) t->shape[0],
                                             (int64_t) t->shape[1]};
        at += (nb + 255u) & ~(uint64_t) 255u;
    }
    std::vector<uint16_t> b16;
    for (const char* n : b16_names) {
        if (x3(P + n)) {   // (an EXL3 pack quantizes the indexer's q_b: the fast path reads it from ws_map_)
            if (!up_x3(P + n)) return false;
            continue;
        }
        const strata::TensorInfo* t = find(P + n, si);
        if (!to_host(t, si)) return false;
        b16.resize(host.size());
        for (size_t i = 0; i < host.size(); ++i) {   // round to nearest even
            uint32_t u;
            std::memcpy(&u, &host[i], 4);
            u += 0x7fffu + ((u >> 16) & 1u);
            b16[i] = (uint16_t) (u >> 16);
        }
        if (cudaMemcpy(base + at, b16.data(), b16.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "mtp: upload"; return false; }
        w16_[P + n] = (const uint16_t*) (base + at);
        at += ((uint64_t) b16.size() * 2 + 255u) & ~(uint64_t) 255u;
    }
    for (const char* n : f32_names) {
        const strata::TensorInfo* t = find(P + n, si);
        if (!to_host(t, si)) return false;
        if (cudaMemcpy(base + at, host.data(), host.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "mtp: upload"; return false; }
        w_[P + n] = (const float*) (base + at);
        ws_map_[P + n] = strata::core::WSlot{(const float*) (base + at), 0, nullptr, 0, 0};
        at += ((uint64_t) host.size() * 4 + 255u) & ~(uint64_t) 255u;
    }
    if (mkind == 2) {   // the dense qwen35: no experts - the block's FFN is among the raw names
        if (pack_emb_src_ == nullptr) {
            int se = -1;
            const strata::TensorInfo* te = find("token_embd.weight", se);
            if (te == nullptr) { err = "mtp: token_embd not found"; return false; }
            pack_emb_src_ = src_of(te, se);
            pack_emb_type_ = (int) te->type;
        }
        mtp_il_ = il;
        std::fprintf(stderr, "glm mtp: CUDA%d the NextN block (blk.%d) loaded: %.0f MB, a dense FFN\n", dev_, il,
                     (double) bytes / 1048576.0);
        return true;
    }
    // the routed experts: gate/up/down by absolute offset, like native_experts.txt rows
    NativeLayer nl;
    nl.layer = il;
    if (exl3_) {   // EXL3: nine pieces an expert, as load_pack's layers
        const auto xl = xt.layers.find(il);
        if (xl == xt.layers.end()) {
            err = "mtp: exl3.txt has no experts for blk." + std::to_string(il);
            return false;
        }
        const Exl3Table::Layer& X = xl->second;
        if (X.k[0] != g_.n_embd || X.n[0] != g_.n_ff_exp || X.k[2] != g_.n_ff_exp || X.n[2] != g_.n_embd) {
            err = "mtp: the draft block's expert shapes disagree with the geometry";
            return false;
        }
        nl.fmt.gu_type = nl.fmt.up_type = nl.fmt.d_type = strata::kernels::exl3::kTypeEXL3;
        nl.x_cb = X.cb;
        for (int r = 0; r < 3; ++r) {
            nl.x_K[r] = X.K[r];
            nl.x_k[r] = X.k[r];
            nl.x_n[r] = X.n[r];
        }
        nl.x_off = X.off;
        nl.x_shard.resize(X.file.size());
        for (size_t i = 0; i < X.file.size(); ++i) {
            nl.x_shard[i] = exl3_shard0_ + X.file[i];
            if (X.off[i] + nl.x_piece((int) (i % 9) / 3, (int) (i % 3)) > pack_shards_[(size_t) nl.x_shard[i]].size) {
                err = "mtp: an expert of the draft block lies past the end of its file";
                return false;
            }
        }
        if (pack_layers_.size() < (size_t) il + 1) pack_layers_.resize((size_t) il + 1);
        pack_layers_[(size_t) il] = std::move(nl);
        if (pack_emb_src_ == nullptr) {
            int se = -1;
            const strata::TensorInfo* te = find("token_embd.weight", se);
            if (te == nullptr) { err = "mtp: token_embd not found"; return false; }
            pack_emb_src_ = src_of(te, se);
            pack_emb_type_ = (int) te->type;
        }
        mtp_il_ = il;
        std::fprintf(stderr, "glm mtp: CUDA%d the NextN block (blk.%d) loaded: %.0f MB dense, EXL3 experts K %d/%d/%d\n",
                     dev_, il, (double) bytes / 1048576.0, X.K[0], X.K[1], X.K[2]);
        return true;
    }
    int sg = -1, su = -1, sd = -1;
    const strata::TensorInfo* tg = find(P + "ffn_gate_exps.weight", sg);
    const strata::TensorInfo* tu = find(P + "ffn_up_exps.weight", su);
    const strata::TensorInfo* td = find(P + "ffn_down_exps.weight", sd);
    if (tg == nullptr || tu == nullptr || td == nullptr) {
        err = "mtp: the draft block's routed experts are missing";
        return false;
    }
    if (!strata::kernels::glmf::moe_supported((int) tg->type) || !strata::kernels::glmf::moe_supported((int) tu->type) ||
        !strata::kernels::glmf::moe_supported((int) td->type)) {
        // (unsloth's Ornith-1.5-122B: Q8_0 experts in the block, which the decode's expert kernels do not take)
        std::fprintf(stderr, "glm mtp: CUDA%d the NextN block's experts are %s / %s, which the expert kernels do not serve - "
                             "no drafts from it (tools/nextn_pack.py repacks the block with Q4_K experts; "
                             "STRATA_GLM_MTP_GGUF=<that file> loads it)\n", dev_, strata::qt::type_name((strata::qt::Type) tg->type),
                     strata::qt::type_name((strata::qt::Type) td->type));
        cudaFree(mtp_arena_);
        mtp_arena_ = nullptr;
        return true;
    }
    if (!strata::kernels::cpu::native_fmt((int) tg->type, (int) tu->type, (int) td->type, g_.n_embd, g_.n_ff_exp, nl.fmt,
                                          err)) return false;
    nl.gate_shard = sg;
    nl.up_shard = su;
    nl.down_shard = sd;
    nl.gate_off = gfs[(size_t) sg]->data_start() + tg->offset;
    nl.up_off = gfs[(size_t) su]->data_start() + tu->offset;
    nl.down_off = gfs[(size_t) sd]->data_start() + td->offset;
    if (pack_layers_.size() < (size_t) il + 1) pack_layers_.resize((size_t) il + 1);
    pack_layers_[(size_t) il] = nl;
    // the draft block embeds the next token: the embedding rows come from the shard mapping on this half too
    if (pack_emb_src_ == nullptr) {
        int se = -1;
        const strata::TensorInfo* te = find("token_embd.weight", se);
        if (te == nullptr) { err = "mtp: token_embd not found"; return false; }
        pack_emb_src_ = src_of(te, se);
        pack_emb_type_ = (int) te->type;
    }
    mtp_il_ = il;
    std::fprintf(stderr, "glm mtp: CUDA%d the NextN block (blk.%d) loaded: %.0f MB dense, experts %s/%s\n", dev_, il,
                 (double) bytes / 1048576.0, strata::qt::type_name((strata::qt::Type) tg->type), strata::qt::type_name((strata::qt::Type) td->type));
    return true;
}
