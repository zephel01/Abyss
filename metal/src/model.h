// model.h - a qwen4exp GGUF (+ its engram table file) as no-copy Metal buffers, and where each weight is.
#pragma once
#include "gguf.h"
#include "mtl.h"

#include <functional>
#include <memory>

namespace abyss {

// a weight: its buffer (the mapped file, or the range of it that holds the weight: Model::wrap_file), byte offset in
// that buffer, type and shape (ne[0] = the input length)
struct WRef {
    id<MTLBuffer> buf = nil;
    uint64_t off = 0, nbytes = 0, row_bytes = 0;
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    bool ok() const { return buf != nil; }
};

struct Layer {
    bool gdn = false, ple = false;
    WRef hc_attn_norm, hc_attn_di, hc_attn_up, hc_ffn_norm, hc_ffn_di, hc_ffn_up;
    // gated delta net
    WRef qkvz, ba, ssm_a, dt_bias, ssm_norm, conv1d, ssm_out;
    // QSA attention
    WRef wq, wk, wv, wo, q_norm, k_norm, iq_proj, ik_proj, iq_norm, ik_norm;
    // MoE
    WRef router, sh_gate_inp, gate_exps, up_exps, down_exps, gate_sh, up_sh, down_sh;
    // PLE
    WRef ple_key, ple_value, ple_conv, ple_nk, ple_nq, ple_nc;
};

struct Hparams {
    int E = 0, L = 0, n_block = 0, H = 0, KV = 0, D = 0, n_rot = 0, hc = 0, hc_lr = 0;
    double base = 1e7, eps = 1e-6;
    int IH = 0, ID = 0, top_k = 0, G = 4;
    int d_conv = 0, S = 0, HK = 0, HV = 0, V = 0, C = 0;
    int n_exp = 0, n_used = 0, ff_exp = 0, ff_sh = 0;
    bool norm_topk = true;
    int ple_layer = -1, ngram = 0, ple_hpn = 0, ple_k = 0, ple_eos = 0;
    std::vector<int64_t> ple_mult, ple_off, ple_size;
    int n_vocab = 0, eos = -1;
    std::vector<int> stop_ids;
};

class Model {
public:
    // path: a GGUF file, or an MLX directory (config.json + *.safetensors: load_mlx, model_mlx.mm)
    bool load(Mtl &m, const std::string &path, const std::string &table, std::string &err);
    Hparams hp;
    std::vector<Layer> layers;
    WRef token_embd, output, out_hc_norm, out_hc_down, out_hc_up, ple_table;
    // the MTP (NextN) block blk.<L>: layers[L] (an attention layer, no PLE) and its nextn.* tensors; has_mtp false
    // when the GGUF has no block
    bool has_mtp = false;
    WRef mtp_enorm, mtp_hnorm, mtp_eh, mtp_hc_norm, mtp_hc_down, mtp_hc_up;
    // an MLX directory: the weights repacked into engine buffers (T_A* rows, F32 / F16 small tensors); the PLE table
    // left in the safetensors files (no-copy wraps of each file's shard range, ple_tabs) with ple_shards: a shard's
    // {tab index, weight, scales, biases offsets} (uint64 x 4), rows ple_shard_rows a shard, A4G32 split in 3 arrays
    bool mlx = false;
    uint64_t mlx_weight_bytes = 0, mlx_ple_bytes = 0;
    std::vector<id<MTLBuffer>> ple_tabs;
    id<MTLBuffer> ple_shards = nil;
    uint32_t ple_shard_rows = 0, ple_nshard = 0;
    float ple_wscale = 1.f;
    // ABYSS_PLE=host (docs/metal/SMALL_MAC.ja.md 3.3, 手順 2): the engram table is read on the CPU from its mapping
    // (ple_host_tab: the table's first row; ple_table keeps type, shape and row_bytes, buf nil when the table is a file
    // of its own, which is then neither wrapped nor in the residency set).  gpu (ABYSS_PLE=gpu, and an MLX folder): the
    // GPU reads the table.  host is the default for a GGUF (v0.2.2)
    bool ple_host = false;
    const uint8_t *ple_host_tab = nullptr;
    // the engram file ple_host_tab is in (--ple) and the table's offset there (ABYSS_PLE_NOCACHE=1 reads the rows with
    // pread; empty when the table is inside the model file)
    std::string ple_host_path;
    uint64_t ple_host_off = 0;
    // small Mac (SMALL_MAC.ja.md 手順 4 B): mtp_off (ABYSS_MTP=0) - the MTP block is not wrapped, has_mtp false;
    // embd_host (ABYSS_EMBED=host, needs ple_host and mtp_off) - token_embd is not wrapped either (buf nil), its rows
    // read on the host from embd_host_tab and staged with the engram's (forward.mm)
    bool mtp_off = false, embd_host = false;
    const uint8_t *embd_host_tab = nullptr;
    Gguf &main_file() { return *main_; }   // GGUF only (mlx false)
    Gguf *table_file() { return table_.get(); }

    // a no-copy wrap of [lo, hi) of a mapped file (byte offsets from its start)
    struct Range {
        uint64_t lo = 0, hi = 0;
        id<MTLBuffer> buf = nil;
    };

private:
    bool load_mlx(Mtl &m, const std::string &dir, std::string &err);
    // wraps a mapped GGUF in buffers of at most `limit` bytes: one buffer when the file fits, else ranges over the
    // tensors in file order, each from the page its first tensor starts in to the page its last tensor ends in (so
    // every tensor is whole in one range; neighbours share less than a page). Stops on a tensor larger than `limit`.
    // skip: tensors left out (a range ends before each)
    bool wrap_file(Mtl &m, const Gguf &g, const std::string &what, uint64_t limit, std::vector<Range> &out,
                   std::string &err, const std::function<bool(const Tensor &)> &skip = nullptr);
    WRef ref(const Gguf &g, const std::vector<Range> &rs, const std::string &name, bool required, std::string &err);
    std::unique_ptr<Gguf> main_, table_;
    std::vector<Range> main_rs_, table_rs_;
};

}  // namespace abyss
