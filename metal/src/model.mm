// model.mm - see model.h.
#include "model.h"

#include <algorithm>
#include <cstring>
#include <functional>

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace abyss {

bool Model::wrap_file(Mtl &m, const Gguf &g, const std::string &what, uint64_t limit, std::vector<Range> &out,
                      std::string &err, const std::function<bool(const Tensor &)> &skip) {
    const uint64_t page = (uint64_t) getpagesize(), size = g.map_size();
    auto mb = [](uint64_t b) { return std::to_string(b >> 20) + " MB"; };
    auto add = [&](uint64_t lo, uint64_t hi, uint64_t overlap) {
        const std::string w = what + " [" + std::to_string(lo) + ", " + std::to_string(hi) + ")";
        id<MTLBuffer> b = m.wrap((void *) (g.data() + lo), hi - lo, err, w, overlap);
        if (!b) return false;
        out.push_back({lo, hi, b});
        return true;
    };
    bool any_skip = false;
    if (skip)
        for (const Tensor &t : g.tensors()) any_skip = any_skip || skip(t);
    if (size <= limit && !any_skip) return add(0, size, 0);
    std::vector<const Tensor *> ts;
    for (const Tensor &t : g.tensors()) ts.push_back(&t);
    std::sort(ts.begin(), ts.end(), [](const Tensor *a, const Tensor *b) { return a->offset < b->offset; });
    auto down = [&](uint64_t x) { return x / page * page; };
    auto up = [&](uint64_t x) { return std::min(size, (x + page - 1) / page * page); };
    uint64_t lo = 0, hi = 0, prev_hi = 0;
    bool open = false;
    for (const Tensor *t : ts) {
        if (skip && skip(*t)) {   // not wrapped: the range open so far ends before it
            if (open) {
                if (!add(lo, hi, prev_hi > lo ? prev_hi - lo : 0)) return false;
                prev_hi = hi;
            }
            open = false;
            continue;
        }
        const uint64_t tl = down(t->offset), th = up(t->offset + t->nbytes);
        if (th - tl > limit) {
            err = what + ": tensor " + t->name + " is " + std::to_string(t->nbytes) + " bytes (" + mb(t->nbytes) +
                  "), over the largest Metal buffer " + std::to_string(limit) + " bytes (" + mb(limit) + ")";
            return false;
        }
        if (open && th - lo <= limit) { hi = std::max(hi, th); continue; }
        if (open) {
            if (!add(lo, hi, prev_hi > lo ? prev_hi - lo : 0)) return false;
            prev_hi = hi;
        }
        lo = tl;
        hi = th;
        open = true;
    }
    if (open && !add(lo, hi, prev_hi > lo ? prev_hi - lo : 0)) return false;
    return true;
}

WRef Model::ref(const Gguf &g, const std::vector<Range> &rs, const std::string &name, bool required, std::string &err) {
    WRef w;
    const Tensor *t = g.tensor(name);
    if (!t) {
        if (required && err.empty()) err = "missing tensor " + name;
        return w;
    }
    for (const Range &r : rs)
        if (t->offset >= r.lo && t->offset + t->nbytes <= r.hi) {
            w.buf = r.buf;
            w.off = t->offset - r.lo;
            break;
        }
    if (!w.buf) {   // wrap_file puts every tensor whole in a range
        if (err.empty()) err = "tensor " + name + " is in no wrapped range";
        return w;
    }
    w.nbytes = t->nbytes;
    w.row_bytes = t->row_bytes();
    w.type = t->type;
    for (int d = 0; d < 4; ++d) w.ne[d] = t->ne[d];
    return w;
}

bool Model::load(Mtl &m, const std::string &path, const std::string &table, std::string &err) {
    ple_host = true;   // a GGUF's default (v0.2.2): the engram is read on the host, not resident on the GPU
    if (const char *v = getenv("ABYSS_PLE"); v && *v) {
        if (!strcmp(v, "gpu")) ple_host = false;
        else if (strcmp(v, "host")) { err = std::string("ABYSS_PLE=") + v + ": gpu or host"; return false; }
    }
    {
        struct stat st;
        if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            // an MLX folder: its PLE table is read by the GPU (host is GGUF only; ABYSS_PLE=host is not an error here)
            if (ple_host && getenv("ABYSS_PLE") && !strcmp(getenv("ABYSS_PLE"), "host"))
                fprintf(stderr, "abyss-metal: ABYSS_PLE=host is for a GGUF; an MLX folder's PLE table stays on the GPU\n");
            ple_host = false;
            return load_mlx(m, path, err);
        }
    }
    main_ = std::make_unique<Gguf>();
    if (!main_->open(path, err)) return false;
    Gguf &g = *main_;
    const std::string arch = g.get_str("general.architecture", "");
    if (arch != "qwen4exp") { err = path + ": architecture '" + arch + "', not qwen4exp"; return false; }
    // small Mac (docs/metal/SMALL_MAC.ja.md 手順 4 B): ABYSS_MTP=0 leaves the MTP block (blk.<L>) out of the GPU's
    // buffers, ABYSS_EMBED=host token_embd (the host copies the rows it needs, as the engram's: forward.mm embd_stage)
    {
        const char *mv = getenv("ABYSS_MTP");
        mtp_off = mv && *mv && atoi(mv) == 0;
        const char *ev = getenv("ABYSS_EMBED");
        if (ev && *ev && strcmp(ev, "host") && strcmp(ev, "gpu")) { err = std::string("ABYSS_EMBED=") + ev + ": gpu or host"; return false; }
        embd_host = ev && !strcmp(ev, "host");
        if (embd_host && !ple_host) { err = "ABYSS_EMBED=host needs ABYSS_PLE=host"; return false; }
        if (embd_host && !mtp_off) { err = "ABYSS_EMBED=host needs ABYSS_MTP=0"; return false; }
    }
    const std::string mtp_pre = "blk." + std::to_string(g.get_int("qwen4exp.block_count", 0) -
                                                        g.get_int("qwen4exp.nextn_predict_layers", 0)) + ".";
    auto skip = [&](const Tensor &t) {
        return (mtp_off && g.get_int("qwen4exp.nextn_predict_layers", 0) > 0 && t.name.compare(0, mtp_pre.size(), mtp_pre) == 0) ||
               (embd_host && t.name == "token_embd.weight");
    };
    // the weights may be larger than one Metal buffer (maxBufferLength; a 16 / 24 GB Mac's is below the file): ranges
    if (!wrap_file(m, g, "weights", m.max_buf(), main_rs_, err, skip)) return false;

    auto I = [&](const char *k, int64_t d) { return (int) g.get_int(std::string("qwen4exp.") + k, d); };
    Hparams &h = hp;
    h.E = I("embedding_length", 0);
    h.n_block = I("block_count", 0);
    h.L = h.n_block - I("nextn_predict_layers", 0);    // the NextN (MTP) block is counted in block_count
    h.H = I("attention.head_count", 0);
    h.KV = I("attention.head_count_kv", 0);
    h.D = I("attention.key_length", 0);
    h.n_rot = I("rope.dimension_count", 0);
    h.base = g.get_f64("qwen4exp.rope.freq_base", 1e7);
    h.eps = g.get_f64("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    h.hc = I("hyper_connection.count", 0);
    h.hc_lr = I("hyper_connection.low_rank", 0);
    h.IH = I("attention.indexer.head_count", 0);
    h.ID = I("attention.indexer.key_length", 0);
    h.top_k = I("attention.indexer.top_k", 0);
    {
        int g4 = 0;
        for (int64_t r : g.get_ints("qwen4exp.attention.compress_ratios")) g4 = std::max(g4, (int) r);
        h.G = g4 > 0 ? g4 : 4;
    }
    h.d_conv = I("ssm.conv_kernel", 0);
    h.S = I("ssm.state_size", 0);
    h.HK = I("ssm.group_count", 0);
    h.HV = I("ssm.time_step_rank", 0);
    h.V = h.HV * h.S;
    h.C = 2 * h.HK * h.S + h.V;
    h.n_exp = I("expert_count", 0);
    h.n_used = I("expert_used_count", 0);
    h.ff_exp = I("expert_feed_forward_length", 0);
    h.ff_sh = I("expert_shared_feed_forward_length", 0);
    h.norm_topk = I("expert_weights_norm", 1) != 0;
    std::vector<int64_t> pl = g.get_ints("qwen4exp.ple.layers");
    if (pl.size() > 1) { err = "more than one PLE layer"; return false; }
    if (pl.size() == 1) {
        h.ple_layer = (int) pl[0];
        h.ngram = I("ple.ngram_size", 0);
        h.ple_hpn = I("ple.heads_per_ngram", 0);
        h.ple_k = I("ple.conv_kernel", 0);
        h.ple_eos = I("ple.eos_token_id", 0);
        h.ple_mult = g.get_ints("qwen4exp.ple.layer_multipliers");
        h.ple_off = g.get_ints("qwen4exp.ple.head_offsets");
        h.ple_size = g.get_ints("qwen4exp.ple.head_vocab_sizes");
    }
    h.eos = (int) g.get_int("tokenizer.ggml.eos_token_id", -1);
    if (h.eos >= 0) h.stop_ids.push_back(h.eos);
    const int64_t eot = g.get_int("tokenizer.ggml.eot_token_id", -1);
    if (eot >= 0 && eot != h.eos) h.stop_ids.push_back((int) eot);

    // the shapes this engine's kernels are written for
    if (h.E % 256 || h.D != 256 || h.hc != 4 || h.S != 128 || h.ID != 128 || h.d_conv != 4 || h.n_used > 16 ||
        h.n_exp > 256 || h.n_rot > h.D || h.hc_lr < 0 || h.hc_lr + h.hc > 1024 ||
        // the engram's ring has 16 rows: the conv reaches (ple_k - 1) * ngram positions back
        (h.ple_layer >= 0 && (h.ngram < 2 || h.ngram > 4 || h.ple_hpn * (h.ngram - 1) != 16 || h.ple_k < 1 ||
                              (h.ple_k - 1) * h.ngram >= 16)))
        { err = "a qwen4exp shape this engine does not handle"; return false; }

    std::vector<int64_t> rec = g.get_ints("qwen4exp.attention.recurrent_layers");
    has_mtp = !mtp_off && h.n_block > h.L && g.tensor("blk." + std::to_string(h.L) + ".nextn.eh_proj.weight") != nullptr;
    const int NL = has_mtp ? h.L + 1 : h.L;
    layers.resize(NL);
    for (int il = 0; il < NL; ++il) {
        Layer &l = layers[il];
        l.gdn = il < h.L && (il < (int) rec.size() ? rec[il] != 0 : ((il + 1) % 4 != 0));
        l.ple = il == h.ple_layer;
        auto R = [&](const char *n, bool req = true) {
            return ref(g, main_rs_, "blk." + std::to_string(il) + "." + n, req, err);
        };
        l.hc_attn_norm = R("hc_attn_norm.weight");
        l.hc_attn_di = R("hc_attn_down_inject.weight");
        l.hc_attn_up = R("hc_attn_up.weight");
        l.hc_ffn_norm = R("hc_ffn_norm.weight");
        l.hc_ffn_di = R("hc_ffn_down_inject.weight");
        l.hc_ffn_up = R("hc_ffn_up.weight");
        if (l.gdn) {
            l.qkvz = R("attn_qkv_gate.weight");
            l.ba = R("ssm_beta_alpha.weight");
            l.ssm_a = R("ssm_a");
            l.dt_bias = R("ssm_dt.bias");
            l.ssm_norm = R("ssm_norm.weight");
            l.conv1d = R("ssm_conv1d.weight");
            l.ssm_out = R("ssm_out.weight");
        } else {
            l.wq = R("attn_q.weight");
            l.wk = R("attn_k.weight");
            l.wv = R("attn_v.weight");
            l.wo = R("attn_output.weight");
            l.q_norm = R("attn_q_norm.weight");
            l.k_norm = R("attn_k_norm.weight");
            l.iq_proj = R("indexer.q_proj.weight");
            l.ik_proj = R("indexer.k_proj.weight");
            l.iq_norm = R("indexer.q_norm.weight");
            l.ik_norm = R("indexer.k_norm.weight");
        }
        l.router = R("ffn_gate_inp.weight");
        l.sh_gate_inp = R("ffn_gate_inp_shexp.weight");
        l.gate_exps = R("ffn_gate_exps.weight");
        l.up_exps = R("ffn_up_exps.weight");
        l.down_exps = R("ffn_down_exps.weight");
        l.gate_sh = R("ffn_gate_shexp.weight");
        l.up_sh = R("ffn_up_shexp.weight");
        l.down_sh = R("ffn_down_shexp.weight");
        if (l.ple) {
            l.ple_key = R("ple_key.weight");
            l.ple_value = R("ple_value.weight");
            l.ple_conv = R("ple_conv1d.weight");
            l.ple_nk = R("ple_norm_key.weight");
            l.ple_nq = R("ple_norm_query.weight");
            l.ple_nc = R("ple_norm_conv.weight");
        }
        if (!err.empty()) return false;
    }
    if (has_mtp) {
        const std::string P = "blk." + std::to_string(h.L) + ".nextn.";
        mtp_enorm = ref(g, main_rs_, P + "enorm.weight", true, err);
        mtp_hnorm = ref(g, main_rs_, P + "hnorm.weight", true, err);
        mtp_eh = ref(g, main_rs_, P + "eh_proj.weight", true, err);
        mtp_hc_norm = ref(g, main_rs_, P + "hc_head_norm.weight", true, err);
        mtp_hc_down = ref(g, main_rs_, P + "hc_head_down.weight", true, err);
        mtp_hc_up = ref(g, main_rs_, P + "hc_head_up.weight", true, err);
        if (!err.empty()) return false;
    }
    if (embd_host) {   // its shape and type only (buf nil); the rows from the mapping
        const Tensor *t = g.tensor("token_embd.weight");
        if (!t) { err = "missing tensor token_embd.weight"; return false; }
        token_embd.nbytes = t->nbytes;
        token_embd.row_bytes = t->row_bytes();
        token_embd.type = t->type;
        for (int d = 0; d < 4; ++d) token_embd.ne[d] = t->ne[d];
        embd_host_tab = g.data() + t->offset;
    } else {
        token_embd = ref(g, main_rs_, "token_embd.weight", true, err);
    }
    output = ref(g, main_rs_, "output.weight", true, err);
    out_hc_norm = ref(g, main_rs_, "output_hc_norm.weight", true, err);
    out_hc_down = ref(g, main_rs_, "output_hc_down.weight", true, err);
    out_hc_up = ref(g, main_rs_, "output_hc_up.weight", true, err);
    if (!err.empty()) return false;
    if (token_embd.type != T_IQ4_NL) { err = "token_embd: only IQ4_NL is handled"; return false; }
    h.n_vocab = (int) output.ne[1];

    if (h.ple_layer >= 0) {
        if (g.tensor("per_layer_token_embd.weight")) {
            ple_table = ref(g, main_rs_, "per_layer_token_embd.weight", true, err);
        } else {
            if (table.empty()) { err = "the PLE table is not in the model file: --ple <engram gguf>"; return false; }
            table_ = std::make_unique<Gguf>();
            if (!table_->open(table, err)) return false;
            if (ple_host) {   // not wrapped: the host copies the rows it needs (random rows: no read-ahead)
                const Tensor *t = table_->tensor("per_layer_token_embd.weight");
                if (!t) { err = "missing tensor per_layer_token_embd.weight in " + table; return false; }
                ple_table.nbytes = t->nbytes;
                ple_table.row_bytes = t->row_bytes();
                ple_table.type = t->type;
                for (int d = 0; d < 4; ++d) ple_table.ne[d] = t->ne[d];
                ple_host_tab = table_->data() + t->offset;
                ple_host_path = table;
                ple_host_off = t->offset;
                madvise((void *) table_->data(), table_->map_size(), MADV_RANDOM);
            } else {
                // one tensor, so one buffer: over maxBufferLength it stops here (ABYSS_TEST_MAXBUF_MB is for the weights)
                if (!wrap_file(m, *table_, "engram", (uint64_t) m.dev.maxBufferLength, table_rs_, err)) return false;
                ple_table = ref(*table_, table_rs_, "per_layer_token_embd.weight", true, err);
                if (!err.empty()) return false;
            }
        }
        if (ple_host && !ple_host_tab)   // the table inside the model file: wrapped with the weights, read from there
            ple_host_tab = g.data() + g.tensor("per_layer_token_embd.weight")->offset;   // (no ple_host_path)
        if (ple_table.type != T_IQ4_NL || ple_table.ne[0] != 128) {
            err = "per_layer_token_embd: IQ4_NL rows of 128 expected";
            return false;
        }
        if (g.tensor("per_layer_token_embd.scale")) { err = "per_layer_token_embd.scale is not handled"; return false; }
    }
    return true;
}

}  // namespace abyss
