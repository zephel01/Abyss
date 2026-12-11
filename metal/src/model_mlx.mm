// model_mlx.mm - Model::load_mlx: an MLX directory (mlx-community safetensors, affine quantization) put into the
// engine's GGUF layout (docs/metal/MLX.ja.md 3, 4).  The affine weights are repacked into per-group blocks
// {bf16 scale, bf16 bias, values} (T_A*, gguf.h); fused tensors (qkv + z, b + a, down + inject, MTP eh) are built
// from their parts, widened to one block type when the parts differ (a 4-bit value is the same 8-bit value, a
// group of 128 the same two groups of 64: no rounding); the GDN value heads are put in the GGUF's order.  The PLE
// table stays in the files (no-copy).
#include "model.h"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

namespace abyss {
namespace {

// ---- a small JSON reader (config.json, generation_config.json, the safetensors headers)
struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } k = Null;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;
    const Json *get(const std::string &key) const {
        if (k != Obj) return nullptr;
        for (auto &kv : obj)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }
    double n(const std::string &key, double def) const {
        const Json *j = get(key);
        return j && j->k == Num ? j->num : j && j->k == Bool ? j->num : def;
    }
};

struct JsonParser {
    const char *p, *e;
    bool ok = true;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool lit(const char *s) {
        const size_t n = strlen(s);
        if ((size_t) (e - p) >= n && !memcmp(p, s, n)) { p += n; return true; }
        return false;
    }
    std::string string() {
        std::string s;
        ++p;   // "
        while (p < e && *p != '"') {
            if (*p == '\\' && p + 1 < e) {
                ++p;
                switch (*p) {
                case 'n': s += '\n'; break;
                case 't': s += '\t'; break;
                case 'r': s += '\r'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'u': {   // only the names and keys are used: a code point as UTF-8, surrogates not joined
                    unsigned v = 0;
                    for (int i = 0; i < 4 && p + 1 < e; ++i) {
                        const char c = *++p;
                        v = v * 16 + (c >= 'a' ? c - 'a' + 10 : c >= 'A' ? c - 'A' + 10 : c - '0');
                    }
                    if (v < 0x80) s += (char) v;
                    else if (v < 0x800) s += (char) (0xc0 | v >> 6), s += (char) (0x80 | (v & 63));
                    else s += (char) (0xe0 | v >> 12), s += (char) (0x80 | ((v >> 6) & 63)), s += (char) (0x80 | (v & 63));
                    break;
                }
                default: s += *p;
                }
                ++p;
            } else {
                s += *p++;
            }
        }
        if (p >= e) ok = false;
        else ++p;
        return s;
    }
    Json value(int depth = 0) {
        Json j;
        ws();
        if (p >= e || depth > 64) { ok = false; return j; }
        if (*p == '{') {
            j.k = Json::Obj;
            ++p;
            ws();
            if (p < e && *p == '}') { ++p; return j; }
            while (ok) {
                ws();
                if (p >= e || *p != '"') { ok = false; break; }
                std::string key = string();
                ws();
                if (p >= e || *p != ':') { ok = false; break; }
                ++p;
                j.obj.emplace_back(std::move(key), value(depth + 1));
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; break; }
                ok = false;
            }
        } else if (*p == '[') {
            j.k = Json::Arr;
            ++p;
            ws();
            if (p < e && *p == ']') { ++p; return j; }
            while (ok) {
                j.arr.push_back(value(depth + 1));
                ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; break; }
                ok = false;
            }
        } else if (*p == '"') {
            j.k = Json::Str;
            j.str = string();
        } else if (lit("true")) {
            j.k = Json::Bool, j.num = 1;
        } else if (lit("false")) {
            j.k = Json::Bool, j.num = 0;
        } else if (lit("null")) {
            j.k = Json::Null;
        } else {
            char *end = nullptr;
            const std::string tmp(p, std::min<size_t>(64, e - p));
            j.num = strtod(tmp.c_str(), &end);
            if (end == tmp.c_str()) { ok = false; return j; }
            j.k = Json::Num;
            p += end - tmp.c_str();
        }
        return j;
    }
};

bool parse_json(const char *p, size_t n, Json &out) {
    JsonParser jp{p, p + n};
    out = jp.value();
    return jp.ok;
}

bool read_json_file(const std::string &path, Json &out, std::string &err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = path + ": cannot open"; return false; }
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string s = ss.str();
    if (!parse_json(s.data(), s.size(), out)) { err = path + ": not JSON"; return false; }
    return true;
}

// ---- the safetensors files
struct STensor {
    std::string dtype;
    std::vector<int64_t> shape;
    int file = -1;
    uint64_t off = 0, len = 0;   // in the file
};

struct SFile {
    std::string path;
    int fd = -1;
    const uint8_t *base = nullptr;
    uint64_t size = 0;
};

uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16) f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
float bf16(uint16_t v) {
    const uint32_t u = (uint32_t) v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

template <class F> void par(int64_t n, const F &f) {
    if (n <= 0) return;
    const F *fp = &f;
    const int64_t ch = std::max<int64_t>(1, (n + 511) / 512);
    const size_t nc = (size_t) ((n + ch - 1) / ch);
    dispatch_apply(nc, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        const int64_t a = (int64_t) c * ch, b = std::min(n, a + ch);
        for (int64_t r = a; r < b; ++r) (*fp)(r);
    });
}

// an affine-quantized tensor: rows (experts x M), K values a row, bits, group size G
struct Aff {
    const uint8_t *w = nullptr;
    const uint16_t *s = nullptr, *b = nullptr;
    int bits = 0, G = 0;
    int64_t K = 0, M = 0, nexp = 1;   // rows = nexp * M
    uint64_t wrow() const { return (uint64_t) K * bits / 8; }
    int64_t ng() const { return K / G; }
    uint32_t get(int64_t row, int64_t i) const {   // value i of row: a little-endian bit stream
        const uint8_t *r = w + row * wrow();
        const uint64_t bp = (uint64_t) i * bits, by = bp / 8;
        uint32_t v = r[by];
        if (by + 1 < wrow()) v |= (uint32_t) r[by + 1] << 8;
        return (v >> (bp % 8)) & ((1u << bits) - 1);
    }
};

struct AType { uint32_t t; int bits, G; };
const AType ATYPES[] = {{T_A4G64, 4, 64}, {T_A4G32, 4, 32}, {T_A6G64, 6, 64}, {T_A8G128, 8, 128}, {T_A8G64, 8, 64}};

// the smallest block type that holds every part without rounding: bits >= each part's, G dividing each part's
const AType *pick(const std::vector<const Aff *> &parts) {
    for (const AType &a : ATYPES) {
        bool ok = true;
        for (const Aff *q : parts) ok = ok && a.bits >= q->bits && q->G % a.G == 0;
        if (ok) return &a;
    }
    return nullptr;
}

uint64_t block_bytes(const AType &a) { return 4 + (uint64_t) a.G * a.bits / 8; }

// row srow of q (K values; column c read from column cmap(c) when cperm: blocks of 128 permuted) as blocks of a
void emit_row(uint8_t *dst, const Aff &q, int64_t srow, const AType &a, const int *cperm) {
    const uint64_t bb = block_bytes(a);
    const int64_t ng = q.K / a.G;
    if (!cperm && a.bits == q.bits && a.G == q.G) {
        const uint64_t vb = (uint64_t) a.G * a.bits / 8;
        const uint8_t *src = q.w + srow * q.wrow();
        for (int64_t g = 0; g < ng; ++g) {
            uint8_t *o = dst + g * bb;
            memcpy(o, q.s + srow * q.ng() + g, 2);
            memcpy(o + 2, q.b + srow * q.ng() + g, 2);
            memcpy(o + 4, src + g * vb, vb);
        }
        return;
    }
    for (int64_t g = 0; g < ng; ++g) {
        uint8_t *o = dst + g * bb;
        auto col = [&](int64_t c) { return cperm ? (int64_t) cperm[c / 128] * 128 + c % 128 : c; };
        const int64_t sg = col(g * a.G) / q.G;
        memcpy(o, q.s + srow * q.ng() + sg, 2);
        memcpy(o + 2, q.b + srow * q.ng() + sg, 2);
        memset(o + 4, 0, bb - 4);
        for (int i = 0; i < a.G; ++i) {
            const uint32_t v = q.get(srow, col(g * a.G + i));
            const uint64_t bp = (uint64_t) i * a.bits;
            uint8_t *vp = o + 4 + bp / 8;
            const uint32_t sh = v << (bp % 8);
            vp[0] |= (uint8_t) sh;
            if ((bp % 8) + a.bits > 8) vp[1] |= (uint8_t) (sh >> 8);
        }
    }
}

struct Loader {
    Mtl &m;
    std::string dir;
    std::string &err;
    Json conf, quant;
    std::vector<SFile> files;
    std::map<std::string, STensor> ts;
    uint64_t alloc_bytes = 0;

    Loader(Mtl &mm, const std::string &d, std::string &e) : m(mm), dir(d), err(e) {}
    ~Loader() {
        for (SFile &f : files) {
            if (f.base) munmap((void *) f.base, f.size);
            if (f.fd >= 0) close(f.fd);
        }
    }

    bool open_files() {
        Json idx;
        std::vector<std::string> names;
        std::string e2;
        if (read_json_file(dir + "/model.safetensors.index.json", idx, e2)) {
            const Json *wm = idx.get("weight_map");
            if (!wm || wm->k != Json::Obj) { err = "model.safetensors.index.json: no weight_map"; return false; }
            for (auto &kv : wm->obj)
                if (std::find(names.begin(), names.end(), kv.second.str) == names.end()) names.push_back(kv.second.str);
            std::sort(names.begin(), names.end());
        } else {
            names.push_back("model.safetensors");
        }
        for (const std::string &n : names) {
            SFile f;
            f.path = dir + "/" + n;
            f.fd = ::open(f.path.c_str(), O_RDONLY);
            if (f.fd < 0) { err = f.path + ": " + strerror(errno); return false; }
            struct stat st;
            fstat(f.fd, &st);
            f.size = (uint64_t) st.st_size;
            void *p = mmap(nullptr, f.size, PROT_READ, MAP_SHARED, f.fd, 0);
            if (p == MAP_FAILED) { err = f.path + ": mmap: " + strerror(errno); return false; }
            f.base = (const uint8_t *) p;
            files.push_back(f);
            const int fi = (int) files.size() - 1;
            uint64_t hl = 0;
            if (f.size < 8) { err = f.path + ": too short"; return false; }
            memcpy(&hl, f.base, 8);
            if (8 + hl > f.size) { err = f.path + ": bad header length"; return false; }
            Json h;
            if (!parse_json((const char *) f.base + 8, hl, h) || h.k != Json::Obj) { err = f.path + ": bad header"; return false; }
            for (auto &kv : h.obj) {
                if (kv.first == "__metadata__") continue;
                const Json &t = kv.second;
                const Json *dt = t.get("dtype"), *sh = t.get("shape"), *of = t.get("data_offsets");
                if (!dt || !sh || !of || of->arr.size() != 2) { err = f.path + ": bad entry " + kv.first; return false; }
                STensor s;
                s.dtype = dt->str;
                for (const Json &d : sh->arr) s.shape.push_back((int64_t) d.num);
                s.file = fi;
                s.off = 8 + hl + (uint64_t) of->arr[0].num;
                s.len = (uint64_t) of->arr[1].num - (uint64_t) of->arr[0].num;
                if (s.off + s.len > f.size) { err = f.path + ": " + kv.first + " past the end"; return false; }
                ts[kv.first] = s;
            }
        }
        return true;
    }

    const STensor *t(const std::string &n, bool req = true) {
        auto it = ts.find(n);
        if (it == ts.end()) {
            if (req && err.empty()) err = "missing tensor " + n;
            return nullptr;
        }
        return &it->second;
    }
    const uint8_t *data(const STensor &s) { return files[s.file].base + s.off; }
    bool has(const std::string &base) { return ts.count(base + ".weight") || ts.count(base); }

    // the affine tensor base (.weight / .scales / .biases); bits and G from config's quantization (per path or default)
    bool aff(const std::string &base, Aff &q) {
        const STensor *w = t(base + ".weight"), *s = t(base + ".scales"), *b = t(base + ".biases");
        if (!w || !s || !b) return false;
        int bits = (int) quant.n("bits", 4), G = (int) quant.n("group_size", 64);
        if (const Json *o = quant.get(base)) {
            if (o->k == Json::Obj) bits = (int) o->n("bits", bits), G = (int) o->n("group_size", G);
        }
        if (const Json *md = quant.get(base)) {
            if (md->k == Json::Obj) {
                const Json *mo = md->get("mode");
                if (mo && mo->str != "affine") { err = base + ": quantization mode " + mo->str + " not handled"; return false; }
            }
        }
        if (w->dtype != "U32" || s->dtype != "BF16" || b->dtype != "BF16" || w->shape.size() != s->shape.size() ||
            w->shape.size() < 2 || w->shape.size() > 3) {
            err = base + ": an affine tensor (U32 weight, BF16 scales / biases) expected";
            return false;
        }
        const size_t nd = w->shape.size();
        q.bits = bits;
        q.G = G;
        q.K = s->shape[nd - 1] * G;
        q.M = w->shape[nd - 2];
        q.nexp = nd == 3 ? w->shape[0] : 1;
        if (w->shape[nd - 1] * 32 != q.K * bits || s->shape != b->shape || s->shape[nd - 2] != q.M ||
            (nd == 3 && s->shape[0] != q.nexp) || !(bits == 4 || bits == 6 || bits == 8) || G % 32) {
            err = base + ": its shapes do not fit " + std::to_string(bits) + "-bit groups of " + std::to_string(G);
            return false;
        }
        q.w = data(*w);
        q.s = (const uint16_t *) data(*s);
        q.b = (const uint16_t *) data(*b);
        return true;
    }

    id<MTLBuffer> buf(uint64_t n) {
        alloc_bytes += n;
        return m.alloc(n, "mlx");
    }

    // rows from parts (a part's rows in rmap order, every row when rmap empty), each row K-concatenated over kparts
    // when given: out row r = [kparts[0] row r | kparts[1] row r ...]
    struct Part { const Aff *q; std::vector<int64_t> rmap; const int *cperm = nullptr; };
    WRef rows(const std::vector<Part> &parts) {
        WRef w;
        std::vector<const Aff *> qs;
        for (auto &p : parts) qs.push_back(p.q);
        const AType *a = pick(qs);
        if (!a) { err = "no block type for a tensor's parts"; return w; }
        const int64_t K = parts[0].q->K, nexp = parts[0].q->nexp;
        int64_t M = 0;
        for (auto &p : parts) {
            if (p.q->K != K || p.q->nexp != nexp) { err = "fused parts differ in K"; return w; }
            M += p.rmap.empty() ? p.q->M : (int64_t) p.rmap.size();
        }
        const uint64_t rb = (uint64_t) (K / a->G) * block_bytes(*a);
        w.buf = buf(rb * M * nexp);
        w.off = 0;
        w.nbytes = rb * M * nexp;
        w.row_bytes = rb;
        w.type = a->t;
        w.ne[0] = K, w.ne[1] = M, w.ne[2] = nexp;
        uint8_t *dst = (uint8_t *) w.buf.contents;
        // (out row) -> (part, source row) for one expert
        std::vector<std::pair<int, int64_t>> src;
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            const Part &p = parts[pi];
            if (p.rmap.empty())
                for (int64_t r = 0; r < p.q->M; ++r) src.push_back({(int) pi, r});
            else
                for (int64_t r : p.rmap) src.push_back({(int) pi, r});
        }
        const std::vector<Part> *pp = &parts;
        const auto *sp = &src;
        const AType *ap = a;
        par(M * nexp, [&, pp, sp, ap, dst, rb, M](int64_t r) {
            const int64_t e = r / M, rr = r % M;
            const auto &s = (*sp)[rr];
            const Part &p = (*pp)[s.first];
            emit_row(dst + r * rb, *p.q, e * p.q->M + s.second, *ap, p.cperm);
        });
        return w;
    }
    WRef kcat(const Aff &a0, const Aff &a1) {   // out row r = [a0 row r | a1 row r]
        WRef w;
        const AType *a = pick({&a0, &a1});
        if (!a || a0.M != a1.M || a0.nexp != 1 || a1.nexp != 1) { err = "MTP eh: the parts do not concatenate"; return w; }
        const uint64_t r0 = (uint64_t) (a0.K / a->G) * block_bytes(*a), rb = r0 + (uint64_t) (a1.K / a->G) * block_bytes(*a);
        w.buf = buf(rb * a0.M);
        w.nbytes = rb * a0.M;
        w.row_bytes = rb;
        w.type = a->t;
        w.ne[0] = a0.K + a1.K, w.ne[1] = a0.M;
        uint8_t *dst = (uint8_t *) w.buf.contents;
        const Aff *p0 = &a0, *p1 = &a1;
        par(a0.M, [=](int64_t r) {
            emit_row(dst + r * rb, *p0, r, *a, nullptr);
            emit_row(dst + r * rb + r0, *p1, r, *a, nullptr);
        });
        return w;
    }
    WRef quant1(const std::string &base) {
        Aff q;
        if (!aff(base, q)) return WRef();
        return rows({{&q, {}}});
    }

    // a float tensor: n values of BF16 / F32 / F16 (or an affine tensor dequantized), f(i, v) -> the stored value
    std::vector<float> floats(const std::string &name) {
        std::vector<float> v;
        const STensor *s = t(name, false);
        if (!s) {   // an affine tensor (base name)
            Aff q;
            if (!aff(name, q)) return v;
            v.resize((size_t) (q.K * q.M * q.nexp));
            for (int64_t r = 0; r < q.M * q.nexp; ++r)
                for (int64_t i = 0; i < q.K; ++i) {
                    const int64_t g = r * q.ng() + i / q.G;
                    v[(size_t) (r * q.K + i)] = bf16(q.s[g]) * (float) q.get(r, i) + bf16(q.b[g]);
                }
            return v;
        }
        int64_t n = 1;
        for (int64_t d : s->shape) n *= d;
        v.resize((size_t) n);
        const uint8_t *p = data(*s);
        if (s->dtype == "BF16")
            for (int64_t i = 0; i < n; ++i) v[i] = bf16(((const uint16_t *) p)[i]);
        else if (s->dtype == "F32")
            for (int64_t i = 0; i < n; ++i) v[i] = ((const float *) p)[i];
        else if (s->dtype == "F16")
            for (int64_t i = 0; i < n; ++i) v[i] = (float) ((const __fp16 *) p)[i];
        else if (err.empty())
            err = name + ": dtype " + s->dtype + " not handled";
        return v;
    }
    std::vector<int64_t> i64s(const std::string &name) {
        std::vector<int64_t> v;
        const STensor *s = t(name);
        if (!s) return v;
        if (s->dtype != "I64") { err = name + ": I64 expected"; return v; }
        v.resize(s->len / 8);
        memcpy(v.data(), data(*s), s->len);
        return v;
    }
    WRef f32(const std::vector<float> &v, int64_t ne0, int64_t ne1 = 1) {
        WRef w;
        w.buf = buf(v.size() * 4);
        memcpy(w.buf.contents, v.data(), v.size() * 4);
        w.nbytes = v.size() * 4;
        w.row_bytes = (uint64_t) ne0 * 4;
        w.type = T_F32;
        w.ne[0] = ne0, w.ne[1] = ne1;
        return w;
    }
    WRef f16(const std::vector<float> &v, int64_t ne0, int64_t ne1 = 1) {
        WRef w;
        w.buf = buf(v.size() * 2);
        uint16_t *o = (uint16_t *) w.buf.contents;
        for (size_t i = 0; i < v.size(); ++i) o[i] = f32_to_f16(v[i]);
        w.nbytes = v.size() * 2;
        w.row_bytes = (uint64_t) ne0 * 2;
        w.type = T_F16;
        w.ne[0] = ne0, w.ne[1] = ne1;
        return w;
    }
    WRef norm1p(const std::string &name) {   // MLX stores these norms' weight - 1 (Qwen's (1 + w) RMSNorm)
        std::vector<float> v = floats(name);
        for (float &x : v) x += 1.f;
        return f32(v, (int64_t) v.size());
    }
};

}  // namespace

bool Model::load_mlx(Mtl &m, const std::string &dir, std::string &err) {
    mlx = true;
    Loader ld(m, dir, err);
    if (!read_json_file(dir + "/config.json", ld.conf, err)) return false;
    if (const Json *q = ld.conf.get("quantization")) ld.quant = *q;
    else { err = dir + ": config.json has no quantization (only MLX affine-quantized models are handled)"; return false; }
    const Json *tc = ld.conf.get("text_config") ? ld.conf.get("text_config") : &ld.conf;
    const std::string mt = tc->get("model_type") ? tc->get("model_type")->str : "";
    if (mt != "qwen4_moe_text" && mt != "qwen4_moe") { err = dir + ": model_type '" + mt + "', not qwen4_moe_text"; return false; }
    if (!ld.open_files()) return false;

    auto N = [&](const char *k, double d) { return tc->n(k, d); };
    Hparams &h = hp;
    h.E = (int) N("hidden_size", 0);
    h.L = (int) N("num_hidden_layers", 0);
    const int n_mtp = (int) N("mtp_num_hidden_layers", 0);
    h.n_block = h.L + n_mtp;
    h.H = (int) N("num_attention_heads", 0);
    h.KV = (int) N("num_key_value_heads", 0);
    h.D = (int) N("head_dim", 0);
    double prf = N("partial_rotary_factor", 1.0);
    double theta = N("rope_theta", 1e7);
    if (const Json *rp = tc->get("rope_parameters")) prf = rp->n("partial_rotary_factor", prf), theta = rp->n("rope_theta", theta);
    h.n_rot = (int) std::lround(h.D * prf);
    h.base = theta;
    h.eps = N("rms_norm_eps", 1e-6);
    h.hc = (int) N("hc_count", 0);
    h.hc_lr = (int) N("hc_lowrank", 0);
    h.IH = (int) N("indexer_n_heads", 0);
    h.ID = (int) N("indexer_head_dim", 0);
    h.top_k = (int) N("indexer_budget", 0);
    h.G = (int) N("indexer_compress_ratio", 4);
    h.d_conv = (int) N("linear_conv_kernel_dim", 0);
    h.S = (int) N("linear_key_head_dim", 0);
    h.HK = (int) N("linear_num_key_heads", 0);
    h.HV = (int) N("linear_num_value_heads", 0);
    h.V = h.HV * h.S;
    h.C = 2 * h.HK * h.S + h.V;
    h.n_exp = (int) N("num_experts", 0);
    h.n_used = (int) N("num_experts_per_tok", 0);
    h.ff_exp = (int) N("moe_intermediate_size", 0);
    h.ff_sh = (int) N("shared_expert_intermediate_size", 0);
    h.norm_topk = N("norm_topk_prob", 1) != 0;
    h.n_vocab = (int) N("vocab_size", 0);
    if ((int) N("linear_value_head_dim", h.S) != h.S || h.HV % std::max(1, h.HK) || h.HV > 64) {
        err = "a qwen4 GDN shape this engine does not handle";
        return false;
    }
    {   // eos: generation_config.json's list (else config's); the first is eos, every one a stop
        Json gc;
        std::string e2;
        const Json *eo = nullptr;
        if (read_json_file(dir + "/generation_config.json", gc, e2)) eo = gc.get("eos_token_id");
        if (!eo) eo = ld.conf.get("eos_token_id");
        if (eo && eo->k == Json::Num) h.stop_ids.push_back((int) eo->num);
        if (eo && eo->k == Json::Arr)
            for (const Json &x : eo->arr) h.stop_ids.push_back((int) x.num);
        h.eos = h.stop_ids.empty() ? -1 : h.stop_ids[0];
    }
    const std::string P = "language_model.model.";
    // the PLE layer: the one holding ple.* (config's ple_layer_ids counts from 1)
    for (int il = 0; il < h.L; ++il)
        if (ld.ts.count(P + "layers." + std::to_string(il) + ".ple.norm_key.weight")) {
            if (h.ple_layer >= 0) { err = "more than one PLE layer"; return false; }
            h.ple_layer = il;
        }
    const std::string PE = P + "layers." + std::to_string(h.ple_layer) + ".ple.ple_embedding.";
    if (h.ple_layer >= 0) {
        h.ngram = (int) N("ngram_size", 0);
        h.ple_hpn = (int) N("heads_per_ngram", 0);
        h.ple_k = (int) N("ple_conv_kernel_size", 0);
        h.ple_eos = (int) N("eos_token_id", 0);
        h.ple_mult = ld.i64s(PE + "layer_multipliers");
        h.ple_off = ld.i64s(PE + "ngram_heads_offsets");
        h.ple_size = ld.i64s(PE + "ngram_heads_vocab_sizes");
        if (!err.empty()) return false;
    }
    if (h.E % 256 || h.D != 256 || h.hc != 4 || h.S != 128 || h.ID != 128 || h.d_conv != 4 || h.n_used > 16 ||
        h.n_exp > 256 || h.n_rot > h.D || h.hc_lr < 0 || h.hc_lr + h.hc > 1024 || n_mtp > 1 ||
        (h.ple_layer >= 0 && (h.ngram < 2 || h.ngram > 4 || h.ple_hpn * (h.ngram - 1) != 16 || h.ple_k < 1 ||
                              (h.ple_k - 1) * h.ngram >= 16 || h.ple_mult.size() < (size_t) h.ngram ||
                              h.ple_off.size() != 16 || h.ple_size.size() != 16)))
        { err = "a qwen4 shape this engine does not handle"; return false; }

    std::vector<std::string> lt;
    if (const Json *l = tc->get("layer_types"))
        for (const Json &x : l->arr) lt.push_back(x.str);
    const int fai = (int) N("full_attention_interval", 4);

    // GGUF value head j is MLX head perm[j] (MLX groups the value heads of a key head together)
    const int rep = h.HV / h.HK;
    std::vector<int> perm(h.HV);
    for (int j = 0; j < h.HV; ++j) perm[j] = (j % h.HK) * rep + j / h.HK;
    auto vrows = [&](int64_t first, int64_t n_before) {   // rows: n_before as-is, then the V value rows permuted
        std::vector<int64_t> r;
        for (int64_t i = 0; i < n_before; ++i) r.push_back(first + i);
        for (int j = 0; j < h.HV; ++j)
            for (int i = 0; i < h.S; ++i) r.push_back(first + n_before + (int64_t) perm[j] * h.S + i);
        return r;
    };

    // a hyper-connection mixer: norm (1 + w), [down ; inject] and up
    auto hcmix = [&](const std::string &b, WRef &norm, WRef *di, WRef &down, WRef &up) {
        norm = ld.norm1p(b + "hc_norm.weight");
        Aff dq, iq, uq;
        if (!ld.aff(b + "input_mix_weight_down", dq) || !ld.aff(b + "input_mix_weight_up", uq)) return;
        if (di) {
            if (!ld.aff(b + "block_inject_weight", iq)) return;
            *di = ld.rows({{&dq, {}}, {&iq, {}}});
        } else {
            down = ld.rows({{&dq, {}}});
        }
        up = ld.rows({{&uq, {}}});
    };

    has_mtp = n_mtp == 1 && ld.ts.count("mtp.fc_embedding.weight");
    const int NL = has_mtp ? h.L + 1 : h.L;
    layers.resize(NL);
    for (int il = 0; il < NL && err.empty(); ++il) {
        Layer &l = layers[il];
        const std::string B = il < h.L ? P + "layers." + std::to_string(il) + "." : "mtp.layers.0.";
        if (il < h.L) {
            l.gdn = il < (int) lt.size() ? lt[il] == "linear_attention" : (il + 1) % fai != 0;
        }
        l.ple = il == h.ple_layer;
        WRef dummy;
        hcmix(B + "attn_hyper_connection.", l.hc_attn_norm, &l.hc_attn_di, dummy, l.hc_attn_up);
        hcmix(B + "mlp_hyper_connection.", l.hc_ffn_norm, &l.hc_ffn_di, dummy, l.hc_ffn_up);
        if (l.gdn) {
            const std::string A = B + "linear_attn.";
            Aff qkv, z, bq, aq, oq;
            if (!ld.aff(A + "in_proj_qkv", qkv) || !ld.aff(A + "in_proj_z", z) || !ld.aff(A + "in_proj_b", bq) ||
                !ld.aff(A + "in_proj_a", aq) || !ld.aff(A + "out_proj", oq))
                break;
            const int64_t qk = 2 * h.HK * h.S;
            if (qkv.M != h.C || z.M != h.V || bq.M != h.HV || aq.M != h.HV || oq.K != h.V || oq.G > 128 || 128 % oq.G) {
                err = A + ": shapes";
                break;
            }
            l.qkvz = ld.rows({{&qkv, vrows(0, qk)}, {&z, vrows(0, 0)}});
            std::vector<int64_t> hperm(perm.begin(), perm.end());
            l.ba = ld.rows({{&bq, hperm}, {&aq, hperm}});
            l.ssm_out = ld.rows({{&oq, {}, perm.data()}});
            std::vector<float> c = ld.floats(A + "conv1d.weight"), cp(c.size());   // [C][d_conv]
            if (c.size() != (size_t) h.C * h.d_conv) { err = A + "conv1d: shape"; break; }
            const std::vector<int64_t> cr = vrows(0, qk);
            for (int64_t r = 0; r < h.C; ++r)
                for (int k = 0; k < h.d_conv; ++k) cp[r * h.d_conv + k] = c[cr[r] * h.d_conv + k];
            l.conv1d = ld.f32(cp, h.d_conv, h.C);
            std::vector<float> al = ld.floats(A + "A_log"), dt = ld.floats(A + "dt_bias"), sa(h.HV), db(h.HV);
            if ((int) al.size() != h.HV || (int) dt.size() != h.HV) { err = A + ": A_log / dt_bias shape"; break; }
            for (int j = 0; j < h.HV; ++j) sa[j] = -std::exp(al[perm[j]]), db[j] = dt[perm[j]];
            l.ssm_a = ld.f32(sa, h.HV);
            l.dt_bias = ld.f32(db, h.HV);
            std::vector<float> nw = ld.floats(A + "norm.weight");
            l.ssm_norm = ld.f32(nw, (int64_t) nw.size());
        } else {
            const std::string A = B + "self_attn.";
            l.wq = ld.quant1(A + "q_proj");
            l.wk = ld.quant1(A + "k_proj");
            l.wv = ld.quant1(A + "v_proj");
            l.wo = ld.quant1(A + "o_proj");
            l.q_norm = ld.norm1p(A + "q_norm.weight");
            l.k_norm = ld.norm1p(A + "k_norm.weight");
            Aff iqk;
            if (!ld.aff(A + "indexer.index_qk_proj", iqk)) break;
            const int64_t nq = (int64_t) h.IH * h.ID;
            if (iqk.M != nq + h.ID) { err = A + "indexer.index_qk_proj: shape"; break; }
            std::vector<int64_t> rq, rk;
            for (int64_t r = 0; r < nq; ++r) rq.push_back(r);
            for (int64_t r = 0; r < h.ID; ++r) rk.push_back(nq + r);
            l.iq_proj = ld.rows({{&iqk, rq}});
            l.ik_proj = ld.rows({{&iqk, rk}});
            l.iq_norm = ld.norm1p(A + "indexer.q_layernorm.weight");
            l.ik_norm = ld.norm1p(A + "indexer.k_layernorm.weight");
        }
        {
            const std::string F = B + "mlp.";
            std::vector<float> r = ld.floats(F + "gate.weight");
            l.router = ld.f32(r, h.E, h.n_exp);
            std::vector<float> sg = ld.floats(F + "shared_expert_gate");
            l.sh_gate_inp = ld.f32(sg, h.E);
            l.gate_exps = ld.quant1(F + "switch_mlp.gate_proj");
            l.up_exps = ld.quant1(F + "switch_mlp.up_proj");
            l.down_exps = ld.quant1(F + "switch_mlp.down_proj");
            l.gate_sh = ld.quant1(F + "shared_expert.gate_proj");
            l.up_sh = ld.quant1(F + "shared_expert.up_proj");
            l.down_sh = ld.quant1(F + "shared_expert.down_proj");
        }
        if (l.ple) {
            const std::string Q = B + "ple.";
            l.ple_key = ld.quant1(Q + "key_proj");
            l.ple_value = ld.quant1(Q + "value_proj");
            std::vector<float> c = ld.floats(Q + "conv1d.weight");
            l.ple_conv = ld.f16(c, h.ple_k, (int64_t) c.size() / std::max(1, h.ple_k));
            l.ple_nk = ld.norm1p(Q + "norm_key.weight");
            l.ple_nq = ld.norm1p(Q + "norm_query.weight");
            l.ple_nc = ld.norm1p(Q + "norm_conv.weight");
        }
    }
    if (!err.empty()) return false;
    if (has_mtp) {
        mtp_enorm = ld.norm1p("mtp.pre_fc_norm_embedding.weight");
        mtp_hnorm = ld.norm1p("mtp.pre_fc_norm_hidden.weight");
        Aff fe, fh;
        if (!ld.aff("mtp.fc_embedding", fe) || !ld.aff("mtp.fc_hidden", fh)) return false;
        mtp_eh = ld.kcat(fe, fh);
        hcmix("mtp.hyper_connection_mixer.", mtp_hc_norm, nullptr, mtp_hc_down, mtp_hc_up);
        if (!err.empty()) return false;
    }
    token_embd = ld.quant1(P + "embed_tokens");
    output = ld.quant1("language_model.lm_head");
    hcmix(P + "hyper_connection_mixer.", out_hc_norm, nullptr, out_hc_down, out_hc_up);
    if (!err.empty()) return false;
    if (token_embd.type != T_A8G64 || token_embd.ne[0] != h.E) { err = "embed_tokens: 8-bit groups of 64 expected"; return false; }
    if (output.ne[1] != h.n_vocab) { err = "lm_head: rows != vocab_size"; return false; }

    if (h.ple_layer >= 0) {   // the table: shards s = 0.. in order, each rows of 128 4-bit values in groups of 32
        const std::string S = PE + "ngram_embedding.shards.";
        std::vector<float> ws = ld.floats(PE + "ngram_embedding.weight_scale");
        ple_wscale = ws.empty() ? 1.f : ws[0];
        err.clear();
        int ns = 0;
        while (ld.ts.count(S + std::to_string(ns) + ".weight")) ++ns;
        if (ns == 0) { err = "the PLE table's shards are missing"; return false; }
        std::vector<Aff> sh(ns);
        std::vector<const STensor *> st(3 * ns);
        for (int s = 0; s < ns; ++s) {
            if (!ld.aff(S + std::to_string(s), sh[s])) return false;
            if (sh[s].bits != 4 || sh[s].G != 32 || sh[s].K != 128 || sh[s].nexp != 1 || sh[s].M != sh[0].M) {
                err = "PLE shard " + std::to_string(s) + ": rows of 128 4-bit values in groups of 32 expected";
                return false;
            }
            st[3 * s] = ld.t(S + std::to_string(s) + ".weight");
            st[3 * s + 1] = ld.t(S + std::to_string(s) + ".scales");
            st[3 * s + 2] = ld.t(S + std::to_string(s) + ".biases");
        }
        ple_shard_rows = (uint32_t) sh[0].M;
        ple_nshard = (uint32_t) ns;
        uint64_t total = (uint64_t) ns * ple_shard_rows;
        for (int i = 0; i < 16; ++i)
            if ((uint64_t) (h.ple_off[i] + h.ple_size[i]) > total) { err = "PLE: a head's rows past the table"; return false; }
        // each file's shard range, page-rounded, as a no-copy buffer
        const uint64_t pg = (uint64_t) getpagesize();
        std::map<int, std::pair<uint64_t, uint64_t>> range;
        for (const STensor *x : st) {
            auto it = range.find(x->file);
            if (it == range.end()) range[x->file] = {x->off, x->off + x->len};
            else it->second.first = std::min(it->second.first, x->off), it->second.second = std::max(it->second.second, x->off + x->len);
        }
        std::map<int, std::pair<int, uint64_t>> tab;   // file -> (tab index, range start)
        for (auto &r : range) {
            const SFile &f = ld.files[r.first];
            const uint64_t a = r.second.first / pg * pg, e = (r.second.second + pg - 1) / pg * pg;
            void *p = mmap(nullptr, e - a, PROT_READ, MAP_SHARED, f.fd, (off_t) a);
            if (p == MAP_FAILED) { err = f.path + ": mmap: " + strerror(errno); return false; }
            id<MTLBuffer> b = m.wrap(p, e - a, err);
            if (!b) return false;
            tab[r.first] = {(int) ple_tabs.size(), a};
            ple_tabs.push_back(b);
            mlx_ple_bytes += e - a;
        }
        if (ple_tabs.size() > 4) { err = "PLE: the shards are spread over more than 4 files"; return false; }
        ple_shards = ld.buf((uint64_t) ns * 32);
        uint64_t *o = (uint64_t *) ple_shards.contents;
        for (int s = 0; s < ns; ++s) {
            const auto &tw = tab[st[3 * s]->file];
            if (tab[st[3 * s + 1]->file].first != tw.first || tab[st[3 * s + 2]->file].first != tw.first) {
                err = "PLE: a shard's arrays are in different files";
                return false;
            }
            o[4 * s] = (uint64_t) tw.first;
            for (int k = 0; k < 3; ++k) o[4 * s + 1 + k] = st[3 * s + k]->off - tw.second;
        }
    }
    mlx_weight_bytes = ld.alloc_bytes;
    return err.empty();
}

}  // namespace abyss
