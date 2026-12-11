// gguf.cpp - see gguf.h.
#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>

namespace abyss {

const char *type_name(uint32_t t) {
    switch (t) {
        case T_F32: return "F32";
        case T_F16: return "F16";
        case T_Q4_0: return "Q4_0";
        case T_Q4_1: return "Q4_1";
        case T_Q5_0: return "Q5_0";
        case T_Q5_1: return "Q5_1";
        case T_Q8_0: return "Q8_0";
        case T_Q8_1: return "Q8_1";
        case T_Q2_K: return "Q2_K";
        case T_Q3_K: return "Q3_K";
        case T_Q4_K: return "Q4_K";
        case T_Q5_K: return "Q5_K";
        case T_Q6_K: return "Q6_K";
        case T_Q8_K: return "Q8_K";
        case T_IQ2_XXS: return "IQ2_XXS";
        case T_IQ2_XS: return "IQ2_XS";
        case T_IQ3_XXS: return "IQ3_XXS";
        case T_IQ1_S: return "IQ1_S";
        case T_IQ4_NL: return "IQ4_NL";
        case T_IQ3_S: return "IQ3_S";
        case T_IQ2_S: return "IQ2_S";
        case T_IQ4_XS: return "IQ4_XS";
        case T_I8: return "I8";
        case T_I16: return "I16";
        case T_I32: return "I32";
        case T_I64: return "I64";
        case T_F64: return "F64";
        case T_IQ1_M: return "IQ1_M";
        case T_BF16: return "BF16";
        case T_A4G64: return "A4G64";
        case T_A6G64: return "A6G64";
        case T_A8G64: return "A8G64";
        case T_A8G128: return "A8G128";
        case T_A4G32: return "A4G32";
        default: return "?";
    }
}

void type_block(uint32_t t, int64_t &be, int64_t &bb) {
    be = 1; bb = 0;
    switch (t) {
        case T_F32: bb = 4; break;
        case T_F16: case T_BF16: bb = 2; break;
        case T_Q4_0: be = 32; bb = 18; break;
        case T_Q4_1: be = 32; bb = 20; break;
        case T_Q5_0: be = 32; bb = 22; break;
        case T_Q5_1: be = 32; bb = 24; break;
        case T_Q8_0: be = 32; bb = 34; break;
        case T_Q8_1: be = 32; bb = 36; break;
        case T_Q2_K: be = 256; bb = 84; break;
        case T_Q3_K: be = 256; bb = 110; break;
        case T_Q4_K: be = 256; bb = 144; break;
        case T_Q5_K: be = 256; bb = 176; break;
        case T_Q6_K: be = 256; bb = 210; break;
        case T_Q8_K: be = 256; bb = 292; break;
        case T_IQ2_XXS: be = 256; bb = 66; break;
        case T_IQ2_XS: be = 256; bb = 74; break;
        case T_IQ3_XXS: be = 256; bb = 98; break;
        case T_IQ1_S: be = 256; bb = 50; break;
        case T_IQ4_NL: be = 32; bb = 18; break;
        case T_IQ3_S: be = 256; bb = 110; break;
        case T_IQ2_S: be = 256; bb = 82; break;
        case T_IQ4_XS: be = 256; bb = 136; break;
        case T_I8: bb = 1; break;
        case T_I16: bb = 2; break;
        case T_I32: bb = 4; break;
        case T_I64: case T_F64: bb = 8; break;
        case T_IQ1_M: be = 256; bb = 56; break;
        case T_A4G64: be = 64; bb = 4 + 32; break;
        case T_A6G64: be = 64; bb = 4 + 48; break;
        case T_A8G64: be = 64; bb = 4 + 64; break;
        case T_A8G128: be = 128; bb = 4 + 128; break;
        case T_A4G32: be = 32; bb = 4 + 16; break;
        default: be = 0; bb = 0; break;
    }
}

uint64_t Tensor::row_bytes() const {
    int64_t be, bb;
    type_block(type, be, bb);
    return be ? (uint64_t) (ne[0] / be * bb) : 0;
}

namespace {
struct Rd {
    const uint8_t *p, *end;
    bool bad = false;
    template <class T> T get() {
        T v{};
        if (p + sizeof(T) > end) { bad = true; return v; }
        memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        uint64_t n = get<uint64_t>();
        if (bad || n > (uint64_t) (end - p)) { bad = true; return {}; }
        std::string s((const char *) p, n);
        p += n;
        return s;
    }
    void skip_str() {
        uint64_t n = get<uint64_t>();
        if (bad || n > (uint64_t) (end - p)) { bad = true; return; }
        p += n;
    }
};

bool read_value(Rd &r, uint32_t t, Value &v, int depth) {
    switch (t) {
        case 0: v.kind = Value::INT; v.i = r.get<uint8_t>(); break;
        case 1: v.kind = Value::INT; v.i = r.get<int8_t>(); break;
        case 2: v.kind = Value::INT; v.i = r.get<uint16_t>(); break;
        case 3: v.kind = Value::INT; v.i = r.get<int16_t>(); break;
        case 4: v.kind = Value::INT; v.i = r.get<uint32_t>(); break;
        case 5: v.kind = Value::INT; v.i = r.get<int32_t>(); break;
        case 6: v.kind = Value::FLOAT; v.f = r.get<float>(); break;
        case 7: v.kind = Value::BOOL; v.i = r.get<uint8_t>() != 0; break;
        case 8: v.kind = Value::STR; v.s = r.str(); break;
        case 10: v.kind = Value::INT; v.i = (int64_t) r.get<uint64_t>(); break;
        case 11: v.kind = Value::INT; v.i = r.get<int64_t>(); break;
        case 12: v.kind = Value::FLOAT; v.f = r.get<double>(); break;
        case 9: {
            if (depth > 2) return false;
            uint32_t at = r.get<uint32_t>();
            uint64_t n = r.get<uint64_t>();
            v.kind = Value::ARR;
            v.arr_len = n;
            if (at == 8 && n > 4096) {                 // the vocabulary / merges: not needed, skipped
                for (uint64_t i = 0; i < n && !r.bad; ++i) r.skip_str();
                break;
            }
            if (n > (1u << 24)) return false;
            v.arr.resize(n);
            for (uint64_t i = 0; i < n && !r.bad; ++i)
                if (!read_value(r, at, v.arr[i], depth + 1)) return false;
            break;
        }
        default: return false;
    }
    return !r.bad;
}
}  // namespace

Gguf::~Gguf() {
    if (base_) munmap(base_, map_size_);
    if (fd_ >= 0) close(fd_);
}

bool Gguf::open(const std::string &path, std::string &err) {
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) { err = path + ": " + strerror(errno); return false; }
    struct stat st;
    if (fstat(fd_, &st) != 0) { err = path + ": stat failed"; return false; }
    size_ = (uint64_t) st.st_size;
    const uint64_t page = (uint64_t) getpagesize();
    map_size_ = (size_ + page - 1) / page * page;
    void *m = mmap(nullptr, map_size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (m == MAP_FAILED) { err = path + ": mmap: " + strerror(errno); return false; }
    base_ = (uint8_t *) m;

    Rd r{base_, base_ + size_};
    if (r.get<uint32_t>() != 0x46554747u) { err = path + ": not a GGUF file"; return false; }
    uint32_t ver = r.get<uint32_t>();
    if (ver < 2 || ver > 3) { err = path + ": GGUF version " + std::to_string(ver); return false; }
    uint64_t nt = r.get<uint64_t>(), nkv = r.get<uint64_t>();
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = r.str();
        uint32_t t = r.get<uint32_t>();
        Value v;
        if (r.bad || !read_value(r, t, v, 0)) { err = path + ": bad metadata at " + k; return false; }
        kv_[k] = std::move(v);
    }
    tensors_.resize(nt);
    for (uint64_t i = 0; i < nt; ++i) {
        Tensor &t = tensors_[i];
        t.name = r.str();
        t.n_dims = (int) r.get<uint32_t>();
        if (t.n_dims < 1 || t.n_dims > 4) { err = path + ": bad tensor " + t.name; return false; }
        for (int d = 0; d < t.n_dims; ++d) t.ne[d] = (int64_t) r.get<uint64_t>();
        t.type = r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        if (r.bad) { err = path + ": truncated tensor table"; return false; }
        int64_t be, bb;
        type_block(t.type, be, bb);
        if (!be) { err = path + ": unknown type " + std::to_string(t.type) + " of " + t.name; return false; }
        t.nbytes = (uint64_t) (t.nelements() / be * bb);
        by_name_[t.name] = i;
    }
    const uint64_t align = (uint64_t) get_int("general.alignment", 32);
    uint64_t data = (uint64_t) (r.p - base_);
    data = (data + align - 1) / align * align;
    for (Tensor &t : tensors_) {
        t.offset += data;
        if (t.offset + t.nbytes > size_) { err = path + ": tensor " + t.name + " past the end"; return false; }
    }
    return true;
}

const Value *Gguf::get(const std::string &key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}
int64_t Gguf::get_int(const std::string &key, int64_t def) const {
    const Value *v = get(key);
    return v && v->kind != Value::ARR && v->kind != Value::STR ? v->as_int() : def;
}
double Gguf::get_f64(const std::string &key, double def) const {
    const Value *v = get(key);
    return v && v->kind != Value::ARR && v->kind != Value::STR ? v->as_f64() : def;
}
std::string Gguf::get_str(const std::string &key, const std::string &def) const {
    const Value *v = get(key);
    return v && v->kind == Value::STR ? v->s : def;
}
std::vector<int64_t> Gguf::get_ints(const std::string &key) const {
    std::vector<int64_t> out;
    const Value *v = get(key);
    if (v && v->kind == Value::ARR)
        for (const Value &e : v->arr) out.push_back(e.as_int());
    return out;
}
const Tensor *Gguf::tensor(const std::string &name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

}  // namespace abyss
