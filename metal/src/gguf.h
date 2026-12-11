// gguf.h - a read-only GGUF view over an mmap of the whole file (no copies: tensor data stays in the mapping,
// which mtl.mm wraps as one no-copy MTLBuffer).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace abyss {

enum GgmlType : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22,
    T_IQ4_XS = 23, T_I8 = 24, T_I16 = 25, T_I32 = 26, T_I64 = 27, T_F64 = 28, T_IQ1_M = 29, T_BF16 = 30,
    // MLX affine (docs/metal/MLX.ja.md), repacked at load: a block of G elements is {bf16 scale, bf16 bias, the G BITS-bit
    // values low bits first}; w = scale q + bias.  Not GGUF types: ids past GGUF's
    T_A4G64 = 200, T_A6G64 = 201, T_A8G64 = 202, T_A8G128 = 203, T_A4G32 = 204,
};

const char *type_name(uint32_t t);
// elements per block, bytes per block (0, 0 for a type this engine does not know)
void type_block(uint32_t t, int64_t &blk_elems, int64_t &blk_bytes);

struct Tensor {
    std::string name;
    uint32_t type = 0;
    int n_dims = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    uint64_t offset = 0;      // from the start of the file (data section + the tensor's offset)
    uint64_t nbytes = 0;
    int64_t nelements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    uint64_t row_bytes() const;   // bytes of one ne[0] row
};

// a metadata value: scalars as int / float / bool, strings, arrays of those
struct Value {
    enum Kind { NONE, INT, FLOAT, BOOL, STR, ARR } kind = NONE;
    int64_t i = 0;
    double f = 0;
    std::string s;
    std::vector<Value> arr;
    uint64_t arr_len = 0;     // the length even when a long string array was skipped
    int64_t as_int() const { return kind == FLOAT ? (int64_t) f : kind == BOOL ? (i != 0) : i; }
    double as_f64() const { return kind == FLOAT ? f : (double) i; }
};

class Gguf {
public:
    ~Gguf();
    bool open(const std::string &path, std::string &err);
    const std::string &path() const { return path_; }
    const uint8_t *data() const { return base_; }
    uint64_t file_size() const { return size_; }
    uint64_t map_size() const { return map_size_; }   // rounded up to the page

    const Value *get(const std::string &key) const;
    int64_t get_int(const std::string &key, int64_t def) const;
    double get_f64(const std::string &key, double def) const;
    std::string get_str(const std::string &key, const std::string &def) const;
    std::vector<int64_t> get_ints(const std::string &key) const;

    const Tensor *tensor(const std::string &name) const;
    const std::vector<Tensor> &tensors() const { return tensors_; }

private:
    std::string path_;
    int fd_ = -1;
    uint8_t *base_ = nullptr;
    uint64_t size_ = 0, map_size_ = 0;
    std::map<std::string, Value> kv_;
    std::vector<Tensor> tensors_;
    std::map<std::string, size_t> by_name_;
};

}  // namespace abyss
