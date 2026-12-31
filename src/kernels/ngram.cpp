// src/kernels/ngram.cpp - P2.S4: the PLE n-gram hash and the IQ4_NL table read.
//
// See include/strata/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "strata/kernels/ngram.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/platform/direct_file.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include <stdexcept>
#if defined(__GNUC__) || defined(__clang__)
#define STRATA_PLE_PREFETCH(p) __builtin_prefetch(p)
#else
#define STRATA_PLE_PREFETCH(p) (void) (p)
#endif

#if defined(_WIN32)
// `PrefetchVirtualMemory` (memoryapi.h, Windows 8+) is the whole point of the change in `gather` below.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace strata::kernels {

namespace {
/// The A/B arm.  Host-token-path only, so it needs no atomics; see the note on `ple_prefetch_enable`.
bool g_ple_prefetch = true;
}  // namespace

void ple_prefetch_enable(bool on) { g_ple_prefetch = on; }
bool ple_prefetch_enabled() { return g_ple_prefetch; }

PleConsts ple_artifact_consts() {
    // docs/gguf-dump-shard1.txt, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    return c;
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == c.eos;
            ctx[s] = cut ? c.eos : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void q8_0_dequant_row(const uint8_t* row, float* out160, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 34;   // [f16 d | 32 x int8], ggml's block_q8_0
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        for (int j = 0; j < 32; ++j) out160[b * 32 + j] = d * (float) (int8_t) blk[2 + j];
    }
}

void q5_1_dequant_row(const uint8_t* row, float* out160, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 24;   // ggml's block_q5_1
        uint16_t dbits, mbits;
        uint32_t qh;
        std::memcpy(&dbits, blk, 2);
        std::memcpy(&mbits, blk + 2, 2);
        std::memcpy(&qh, blk + 4, 4);
        const float d = f32_from_f16(dbits), m = f32_from_f16(mbits);
        const uint8_t* qs = blk + 8;
        for (int j = 0; j < 16; ++j) {
            const int x0 = (qs[j] & 0x0F) | (int) (((qh >> j) & 1u) << 4);
            const int x1 = (qs[j] >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4);
            out160[b * 32 + j] = d * (float) x0 + m;
            out160[b * 32 + j + 16] = d * (float) x1 + m;
        }
    }
}

void q4_0_dequant_row(const uint8_t* row, float* out160, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;   // ggml's block_q4_0: f16 d | 16 bytes of nibbles, value (q - 8) * d
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) ((qs[j] & 0x0F) - 8);
            out160[b * 32 + j + 16] = d * (float) ((qs[j] >> 4) - 8);
        }
    }
}

void q4_1_dequant_row(const uint8_t* row, float* out160, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 20;   // ggml's block_q4_1: f16 d | f16 m | 16 bytes of nibbles, q * d + m
        uint16_t dbits, mbits;
        std::memcpy(&dbits, blk, 2);
        std::memcpy(&mbits, blk + 2, 2);
        const float d = f32_from_f16(dbits), m = f32_from_f16(mbits);
        const uint8_t* qs = blk + 4;
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) (qs[j] & 0x0F) + m;
            out160[b * 32 + j + 16] = d * (float) (qs[j] >> 4) + m;
        }
    }
}

void q5_0_dequant_row(const uint8_t* row, float* out160, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 22;   // ggml's block_q5_0: f16 d | u32 high bits | 16 bytes of nibbles
        uint16_t dbits;
        uint32_t qh;
        std::memcpy(&dbits, blk, 2);
        std::memcpy(&qh, blk + 2, 4);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 6;
        for (int j = 0; j < 16; ++j) {
            const int x0 = ((qs[j] & 0x0F) | (int) (((qh >> j) & 1u) << 4)) - 16;
            const int x1 = ((qs[j] >> 4) | (int) (((qh >> (j + 16)) & 1u) << 4)) - 16;
            out160[b * 32 + j] = d * (float) x0;
            out160[b * 32 + j + 16] = d * (float) x1;
        }
    }
}

// FP8 E4M3 (fn) codes times the table's one scale (RadixArk's Qwen4-35B-A3B-NVFP4: ModelOpt's FP8 n-gram table, a
// float32 scale): each value e4m3(code) * scale in float32 - the checkpoint's own numbers, nothing re-quantized
void fp8_e4m3_row(const uint8_t* row, float* out160, int n, float scale) {
    static const auto lut = [] {
        std::array<float, 256> t{};
        for (int c = 0; c < 256; ++c) {
            const int e = (c >> 3) & 0xF, m = c & 7;
            const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
            t[(size_t) c] = (e == 15 && m == 7) ? 0.0f : ((c & 0x80) ? -v : v);   // (0x7F / 0xFF, NaN: read as 0)
        }
        return t;
    }();
    for (int i = 0; i < n; ++i) out160[i] = lut[row[i]] * scale;
}

void bf16_row(const uint8_t* row, float* out160, int n) {
    for (int i = 0; i < n; ++i) {
        uint16_t b;
        std::memcpy(&b, row + 2 * i, 2);
        const uint32_t u = (uint32_t) b << 16;
        std::memcpy(&out160[i], &u, 4);
    }
}

void iq4nl_dequant_row(const uint8_t* row, float* out160, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out160[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out160[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}

// PleIo::Ram's load: [off, off + need) of `path` into one page-aligned buffer, by unbuffered 16 MB reads kept 16 deep
// (the table goes straight to its buffer, not through the file cache as well).  `base` / `base_bytes` is the
// allocation, `lead` the table's first byte in it.
static bool ple_load_resident(const std::string& path, uint64_t off, uint64_t need, uint8_t*& base,
                              uint64_t& base_bytes, uint64_t& lead, std::string& err) {
    using strata::platform::DirectFile;
    DirectFile f;
    if (!f.open(path, err)) return false;
    const uint64_t A = DirectFile::alignment();
    const uint64_t a0 = off / A * A, end = off + need - a0;   // (end: relative to a0)
    const uint64_t len = (end + A - 1) / A * A;
    auto* buf = (uint8_t*) DirectFile::alloc_aligned((size_t) len);
    if (buf == nullptr) {
        err = "cannot allocate " + std::to_string(len >> 20) + " MB for the table";
        return false;
    }
    constexpr uint64_t kChunk = 16ull << 20;
    constexpr int kDepth = 16;
    uint64_t next = 0;
    int inflight = 0;
    bool ok = true;
    strata::platform::Completion c[kDepth];
    while (inflight > 0 || (ok && next < len)) {
        while (ok && inflight < kDepth && next < len) {
            const uint32_t l = (uint32_t) std::min<uint64_t>(kChunk, len - next);
            if (!f.submit(a0 + next, buf + next, l, next, err)) { ok = false; break; }
            next += l;
            ++inflight;
        }
        if (inflight == 0) break;
        const int n = f.wait(c, kDepth, -1);
        for (int i = 0; i < n; ++i) {
            if (c[i].tag == DirectFile::WAKE_TAG) continue;
            --inflight;
            const uint64_t at = c[i].tag;
            const uint64_t l = std::min<uint64_t>(kChunk, len - at);
            // (short only at the end of the file, and never short of the table's last byte)
            if (ok && (!c[i].ok || (c[i].bytes < l && at + c[i].bytes < end))) {
                ok = false;
                err = "a table read failed at offset " + std::to_string(a0 + at);
            }
        }
    }
    if (!ok) {
        DirectFile::free_aligned(buf);
        return false;
    }
    base = buf;
    base_bytes = len;
    lead = off - a0;
    return true;
}

// ---------------------------------------------------------------------------------------------------
struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    // PleIo::Ram: the loaded table (data points into it), whether io.pin locked it, the load's seconds
    uint8_t* res = nullptr;
    uint64_t res_bytes = 0;
    bool res_pinned = false;
    void (*unpin)(void*) = nullptr;
    double res_load_s = 0;
    uint64_t n_rows = 0;
    mutable uint64_t bytes_read = 0;
    // Direct mode (plan v0.3 P2): the mapping above is released after the header parse and every row comes
    // from an unbuffered SSD read into `raw`.
    PleIo mode = PleIo::Mmap;
    // the table's type: IQ4_NL (90-byte rows, the original release), Q8_0 (170, e.g. magnitudedev's NVFP4 GGUF), or
    // unsloth's separate engram files (2026-11-04: Q5_1 120, BF16 320 - and IQ4_NL / Q8_0 again)
    enum Kind { kIq4Nl, kQ8_0, kQ5_1, kQ5_0, kQ4_1, kQ4_0, kBf16, kFp8 } kind = kIq4Nl;
    float fp8_scale = 1.0f;   // (kFp8: the table's one scale, qwen4exp.ple.table_scale)
    int rb = PLE_ROW_BYTES;
    int hd = PLE_HEAD_DIM;   // the row width (Flash-Next 160, Qwen4-35B-A3B 128)
    void dq(const uint8_t* row, float* out160) const {
        switch (kind) {
        case kQ8_0: q8_0_dequant_row(row, out160, hd); break;
        case kQ5_1: q5_1_dequant_row(row, out160, hd); break;
        case kQ5_0: q5_0_dequant_row(row, out160, hd); break;
        case kQ4_1: q4_1_dequant_row(row, out160, hd); break;
        case kQ4_0: q4_0_dequant_row(row, out160, hd); break;
        case kBf16: bf16_row(row, out160, hd); break;
        case kFp8: fp8_e4m3_row(row, out160, hd, fp8_scale); break;
        default: iq4nl_dequant_row(row, out160, hd);
        }
    }
    strata::ngram::PleReader reader;
    strata::ngram::PleReader::Ticket ticket;
    bool pending = false;
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * PLE_ROW_BYTES_MAX] = {};
    // issue_batch / collect_batch's one batch in flight, and the prefetches' tickets with their landing buffers
    bool batch_pending = false;
    strata::ngram::PleReader::Ticket batch_ticket;
    std::vector<uint32_t> batch_rows;
    std::vector<uint8_t> batch_raw;
    struct Prefetch {
        strata::ngram::PleReader::Ticket ticket;
        std::vector<uint8_t> raw;
    };
    std::vector<Prefetch> prefetches;
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{});
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io) {
    close();
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [160, 320001536]: ne0 = 160 is the FAST axis, so the ROW index is shape[1] and a row is contiguous.
    // (some converters write every tensor with 4 dimensions, [160, n, 1, 1]: the trailing 1s add no bytes)
    size_t dims = t->shape.size();
    while (dims > 2 && t->shape[dims - 1] == 1) --dims;
    if (dims != 2 || t->shape[0] != (uint64_t) io.head_dim || io.head_dim % 32 != 0 ||
        io.head_dim > PLE_HEAD_DIM) {
        err = "per_layer_token_embd.weight has an unexpected shape (ne0 " + std::to_string(t->shape[0]) +
              ", the model's per-layer input width " + std::to_string(io.head_dim) + ")";
        close();
        return false;
    }
    const int nb = io.head_dim / 32;
    impl_->hd = io.head_dim;
    const std::string ty = t->type_name();
    if (ty == "IQ4_NL") { impl_->kind = Impl::kIq4Nl; impl_->rb = nb * 18; }
    else if (ty == "Q8_0") { impl_->kind = Impl::kQ8_0; impl_->rb = nb * 34; }
    else if (ty == "Q5_1") { impl_->kind = Impl::kQ5_1; impl_->rb = nb * 24; }
    else if (ty == "Q5_0") { impl_->kind = Impl::kQ5_0; impl_->rb = nb * 22; }   // (ggml-org's Qwen4 Q4_K_M)
    else if (ty == "Q4_1") { impl_->kind = Impl::kQ4_1; impl_->rb = nb * 20; }   // (AtomicChat's Qwen4 AD-IQ4_XS)
    else if (ty == "Q4_0") { impl_->kind = Impl::kQ4_0; impl_->rb = nb * 18; }   // (soyaakinohara's Qwen4 MXFP4 mix)
    else if (ty == "BF16") { impl_->kind = Impl::kBf16; impl_->rb = io.head_dim * 2; }
    else if (ty == "F8_E4M3") {   // (tools/q4_nvfp4_convert.py: the codes, and the scale as a key beside them)
        const strata::MetaValue* sc = impl_->file->get("qwen4exp.ple.table_scale");
        if (sc == nullptr || !sc->is_num() || !(sc->num() > 0)) {
            err = "per_layer_token_embd.weight is F8_E4M3 but the file has no qwen4exp.ple.table_scale";
            close();
            return false;
        }
        impl_->kind = Impl::kFp8;
        impl_->fp8_scale = (float) sc->num();
        impl_->rb = io.head_dim;
    }
    else {
        err = "per_layer_token_embd.weight is " + ty + ", not IQ4_NL, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, BF16 or F8_E4M3";
        close();
        return false;
    }
    impl_->n_rows = t->shape[1];
    impl_->data = impl_->file->tensor_data(*t);

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1;
    if (alone ? need != have : t->offset + need > have) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, impl_->rb, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = buf;
        close();
        return false;
    }
    if (io.mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                (uint32_t) impl_->rb)) {
            close();
            return false;
        }
        impl_->n_rows = n_rows;
    }
    if (io.mode == PleIo::Ram) {
        // (the mapping goes first, as for Direct: a live section on the file serializes unbuffered reads)
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        const double t0 = strata::platform::now_us();
        uint64_t lead = 0;
        if (!ple_load_resident(gguf_path, table_offset, need, impl_->res, impl_->res_bytes, lead, err)) {
            err = "loading the table into RAM: " + err;
            close();
            return false;
        }
        impl_->data = impl_->res + lead;
        impl_->n_rows = n_rows;
        if (io.pin != nullptr && io.pin(impl_->res, (size_t) impl_->res_bytes)) {
            impl_->res_pinned = true;
            impl_->unpin = io.unpin;
        }
        impl_->res_load_s = (strata::platform::now_us() - t0) * 1e-6;
    }
    impl_->mode = io.mode;
    return true;
}

void PleTable::close() {
    impl_->reader.close();   // (drains the reads in flight before their buffers below go)
    impl_->pending = false;
    impl_->batch_pending = false;
    impl_->prefetches.clear();
    impl_->mode = PleIo::Mmap;
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    if (impl_->res != nullptr) {
        if (impl_->res_pinned && impl_->unpin != nullptr) impl_->unpin(impl_->res);
        strata::platform::DirectFile::free_aligned(impl_->res);
    }
    impl_->res = nullptr;
    impl_->res_bytes = 0;
    impl_->res_pinned = false;
    impl_->unpin = nullptr;
    impl_->n_rows = 0;
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open(); }
PleIo PleTable::mode() const { return impl_->mode; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
int PleTable::head_dim() const { return impl_->hd; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }
uint64_t PleTable::resident_bytes() const { return impl_->res != nullptr ? impl_->res_bytes : 0; }
bool PleTable::resident_pinned() const { return impl_->res_pinned; }
double PleTable::resident_load_s() const { return impl_->res_load_s; }
uint64_t PleTable::table_bytes() const { return impl_->n_rows * (uint64_t) impl_->rb; }

void PleTable::read_row(uint32_t row, float* out160) const {
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        uint8_t raw[PLE_ROW_BYTES_MAX];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out160, 0, (size_t) impl_->hd * sizeof(float));
            return;
        }
        impl_->dq(raw, out160);
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out160, 0, (size_t) impl_->hd * sizeof(float));
        return;
    }
    impl_->dq(impl_->data + (size_t) row * impl_->rb, out160);
    impl_->bytes_read += impl_->rb;
}

bool PleTable::issue(const uint32_t* rows16) {
    std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
    if (impl_->mode == PleIo::Direct) {
        if (impl_->pending) return false;              // one token in flight per table
        impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
        impl_->pending = true;
        return true;
    }
#if defined(_WIN32)
    if (impl_->mode == PleIo::Mmap && impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
    impl_->pending = true;
    return true;
}

bool PleTable::collect(float* out2560, std::string& err) {
    if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
    impl_->pending = false;
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->ticket, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            impl_->dq(impl_->raw + (size_t) h * impl_->rb, out2560 + (size_t) h * impl_->hd);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return true;
    }
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out2560 + (size_t) h * impl_->hd);
    return true;
}

int PleTable::row_bytes() const { return impl_->rb; }
int PleTable::row_type() const {
    if (impl_->mode != PleIo::Ram || impl_->res == nullptr) return -1;
    switch (impl_->kind) {
    case Impl::kIq4Nl: return 20;
    case Impl::kQ8_0: return 8;
    default: return -1;   // (the separate engram files' other types: gather_batch)
    }
}
void PleTable::gather_raw(const uint32_t* rows, size_t t0, size_t t1, uint8_t* out) const {
    // (every row a cache miss, most of them a TLB miss too: asked for 24 rows ahead; a row outside the table: zeros,
    // which decode to zeros in every type row_type names - as gather_batch)
    const size_t rb = (size_t) impl_->rb, n1 = t1 * PLE_N_HEADS;
    for (size_t i = t0 * PLE_N_HEADS; i < n1; ++i) {
        if (i + 24 < n1 && rows[i + 24] < impl_->n_rows) {
            const uint8_t* p = impl_->data + (size_t) rows[i + 24] * rb;
            STRATA_PLE_PREFETCH(p);
            STRATA_PLE_PREFETCH(p + rb - 1);
        }
        if (rows[i] < impl_->n_rows) std::memcpy(out + i * rb, impl_->data + (size_t) rows[i] * rb, rb);
        else std::memset(out + i * rb, 0, rb);
    }
}
bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    if (impl_->mode == PleIo::Direct) {
        std::vector<uint8_t> raw(n * impl_->rb);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i) impl_->dq(raw.data() + i * impl_->rb, out + i * impl_->hd);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    // a prompt chunk's rows out of a table in RAM: a cache miss each (a 32K chunk: 524K rows, 130 ms on one thread, the
    // GPU waiting), so over threads
    const size_t nt = std::min<size_t>({n / 4096, (size_t) std::max(1u, std::thread::hardware_concurrency() / 2), 16});
    if (nt < 2 || impl_->data == nullptr) {
        for (size_t i = 0; i < n; ++i) read_row(rows[i], out + i * impl_->hd);
        return true;
    }
    const auto part = [&](size_t a, size_t b) {
        for (size_t i = a; i < b; ++i) {
            if (i + 16 < b && rows[i + 16] < impl_->n_rows) STRATA_PLE_PREFETCH(impl_->data + (size_t) rows[i + 16] * impl_->rb);
            if (rows[i] < impl_->n_rows) impl_->dq(impl_->data + (size_t) rows[i] * impl_->rb, out + i * impl_->hd);
            else std::memset(out + i * impl_->hd, 0, (size_t) impl_->hd * sizeof(float));
        }
    };
    std::vector<std::thread> th;
    for (size_t k = 1; k < nt; ++k) th.emplace_back(part, n * k / nt, n * (k + 1) / nt);
    part(0, n / nt);
    for (auto& t : th) t.join();
    impl_->bytes_read += (uint64_t) n * impl_->rb;
    return true;
}

bool PleTable::issue_batch(const uint32_t* rows, size_t n_tokens) {
    if (impl_->batch_pending) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    impl_->batch_rows.assign(rows, rows + n);
    impl_->batch_pending = true;
    if (impl_->mode == PleIo::Direct) {
        impl_->batch_raw.resize(n * impl_->rb);
        impl_->batch_ticket = impl_->reader.issue(impl_->batch_rows.data(), n, impl_->batch_raw.data());
    }
    return true;
}

bool PleTable::collect_batch(float* out, std::string& err) {
    if (!impl_->batch_pending) { err = "PleTable::collect_batch without issue_batch"; return false; }
    impl_->batch_pending = false;
    const size_t n = impl_->batch_rows.size();
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->batch_ticket, err)) return false;
        for (size_t i = 0; i < n; ++i)
            impl_->dq(impl_->batch_raw.data() + i * impl_->rb, out + i * impl_->hd);
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    for (size_t i = 0; i < n; ++i) read_row(impl_->batch_rows[i], out + i * impl_->hd);
    return true;
}

void PleTable::prefetch(const uint32_t* rows, size_t n) {
    if (impl_->mode != PleIo::Direct || n == 0) return;
    Impl::Prefetch f;
    f.raw.resize(n * impl_->rb);
    f.ticket = impl_->reader.issue(rows, n, f.raw.data());
    impl_->prefetches.push_back(std::move(f));
}

void PleTable::reap_prefetches() {
    std::string err;
    for (Impl::Prefetch& f : impl_->prefetches) (void) impl_->reader.collect(f.ticket, err);   // (a failed read: the
    impl_->prefetches.clear();                                                                 // gather reads it again)
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const strata::ngram::ReaderStats& s = impl_->reader.stats();
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out2560) const {
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out2560, err)) {
            std::fprintf(stderr, "PleTable::gather: %s\n", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out2560, 0, (size_t) PLE_N_HEADS * impl_->hd * sizeof(float));
        }
        return;
    }
    // ================================ SIXTEEN SERIAL PAGE FAULTS, MEASURED ================================
    //
    // **THIS COST 2.10-2.61 ms PER TOKEN AND HAD NEVER BEEN IN THE PLAN'S BUDGET AT ALL.**  The round-309
    // `token host phases` line put it second behind the layer loop among avoidable terms, and the arithmetic
    // says why: the table is 320,001,536 rows of `PLE_ROW_BYTES` = 90 B in a 26.8 GB mapping, so the sixteen
    // rows a token needs are 1,440 B - **0.5 MB/s**.  That is not bandwidth, it is latency: sixteen reads into
    // sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME, and on this machine the PLE
    // shard is 26.8 GB against 63 GB of RAM that the 31.6 GB expert arena is also competing for, so they are
    // not in the OS cache.  Sixteen serial NVMe reads at ~150 us is 2.4 ms, which is the measurement.
    //
    // `PrefetchVirtualMemory` issues all sixteen in ONE call and lets them complete in parallel.  It is a hint
    // and cannot change the answer - a range it does not fetch is simply faulted in by the read that follows -
    // so the only risk is that it does nothing.
#if defined(_WIN32)
    if (impl_->mode == PleIo::Mmap && impl_->data != nullptr && g_ple_prefetch) {
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            // Out-of-range rows are handled by `read_row` as zeros and have no address to prefetch.
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
    }
#endif
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out2560 + (size_t) h * impl_->hd);
}

}  // namespace strata::kernels
