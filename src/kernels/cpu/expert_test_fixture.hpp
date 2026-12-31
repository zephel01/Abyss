#pragma once

// Deterministic, pack-free Q2_0 expert fixtures for the CPU tests.  This is test-only code: it writes the
// published planar code/scale layout directly and never reads a model or a pack.
#include "strata/kernels/cpu/expert.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::kernels::cpu::synthetic {

inline uint32_t next_u32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

inline void put_half(uint8_t* p, uint16_t h) { std::memcpy(p, &h, 2); }

inline uint16_t half_at(const std::vector<uint8_t>& blob, size_t offset) {
    uint16_t h;
    std::memcpy(&h, blob.data() + offset, 2);
    return h;
}

inline size_t scale_offset(size_t index) { return O_GU_SCALES + index * 2; }
inline size_t down_scale_offset(size_t index) { return O_D_SCALES + index * 2; }

inline void make_blob(std::vector<uint8_t>& blob, uint32_t seed) {
    blob.assign(BLOB, 0);
    uint32_t state = seed;
    for (size_t i = 0; i < O_GU_SCALES; ++i) blob[i] = (uint8_t) next_u32(state);

    size_t scale = 0;
    for (size_t i = O_GU_SCALES; i < BLOB; i += 2, ++scale) {
        uint16_t h = (uint16_t) (0x1C00u + (next_u32(state) & 0x07FFu));
        // Keep the fixture finite while exercising zero, subnormal, and signed-subnormal scales in the real kernel.
        if (scale % 128 == 0) h = 0x0001;
        else if (scale % 131 == 0) h = 0x0000;
        else if (scale % 137 == 0) h = 0x8001;
        put_half(blob.data() + i, h);
    }
}

inline void make_activation(std::vector<float>& x, uint32_t seed) {
    x.resize(H);
    uint32_t state = seed;
    for (int i = 0; i < H; ++i) {
        const int v = (int) (next_u32(state) & 0xFFu) - 128;
        x[(size_t) i] = (float) v * 0.015625f;
        if (i % 31 == 0) x[(size_t) i] = 0.f;
        if (i % 47 == 0) x[(size_t) i] = 0.5f;
    }
}

inline uint64_t digest(const std::vector<uint8_t>& blob) {
    uint64_t h = 14695981039346656037ull;
    for (const uint8_t b : blob) {
        h ^= b;
        h *= 1099511628211ull;
    }
    return h;
}

}  // namespace strata::kernels::cpu::synthetic
