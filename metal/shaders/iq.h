// iq.h - ggml's IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S super-blocks (256 weights, the fp16 d first), read 8 weights at a
// time: the unit j (32 weights, 0..7) of a block has 4 groups l of 8.  g8 gives a group's scale and its 8 grid values
// with their signs; a weight is scale x value, the same float product as ggml's dequantize_row_iq* (so a dequantized
// weight is bit-exact).  gemv.metal's dot32 and mm.metal's deq16 both read the bytes through g8.
// Layouts (ggml-common.h's block_iq*; the grids are iq_tables.h):
//   IQ2_XXS  66 B: d, ushort qs[32]: a unit is 2 words: word 0's bytes are the 4 groups' indices into iq2xxs_grid,
//            word 1's bits 7l..7l+6 the group's sign index, bits 28..31 the unit's scale s: d (0.5 + s) / 4
//   IQ2_XS   74 B: d, ushort qs[32] (a group: bits 0..8 the iq2xs_grid index, 9..15 the sign index), uchar scales[8]
//            (a unit's byte: groups 0-1 the low nibble, 2-3 the high; d (0.5 + s) / 4)
//   IQ2_S    82 B: d, uchar qs[32] (a group's low 8 index bits), uchar signs[32] (a group's 8 sign bits as they are),
//            uchar qh[8] (a unit's byte: 2 high index bits a group, into iq2s_grid's 1024), uchar scales[8] (as IQ2_XS)
//   IQ3_XXS  98 B: d, uchar qs[64] (2 indices a group into iq3xxs_grid, 4 values each), then a word a unit: the sign
//            indices as IQ2_XXS's word 1 and the scale d (0.5 + s) / 2
//   IQ3_S   110 B: d, uchar qs[64] (a group's 2 indices, low 8 bits), uchar qh[8] (a unit's byte: the indices' 9th
//            bits, 2 a group), uchar signs[32] (a group's 8 sign bits as they are), uchar scales[4] (a nibble a unit,
//            the low one for the even unit): d (1 + 2 s), into iq3s_grid's 512 (4 values each)
// A sign index i (7 bits) stands for the 8 signs i | parity(i) << 7 (ggml's ksigns_iq2xs; computed here, the tests
// check it against the table).
#pragma once
#include "iq_tables.h"

static inline uint iq_signs(uint i) { return i | ((popcount(i) & 1u) << 7); }
// 8 grid bytes (a uint2), negated where the sign bit is set
static inline void iq_apply(uint2 g, uint sg, thread float4 &lo, thread float4 &hi) {
    lo = float4(as_type<uchar4>(g.x));
    hi = float4(as_type<uchar4>(g.y));
    lo = select(lo, -lo, bool4(sg & 1u, sg & 2u, sg & 4u, sg & 8u));
    hi = select(hi, -hi, bool4(sg & 16u, sg & 32u, sg & 64u, sg & 128u));
}
static inline uint iq_u16(device const uchar *p) { return (uint) p[0] | ((uint) p[1] << 8); }
static inline uint iq_u32(device const uchar *p) { return iq_u16(p) | (iq_u16(p + 2) << 16); }

struct IqXXS2 {
    enum { BYTES = 66 };
    static float g8(device const uchar *b, uint j, uint l, thread float4 &lo, thread float4 &hi) {
        const float d = (float) *(device const half *) b;
        device const uchar *q = b + 2 + 8 * j;
        const uint w1 = iq_u32(q + 4);
        const ulong g = iq2xxs_grid[q[l]];
        iq_apply(uint2((uint) g, (uint) (g >> 32)), iq_signs((w1 >> (7 * l)) & 127u), lo, hi);
        return d * (0.5f + (float) (w1 >> 28)) * 0.25f;
    }
};
struct IqXS2 {
    enum { BYTES = 74 };
    static float g8(device const uchar *b, uint j, uint l, thread float4 &lo, thread float4 &hi) {
        const float d = (float) *(device const half *) b;
        const uint v = iq_u16(b + 2 + 8 * j + 2 * l);
        const ulong g = iq2xs_grid[v & 511u];
        iq_apply(uint2((uint) g, (uint) (g >> 32)), iq_signs(v >> 9), lo, hi);
        return d * (0.5f + (float) ((b[66 + j] >> (4 * (l >> 1))) & 15u)) * 0.25f;
    }
};
struct IqS2 {
    enum { BYTES = 82 };
    static float g8(device const uchar *b, uint j, uint l, thread float4 &lo, thread float4 &hi) {
        const float d = (float) *(device const half *) b;
        const uint idx = (uint) b[2 + 4 * j + l] | (((uint) b[66 + j] << (8 - 2 * l)) & 0x300u);
        const ulong g = iq2s_grid[idx];
        iq_apply(uint2((uint) g, (uint) (g >> 32)), b[34 + 4 * j + l], lo, hi);
        return d * (0.5f + (float) ((b[74 + j] >> (4 * (l >> 1))) & 15u)) * 0.25f;
    }
};
struct IqXXS3 {
    enum { BYTES = 98 };
    static float g8(device const uchar *b, uint j, uint l, thread float4 &lo, thread float4 &hi) {
        const float d = (float) *(device const half *) b;
        device const uchar *q = b + 2 + 8 * j + 2 * l;
        const uint w = iq_u32(b + 66 + 4 * j);
        iq_apply(uint2(iq3xxs_grid[q[0]], iq3xxs_grid[q[1]]), iq_signs((w >> (7 * l)) & 127u), lo, hi);
        return d * (0.5f + (float) (w >> 28)) * 0.5f;
    }
};
struct IqS3 {
    enum { BYTES = 110 };
    static float g8(device const uchar *b, uint j, uint l, thread float4 &lo, thread float4 &hi) {
        const float d = (float) *(device const half *) b;
        device const uchar *q = b + 2 + 8 * j + 2 * l;
        const uint h = b[66 + j];
        const uint i0 = (uint) q[0] | ((h << (8 - 2 * l)) & 256u), i1 = (uint) q[1] | ((h << (7 - 2 * l)) & 256u);
        iq_apply(uint2(iq3s_grid[i0], iq3s_grid[i1]), b[74 + 4 * j + l], lo, hi);
        return d * (float) (1u + 2u * ((b[106 + (j >> 1)] >> (4 * (j & 1))) & 15u));
    }
};
