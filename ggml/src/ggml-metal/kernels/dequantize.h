#pragma once

#include "common.h"

#define GGML_COMMON_DECL_METAL
#define GGML_COMMON_IMPL_METAL
#if defined(GGML_METAL_EMBED_LIBRARY)
__embed_ggml-common.h__
#else
#include "ggml-common.h"
#endif

#define QK_NL 16 // shared by mul_mm and get_rows_q instantiations

// NOTE: this is not dequantizing - we are simply fitting the template
template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4>
void dequantize_f32_t4(device const float4 * src, short il, thread type4 & reg) {
    reg = (type4)(*src);
}

template <typename type4x4>
void dequantize_bf16e(device const bf16e4x4 * src, short il, thread type4x4 & reg) {
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        const float4 f = as_type<float4>(uint4(src->b[i]) << 16);
        reg[i][0] = f.x;
        reg[i][1] = f.y;
        reg[i][2] = f.z;
        reg[i][3] = f.w;
    }
}

template <typename type4>
void dequantize_bf16e_t4(device const bf16e4 * src, short il, thread type4 & reg) {
    reg = (type4) as_type<float4>(uint4(src->b) << 16);
}

template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4>
void dequantize_f16_t4(device const half4 * src, short il, thread type4 & reg) {
    reg = (type4)(*(src));
}

#if defined(GGML_METAL_HAS_BF16)
template <typename type4x4>
void dequantize_bf16(device const bfloat4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4>
void dequantize_bf16_t4(device const bfloat4 * src, short il, thread type4 & reg) {
    reg = (type4)(*(src));
}
#endif

#define QK_F8_E4M3 32
typedef struct {
    uint8_t qs[QK_F8_E4M3];
} block_f8_e4m3;

template <typename type4x4>
void dequantize_f8_e4m3(device const block_f8_e4m3 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * q = xb->qs + 16*il;

    half4x4 reg_h;

    for (int i = 0; i < 4; ++i) {
        reg_h[i] = half4(
            f8_e4m3_to_fp16(q[4*i + 0]),
            f8_e4m3_to_fp16(q[4*i + 1]),
            f8_e4m3_to_fp16(q[4*i + 2]),
            f8_e4m3_to_fp16(q[4*i + 3]));
    }

    reg = (type4x4) reg_h;
}

template <typename type4>
void dequantize_f8_e4m3_t4(device const block_f8_e4m3 * xb, short il, thread type4 & reg) {
    device const uint8_t * q = xb->qs + 4*il;

    reg = (type4) half4(
        f8_e4m3_to_fp16(q[0]),
        f8_e4m3_to_fp16(q[1]),
        f8_e4m3_to_fp16(q[2]),
        f8_e4m3_to_fp16(q[3]));
}

template <typename type4x4>
void dequantize_q1_0(device const block_q1_0 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * qs = xb->qs;
    const float d = xb->d;
    const float neg_d = -d;

    const int byte_offset = il * 2;  // il*16 bits = il*2 bytes
    const uint8_t b0 = qs[byte_offset];
    const uint8_t b1 = qs[byte_offset + 1];

    float4x4 reg_f;

    reg_f[0][0] = select(neg_d, d, bool(b0 & 0x01));
    reg_f[0][1] = select(neg_d, d, bool(b0 & 0x02));
    reg_f[0][2] = select(neg_d, d, bool(b0 & 0x04));
    reg_f[0][3] = select(neg_d, d, bool(b0 & 0x08));
    reg_f[1][0] = select(neg_d, d, bool(b0 & 0x10));
    reg_f[1][1] = select(neg_d, d, bool(b0 & 0x20));
    reg_f[1][2] = select(neg_d, d, bool(b0 & 0x40));
    reg_f[1][3] = select(neg_d, d, bool(b0 & 0x80));

    reg_f[2][0] = select(neg_d, d, bool(b1 & 0x01));
    reg_f[2][1] = select(neg_d, d, bool(b1 & 0x02));
    reg_f[2][2] = select(neg_d, d, bool(b1 & 0x04));
    reg_f[2][3] = select(neg_d, d, bool(b1 & 0x08));
    reg_f[3][0] = select(neg_d, d, bool(b1 & 0x10));
    reg_f[3][1] = select(neg_d, d, bool(b1 & 0x20));
    reg_f[3][2] = select(neg_d, d, bool(b1 & 0x40));
    reg_f[3][3] = select(neg_d, d, bool(b1 & 0x80));

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q1_0_t4(device const block_q1_0 * xb, short il, thread type4 & reg) {
    const float d = xb->d;
    const float neg_d = -d;
    const int base = il * 4;
    const uint8_t byte = xb->qs[base / 8];
    const int s = base % 8;

    float4 reg_f;
    reg_f[0] = select(neg_d, d, bool((byte >> (s    )) & 1));
    reg_f[1] = select(neg_d, d, bool((byte >> (s + 1)) & 1));
    reg_f[2] = select(neg_d, d, bool((byte >> (s + 2)) & 1));
    reg_f[3] = select(neg_d, d, bool((byte >> (s + 3)) & 1));

    reg = (type4) reg_f;
}

template <typename type4x4>
void dequantize_q2_0(device const block_q2_0 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * qs = xb->qs;
    const float d = xb->d;

    const int byte_offset = il * 4;  // il*16 elements = il*4 bytes (4 elements per byte)
    float4x4 reg_f;

    for (int i = 0; i < 4; i++) {
        const uint8_t b = qs[byte_offset + i];
        reg_f[i][0] = ((float)((b >> 0) & 3) - 1.0f) * d;
        reg_f[i][1] = ((float)((b >> 2) & 3) - 1.0f) * d;
        reg_f[i][2] = ((float)((b >> 4) & 3) - 1.0f) * d;
        reg_f[i][3] = ((float)((b >> 6) & 3) - 1.0f) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q2_0_t4(device const block_q2_0 * xb, short il, thread type4 & reg) {
    const float d = xb->d;
    const uint8_t b = xb->qs[il];

    float4 reg_f;
    reg_f[0] = ((float)((b >> 0) & 3) - 1.0f) * d;
    reg_f[1] = ((float)((b >> 2) & 3) - 1.0f) * d;
    reg_f[2] = ((float)((b >> 4) & 3) - 1.0f) * d;
    reg_f[3] = ((float)((b >> 6) & 3) - 1.0f) * d;

    reg = (type4) reg_f;
}

// PQ2_0: each 2-bit field is OR-ed into the mantissa of 1024.0h, so the half minus 1025 is the
// signed weight; a 16-bit lane pair covers elements s and s + 8 of the 16 in one operation
template <typename type4x4>
void dequantize_pq2_0(device const block_pq2_0 * xb, short il, thread type4x4 & reg) {
    device const ushort * qs = (device const ushort *) xb->qs + 2*il;
    const uint w = uint(qs[0]) | (uint(qs[1]) << 16);
    const half d = xb->d;

    half4x4 r;
    FOR_UNROLL (short s = 0; s < 8; ++s) {
        const half2 h = (as_type<half2>(((w >> (2*s)) & 0x00030003u) | 0x64006400u) - half2(1025.0h))*d;
        r[s/4][s%4]     = h[0];
        r[s/4 + 2][s%4] = h[1];
    }
    reg = (type4x4) r;
}

template <typename type4>
void dequantize_pq2_0_t4(device const block_pq2_0 * xb, short il, thread type4 & reg) {
    const uint b = xb->qs[il];
    const float d = xb->d;

    reg = (type4) ((float4(b & 3u, (b >> 2) & 3u, (b >> 4) & 3u, b >> 6) - 1.0f)*d);
}

// element e of a PTQ1_0 block: 16 bytes carry trits 0..4 of elements 0..79, the next 8 bytes
// trits 0..4 of elements 80..119, and qh four trits each of elements 120..127
inline float ptq1_0_q(device const block_ptq1_0 * xb, int e) {
    const float pow3f[5] = {1.0f, 3.0f, 9.0f, 27.0f, 81.0f};
    float b;
    int n;
    if (e < 80) {
        b = xb->qs[e & 15];                n = e >> 4;
    } else if (e < 120) {
        b = xb->qs[16 + ((e - 80) & 7)];   n = (e - 80) >> 3;
    } else {
        b = xb->qh[(e - 120) & 1];         n = (e - 120) >> 1;
    }
    const float c0 = pow3f[n]*(1.0f/256.0f);
    return floor(3.0f*c0*b) - 3.0f*floor(c0*b);
}

// trit n of the two bytes held in the low halves of a pair of 16-bit lanes, as TQ1_0 packs them,
// ((b * 3^n) mod 256) * 3 >> 8, returned as the half pair of trit - 1
inline half2 ptq1_0_trit2(ushort2 b, ushort p) {
    const ushort2 t = (((b*p) & ushort2(0xFF))*ushort2(3)) >> 8;
    return as_type<half2>(t | ushort2(0x6400)) - half2(1025.0h);
}

// the sixteen elements of a call are regular in il: il 0..4 are trit il of qs[0..15]; il 5 and 6
// trits 2(il-5) and 2(il-5)+1 of qs[16..23]; il 7 trit 4 of those, then the four trits of each qh
// byte. Written as eight byte pairs with a power of three each, so lanes on different il run the
// same code instead of diverging.
template <typename type4x4>
void dequantize_ptq1_0(device const block_ptq1_0 * xb, short il, thread type4x4 & reg) {
    const half d = xb->d;
    device const ushort * q16 = (device const ushort *) xb->qs; // qs then qh, 13 byte pairs

    const bool lo = il < 5;
    const bool md = il < 7;
    const ushort p0 = il == 0 ? 1 : il == 1 ? 3 : il == 2 ? 9 : il == 3 ? 27 : 81; // 3^il below 5
    const ushort pm = il == 5 ? 1 : 9;                                              // 3^(2(il-5))

    half4x4 r;
    FOR_UNROLL (short j = 0; j < 8; j++) {
        const short  src = lo ? j : md ? 8 + (j & 3) : (j < 4 ? 8 + j : 12);
        const ushort hp  = j < 4 ? 81 : (j == 4 ? 1 : j == 5 ? 3 : j == 6 ? 9 : 27);
        const ushort p   = lo ? p0 : md ? (j < 4 ? pm : 3*pm) : hp;

        const ushort w = q16[src];
        const half2  t = ptq1_0_trit2(ushort2(w & 0xFF, w >> 8), p)*d;
        r[(2*j)/4][(2*j)%4]         = t[0];
        r[(2*j + 1)/4][(2*j + 1)%4] = t[1];
    }

    reg = (type4x4) r;
}

template <typename type4>
void dequantize_ptq1_0_t4(device const block_ptq1_0 * xb, short il, thread type4 & reg) {
    const float d = xb->d;

    float4 r;
    FOR_UNROLL (short k = 0; k < 4; ++k) {
        r[k] = (ptq1_0_q(xb, 4*il + k) - 1.0f)*d;
    }
    reg = (type4) r;
}

template <typename type4x4>
void dequantize_q4_0(device const block_q4_0 * xb, short il, thread type4x4 & reg) {
    // packed: the block is 18 bytes, so qs is only 2-byte aligned
    device const packed_ushort4 * qs = (device const packed_ushort4 *)((device const uint16_t *)xb + 1);
    const float d1 = il ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float md = -8.h * xb->d;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    const ushort4 q0 = ushort4(qs[0]);
    const ushort4 q1 = ushort4(qs[1]);

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        const ushort qsi = i < 4 ? q0[i] : q1[i - 4];
        reg_f[i/2][2*(i%2) + 0] = d1 * (qsi & mask0) + md;
        reg_f[i/2][2*(i%2) + 1] = d2 * (qsi & mask1) + md;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q4_0_t4(device const block_q4_0 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 1);
    const float d1 = (il/4) ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float md = -8.h * xb->d;
    const ushort mask0 = (il/4) ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    for (int i = 0; i < 2; i++) {
        reg[2*i + 0] = d1 * (qs[2*(il%4) + i] & mask0) + md;
        reg[2*i + 1] = d2 * (qs[2*(il%4) + i] & mask1) + md;
    }
}



template <typename type4x4>
void dequantize_q4_1(device const block_q4_1 * xb, short il, thread type4x4 & reg) {
    // packed: the block is 20 bytes, so qs is only 4-byte aligned
    device const packed_ushort4 * qs = (device const packed_ushort4 *)((device const uint16_t *)xb + 2);
    const float d1 = il ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float  m = xb->m;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    const ushort4 q0 = ushort4(qs[0]);
    const ushort4 q1 = ushort4(qs[1]);

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        const ushort qsi = i < 4 ? q0[i] : q1[i - 4];
        reg_f[i/2][2*(i%2) + 0] = ((qsi & mask0) * d1) + m;
        reg_f[i/2][2*(i%2) + 1] = ((qsi & mask1) * d2) + m;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q4_1_t4(device const block_q4_1 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 2);
    const float d1 = (il/4) ? (xb->d / 16.h) : xb->d;
    const float d2 = d1 / 256.f;
    const float  m = xb->m;
    const ushort mask0 = (il/4) ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    for (int i = 0; i < 2; i++) {
        reg[2*i + 0] = d1 * (qs[2*(il%4) + i] & mask0) + m;
        reg[2*i + 1] = d2 * (qs[2*(il%4) + i] & mask1) + m;
    }
}

template <typename type4x4>
void dequantize_q5_0(device const block_q5_0 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 3);
    const float d = xb->d;
    const float md = -16.h * xb->d;
    const ushort mask = il ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = il ? 4 : 0;

    const int gh_mv = il ? 12 : 0;
    const int gh_bk = il ?  0 : 4;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg_f[i/2][2*(i%2) + 0] = d * x0 + md;
        reg_f[i/2][2*(i%2) + 1] = d * x1 + md;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q5_0_t4(device const block_q5_0 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 3);
    const float d = xb->d;
    const float md = -16.h * xb->d;
    const ushort mask = (il/4) ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = (il/4) ? 4 : 0;

    const int gh_mv = (il/4) ? 12 : 0;
    const int gh_bk = (il/4) ?  0 : 4;

    for (int ii = 0; ii < 2; ii++) {
        int i = 2*(il%4) + ii;

        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg[2*ii + 0] = d * x0 + md;
        reg[2*ii + 1] = d * x1 + md;
    }
}

template <typename type4x4>
void dequantize_q5_1(device const block_q5_1 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 4);
    const float d = xb->d;
    const float m = xb->m;
    const ushort mask = il ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = il ? 4 : 0;

    const int gh_mv = il ? 12 : 0;
    const int gh_bk = il ?  0 : 4;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg_f[i/2][2*(i%2) + 0] = d * x0 + m;
        reg_f[i/2][2*(i%2) + 1] = d * x1 + m;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q5_1_t4(device const block_q5_1 * xb, short il, thread type4 & reg) {
    device const uint16_t * qs = ((device const uint16_t *)xb + 4);
    const float d = xb->d;
    const float m = xb->m;
    const ushort mask = (il/4) ? 0x00F0 : 0x000F;

    const uint32_t qh = *((device const uint32_t *)xb->qh);

    const int x_mv = (il/4) ? 4 : 0;

    const int gh_mv = (il/4) ? 12 : 0;
    const int gh_bk = (il/4) ?  0 : 4;

    for (int ii = 0; ii < 2; ii++) {
        int i = 2*(il%4) + ii;

        // extract the 5-th bits for x0 and x1
        const uint8_t xh_0 = ((qh >> (gh_mv + 2*i  )) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2*i+1)) << gh_bk) & 0x10;

        // combine the 4-bits from qs with the 5th bit
        const int32_t x0 = ((((qs[i]     ) & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);

        reg[2*ii + 0] = d * x0 + m;
        reg[2*ii + 1] = d * x1 + m;
    }
}

template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 *xb, short il, thread type4x4 & reg) {
    // 4 packed loads instead of 16 byte loads; packed_char4 because qs is only
    // 2-byte aligned inside the 34-byte block. int offset: AMD miscompiles short here
    device const packed_char4 * qs = (device const packed_char4 *)((device const int8_t *)xb->qs + 16*(int)il);
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 4; i++) {
        const char4 q = qs[i];
        reg_f[i] = float4(q.x, q.y, q.z, q.w) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_q8_0_t4(device const block_q8_0 *xb, short il, thread type4 & reg) {
    device const packed_char4 * qs = (device const packed_char4 *) xb->qs;
    const float d = xb->d;

    reg = (type4) (float4(qs[il]) * d);
}

// the 34-byte block leaves every other quad off a 4-byte boundary, so a packed char4 load
// becomes four byte loads; the quads always sit on 2 bytes, so this reads two halves.
// Faster in attention on both widths and in the 64-lane mat-vec, slower in the 32-lane one
template <typename type4>
void dequantize_q8_0_t4_h2(device const block_q8_0 *xb, short il, thread type4 & reg) {
    device const ushort * qs = (device const ushort *) xb->qs + 2*il;
    const char2 lo = as_type<char2>(qs[0]);
    const char2 hi = as_type<char2>(qs[1]);
    const float d = xb->d;

    reg = (type4) (float4(lo.x, lo.y, hi.x, hi.y) * d);
}

template <typename type4x4>
void dequantize_mxfp4(device const block_mxfp4 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * q2 = (device const uint8_t *)xb->qs;

    const float d = e8m0_to_fp32(xb->e);
    const uint8_t shr = il >= 1 ? 4 : 0;

    float4x4 reg_f;

    for (int i = 0; i < 4; ++i) {
        reg_f[i][0] = d * kvalues_mxfp4_f[(q2[4*i + 0] >> shr) & 0x0F];
        reg_f[i][1] = d * kvalues_mxfp4_f[(q2[4*i + 1] >> shr) & 0x0F];
        reg_f[i][2] = d * kvalues_mxfp4_f[(q2[4*i + 2] >> shr) & 0x0F];
        reg_f[i][3] = d * kvalues_mxfp4_f[(q2[4*i + 3] >> shr) & 0x0F];
    }

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_mxfp4_t4(device const block_mxfp4 * xb, short il, thread type4 & reg) {
    device const uint8_t * q2 = (device const uint8_t *)xb->qs;

    const float d = e8m0_to_fp32(xb->e);
    const short il4 = il%4;

    const uint8_t shr = il >= 4 ? 4 : 0;

    reg[0] = d * kvalues_mxfp4_f[(q2[4*il4 + 0] >> shr) & 0x0F];
    reg[1] = d * kvalues_mxfp4_f[(q2[4*il4 + 1] >> shr) & 0x0F];
    reg[2] = d * kvalues_mxfp4_f[(q2[4*il4 + 2] >> shr) & 0x0F];
    reg[3] = d * kvalues_mxfp4_f[(q2[4*il4 + 3] >> shr) & 0x0F];
}

// NVFP4: 64 weights per block split into four 16-weight sub-blocks, each with its own UE4M3 scale.
// the 16 weights of a sub-block are the low nibbles of its 8 bytes followed by the high nibbles
template <typename type4x4>
void dequantize_nvfp4(device const block_nvfp4 * xb, short il, thread type4x4 & reg) {
    device const uint32_t * q32 = (device const uint32_t *) (xb->qs + 8*(int)il);
    const uint32_t w0 = q32[0];
    const uint32_t w1 = q32[1];

    const float d = ue4m3_to_fp32_s14(xb->d[(int) il]);

    const float2 a0 = e2m1_pk2(w0      ) * d;
    const float2 b0 = e2m1_pk2(w0 >>  8) * d;
    const float2 a1 = e2m1_pk2(w1      ) * d;
    const float2 b1 = e2m1_pk2(w1 >>  8) * d;
    const float2 c0 = e2m1_pk2(w0 >>  4) * d;
    const float2 d0 = e2m1_pk2(w0 >> 12) * d;
    const float2 c1 = e2m1_pk2(w1 >>  4) * d;
    const float2 d1 = e2m1_pk2(w1 >> 12) * d;

    float4x4 reg_f;
    reg_f[0] = float4(a0.x, b0.x, a0.y, b0.y);
    reg_f[1] = float4(a1.x, b1.x, a1.y, b1.y);
    reg_f[2] = float4(c0.x, d0.x, c0.y, d0.y);
    reg_f[3] = float4(c1.x, d1.x, c1.y, d1.y);

    reg = (type4x4) reg_f;
}

// prescaled by 2^-6 so max UE4M3*E2M1 (448*6 = 2688 -> 42) stays in half range during manual GEMM accumulation
template <typename type4x4>
void dequantize_nvfp4_s6(device const block_nvfp4 * xb, short il, thread type4x4 & reg) {
    device const uint32_t * q32 = (device const uint32_t *) (xb->qs + 8*(int)il);
    const uint32_t w0 = q32[0];
    const uint32_t w1 = q32[1];

    const float d = ue4m3_to_fp32_s8(xb->d[(int) il]);

    const float2 a0 = e2m1_pk2(w0      ) * d;
    const float2 b0 = e2m1_pk2(w0 >>  8) * d;
    const float2 a1 = e2m1_pk2(w1      ) * d;
    const float2 b1 = e2m1_pk2(w1 >>  8) * d;
    const float2 c0 = e2m1_pk2(w0 >>  4) * d;
    const float2 d0 = e2m1_pk2(w0 >> 12) * d;
    const float2 c1 = e2m1_pk2(w1 >>  4) * d;
    const float2 d1 = e2m1_pk2(w1 >> 12) * d;

    float4x4 reg_f;
    reg_f[0] = float4(a0.x, b0.x, a0.y, b0.y);
    reg_f[1] = float4(a1.x, b1.x, a1.y, b1.y);
    reg_f[2] = float4(c0.x, d0.x, c0.y, d0.y);
    reg_f[3] = float4(c1.x, d1.x, c1.y, d1.y);

    reg = (type4x4) reg_f;
}

template <typename type4>
void dequantize_nvfp4_t4(device const block_nvfp4 * xb, short il, thread type4 & reg) {
    const short s   = il/4; // sub-block
    const short il4 = il%4; // 4-weight chunk within the sub-block

    const uint32_t w   = *(device const uint32_t *) (xb->qs + 8*(int)s + 4*((int)il4 % 2));
    const uint     shr = il4 >= 2 ? 4u : 0u;
    const float    d   = ue4m3_to_fp32_s14(xb->d[(int) s]);

    const float2 a = e2m1_pk2(w >> shr) * d;
    const float2 b = e2m1_pk2(w >> (shr + 8u)) * d;

    reg = (type4) float4(a.x, b.x, a.y, b.y);
}

template <typename type4x4>
void dequantize_q2_K(device const block_q2_K *xb, short il, thread type4x4 & reg) {
    const float d = xb->d;
    const float min = xb->dmin;
    device const uint8_t * q = (device const uint8_t *)xb->qs;
    float dl, ml;
    uint8_t sc = xb->scales[il];

    // 16-bit loads, high byte folded into the scale (see dequantize_q4_K).
    // int offset: AMD miscompiles short device address math.
    const int qoff = 32*((int) il/8) + 16*((int) il & 1);
    device const uint16_t * qv = (device const uint16_t *)(q + qoff);
    il = (il/2)%4;

    half  coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    uchar mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl = d * (sc & 0xF) * coef, ml = min * (sc >> 4);

    const ushort mask1 = (ushort) mask << 8;
    const float  dl2   = dl / 256.f;

    float4x4 reg_f;

    for (int i = 0; i < 8; ++i) {
        reg_f[i/2][2*(i%2) + 0] = dl  * (qv[i] & mask)  - ml;
        reg_f[i/2][2*(i%2) + 1] = dl2 * (qv[i] & mask1) - ml;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q3_K(device const block_q3_K *xb, short il, thread type4x4 & reg) {
    const half d_all = xb->d;
    device const uint8_t * q = (device const uint8_t *)xb->qs;
    device const uint8_t * h = (device const uint8_t *)xb->hmask;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    // Same 16-bit loads as dequantize_q4_K, over qs and hmask.
    const int qoff = 32 * ((int) il/8) + 16 * ((int) il & 1);
    const int hoff = 16 * ((int) il & 1);
    device const uint16_t * qv = (device const uint16_t *)(q + qoff);
    device const uint16_t * hv = (device const uint16_t *)(h + hoff);
    const ushort m0 = 1 << (il/2);
    const ushort m1 = m0 << 8;
    uint16_t kmask1 = (il/4)>1 ? ((il/4)>2 ? 192 : 48) : \
                                 ((il/4)>0 ? 12  : 3);
    uint16_t kmask2 = il/8 ? 0xF0 : 0x0F;
    uint16_t scale_2 = scales[il%8], scale_1 = scales[8 + il%4];
    int16_t  dl_int = (il/4)&1 ? (scale_2&kmask2) | ((scale_1&kmask1) << 2)
                               : (scale_2&kmask2) | ((scale_1&kmask1) << 4);
    float dl = il<8 ? d_all * (dl_int - 32.f) : d_all * (dl_int / 16.f - 32.f);
    const float ml = 4.f * dl;

    il = (il/2) & 3;
    const half    coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    const uint8_t mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    dl *= coef;

    const ushort mask1 = (ushort)mask << 8;
    const float  dl2   = dl / 256.f;

    float4x4 reg_f;

    for (int i = 0; i < 8; ++i) {
        const ushort hi = hv[i];
        reg_f[i/2][2*(i%2) + 0] = dl  * (qv[i] & mask)  - (hi & m0 ? 0.f : ml);
        reg_f[i/2][2*(i%2) + 1] = dl2 * (qv[i] & mask1) - (hi & m1 ? 0.f : ml);
    }

    reg = (type4x4) reg_f;
}

// uniform: j < 4 comes in as j_lo, known for the whole wave
template <bool uniform>
static inline uchar2 get_scale_min_k4_just2(int j, int k, device const uchar * q, bool j_lo) {
    return (uniform ? j_lo : j < 4) ? uchar2{uchar(q[j+0+k] & 63), uchar(q[j+4+k] & 63)}
                 : uchar2{uchar((q[j+4+k] & 0xF) | ((q[j-4+k] & 0xc0) >> 2)), uchar((q[j+4+k] >> 4) | ((q[j-0+k] & 0xc0) >> 2))};
}

template <bool uniform>
static inline uchar2 get_scale_min_k4_just2_w(int j, int k, uint w0, uint w1, uint w2, bool j_lo) {
    const int  a  = j + k;
    const uint sh = 8*(a & 3);

    const uint lo = (a < 4 ? w0 : w1) >> sh; // byte a
    const uint hi = (a < 4 ? w1 : w2) >> sh; // byte a+4

    if (uniform ? j_lo : j < 4) {
        return uchar2{uchar(lo & 63), uchar(hi & 63)};
    }

    const uint pv = w0 >> sh;                // byte a-4, only reached when j >= 4
    return uchar2{uchar((hi & 0xF) | ((pv & 0xc0) >> 2)), uchar(((hi & 0xFF) >> 4) | ((lo & 0xc0) >> 2))};
}

template <bool uniform, typename type4x4>
void dequantize_q4_K_impl(device const block_q4_K * xb, short il, bool lo, thread type4x4 & reg) {
    // high nibble picked by a shifted mask and folded into the scale (as in dequantize_q4_0).
    // int offsets: AMD miscompiles short device address math.
    // 128-bit load: the block is 144 bytes (9*16) so the window lands 16-byte aligned
    const int qoff = (int) (il/4) * 32 + 16 * ((int) il & 1);
    const uint4 qsv = *(device const uint4 *)(xb->qs + qoff);

    // d, dmin and the 12 scale bytes are the block's first 16 bytes, and the block is 16-byte
    // aligned, so one load replaces the two halves and the three separate scale bytes
    const uint4 hdr = *(device const uint4 *) xb;
    const half2 dm  = as_type<half2>(hdr.x);

    short is = (il/4) * 2;
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2_w<uniform>(is, il/2, hdr.y, hdr.z, hdr.w, lo);
    const float d   = il < 2 ? (float) dm[0] : (float) (dm[0] / 16.h);
    const float min = dm[1];
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    const ushort mask0 = il < 2 ? 0x000F : 0x00F0;
    const ushort mask1 = mask0 << 8;
    const float dl2 = dl / 256.f;

    // write straight into reg, the float4x4 staging was redundant
    for (int i = 0; i < 8; ++i) {
        const ushort qsi = (i & 1) ? (ushort)(qsv[i/2] >> 16) : (ushort)(qsv[i/2] & 0xFFFF);
        reg[i/2][2*(i%2) + 0] = dl  * (qsi & mask0) - ml;
        reg[i/2][2*(i%2) + 1] = dl2 * (qsi & mask1) - ml;
    }
}

template <typename type4x4>
void dequantize_q4_K(device const block_q4_K * xb, short il, thread type4x4 & reg) {
    dequantize_q4_K_impl<false>(xb, il, false, reg);
}

template <bool uniform, typename type4x4>
void dequantize_q5_K_impl(device const block_q5_K *xb, short il, bool lo, thread type4x4 & reg) {
    // 128-bit loads: the block is 176 bytes (11*16) and both windows land 16-byte aligned
    const int qoff = 32 * (int) (il/4) + 16 * ((int) il & 1);
    const int hoff = 16 * ((int) il & 1);
    const uint4 qsv = *(device const uint4 *)(xb->qs + qoff);
    const uint4 qhv = *(device const uint4 *)(xb->qh + hoff);

    short is = (il/4) * 2;
    const ushort ul0 = 1 << (il/2);
    const ushort ul1 = ul0 << 8;
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2<uniform>(is, il/2, xb->scales, lo);
    const float d = il < 2 ? xb->d : xb->d / 16.f;
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    const ushort mask0 = il < 2 ? 0x000F : 0x00F0;
    const ushort mask1 = mask0 << 8;
    const float dl2 = dl / 256.f;
    const float dqh = dl * (il < 2 ? 16.f : 256.f);

    float4x4 reg_f;

    for (int i = 0; i < 8; ++i) {
        const ushort qsi = (i & 1) ? (ushort)(qsv[i/2] >> 16) : (ushort)(qsv[i/2] & 0xFFFF);
        const ushort qhi = (i & 1) ? (ushort)(qhv[i/2] >> 16) : (ushort)(qhv[i/2] & 0xFFFF);
        reg_f[i/2][2*(i%2) + 0] = dl  * (qsi & mask0) + (qhi & ul0 ? dqh : 0.f) - ml;
        reg_f[i/2][2*(i%2) + 1] = dl2 * (qsi & mask1) + (qhi & ul1 ? dqh : 0.f) - ml;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q5_K(device const block_q5_K *xb, short il, thread type4x4 & reg) {
    dequantize_q5_K_impl<false>(xb, il, false, reg);
}

// for kernels that know j < 4 per wave; a no-op for every other block type
template <typename block_q, typename type4x4>
void dequantize_lo(device const block_q * xb, short il, bool lo, thread type4x4 & reg) {}

template <typename type4x4>
void dequantize_lo(device const block_q4_K * xb, short il, bool lo, thread type4x4 & reg) {
    dequantize_q4_K_impl<true>(xb, il, lo, reg);
}

template <typename type4x4>
void dequantize_lo(device const block_q5_K * xb, short il, bool lo, thread type4x4 & reg) {
    dequantize_q5_K_impl<true>(xb, il, lo, reg);
}

// Word-sized reads for the manual GEMM path, where narrow device loads are what the dequant
// pays for. q8_0 and q4_0 blocks sit on 2 bytes (q4_0 on 4 every other block), q4_1 and q2_K
// on 4. q3_K and q6_K lose with the alignment branch, so they keep their own dequant.
template <typename block_q>
constexpr bool has_dequantize_words() {
    return is_same<block_q, block_q8_0>::value || is_same<block_q, block_q4_0>::value ||
           is_same<block_q, block_q4_1>::value || is_same<block_q, block_q2_K>::value ||
           is_same<block_q, block_q5_0>::value || is_same<block_q, block_q5_1>::value ||
           is_same<block_q, block_mxfp4>::value || is_same<block_q, block_nvfp4>::value;
}

// 16 bytes on a 4-byte boundary
static inline uint4 load_words16(device const uint16_t * p) {
    device const uint * q = (device const uint *) p;
    return uint4(q[0], q[1], q[2], q[3]);
}

static inline ushort word_half(uint4 w, int i) {
    return (i & 1) ? ushort(w[i/2] >> 16) : ushort(w[i/2] & 0xFFFF);
}

template <typename block_q, typename type4x4>
void dequantize_words(device const block_q * xb, short il, thread type4x4 & reg) {}

template <typename type4x4>
void dequantize_words(device const block_q8_0 * xb, short il, thread type4x4 & reg) {
    // a packed char4 still becomes four byte loads off a 4-byte boundary
    device const ushort * qs = (device const ushort *) xb->qs + 8*(int)il;
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 4; i++) {
        const char2 lo = as_type<char2>(qs[2*i + 0]);
        const char2 hi = as_type<char2>(qs[2*i + 1]);
        reg_f[i] = float4(lo.x, lo.y, hi.x, hi.y) * d;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_words(device const block_q4_0 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * q16 = (device const uint16_t *) xb;
    half dh;
    uint4 w;
    if ((ulong) xb & 2) {
        device const uint * q = (device const uint *)(q16 + 1);
        dh = as_type<half>(q16[0]);
        w  = uint4(q[0], q[1], q[2], q[3]);
    } else {
        // d and the first two quants share a word; the last two quants are read on their own
        device const uint * q = (device const uint *) q16;
        const uint a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3];
        const uint h  = q16[8];
        dh = as_type<half>(ushort(a0 & 0xFFFF));
        w  = uint4((a0 >> 16) | (a1 << 16), (a1 >> 16) | (a2 << 16), (a2 >> 16) | (a3 << 16), (a3 >> 16) | (h << 16));
    }

    const float d1 = il ? (dh / 16.h) : dh;
    const float d2 = d1 / 256.f;
    const float md = -8.h * dh;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        const ushort qsi = word_half(w, i);
        reg_f[i/2][2*(i%2) + 0] = d1 * (qsi & mask0) + md;
        reg_f[i/2][2*(i%2) + 1] = d2 * (qsi & mask1) + md;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_words(device const block_q4_1 * xb, short il, thread type4x4 & reg) {
    device const uint32_t * q32 = (device const uint32_t *) xb;
    const half2 dm = as_type<half2>(q32[0]);
    const uint4 w  = uint4(q32[1], q32[2], q32[3], q32[4]);

    const float d1 = il ? (dm.x / 16.h) : dm.x;
    const float d2 = d1 / 256.f;
    const float  m = dm.y;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        const ushort qsi = word_half(w, i);
        reg_f[i/2][2*(i%2) + 0] = ((qsi & mask0) * d1) + m;
        reg_f[i/2][2*(i%2) + 1] = ((qsi & mask1) * d2) + m;
    }

    reg = (type4x4) reg_f;
}

// The fifth bit goes into the integer next to its nibble, so each weight is still one exact
// product and one add, as in dequantize_q5_0, with no per-weight shifts of the nibble.
template <typename type4x4>
static inline void dequantize_q5_words(uint4 w, uint qh, float d, float m, short il, thread type4x4 & reg) {
    const float d1 = il ? d/16.f : d;
    const float d2 = d1/256.f;
    const ushort mask0 = il ? 0x00F0 : 0x000F;
    const ushort mask1 = mask0 << 8;
    const uint hq = qh >> (16*il);
    const short s0 = 4 + 4*il;

    float4x4 reg_f;

    for (int i = 0; i < 8; i++) {
        const uint u  = word_half(w, i);
        const uint x0 = (u & mask0) | (((hq >> (2*i    )) & 1) << s0);
        const uint x1 = (u & mask1) | (((hq >> (2*i + 1)) & 1) << (s0 + 8));
        reg_f[i/2][2*(i%2) + 0] = d1 * x0 + m;
        reg_f[i/2][2*(i%2) + 1] = d2 * x1 + m;
    }

    reg = (type4x4) reg_f;
}

// 22-byte blocks: every other one starts 2 past a 4-byte boundary, which puts qh and qs on 4
template <typename type4x4>
void dequantize_words(device const block_q5_0 * xb, short il, thread type4x4 & reg) {
    device const uint16_t * q16 = (device const uint16_t *) xb;
    float d;
    uint qh;
    uint4 w;
    if ((ulong) xb & 2) {
        device const uint * q = (device const uint *)(q16 + 1);
        d  = as_type<half>(q16[0]);
        qh = q[0];
        w  = uint4(q[1], q[2], q[3], q[4]);
    } else {
        // d shares a word with half of qh, and qh with the first two quants
        device const uint * q = (device const uint *) q16;
        d  = as_type<half>(ushort(q[0] & 0xFFFF));
        qh = (q[0] >> 16) | (q[1] << 16);
        w  = uint4((q[1] >> 16) | (q[2] << 16), (q[2] >> 16) | (q[3] << 16), (q[3] >> 16) | (q[4] << 16), (q[4] >> 16) | (uint(q16[10]) << 16));
    }
    dequantize_q5_words(w, qh, d, -16.f*d, il, reg);
}

// 24-byte blocks: always on 4 bytes
template <typename type4x4>
void dequantize_words(device const block_q5_1 * xb, short il, thread type4x4 & reg) {
    device const uint * q = (device const uint *) xb;
    const half2 dm = as_type<half2>(q[0]);
    dequantize_q5_words(uint4(q[2], q[3], q[4], q[5]), q[1], dm.x, dm.y, il, reg);
}

// 84-byte blocks: always on 4 bytes
template <typename type4x4>
void dequantize_words(device const block_q2_K * xb, short il, thread type4x4 & reg) {
    const half2 dm = as_type<half2>(*((device const uint *) &xb->d));
    const float d = dm.x;
    const float min = dm.y;
    const uint8_t sc = xb->scales[il];

    const int qoff = 32*((int) il/8) + 16*((int) il & 1);
    const uint4 qw = load_words16((device const uint16_t *)(xb->qs + qoff));
    const uint sh = 2*((uint) (il/2) & 3u);
    const float dl = d * (sc & 0xF);
    const float ml = min * (sc >> 4);

    float4x4 reg_f;

    for (int i = 0; i < 4; ++i) {
        reg_f[i] = float4(as_type<uchar4>((qw[i] >> sh) & 0x03030303u)) * dl - ml;
    }

    reg = (type4x4) reg_f;
}

// 17-byte blocks start on any byte, so five words from the boundary below cover one. The fifth
// can reach 3 bytes past the block, which stays inside the tensor's padded allocation.
template <typename type4x4>
void dequantize_words(device const block_mxfp4 * xb, short il, thread type4x4 & reg) {
    const uint s = (uint) ((ulong) xb & 3);
    device const uint * q = (device const uint *) ((device const uint8_t *) xb - s);
    const uint q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = q[4];

    // 64-bit shifts, since s == 3 moves a whole word
    const uint sh = 8*s + 8;
    const uint4 w = uint4(uint(as_type<ulong>(uint2(q0, q1)) >> sh), uint(as_type<ulong>(uint2(q1, q2)) >> sh),
                          uint(as_type<ulong>(uint2(q2, q3)) >> sh), uint(as_type<ulong>(uint2(q3, q4)) >> sh));

    const uint8_t e = uint8_t(q0 >> 8*s);
    const uint shr = 4*il;

    float4x4 reg_f;

    if (e <= 240u) {
        const float d = e8m0_to_fp32_s14(e);
        for (int i = 0; i < 4; ++i) {
            const uint x = w[i] >> shr;
            const float2 a = e2m1_pk2(x)      * d;
            const float2 b = e2m1_pk2(x >> 8) * d;
            reg_f[i] = float4(a.x, b.x, a.y, b.y);
        }
    } else {
        const float d = e8m0_to_fp32(e);
        for (int i = 0; i < 4; ++i) {
            const uint x = w[i] >> shr;
            const float2 a = (e2m1_pk2(x)      * 16384.0f) * d;
            const float2 b = (e2m1_pk2(x >> 8) * 16384.0f) * d;
            reg_f[i] = float4(a.x, b.x, a.y, b.y);
        }
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_words(device const block_nvfp4 * xb, short il, thread type4x4 & reg) {
    dequantize_nvfp4_s6(xb, il, reg);
}

// Legacy pre-C9 word dequantizers retained solely for TOSH_C9_DISABLE=1 A/B parity in mul_mm_w64
template <typename block_q, typename type4x4>
void dequantize_words_legacy(device const block_q * xb, short il, thread type4x4 & reg) {
    dequantize_words(xb, il, reg);
}

template <typename type4x4>
void dequantize_words_legacy(device const block_q2_K * xb, short il, thread type4x4 & reg) {
    const half2 dm = as_type<half2>(*((device const uint *) &xb->d));
    const float d = dm.x;
    const float min = dm.y;
    const uint8_t sc = xb->scales[il];

    const int qoff = 32*((int) il/8) + 16*((int) il & 1);
    const uint4 qw = load_words16((device const uint16_t *)(xb->qs + qoff));
    il = (il/2)%4;

    half  coef = il>1 ? (il>2 ? 1/64.h : 1/16.h) : (il>0 ? 1/4.h : 1.h);
    uchar mask = il>1 ? (il>2 ? 192    : 48)     : (il>0 ? 12    : 3);
    const float dl = d * (sc & 0xF) * coef, ml = min * (sc >> 4);

    const ushort mask1 = (ushort) mask << 8;
    const float  dl2   = dl / 256.f;

    float4x4 reg_f;

    for (int i = 0; i < 8; ++i) {
        const ushort qv = word_half(qw, i);
        reg_f[i/2][2*(i%2) + 0] = dl  * (qv & mask)  - ml;
        reg_f[i/2][2*(i%2) + 1] = dl2 * (qv & mask1) - ml;
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_words_legacy(device const block_mxfp4 * xb, short il, thread type4x4 & reg) {
    const uint s = (uint) ((ulong) xb & 3);
    device const uint * q = (device const uint *) ((device const uint8_t *) xb - s);
    const uint q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = q[4];

    const uint sh = 8*s + 8;
    const uint4 w = uint4(uint(as_type<ulong>(uint2(q0, q1)) >> sh), uint(as_type<ulong>(uint2(q1, q2)) >> sh),
                          uint(as_type<ulong>(uint2(q2, q3)) >> sh), uint(as_type<ulong>(uint2(q3, q4)) >> sh));

    const float d = e8m0_to_fp32(uint8_t(q0 >> 8*s));
    const uint shr = 4*il;

    float4x4 reg_f;

    for (int i = 0; i < 4; ++i) {
        const uint x = w[i] >> shr;
        reg_f[i][0] = d * kvalues_mxfp4_f[(x      ) & 0x0F];
        reg_f[i][1] = d * kvalues_mxfp4_f[(x >>  8) & 0x0F];
        reg_f[i][2] = d * kvalues_mxfp4_f[(x >> 16) & 0x0F];
        reg_f[i][3] = d * kvalues_mxfp4_f[(x >> 24) & 0x0F];
    }

    reg = (type4x4) reg_f;
}

template <typename type4x4>
void dequantize_q6_K(device const block_q6_K *xb, short il, thread type4x4 & reg) {
    const half d_all = xb->d;
    device const uint16_t * ql = (device const uint16_t *)xb->ql;
    device const uint16_t * qh = (device const uint16_t *)xb->qh;
    device const int8_t * scales = (device const int8_t *)xb->scales;

    ql = ql + 32*(il/8) + 16*((il/2)&1) + 8*(il&1);
    qh = qh + 16*(il/8) + 8*(il&1);
    float sc = scales[(il%2) + 2 * ((il/2))];
    il = (il/2) & 3;

    const uint32_t kmask1 = il>1 ? (il>2 ? 0xC0C0C0C0 : 0x30303030) : (il>0 ? 0x0C0C0C0C : 0x03030303);
    const uint32_t kmask2 = il>1 ? 0xF0F0F0F0                       : 0x0F0F0F0F;
    const float ml = d_all * sc * 32.f;
    const float dl0 = d_all * sc;
    const float dl1 = dl0 / 256.f;
    const float dl2 = dl0 / (256.f * 256.f);
    const float dl3 = dl0 / (256.f * 256.f * 256.f);
    const uint8_t shr_h = il>2 ? 2 : 0;
    const uint8_t shl_h = il>1 ? 0 : (il>0 ? 2 : 4);
    const uint8_t shr_l = il>1 ? 4 : 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t  low = (ql[2*i] | (uint32_t)(ql[2*i+1] << 16)) & kmask2;
        const uint32_t high = (qh[2*i] | (uint32_t)(qh[2*i+1] << 16)) & kmask1;
        const uint32_t q = ((high << shl_h) >> shr_h) | (low >> shr_l);
        reg[i][0] = (typename value_type<type4x4>::type) (dl0 *  ((half)(q & 0xFF))       - ml);
        reg[i][1] = (typename value_type<type4x4>::type) (dl1 * ((float)(q & 0xFF00))     - ml);
        reg[i][2] = (typename value_type<type4x4>::type) (dl2 * ((float)(q & 0xFF0000))   - ml);
        reg[i][3] = (typename value_type<type4x4>::type) (dl3 * ((float)(q & 0xFF000000)) - ml);
    }
}

template <typename type4x4>
void dequantize_iq2_xxs(device const block_iq2_xxs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    // each block of 32 needs 2 uint32_t's for the quants & scale, so 4 uint16_t's.
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const uint32_t aux32_g = q2[0] | (q2[1] << 16);
    const uint32_t aux32_s = q2[2] | (q2[3] << 16);
    thread const uint8_t * aux8 = (thread const uint8_t *)&aux32_g;
    const float dl = d * (0.5f + (aux32_s >> 28)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+0]);
    uint8_t signs = ksigns_iq2xs[(aux32_s >> 14*il) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[i/4][i%4] = (typename value_type<type4x4>::type) (dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f));
    }
    grid = (constant uint8_t *)(iq2xxs_grid + aux8[2*il+1]);
    signs = ksigns_iq2xs[(aux32_s >> (14*il+7)) & 127];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = (typename value_type<type4x4>::type) (dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f));
    }
}

template <typename type4x4>
void dequantize_iq2_xs(device const block_iq2_xs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint16_t * q2 = xb->qs + 4*ib32;
    const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f;
    constant uint8_t * grid = (constant uint8_t *)(iq2xs_grid + (q2[2*il+0] & 511));
    uint8_t signs = ksigns_iq2xs[q2[2*il+0] >> 9];
    for (int i = 0; i < 8; ++i) {
        reg[i/4][i%4] = (typename value_type<type4x4>::type) (dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f));
    }
    grid = (constant uint8_t *)(iq2xs_grid + (q2[2*il+1] & 511));
    signs = ksigns_iq2xs[q2[2*il+1] >> 9];
    for (int i = 0; i < 8; ++i) {
        reg[2+i/4][i%4] = (typename value_type<type4x4>::type) (dl * grid[i] * (signs & kmask_iq2xs[i] ? -1.f : 1.f));
    }
}

template <typename type4x4>
void dequantize_iq3_xxs(device const block_iq3_xxs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * q3 = xb->qs + 8*ib32;
    device const uint16_t * gas = (device const uint16_t *)(xb->qs + QK_K/4) + 2*ib32;
    const uint32_t aux32 = gas[0] | (gas[1] << 16);
    const float dl = d * (0.5f + (aux32 >> 28)) * 0.5f;
    constant uint8_t * grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+0]);
    constant uint8_t * grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+1]);
    uint8_t signs = ksigns_iq2xs[(aux32 >> 14*il) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = (typename value_type<type4x4>::type) (dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f));
        reg[1][i] = (typename value_type<type4x4>::type) (dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f));
    }
    grid1 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+2]);
    grid2 = (constant uint8_t *)(iq3xxs_grid + q3[4*il+3]);
    signs = ksigns_iq2xs[(aux32 >> (14*il+7)) & 127];
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = (typename value_type<type4x4>::type) (dl * grid1[i] * (signs & kmask_iq2xs[i+0] ? -1.f : 1.f));
        reg[3][i] = (typename value_type<type4x4>::type) (dl * grid2[i] * (signs & kmask_iq2xs[i+4] ? -1.f : 1.f));
    }
}

template <typename type4x4>
void dequantize_iq3_s(device const block_iq3_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * qs = xb->qs + 8*ib32;
    device const uint8_t * signs = xb->signs + 4*ib32 + 2*il;
    const uint8_t qh = xb->qh[ib32] >> 4*il;
    const float dl = d * (1 + 2*((xb->scales[ib32/2] >> 4*(ib32%2)) & 0xf));
    constant uint8_t * grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+0] | ((qh << 8) & 256)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+1] | ((qh << 7) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = (typename value_type<type4x4>::type) (dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i+0]));
        reg[1][i] = (typename value_type<type4x4>::type) (dl * grid2[i] * select(1, -1, signs[0] & kmask_iq2xs[i+4]));
    }
    grid1 = (constant uint8_t *)(iq3s_grid + (qs[4*il+2] | ((qh << 6) & 256)));
    grid2 = (constant uint8_t *)(iq3s_grid + (qs[4*il+3] | ((qh << 5) & 256)));
    for (int i = 0; i < 4; ++i) {
        reg[2][i] = (typename value_type<type4x4>::type) (dl * grid1[i] * select(1, -1, signs[1] & kmask_iq2xs[i+0]));
        reg[3][i] = (typename value_type<type4x4>::type) (dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i+4]));
    }
}

template <typename type4x4>
void dequantize_iq2_s(device const block_iq2_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const float d = xb->d;
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    device const uint8_t * signs = qs + QK_K/8;
    const uint8_t qh = xb->qh[ib32] >> 4*il;
    const float dl = d * (0.5f + ((xb->scales[ib32] >> 4*il) & 0xf)) * 0.25f;
    constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[0] | ((qh << 8) & 0x300)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[1] | ((qh << 6) & 0x300)));
    for (int i = 0; i < 8; ++i) {
        reg[i/4+0][i%4] = (typename value_type<type4x4>::type) (dl * grid1[i] * select(1, -1, signs[0] & kmask_iq2xs[i]));
        reg[i/4+2][i%4] = (typename value_type<type4x4>::type) (dl * grid2[i] * select(1, -1, signs[1] & kmask_iq2xs[i]));
    }
}

template <typename type4x4>
void dequantize_iq1_s(device const block_iq1_s * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    const float d = xb->d;
    device const uint8_t  * qs = xb->qs + 4*ib32 + 2*il;
    device const uint16_t * qh = xb->qh;
    const float dl = d * (2*((qh[ib32] >> 12) & 7) + 1);
    const float ml = dl * (qh[ib32] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA);
    const uint16_t h = qh[ib32] >> 6*il;
    constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((h << 8) & 0x700)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((h << 5) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] & 0xf) + ml);
        reg[1][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] >>  4) + ml);
        reg[2][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] & 0xf) + ml);
        reg[3][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] >>  4) + ml);
    }
}

template <typename type4x4>
void dequantize_iq1_m(device const block_iq1_m * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    device const uint16_t * sc = (device const uint16_t *)xb->scales;

    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = scale.f16;

    device const uint8_t * qs = xb->qs + 4*ib32 + 2*il;
    device const uint8_t * qh = xb->qh + 2*ib32 + il;

    const float dl  = d * (2*((sc[ib32/2] >> (6*(ib32%2)+3*il)) & 7) + 1);
    const float ml1 = dl * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    const float ml2 = dl * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
    constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
    constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
    for (int i = 0; i < 4; ++i) {
        reg[0][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] & 0xf) + ml1);
        reg[1][i] = (typename value_type<type4x4>::type) (dl * (grid1[i] >>  4) + ml1);
        reg[2][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] & 0xf) + ml2);
        reg[3][i] = (typename value_type<type4x4>::type) (dl * (grid2[i] >>  4) + ml2);
    }
}

template <typename type4x4>
void dequantize_iq4_nl(device const block_iq4_nl * xb, short il, thread type4x4 & reg) {
    device const uint16_t * q4 = (device const uint16_t *)xb->qs;
    const float d = xb->d;
    for (int i = 0; i < 4; ++i) {
        const uint32_t aux32 = (((uint32_t) q4[2*i] | ((uint32_t) q4[2*i+1] << 16)) >> 4*il) & 0x0f0f0f0f;
        const uchar4 q8 = as_type<uchar4>(aux32);
        reg[i][0] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8.x]);
        reg[i][1] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8.y]);
        reg[i][2] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8.z]);
        reg[i][3] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8.w]);
    }
}

template <typename type4>
void dequantize_iq4_nl_t4(device const block_iq4_nl * xb, short il, thread type4 & reg) {
    device const uint16_t * q4 = (device const uint16_t *)xb->qs;
    const float d = xb->d;
    const uint32_t aux32 = (((uint32_t) q4[2*(il%4)] | ((uint32_t) q4[2*(il%4)+1] << 16)) >> 4*(il/4)) & 0x0f0f0f0f;
    const uchar4 q8 = as_type<uchar4>(aux32);
    reg[0] = d * kvalues_iq4nl_f[q8.x];
    reg[1] = d * kvalues_iq4nl_f[q8.y];
    reg[2] = d * kvalues_iq4nl_f[q8.z];
    reg[3] = d * kvalues_iq4nl_f[q8.w];
}

template <typename type4x4>
void dequantize_iq4_xs(device const block_iq4_xs * xb, short il, thread type4x4 & reg) {
    // il is 0...15 for QK_K = 256 => index of block of 32 is il/2
    const int ib32 = il/2;
    il = il%2;
    // il = 0 or 1. il = 0 processes the first 16 quants in a block of 32, il = 1 the second 16
    device const uint32_t * q4 = (device const uint32_t *)xb->qs + 4*ib32;
    const int ls = ((xb->scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((xb->scales_h >> 2*ib32) & 3) << 4);
    const float d = (float)xb->d * (ls - 32);
    for (int i = 0; i < 4; ++i) {
        const uint32_t aux32 = (q4[i] >> 4*il) & 0x0f0f0f0f;
        const uchar4 q8 = as_type<uchar4>(aux32);
        reg[i][0] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8.x]);
        reg[i][1] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8.y]);
        reg[i][2] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8.z]);
        reg[i][3] = (typename value_type<type4x4>::type) (d * kvalues_iq4nl_f[q8.w]);
    }
}

template <typename type4x4>
void dequantize_tq2_0(device const block_tq2_0 * xb, short il, thread type4x4 & reg) {
    device const uint8_t * qs = xb->qs;
    const float d = xb->d;

    float4x4 reg_f;

    // 2 bits per element, 4 elements per byte, 128 elements per 32-byte group
    const short base = il * 16;
    for (int k = 0; k < 16; k++) {
        const int i = base + k;
        const int byte = ((i >> 7) & 1) * 32 + (i & 31);
        const int l = (i >> 5) & 3;
        reg_f[k/4][k%4] = d * (float)(((qs[byte] >> (2*l)) & 3) - 1);
    }

    reg = (type4x4) reg_f;
}

constant float turbo_centroids_2bit[4] = { -0.133462f, -0.039994f, 0.039994f, 0.133462f };
// 3-bit centroids for d=128
constant float turbo_centroids_3bit[8] = {
    -0.190685f, -0.117832f, -0.065717f, -0.021460f,
     0.021460f,  0.065717f,  0.117832f,  0.190685f
};
// Midpoints for 2-bit nearest centroid lookup
constant float turbo_mid_2bit[3] = { -0.086728f, 0.0f, 0.086728f };
// Midpoints for 3-bit
constant float turbo_mid_3bit[7] = { -0.154259f, -0.091775f, -0.043589f, 0.0f, 0.043589f, 0.091775f, 0.154259f };

// 4-bit PolarQuant centroids (16 levels) — optimal for N(0, 1/sqrt(128))
constant float turbo_centroids_4bit[16] = {
    -0.173926f, -0.117195f, -0.089527f, -0.068756f,
    -0.051262f, -0.035597f, -0.020989f, -0.006938f,
     0.006938f,  0.020989f,  0.035597f,  0.051262f,
     0.068756f,  0.089527f,  0.117195f,  0.173926f
};
constant float turbo_mid_4bit[15] = {
    -0.145560f, -0.103361f, -0.079142f, -0.060009f,
    -0.043430f, -0.028293f, -0.013963f,  0.000000f,
     0.013963f,  0.028293f,  0.043430f,  0.060009f,
     0.079142f,  0.103361f,  0.145560f
};

// Half-precision 4-bit centroid LUT for vec path
constant half turbo_centroids_4bit_h[16] = {
    -0.173926h, -0.117195h, -0.089527h, -0.068756h,
    -0.051262h, -0.035597h, -0.020989h, -0.006938h,
     0.006938h,  0.020989h,  0.035597h,  0.051262h,
     0.068756h,  0.089527h,  0.117195h,  0.173926h
};

// magnitudes of the 4-bit centroids, positive half only: they are symmetric, so index 8-15 map
// to mag[idx & 7] and 0-7 to mag[7 - (idx & 7)] with the sign flipped
constant half turbo_mag_4bit_h[8] = {
    0.006938h, 0.020989h, 0.035597h, 0.051262h,
    0.068756h, 0.089527h, 0.117195h, 0.173926h
};

// Half-precision 2-bit centroid LUT for vec path
constant half turbo_centroids_2bit_h[4] = {
    -0.133462h, -0.039994h, 0.039994h, 0.133462h
};

// Quantize 32 elements into one block_turbo2_0 (NO rotation — rotation happens
// at the 128-element group level in kernel_set_rows_turbo)
void quantize_turbo2_0(device const float * src, device block_turbo2_0 & dst) {
#pragma METAL fp math_mode(safe)
    float norm_sq = 0.0f;
    for (int j = 0; j < QK_TURBO2; j++) norm_sq += src[j] * src[j];
    float norm = sqrt(norm_sq);
    float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
    dst.norm = half(norm);

    for (int j = 0; j < QK_TURBO2 / 4; j++) dst.qs[j] = 0;

    for (int j = 0; j < QK_TURBO2; j++) {
        float val = src[j] * inv_norm;
        uint8_t idx;
        if      (val < turbo_mid_2bit[0]) idx = 0;
        else if (val < turbo_mid_2bit[1]) idx = 1;
        else if (val < turbo_mid_2bit[2]) idx = 2;
        else                              idx = 3;

        dst.qs[j / 4] |= (idx & 0x3) << ((j % 4) * 2);
    }
}

// Quantize 32 elements into one block_turbo3_0 (NO rotation — rotation happens
// at the 128-element group level in kernel_set_rows_turbo)
void quantize_turbo3_0(device const float * src, device block_turbo3_0 & dst) {
#pragma METAL fp math_mode(safe)
    // Compute norm for this 32-element sub-block
    float norm_sq = 0.0f;
    for (int j = 0; j < QK_TURBO3; j++) norm_sq += src[j] * src[j];
    float norm = sqrt(norm_sq);
    float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
    dst.norm = half(norm);

    // Quantize to 3-bit centroids
    for (int j = 0; j < QK_TURBO3 / 4; j++) dst.qs[j] = 0;
    for (int j = 0; j < QK_TURBO3 / 8; j++) dst.signs[j] = 0;

    for (int j = 0; j < QK_TURBO3; j++) {
        float val = src[j] * inv_norm;
        uint8_t idx;
        if      (val < turbo_mid_3bit[0]) idx = 0;
        else if (val < turbo_mid_3bit[1]) idx = 1;
        else if (val < turbo_mid_3bit[2]) idx = 2;
        else if (val < turbo_mid_3bit[3]) idx = 3;
        else if (val < turbo_mid_3bit[4]) idx = 4;
        else if (val < turbo_mid_3bit[5]) idx = 5;
        else if (val < turbo_mid_3bit[6]) idx = 6;
        else                              idx = 7;

        dst.qs[j / 4] |= (idx & 0x3) << ((j % 4) * 2);
        if (idx & 0x4) {
            dst.signs[j / 8] |= (1 << (j % 8));
        }
    }
}

void quantize_turbo4_0(device const float * src, device block_turbo4_0 & dst) {
#pragma METAL fp math_mode(safe)
    // 4-bit PolarQuant: normalize → rotate → quantize to 16 centroids → nibble pack
    float norm_sq = 0.0f;
    for (int j = 0; j < 128; j++) norm_sq += src[j] * src[j];
    float grp_norm = sqrt(norm_sq);
    float inv_norm = grp_norm > 1e-10f ? 1.0f / grp_norm : 0.0f;

    float x[128];
    for (int j = 0; j < 128; j++) x[j] = src[j] * inv_norm;
    turbo_rotate_forward(x, turbo_wht_signs1, turbo_wht_signs2);

    for (int j = 0; j < QK_TURBO4 / 2; j++) dst.qs[j] = 0;

    float recon_norm_sq = 0.0f;
    for (int j = 0; j < 128; j++) {
        float val = x[j];
        uint8_t idx;
        if      (val < turbo_mid_4bit[ 0]) idx = 0;
        else if (val < turbo_mid_4bit[ 1]) idx = 1;
        else if (val < turbo_mid_4bit[ 2]) idx = 2;
        else if (val < turbo_mid_4bit[ 3]) idx = 3;
        else if (val < turbo_mid_4bit[ 4]) idx = 4;
        else if (val < turbo_mid_4bit[ 5]) idx = 5;
        else if (val < turbo_mid_4bit[ 6]) idx = 6;
        else if (val < turbo_mid_4bit[ 7]) idx = 7;
        else if (val < turbo_mid_4bit[ 8]) idx = 8;
        else if (val < turbo_mid_4bit[ 9]) idx = 9;
        else if (val < turbo_mid_4bit[10]) idx = 10;
        else if (val < turbo_mid_4bit[11]) idx = 11;
        else if (val < turbo_mid_4bit[12]) idx = 12;
        else if (val < turbo_mid_4bit[13]) idx = 13;
        else if (val < turbo_mid_4bit[14]) idx = 14;
        else                               idx = 15;

        dst.qs[j / 2] |= (idx & 0xF) << ((j % 2) * 4);
        recon_norm_sq += turbo_centroids_4bit[idx] * turbo_centroids_4bit[idx];
    }

    dst.rnorm = half(0.0f);
    float recon_norm = sqrt(recon_norm_sq);
    dst.norm = half((recon_norm > 1e-10f) ? grp_norm / recon_norm : grp_norm);
}

// TurboQuant FA dequant (t4): decode 4 elements of a 128-value block in the
// WHT-rotated domain (no inverse WHT — the graph un-rotates the attention output).
// il selects the 4-element chunk (0..31) within the block.
template <typename type4>
void dequantize_turbo3_0_t4(device const block_turbo3_0 * xb, short il, thread type4 & reg) {
    const float norm = (float) xb->norm;
    // the 4-element chunk shares one qs byte (il) and one signs nibble (il>>1); load once
    const uint8_t qb = xb->qs[il];
    const uint8_t sb = xb->signs[il >> 1];
    const short so = (il & 1) * 4;
    for (short j = 0; j < 4; j++) {
        uint8_t low2 = (qb >> (j * 2)) & 0x3;
        uint8_t hi1  = (sb >> (so + j)) & 0x1;
        reg[j] = turbo_centroids_3bit[low2 | (hi1 << 2)] * norm;
    }
}

template <typename type4>
void dequantize_turbo2_0_t4(device const block_turbo2_0 * xb, short il, thread type4 & reg) {
    const float norm = (float) xb->norm;
    const uint8_t qb = xb->qs[il];  // 4 x 2-bit indices in one byte
    for (short j = 0; j < 4; j++) {
        uint8_t idx = (qb >> (j * 2)) & 0x3;
        reg[j] = turbo_centroids_2bit[idx] * norm;
    }
}

template <typename type4>
void dequantize_turbo4_0_t4(device const block_turbo4_0 * xb, short il, thread type4 & reg) {
    const float norm = (float) xb->norm;
    const uint8_t b0 = xb->qs[il*2];      // elements 0,1 (nibbles)
    const uint8_t b1 = xb->qs[il*2 + 1];  // elements 2,3
    reg[0] = turbo_centroids_4bit[ b0       & 0xF] * norm;
    reg[1] = turbo_centroids_4bit[(b0 >> 4) & 0xF] * norm;
    reg[2] = turbo_centroids_4bit[ b1       & 0xF] * norm;
    reg[3] = turbo_centroids_4bit[(b1 >> 4) & 0xF] * norm;
}

// ============================================================================
// C7 BK=64 wave64 GEMM fast single (16-elem) and pair (32-elem) dequantizers
// ============================================================================

template <typename block_q>
constexpr bool c7_pair_is_kquant() {
    return is_same<block_q, block_q2_K>::value ||
           is_same<block_q, block_q3_K>::value ||
           is_same<block_q, block_q4_K>::value ||
           is_same<block_q, block_q5_K>::value ||
           is_same<block_q, block_q6_K>::value;
}

template <typename block_q>
constexpr bool c7_uses_iq4nl_lut() {
    return is_same<block_q, block_iq4_nl>::value ||
           is_same<block_q, block_iq4_xs>::value;
}

template <typename block_q>
constexpr bool has_c7_dequant_pair() {
    return is_same<block_q, block_q8_0>::value    ||
           is_same<block_q, block_q4_0>::value    ||
           is_same<block_q, block_q4_1>::value    ||
           is_same<block_q, block_q5_0>::value    ||
           is_same<block_q, block_q5_1>::value    ||
           is_same<block_q, block_mxfp4>::value   ||
           is_same<block_q, block_nvfp4>::value   ||
           is_same<block_q, block_iq4_nl>::value  ||
           is_same<block_q, block_iq4_xs>::value  ||
           is_same<block_q, block_q4_K>::value    ||
           is_same<block_q, block_q2_K>::value    ||
           is_same<block_q, block_q3_K>::value    ||
           is_same<block_q, block_q5_K>::value    ||
           is_same<block_q, block_q6_K>::value    ||
           is_same<block_q, block_iq1_s>::value   ||
           is_same<block_q, block_iq1_m>::value   ||
           is_same<block_q, block_iq2_xxs>::value ||
           is_same<block_q, block_iq2_xs>::value  ||
           is_same<block_q, block_iq2_s>::value   ||
           is_same<block_q, block_iq3_xxs>::value ||
           is_same<block_q, block_iq3_s>::value;
}

// 4-byte-aligned loads for 2-byte-aligned quant arrays (caller guarantees base tensor data % 4 == 0)
static inline uint4 c7_load_u32x4_al2(device const uint16_t * p) {
    if (((ulong) p & 2u) == 0u) {
        device const uint * q = (device const uint *) p;
        return uint4(q[0], q[1], q[2], q[3]);
    }
    device const uint * q = (device const uint *) (p - 1);
    const uint a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3];
    const uint hi = p[7];
    return uint4((a0 >> 16) | (a1 << 16), (a1 >> 16) | (a2 << 16), (a2 >> 16) | (a3 << 16), (a3 >> 16) | (hi << 16));
}

static inline uint2 c7_load_u32x2_al2(device const uint16_t * p) {
    if (((ulong) p & 2u) == 0u) {
        device const uint * q = (device const uint *) p;
        return uint2(q[0], q[1]);
    }
    device const uint * q = (device const uint *) (p - 1);
    const uint a0 = q[0], a1 = q[1];
    const uint hi = p[3];
    return uint2((a0 >> 16) | (a1 << 16), (a1 >> 16) | (hi << 16));
}

template <typename block_q, typename type4x4>
inline void dequantize_c7_pair(device const block_q * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) xb; (void) il; (void) lut_h2; (void) r0; (void) r1;
}

// Q8_0 (34B, nl=2): single alignment branch, read d + 32 int8s once -> packed half2 multiply
template <typename type4x4>
inline void dequantize_c7_pair(device const block_q8_0 * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) il; (void) lut_h2;
    device const ushort * q16 = (device const ushort *) xb;
    half dh;
    uint w[8];
    if (((ulong) xb & 2u) != 0u) {
        dh = as_type<half>(q16[0]);
        device const uint * q32 = (device const uint *) (q16 + 1);
        FOR_UNROLL (int i = 0; i < 8; ++i) {
            w[i] = q32[i];
        }
    } else {
        device const uint * q32 = (device const uint *) q16;
        const uint a0 = q32[0], a1 = q32[1], a2 = q32[2], a3 = q32[3];
        const uint a4 = q32[4], a5 = q32[5], a6 = q32[6], a7 = q32[7];
        const uint hi = q16[16];
        dh   = as_type<half>(ushort(a0 & 0xFFFFu));
        w[0] = (a0 >> 16) | (a1 << 16);
        w[1] = (a1 >> 16) | (a2 << 16);
        w[2] = (a2 >> 16) | (a3 << 16);
        w[3] = (a3 >> 16) | (a4 << 16);
        w[4] = (a4 >> 16) | (a5 << 16);
        w[5] = (a5 >> 16) | (a6 << 16);
        w[6] = (a6 >> 16) | (a7 << 16);
        w[7] = (a7 >> 16) | (hi << 16);
    }
    const half2 d2 = half2(dh);
    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const char4 c0 = as_type<char4>(w[i]);
        const char4 c1 = as_type<char4>(w[i + 4]);
        h0[i] = half4(half2(c0.x, c0.y) * d2, half2(c0.z, c0.w) * d2);
        h1[i] = half4(half2(c1.x, c1.y) * d2, half2(c1.z, c1.w) * d2);
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// Q4_0 (18B, nl=2): read d + 16B qs once -> low/high nibbles via packed half2 FMA
template <typename type4x4>
inline void dequantize_c7_pair(device const block_q4_0 * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) il; (void) lut_h2;
    device const uint16_t * q16 = (device const uint16_t *) xb;
    half dh;
    uint4 w;
    if ((ulong) xb & 2u) {
        device const uint * q = (device const uint *) (q16 + 1);
        dh = as_type<half>(q16[0]);
        w  = uint4(q[0], q[1], q[2], q[3]);
    } else {
        device const uint * q = (device const uint *) q16;
        const uint a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3];
        const uint h  = q16[8];
        dh = as_type<half>(ushort(a0 & 0xFFFFu));
        w  = uint4((a0 >> 16) | (a1 << 16), (a1 >> 16) | (a2 << 16), (a2 >> 16) | (a3 << 16), (a3 >> 16) | (h << 16));
    }
    const half2 d2  = half2(dh);
    const half2 md2 = half2(-8.0h * dh);
    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 b = as_type<uchar4>(w[i]);
        h0[i] = half4(fma(half2(b.x & 15u, b.y & 15u), d2, md2), fma(half2(b.z & 15u, b.w & 15u), d2, md2));
        h1[i] = half4(fma(half2(b.x >> 4u, b.y >> 4u), d2, md2), fma(half2(b.z >> 4u, b.w >> 4u), d2, md2));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// Q4_1 (20B, nl=2): 4-byte aligned, read dm + 16B qs once
template <typename type4x4>
inline void dequantize_c7_pair(device const block_q4_1 * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) il; (void) lut_h2;
    device const uint * q32 = (device const uint *) xb;
    const half2 dm = as_type<half2>(q32[0]);
    const uint4 w  = uint4(q32[1], q32[2], q32[3], q32[4]);
    const half2 d2 = half2(dm.x);
    const half2 m2 = half2(dm.y);
    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 b = as_type<uchar4>(w[i]);
        h0[i] = half4(fma(half2(b.x & 15u, b.y & 15u), d2, m2), fma(half2(b.z & 15u, b.w & 15u), d2, m2));
        h1[i] = half4(fma(half2(b.x >> 4u, b.y >> 4u), d2, m2), fma(half2(b.z >> 4u, b.w >> 4u), d2, m2));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// Q5_0 (22B, nl=2): read d, qh, and 16B qs once
template <typename type4x4>
inline void dequantize_c7_pair(device const block_q5_0 * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) il; (void) lut_h2;
    device const uint16_t * q16 = (device const uint16_t *) xb;
    half dh;
    uint qh;
    uint4 w;
    if ((ulong) xb & 2u) {
        device const uint * q = (device const uint *) (q16 + 1);
        dh = as_type<half>(q16[0]);
        qh = q[0];
        w  = uint4(q[1], q[2], q[3], q[4]);
    } else {
        device const uint * q = (device const uint *) q16;
        dh = as_type<half>(ushort(q[0] & 0xFFFFu));
        qh = (q[0] >> 16) | (q[1] << 16);
        w  = uint4((q[1] >> 16) | (q[2] << 16), (q[2] >> 16) | (q[3] << 16), (q[3] >> 16) | (q[4] << 16), (q[4] >> 16) | (uint(q16[10]) << 16));
    }
    const half2 d2  = half2(dh);
    const half2 md2 = half2(-16.0h * dh);
    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 b = as_type<uchar4>(w[i]);
        const uint hl  = qh >> (4 * i);
        const uint hh  = qh >> (16 + 4 * i);
        const half2 l0 = half2((b.x & 15u) | ((hl & 1u) << 4), (b.y & 15u) | ((hl & 2u) << 3));
        const half2 l1 = half2((b.z & 15u) | ((hl & 4u) << 2), (b.w & 15u) | ((hl & 8u) << 1));
        const half2 u0 = half2((b.x >> 4u) | ((hh & 1u) << 4), (b.y >> 4u) | ((hh & 2u) << 3));
        const half2 u1 = half2((b.z >> 4u) | ((hh & 4u) << 2), (b.w >> 4u) | ((hh & 8u) << 1));
        h0[i] = half4(fma(l0, d2, md2), fma(l1, d2, md2));
        h1[i] = half4(fma(u0, d2, md2), fma(u1, d2, md2));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// Q5_1 (24B, nl=2): 4-byte aligned, read dm, qh, and 16B qs once
template <typename type4x4>
inline void dequantize_c7_pair(device const block_q5_1 * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) il; (void) lut_h2;
    device const uint * q = (device const uint *) xb;
    const half2 dm = as_type<half2>(q[0]);
    const uint  qh = q[1];
    const uint4 w  = uint4(q[2], q[3], q[4], q[5]);
    const half2 d2 = half2(dm.x);
    const half2 m2 = half2(dm.y);
    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 b = as_type<uchar4>(w[i]);
        const uint hl  = qh >> (4 * i);
        const uint hh  = qh >> (16 + 4 * i);
        const half2 l0 = half2((b.x & 15u) | ((hl & 1u) << 4), (b.y & 15u) | ((hl & 2u) << 3));
        const half2 l1 = half2((b.z & 15u) | ((hl & 4u) << 2), (b.w & 15u) | ((hl & 8u) << 1));
        const half2 u0 = half2((b.x >> 4u) | ((hh & 1u) << 4), (b.y >> 4u) | ((hh & 2u) << 3));
        const half2 u1 = half2((b.z >> 4u) | ((hh & 4u) << 2), (b.w >> 4u) | ((hh & 8u) << 1));
        h0[i] = half4(fma(l0, d2, m2), fma(l1, d2, m2));
        h1[i] = half4(fma(u0, d2, m2), fma(u1, d2, m2));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// MXFP4 (17B, nl=2): read 5 aligned words once -> branchless e2m1_pk2 for both low & high nibbles
template <typename type4x4>
inline void dequantize_c7_pair(device const block_mxfp4 * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) il; (void) lut_h2;
    const uint s = (uint) ((ulong) xb & 3u);
    device const uint * q = (device const uint *) ((device const uint8_t *) xb - s);
    const uint q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = q[4];
    const uint sh = 8u * s + 8u;
    const uint4 w = uint4(uint(as_type<ulong>(uint2(q0, q1)) >> sh), uint(as_type<ulong>(uint2(q1, q2)) >> sh),
                          uint(as_type<ulong>(uint2(q2, q3)) >> sh), uint(as_type<ulong>(uint2(q3, q4)) >> sh));
    const uint8_t e = uint8_t(q0 >> (8u * s));

    float4x4 f0, f1;
    if (e <= 240u) {
        const float d = e8m0_to_fp32_s14(e);
        FOR_UNROLL (int i = 0; i < 4; ++i) {
            const uint x = w[i];
            const float2 a0 = e2m1_pk2(x      ) * d;
            const float2 b0 = e2m1_pk2(x >>  8) * d;
            const float2 a1 = e2m1_pk2(x >>  4) * d;
            const float2 b1 = e2m1_pk2(x >> 12) * d;
            f0[i] = float4(a0.x, b0.x, a0.y, b0.y);
            f1[i] = float4(a1.x, b1.x, a1.y, b1.y);
        }
    } else {
        const float d = e8m0_to_fp32(e);
        FOR_UNROLL (int i = 0; i < 4; ++i) {
            const uint x = w[i];
            const float2 a0 = (e2m1_pk2(x      ) * 16384.0f) * d;
            const float2 b0 = (e2m1_pk2(x >>  8) * 16384.0f) * d;
            const float2 a1 = (e2m1_pk2(x >>  4) * 16384.0f) * d;
            const float2 b1 = (e2m1_pk2(x >> 12) * 16384.0f) * d;
            f0[i] = float4(a0.x, b0.x, a0.y, b0.y);
            f1[i] = float4(a1.x, b1.x, a1.y, b1.y);
        }
    }
    r0 = (type4x4) f0;
    r1 = (type4x4) f1;
}

// IQ4_NL (18B, nl=2): read d + 16B qs once -> 16x LDS half2 LUT lookups produce all 32 weights
template <typename type4x4>
inline void dequantize_c7_pair(device const block_iq4_nl * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) il;
    device const uint16_t * q16 = (device const uint16_t *) xb;
    half dh;
    uint4 w;
    if ((ulong) xb & 2u) {
        device const uint * q = (device const uint *) (q16 + 1);
        dh = as_type<half>(q16[0]);
        w  = uint4(q[0], q[1], q[2], q[3]);
    } else {
        device const uint * q = (device const uint *) q16;
        const uint a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3];
        const uint h  = q16[8];
        dh = as_type<half>(ushort(a0 & 0xFFFFu));
        w  = uint4((a0 >> 16) | (a1 << 16), (a1 >> 16) | (a2 << 16), (a2 >> 16) | (a3 << 16), (a3 >> 16) | (h << 16));
    }
    const half2 d2 = half2(dh);
    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 b = as_type<uchar4>(w[i]);
        const half2 p0 = lut_h2[b.x] * d2;
        const half2 p1 = lut_h2[b.y] * d2;
        const half2 p2 = lut_h2[b.z] * d2;
        const half2 p3 = lut_h2[b.w] * d2;
        h0[i] = half4(p0.x, p1.x, p2.x, p3.x);
        h1[i] = half4(p0.y, p1.y, p2.y, p3.y);
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// IQ4_XS (136B, nl=16): ib32 = il/2, read 4 words + scale once -> 16x LDS half2 LUT -> 32 weights
template <typename type4x4>
inline void dequantize_c7_pair(device const block_iq4_xs * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    const int ib32 = (int) il >> 1;
    device const uint32_t * q4 = (device const uint32_t *) xb->qs + 4 * ib32;
    const uint4 w  = uint4(q4[0], q4[1], q4[2], q4[3]);
    const int ls   = ((xb->scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0xf) | (((xb->scales_h >> (2 * ib32)) & 3) << 4);
    const half2 d2 = half2((half) ((float) xb->d * (ls - 32)));
    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 b = as_type<uchar4>(w[i]);
        const half2 p0 = lut_h2[b.x] * d2;
        const half2 p1 = lut_h2[b.y] * d2;
        const half2 p2 = lut_h2[b.z] * d2;
        const half2 p3 = lut_h2[b.w] * d2;
        h0[i] = half4(p0.x, p1.x, p2.x, p3.x);
        h1[i] = half4(p0.y, p1.y, p2.y, p3.y);
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// Q4_K (144B, nl=16): K-quant pair (il, il+2) shares hdr + uint4 qs -> 2x global_load_dwordx4 for 32 weights
template <typename type4x4>
inline void dequantize_c7_pair(device const block_q4_K * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const int qoff  = ((int) il / 4) * 32 + 16 * ((int) il & 1);
    const uint4 qsv = *(device const uint4 *) (xb->qs + qoff);
    const uint4 hdr = *(device const uint4 *) xb;
    const half2 dm  = as_type<half2>(hdr.x);

    const short is   = (il / 4) * 2;
    const uchar2 sc0 = get_scale_min_k4_just2_w<false>(is, 0, hdr.y, hdr.z, hdr.w, false);
    const uchar2 sc1 = get_scale_min_k4_just2_w<false>(is, 1, hdr.y, hdr.z, hdr.w, false);

    const half2 dl0 = half2((half) ((float) dm[0] * (float) sc0[0]));
    const half2 ml0 = half2((half) (-(float) dm[1] * (float) sc0[1]));
    const half2 dl1 = half2((half) ((float) dm[0] * (float) sc1[0]));
    const half2 ml1 = half2((half) (-(float) dm[1] * (float) sc1[1]));

    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 b = as_type<uchar4>(qsv[i]);
        h0[i] = half4(fma(half2(b.x & 15u, b.y & 15u), dl0, ml0), fma(half2(b.z & 15u, b.w & 15u), dl0, ml0));
        h1[i] = half4(fma(half2(b.x >> 4u, b.y >> 4u), dl1, ml1), fma(half2(b.z >> 4u, b.w >> 4u), dl1, ml1));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// Q5_K (176B, nl=16): K-quant pair (il, il+2) shares hdr + uint4 qs + uint4 qh
template <typename type4x4>
inline void dequantize_c7_pair(device const block_q5_K * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const int qoff  = 32 * ((int) il / 4) + 16 * ((int) il & 1);
    const int hoff  = 16 * ((int) il & 1);
    const uint4 qsv = *(device const uint4 *) (xb->qs + qoff);
    const uint4 qhv = *(device const uint4 *) (xb->qh + hoff);
    const uint4 hdr = *(device const uint4 *) xb;
    const half2 dm  = as_type<half2>(hdr.x);

    const short is   = (il / 4) * 2;
    const uchar2 sc0 = get_scale_min_k4_just2_w<false>(is, 0, hdr.y, hdr.z, hdr.w, false);
    const uchar2 sc1 = get_scale_min_k4_just2_w<false>(is, 1, hdr.y, hdr.z, hdr.w, false);

    const half2 dl0 = half2((half) ((float) dm[0] * (float) sc0[0]));
    const half2 ml0 = half2((half) (-(float) dm[1] * (float) sc0[1]));
    const half2 dl1 = half2((half) ((float) dm[0] * (float) sc1[0]));
    const half2 ml1 = half2((half) (-(float) dm[1] * (float) sc1[1]));

    const uint s0 = (uint) (il / 2);
    const uint s1 = s0 + 1u;

    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 b = as_type<uchar4>(qsv[i]);
        const uchar4 h = as_type<uchar4>(qhv[i]);
        const half2 l0 = half2((b.x & 15u) | (((h.x >> s0) & 1u) << 4), (b.y & 15u) | (((h.y >> s0) & 1u) << 4));
        const half2 l1 = half2((b.z & 15u) | (((h.z >> s0) & 1u) << 4), (b.w & 15u) | (((h.w >> s0) & 1u) << 4));
        const half2 u0 = half2((b.x >> 4u) | (((h.x >> s1) & 1u) << 4), (b.y >> 4u) | (((h.y >> s1) & 1u) << 4));
        const half2 u1 = half2((b.z >> 4u) | (((h.z >> s1) & 1u) << 4), (b.w >> 4u) | (((h.w >> s1) & 1u) << 4));
        h0[i] = half4(fma(l0, dl0, ml0), fma(l1, dl0, ml0));
        h1[i] = half4(fma(u0, dl1, ml1), fma(u1, dl1, ml1));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// Q2_K (84B, nl=16): K-quant pair (il, il+2) shares dm + uint4 qs
template <typename type4x4>
inline void dequantize_c7_pair(device const block_q2_K * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const half2 dm   = as_type<half2>(*((device const uint *) &xb->d));
    const uint8_t s0 = xb->scales[il];
    const uint8_t s1 = xb->scales[il + 2];

    const int qoff = 32 * ((int) il / 8) + 16 * ((int) il & 1);
    const uint4 qw = load_words16((device const uint16_t *) (xb->qs + qoff));
    const uint sh0 = 2u * ((uint) (il / 2) & 3u);
    const uint sh1 = sh0 + 2u;

    const half2 dl0 = half2((half) ((float) dm.x * (float) (s0 & 0xFu)));
    const half2 ml0 = half2((half) (-(float) dm.y * (float) (s0 >> 4)));
    const half2 dl1 = half2((half) ((float) dm.x * (float) (s1 & 0xFu)));
    const half2 ml1 = half2((half) (-(float) dm.y * (float) (s1 >> 4)));

    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 q0 = as_type<uchar4>((qw[i] >> sh0) & 0x03030303u);
        const uchar4 q1 = as_type<uchar4>((qw[i] >> sh1) & 0x03030303u);
        h0[i] = half4(fma(half2(q0.x, q0.y), dl0, ml0), fma(half2(q0.z, q0.w), dl0, ml0));
        h1[i] = half4(fma(half2(q1.x, q1.y), dl1, ml1), fma(half2(q1.z, q1.w), dl1, ml1));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// Q6_K (210B, nl=16): K-quant pair (il, il+2) shares d_all + qh, uses 4B-aligned loads + packed half2 FMA
template <typename type4x4>
inline void dequantize_c7_pair(device const block_q6_K * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const float d_all = (float) xb->d;
    const float sc0   = (float) xb->scales[il];
    const float sc1   = (float) xb->scales[il + 2];
    const half2 dl0   = half2((half) (d_all * sc0));
    const half2 ml0   = half2((half) (-32.0f * d_all * sc0));
    const half2 dl1   = half2((half) (d_all * sc1));
    const half2 ml1   = half2((half) (-32.0f * d_all * sc1));

    const int base_ql = 32 * ((int) il / 8) + 8 * ((int) il & 1);
    const int base_qh = 16 * ((int) il / 8) + 8 * ((int) il & 1);
    device const uint16_t * ql0 = (device const uint16_t *) xb->ql + base_ql;
    device const uint16_t * ql1 = ql0 + 16;
    device const uint16_t * qh  = (device const uint16_t *) xb->qh + base_qh;

    const uint4 wl0 = c7_load_u32x4_al2(ql0);
    const uint4 wl1 = c7_load_u32x4_al2(ql1);
    const uint4 wh  = c7_load_u32x4_al2(qh);

    const bool hi_nib = (((int) il / 2) & 2) != 0;
    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        uint q0_u, q1_u;
        if (!hi_nib) {
            q0_u = (wl0[i] & 0x0F0F0F0Fu) | ((wh[i] & 0x03030303u) << 4);
            q1_u = (wl1[i] & 0x0F0F0F0Fu) | ((wh[i] & 0x0C0C0C0Cu) << 2);
        } else {
            q0_u = ((wl0[i] >> 4) & 0x0F0F0F0Fu) | (wh[i] & 0x30303030u);
            q1_u = ((wl1[i] >> 4) & 0x0F0F0F0Fu) | ((wh[i] >> 2) & 0x30303030u);
        }
        const uchar4 q0 = as_type<uchar4>(q0_u);
        const uchar4 q1 = as_type<uchar4>(q1_u);
        h0[i] = half4(fma(half2(q0.x, q0.y), dl0, ml0), fma(half2(q0.z, q0.w), dl0, ml0));
        h1[i] = half4(fma(half2(q1.x, q1.y), dl1, ml1), fma(half2(q1.z, q1.w), dl1, ml1));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// Q3_K (110B, nl=16): K-quant pair (il, il+2) shares qs + hmask, branchless half2 FMA
template <typename type4x4>
inline void dequantize_c7_pair(device const block_q3_K * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const float d_all = (float) xb->d;
    const int is0 = (int) il;
    const int is1 = is0 + 2;

    const uint8_t s0_lo = ((uint8_t) xb->scales[is0 & 7]) >> (is0 >= 8 ? 4 : 0);
    const uint8_t s0_hi = (((uint8_t) xb->scales[8 + (is0 & 3)]) >> (2 * (is0 >> 2))) & 3u;
    const uint8_t s1_lo = ((uint8_t) xb->scales[is1 & 7]) >> (is1 >= 8 ? 4 : 0);
    const uint8_t s1_hi = (((uint8_t) xb->scales[8 + (is1 & 3)]) >> (2 * (is1 >> 2))) & 3u;

    const float dl0_f = d_all * (float) ((int) ((s0_lo & 0xFu) | (s0_hi << 4)) - 32);
    const float dl1_f = d_all * (float) ((int) ((s1_lo & 0xFu) | (s1_hi << 4)) - 32);
    const half2 dl0   = half2((half) dl0_f);
    const half2 ml0   = half2((half) (-4.0f * dl0_f));
    const half2 dl1   = half2((half) dl1_f);
    const half2 ml1   = half2((half) (-4.0f * dl1_f));

    const int qoff = 32 * (is0 / 8) + 16 * (is0 & 1);
    const int hoff = 16 * (is0 & 1);
    const uint4 wq = c7_load_u32x4_al2((device const uint16_t *) (xb->qs + qoff));
    const uint4 wh = c7_load_u32x4_al2((device const uint16_t *) (xb->hmask + hoff));

    const uint sh0 = 2u * ((uint) (is0 / 2) & 3u);
    const uint sh1 = sh0 + 2u;
    const uint hb0 = (uint) (is0 / 2);
    const uint hb1 = hb0 + 1u;

    half4x4 h0, h1;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 q0 = as_type<uchar4>(((wq[i] >> sh0) & 0x03030303u) | (((wh[i] >> hb0) & 0x01010101u) << 2));
        const uchar4 q1 = as_type<uchar4>(((wq[i] >> sh1) & 0x03030303u) | (((wh[i] >> hb1) & 0x01010101u) << 2));
        h0[i] = half4(fma(half2(q0.x, q0.y), dl0, ml0), fma(half2(q0.z, q0.w), dl0, ml0));
        h1[i] = half4(fma(half2(q1.x, q1.y), dl1, ml1), fma(half2(q1.z, q1.w), dl1, ml1));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// NVFP4 (36B, nl=4): prescaled by 2^-6 (caller multiplies final acc by 64.0f)
template <typename type4x4>
inline void dequantize_c7_pair(device const block_nvfp4 * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    device const uint32_t * q32 = (device const uint32_t *) (xb->qs + 8 * (int) il);
    const uint32_t w0 = q32[0], w1 = q32[1], w2 = q32[2], w3 = q32[3];
    const float d0 = ue4m3_to_fp32_s8(xb->d[(int) il]);
    const float d1 = ue4m3_to_fp32_s8(xb->d[(int) il + 1]);

    float4x4 f0, f1;
    {
        const float2 a0 = e2m1_pk2(w0      ) * d0;
        const float2 b0 = e2m1_pk2(w0 >>  8) * d0;
        const float2 a1 = e2m1_pk2(w1      ) * d0;
        const float2 b1 = e2m1_pk2(w1 >>  8) * d0;
        const float2 c0 = e2m1_pk2(w0 >>  4) * d0;
        const float2 d_0 = e2m1_pk2(w0 >> 12) * d0;
        const float2 c1 = e2m1_pk2(w1 >>  4) * d0;
        const float2 d_1 = e2m1_pk2(w1 >> 12) * d0;
        f0[0] = float4(a0.x, b0.x, a0.y, b0.y);
        f0[1] = float4(a1.x, b1.x, a1.y, b1.y);
        f0[2] = float4(c0.x, d_0.x, c0.y, d_0.y);
        f0[3] = float4(c1.x, d_1.x, c1.y, d_1.y);
    }
    {
        const float2 a0 = e2m1_pk2(w2      ) * d1;
        const float2 b0 = e2m1_pk2(w2 >>  8) * d1;
        const float2 a1 = e2m1_pk2(w3      ) * d1;
        const float2 b1 = e2m1_pk2(w3 >>  8) * d1;
        const float2 c0 = e2m1_pk2(w2 >>  4) * d1;
        const float2 d_0 = e2m1_pk2(w2 >> 12) * d1;
        const float2 c1 = e2m1_pk2(w3 >>  4) * d1;
        const float2 d_1 = e2m1_pk2(w3 >> 12) * d1;
        f1[0] = float4(a0.x, b0.x, a0.y, b0.y);
        f1[1] = float4(a1.x, b1.x, a1.y, b1.y);
        f1[2] = float4(c0.x, d_0.x, c0.y, d_0.y);
        f1[3] = float4(c1.x, d_1.x, c1.y, d_1.y);
    }
    r0 = (type4x4) f0;
    r1 = (type4x4) f1;
}

// IQ1_M (56B, nl=16): ib32 = il/2, read scales + qs + qh once, 32-bit grid loads + half2 FMA
template <typename type4x4>
inline void dequantize_c7_pair(device const block_iq1_m * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const int ib32 = (int) il >> 1;
    device const uint16_t * sc = (device const uint16_t *) xb->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u);
    const float d = scale.f16;

    const uint16_t sc_w = sc[ib32 >> 1];
    const float dl0_f   = d * (float) (2 * ((sc_w >> (6 * (ib32 & 1) + 0)) & 7) + 1);
    const float dl1_f   = d * (float) (2 * ((sc_w >> (6 * (ib32 & 1) + 3)) & 7) + 1);
    const half2 dl0     = half2((half) dl0_f);
    const half2 dl1     = half2((half) dl1_f);

    const uint32_t qsw = ((device const uint32_t *) xb->qs)[ib32];
    const uint16_t qhw = ((device const uint16_t *) xb->qh)[ib32];

    const half2 ml0 = half2((half) (dl0_f * ((qhw & 0x0008u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA))));
    const half2 ml1 = half2((half) (dl0_f * ((qhw & 0x0080u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA))));
    const half2 ml2 = half2((half) (dl1_f * ((qhw & 0x0800u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA))));
    const half2 ml3 = half2((half) (dl1_f * ((qhw & 0x8000u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA))));

    const uint g0 = iq1s_grid_gpu[(qsw & 0xFFu)          | (((uint) qhw << 8) & 0x700u)];
    const uint g1 = iq1s_grid_gpu[((qsw >>  8) & 0xFFu)  | (((uint) qhw << 4) & 0x700u)];
    const uint g2 = iq1s_grid_gpu[((qsw >> 16) & 0xFFu)  | ((uint) qhw & 0x700u)];
    const uint g3 = iq1s_grid_gpu[(qsw >> 24)            | (((uint) qhw >> 4) & 0x700u)];

    half4x4 h0, h1;
    {
        const uchar4 lo = as_type<uchar4>(g0 & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((g0 >> 4) & 0x0F0F0F0Fu);
        h0[0] = half4(fma(half2(lo.x, lo.y), dl0, ml0), fma(half2(lo.z, lo.w), dl0, ml0));
        h0[1] = half4(fma(half2(hi.x, hi.y), dl0, ml0), fma(half2(hi.z, hi.w), dl0, ml0));
    }
    {
        const uchar4 lo = as_type<uchar4>(g1 & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((g1 >> 4) & 0x0F0F0F0Fu);
        h0[2] = half4(fma(half2(lo.x, lo.y), dl0, ml1), fma(half2(lo.z, lo.w), dl0, ml1));
        h0[3] = half4(fma(half2(hi.x, hi.y), dl0, ml1), fma(half2(hi.z, hi.w), dl0, ml1));
    }
    {
        const uchar4 lo = as_type<uchar4>(g2 & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((g2 >> 4) & 0x0F0F0F0Fu);
        h1[0] = half4(fma(half2(lo.x, lo.y), dl1, ml2), fma(half2(lo.z, lo.w), dl1, ml2));
        h1[1] = half4(fma(half2(hi.x, hi.y), dl1, ml2), fma(half2(hi.z, hi.w), dl1, ml2));
    }
    {
        const uchar4 lo = as_type<uchar4>(g3 & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((g3 >> 4) & 0x0F0F0F0Fu);
        h1[2] = half4(fma(half2(lo.x, lo.y), dl1, ml3), fma(half2(lo.z, lo.w), dl1, ml3));
        h1[3] = half4(fma(half2(hi.x, hi.y), dl1, ml3), fma(half2(hi.z, hi.w), dl1, ml3));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// IQ2_XS (74B, nl=16): ib32 = il/2, read 4x uint16 qs + scales once, 64-bit grid + sign-bit XOR
template <typename type4x4>
inline void dequantize_c7_pair(device const block_iq2_xs * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const int ib32  = (int) il >> 1;
    const uint2 q2w = c7_load_u32x2_al2(xb->qs + 4 * ib32);
    const uint8_t sc = xb->scales[ib32];
    const half2 dl0 = half2((half) ((float) xb->d * (0.5f + (float) (sc & 0xfu)) * 0.25f));
    const half2 dl1 = half2((half) ((float) xb->d * (0.5f + (float) (sc >> 4))   * 0.25f));

    half4x4 h0, h1;
    FOR_UNROLL (int g = 0; g < 4; ++g) {
        const uint16_t qw = (uint16_t) (((g < 2 ? q2w.x : q2w.y) >> (16 * (g & 1))) & 0xFFFFu);
        const uint2 gv    = as_type<uint2>(iq2xs_grid[qw & 511u]);
        const uint8_t sg  = ksigns_iq2xs[qw >> 9];
        const half2 dlh   = (g < 2) ? dl0 : dl1;
        const uchar4 lo   = as_type<uchar4>(gv.x);
        const uchar4 hi   = as_type<uchar4>(gv.y);

        half2 v0 = half2(lo.x, lo.y) * dlh;
        half2 v1 = half2(lo.z, lo.w) * dlh;
        half2 v2 = half2(hi.x, hi.y) * dlh;
        half2 v3 = half2(hi.z, hi.w) * dlh;
        v0 = as_type<half2>(as_type<ushort2>(v0) ^ ushort2((sg & 1u) ? 0x8000u : 0u, (sg & 2u) ? 0x8000u : 0u));
        v1 = as_type<half2>(as_type<ushort2>(v1) ^ ushort2((sg & 4u) ? 0x8000u : 0u, (sg & 8u) ? 0x8000u : 0u));
        v2 = as_type<half2>(as_type<ushort2>(v2) ^ ushort2((sg & 16u) ? 0x8000u : 0u, (sg & 32u) ? 0x8000u : 0u));
        v3 = as_type<half2>(as_type<ushort2>(v3) ^ ushort2((sg & 64u) ? 0x8000u : 0u, (sg & 128u) ? 0x8000u : 0u));
        if (g == 0)      { h0[0] = half4(v0, v1); h0[1] = half4(v2, v3); }
        else if (g == 1) { h0[2] = half4(v0, v1); h0[3] = half4(v2, v3); }
        else if (g == 2) { h1[0] = half4(v0, v1); h1[1] = half4(v2, v3); }
        else             { h1[2] = half4(v0, v1); h1[3] = half4(v2, v3); }
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// IQ2_S (82B, nl=16): ib32 = il/2, read qs + signs + qh + scales once, 64-bit grid + sign-bit XOR
template <typename type4x4>
inline void dequantize_c7_pair(device const block_iq2_s * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const int ib32 = (int) il >> 1;
    device const uint16_t * qs16 = (device const uint16_t *) (xb->qs + 4 * ib32);
    device const uint16_t * sg16 = (device const uint16_t *) (xb->qs + QK_K / 8 + 4 * ib32);
    const uint32_t qsw = (uint32_t) qs16[0] | ((uint32_t) qs16[1] << 16);
    const uint32_t sgw = (uint32_t) sg16[0] | ((uint32_t) sg16[1] << 16);
    const uint32_t qh  = (uint32_t) xb->qh[ib32];
    const uint8_t  sc  = xb->scales[ib32];
    const half2 dl0 = half2((half) ((float) xb->d * (0.5f + (float) (sc & 0xfu)) * 0.25f));
    const half2 dl1 = half2((half) ((float) xb->d * (0.5f + (float) (sc >> 4))   * 0.25f));

    half4x4 h0, h1;
    FOR_UNROLL (int g = 0; g < 4; ++g) {
        const uint32_t idx = ((qsw >> (8 * g)) & 0xFFu) | (((qh >> (2 * g)) & 3u) << 8);
        const uint2 gv     = as_type<uint2>(iq2s_grid[idx]);
        const uint32_t sg  = (sgw >> (8 * g)) & 0xFFu;
        const half2 dlh    = (g < 2) ? dl0 : dl1;
        const uchar4 lo    = as_type<uchar4>(gv.x);
        const uchar4 hi    = as_type<uchar4>(gv.y);

        half2 v0 = half2(lo.x, lo.y) * dlh;
        half2 v1 = half2(lo.z, lo.w) * dlh;
        half2 v2 = half2(hi.x, hi.y) * dlh;
        half2 v3 = half2(hi.z, hi.w) * dlh;
        v0 = as_type<half2>(as_type<ushort2>(v0) ^ ushort2((sg & 1u) ? 0x8000u : 0u, (sg & 2u) ? 0x8000u : 0u));
        v1 = as_type<half2>(as_type<ushort2>(v1) ^ ushort2((sg & 4u) ? 0x8000u : 0u, (sg & 8u) ? 0x8000u : 0u));
        v2 = as_type<half2>(as_type<ushort2>(v2) ^ ushort2((sg & 16u) ? 0x8000u : 0u, (sg & 32u) ? 0x8000u : 0u));
        v3 = as_type<half2>(as_type<ushort2>(v3) ^ ushort2((sg & 64u) ? 0x8000u : 0u, (sg & 128u) ? 0x8000u : 0u));
        if (g == 0)      { h0[0] = half4(v0, v1); h0[1] = half4(v2, v3); }
        else if (g == 1) { h0[2] = half4(v0, v1); h0[3] = half4(v2, v3); }
        else if (g == 2) { h1[0] = half4(v0, v1); h1[1] = half4(v2, v3); }
        else             { h1[2] = half4(v0, v1); h1[3] = half4(v2, v3); }
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// IQ3_XXS (98B, nl=16): ib32 = il/2, read 8B qs + 4B gas once, 32-bit grid + sign-bit XOR
template <typename type4x4>
inline void dequantize_c7_pair(device const block_iq3_xxs * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const int ib32 = (int) il >> 1;
    const uint2 qsw = c7_load_u32x2_al2((device const uint16_t *) (xb->qs + 8 * ib32));
    device const uint16_t * gas = (device const uint16_t *) (xb->qs + QK_K / 4) + 2 * ib32;
    const uint32_t aux32 = (uint32_t) gas[0] | ((uint32_t) gas[1] << 16);
    const half2 dlh = half2((half) ((float) xb->d * (0.5f + (float) (aux32 >> 28)) * 0.5f));

    half4x4 h0, h1;
    FOR_UNROLL (int g = 0; g < 4; ++g) {
        const uint32_t word = (g < 2) ? qsw.x : qsw.y;
        const uint32_t idx0 = (word >> (16 * (g & 1) + 0)) & 0xFFu;
        const uint32_t idx1 = (word >> (16 * (g & 1) + 8)) & 0xFFu;
        const uchar4 g0 = as_type<uchar4>(iq3xxs_grid[idx0]);
        const uchar4 g1 = as_type<uchar4>(iq3xxs_grid[idx1]);
        const uint8_t sg = ksigns_iq2xs[(aux32 >> (7 * g)) & 127u];

        half2 v0 = half2(g0.x, g0.y) * dlh;
        half2 v1 = half2(g0.z, g0.w) * dlh;
        half2 v2 = half2(g1.x, g1.y) * dlh;
        half2 v3 = half2(g1.z, g1.w) * dlh;
        v0 = as_type<half2>(as_type<ushort2>(v0) ^ ushort2((sg & 1u) ? 0x8000u : 0u, (sg & 2u) ? 0x8000u : 0u));
        v1 = as_type<half2>(as_type<ushort2>(v1) ^ ushort2((sg & 4u) ? 0x8000u : 0u, (sg & 8u) ? 0x8000u : 0u));
        v2 = as_type<half2>(as_type<ushort2>(v2) ^ ushort2((sg & 16u) ? 0x8000u : 0u, (sg & 32u) ? 0x8000u : 0u));
        v3 = as_type<half2>(as_type<ushort2>(v3) ^ ushort2((sg & 64u) ? 0x8000u : 0u, (sg & 128u) ? 0x8000u : 0u));
        if (g == 0)      { h0[0] = half4(v0, v1); h0[1] = half4(v2, v3); }
        else if (g == 1) { h0[2] = half4(v0, v1); h0[3] = half4(v2, v3); }
        else if (g == 2) { h1[0] = half4(v0, v1); h1[1] = half4(v2, v3); }
        else             { h1[2] = half4(v0, v1); h1[3] = half4(v2, v3); }
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// IQ3_S (110B, nl=16): ib32 = il/2, read 8B qs + 4B signs + qh + scale once, 32-bit grid + sign-bit XOR
template <typename type4x4>
inline void dequantize_c7_pair(device const block_iq3_s * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const int ib32  = (int) il >> 1;
    const uint2 qsw = c7_load_u32x2_al2((device const uint16_t *) (xb->qs + 8 * ib32));
    device const uint16_t * sg16 = (device const uint16_t *) (xb->signs + 4 * ib32);
    const uint32_t sgw = (uint32_t) sg16[0] | ((uint32_t) sg16[1] << 16);
    const uint32_t qh  = (uint32_t) xb->qh[ib32];
    const half2 dlh = half2((half) ((float) xb->d * (float) (1 + 2 * ((xb->scales[ib32 >> 1] >> (4 * (ib32 & 1))) & 0xf))));

    half4x4 h0, h1;
    FOR_UNROLL (int g = 0; g < 4; ++g) {
        const uint32_t word = (g < 2) ? qsw.x : qsw.y;
        const uint32_t idx0 = ((word >> (16 * (g & 1) + 0)) & 0xFFu) | (((qh >> (2 * g + 0)) & 1u) << 8);
        const uint32_t idx1 = ((word >> (16 * (g & 1) + 8)) & 0xFFu) | (((qh >> (2 * g + 1)) & 1u) << 8);
        const uchar4 g0 = as_type<uchar4>(iq3s_grid[idx0]);
        const uchar4 g1 = as_type<uchar4>(iq3s_grid[idx1]);
        const uint32_t sg = (sgw >> (8 * g)) & 0xFFu;

        half2 v0 = half2(g0.x, g0.y) * dlh;
        half2 v1 = half2(g0.z, g0.w) * dlh;
        half2 v2 = half2(g1.x, g1.y) * dlh;
        half2 v3 = half2(g1.z, g1.w) * dlh;
        v0 = as_type<half2>(as_type<ushort2>(v0) ^ ushort2((sg & 1u) ? 0x8000u : 0u, (sg & 2u) ? 0x8000u : 0u));
        v1 = as_type<half2>(as_type<ushort2>(v1) ^ ushort2((sg & 4u) ? 0x8000u : 0u, (sg & 8u) ? 0x8000u : 0u));
        v2 = as_type<half2>(as_type<ushort2>(v2) ^ ushort2((sg & 16u) ? 0x8000u : 0u, (sg & 32u) ? 0x8000u : 0u));
        v3 = as_type<half2>(as_type<ushort2>(v3) ^ ushort2((sg & 64u) ? 0x8000u : 0u, (sg & 128u) ? 0x8000u : 0u));
        if (g == 0)      { h0[0] = half4(v0, v1); h0[1] = half4(v2, v3); }
        else if (g == 1) { h0[2] = half4(v0, v1); h0[3] = half4(v2, v3); }
        else if (g == 2) { h1[0] = half4(v0, v1); h1[1] = half4(v2, v3); }
        else             { h1[2] = half4(v0, v1); h1[3] = half4(v2, v3); }
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// IQ1_S (50B, nl=16): ib32 = il/2, read d + qh + 4B qs once, 32-bit grid loads + packed half2 FMA
template <typename type4x4>
inline void dequantize_c7_pair(device const block_iq1_s * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const int ib32    = (int) il >> 1;
    const uint16_t qh = xb->qh[ib32];
    const float dl    = (float) xb->d * (float) (2 * ((qh >> 12) & 7) + 1);
    const float ml    = dl * ((qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA));
    const half2 dlh   = half2((half) dl);
    const half2 mlh   = half2((half) ml);

    device const uint8_t * qs = xb->qs + 4 * ib32;
    const uint g0 = iq1s_grid_gpu[qs[0] | ((qh << 8) & 0x700u)];
    const uint g1 = iq1s_grid_gpu[qs[1] | ((qh << 5) & 0x700u)];
    const uint g2 = iq1s_grid_gpu[qs[2] | ((qh << 2) & 0x700u)];
    const uint g3 = iq1s_grid_gpu[qs[3] | ((qh >> 1) & 0x700u)];

    half4x4 h0, h1;
    {
        const uchar4 lo = as_type<uchar4>(g0 & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((g0 >> 4) & 0x0F0F0F0Fu);
        h0[0] = half4(fma(half2(lo.x, lo.y), dlh, mlh), fma(half2(lo.z, lo.w), dlh, mlh));
        h0[1] = half4(fma(half2(hi.x, hi.y), dlh, mlh), fma(half2(hi.z, hi.w), dlh, mlh));
    }
    {
        const uchar4 lo = as_type<uchar4>(g1 & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((g1 >> 4) & 0x0F0F0F0Fu);
        h0[2] = half4(fma(half2(lo.x, lo.y), dlh, mlh), fma(half2(lo.z, lo.w), dlh, mlh));
        h0[3] = half4(fma(half2(hi.x, hi.y), dlh, mlh), fma(half2(hi.z, hi.w), dlh, mlh));
    }
    {
        const uchar4 lo = as_type<uchar4>(g2 & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((g2 >> 4) & 0x0F0F0F0Fu);
        h1[0] = half4(fma(half2(lo.x, lo.y), dlh, mlh), fma(half2(lo.z, lo.w), dlh, mlh));
        h1[1] = half4(fma(half2(hi.x, hi.y), dlh, mlh), fma(half2(hi.z, hi.w), dlh, mlh));
    }
    {
        const uchar4 lo = as_type<uchar4>(g3 & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((g3 >> 4) & 0x0F0F0F0Fu);
        h1[2] = half4(fma(half2(lo.x, lo.y), dlh, mlh), fma(half2(lo.z, lo.w), dlh, mlh));
        h1[3] = half4(fma(half2(hi.x, hi.y), dlh, mlh), fma(half2(hi.z, hi.w), dlh, mlh));
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// IQ2_XXS (66B, nl=16): ib32 = il/2, read aux32_g + aux32_s + dl once, 64-bit grid loads + sign-bit XOR
template <typename type4x4>
inline void dequantize_c7_pair(device const block_iq2_xxs * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & r0, thread type4x4 & r1) {
    (void) lut_h2;
    const int ib32 = (int) il >> 1;
    device const uint16_t * q2 = xb->qs + 4 * ib32;
    const uint32_t aux32_g = (uint32_t) q2[0] | ((uint32_t) q2[1] << 16);
    const uint32_t aux32_s = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
    const half2 dlh = half2((half) ((float) xb->d * (0.5f + (float) (aux32_s >> 28)) * 0.25f));

    const uchar4 gi = as_type<uchar4>(aux32_g);
    half4x4 h0, h1;
    FOR_UNROLL (int g = 0; g < 4; ++g) {
        const uint8_t idx = (g == 0) ? gi.x : (g == 1 ? gi.y : (g == 2 ? gi.z : gi.w));
        const uint2 gv    = as_type<uint2>(iq2xxs_grid[idx]);
        const uint8_t sg  = ksigns_iq2xs[(aux32_s >> (7 * g)) & 127u];
        const uchar4 lo   = as_type<uchar4>(gv.x);
        const uchar4 hi   = as_type<uchar4>(gv.y);

        half2 v0 = half2(lo.x, lo.y) * dlh;
        half2 v1 = half2(lo.z, lo.w) * dlh;
        half2 v2 = half2(hi.x, hi.y) * dlh;
        half2 v3 = half2(hi.z, hi.w) * dlh;
        v0 = as_type<half2>(as_type<ushort2>(v0) ^ ushort2((sg & 1u) ? 0x8000u : 0u, (sg & 2u) ? 0x8000u : 0u));
        v1 = as_type<half2>(as_type<ushort2>(v1) ^ ushort2((sg & 4u) ? 0x8000u : 0u, (sg & 8u) ? 0x8000u : 0u));
        v2 = as_type<half2>(as_type<ushort2>(v2) ^ ushort2((sg & 16u) ? 0x8000u : 0u, (sg & 32u) ? 0x8000u : 0u));
        v3 = as_type<half2>(as_type<ushort2>(v3) ^ ushort2((sg & 64u) ? 0x8000u : 0u, (sg & 128u) ? 0x8000u : 0u));
        if (g == 0) { h0[0] = half4(v0, v1); h0[1] = half4(v2, v3); }
        else if (g == 1) { h0[2] = half4(v0, v1); h0[3] = half4(v2, v3); }
        else if (g == 2) { h1[0] = half4(v0, v1); h1[1] = half4(v2, v3); }
        else             { h1[2] = half4(v0, v1); h1[3] = half4(v2, v3); }
    }
    r0 = (type4x4) h0;
    r1 = (type4x4) h1;
}

// Fast 16-elem IQ4_NL/IQ4_XS using LDS lut_h2 when A_TPR == 4
template <typename block_q, typename type4x4>
inline void dequantize_c7_16_lut(device const block_q * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & reg) {
    (void) xb; (void) il; (void) lut_h2; (void) reg;
}

template <typename type4x4>
inline void dequantize_c7_16_lut(device const block_iq4_nl * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & reg) {
    device const uint16_t * q16 = (device const uint16_t *) xb;
    half dh;
    uint4 w;
    if ((ulong) xb & 2u) {
        device const uint * q = (device const uint *) (q16 + 1);
        dh = as_type<half>(q16[0]);
        w  = uint4(q[0], q[1], q[2], q[3]);
    } else {
        device const uint * q = (device const uint *) q16;
        const uint a0 = q[0], a1 = q[1], a2 = q[2], a3 = q[3];
        const uint h  = q16[8];
        dh = as_type<half>(ushort(a0 & 0xFFFFu));
        w  = uint4((a0 >> 16) | (a1 << 16), (a1 >> 16) | (a2 << 16), (a2 >> 16) | (a3 << 16), (a3 >> 16) | (h << 16));
    }
    const half2 d2 = half2(dh);
    half4x4 h;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 b = as_type<uchar4>(w[i]);
        const half2 p0 = lut_h2[b.x] * d2;
        const half2 p1 = lut_h2[b.y] * d2;
        const half2 p2 = lut_h2[b.z] * d2;
        const half2 p3 = lut_h2[b.w] * d2;
        h[i] = il ? half4(p0.y, p1.y, p2.y, p3.y) : half4(p0.x, p1.x, p2.x, p3.x);
    }
    reg = (type4x4) h;
}

template <typename type4x4>
inline void dequantize_c7_16_lut(device const block_iq4_xs * xb, short il, threadgroup const half2 * lut_h2, thread type4x4 & reg) {
    const int ib32 = (int) il >> 1;
    device const uint32_t * q4 = (device const uint32_t *) xb->qs + 4 * ib32;
    const uint4 w  = uint4(q4[0], q4[1], q4[2], q4[3]);
    const int ls   = ((xb->scales_l[ib32 >> 1] >> (4 * (ib32 & 1))) & 0xf) | (((xb->scales_h >> (2 * ib32)) & 3) << 4);
    const half2 d2 = half2((half) ((float) xb->d * (ls - 32)));
    half4x4 h;
    const bool hi = (il & 1) != 0;
    FOR_UNROLL (int i = 0; i < 4; ++i) {
        const uchar4 b = as_type<uchar4>(w[i]);
        const half2 p0 = lut_h2[b.x] * d2;
        const half2 p1 = lut_h2[b.y] * d2;
        const half2 p2 = lut_h2[b.z] * d2;
        const half2 p3 = lut_h2[b.w] * d2;
        h[i] = hi ? half4(p0.y, p1.y, p2.y, p3.y) : half4(p0.x, p1.x, p2.x, p3.x);
    }
    reg = (type4x4) h;
}

