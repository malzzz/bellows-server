// Kernels written for a 64-wide simdgroup. They do not share a lane mapping with the ones in
// mul_mv.metal, so they live apart: a change here cannot reach the 32-lane path. Kernels that
// only differ by a function constant stay there, where each width already compiles its own
// pipeline from the same source.

#include "common.h"
#include "dequantize.h"

constant bool  FC_mul_mv_align [[function_constant(FC_MUL_MV + 8)]];
// ids of a mixed expert layer mark host-run experts with -1
constant bool  FC_mul_mv_id_skip [[function_constant(FC_MUL_MV + 9)]];
// compact blockmap mode for routing-aware hybrid MoE dispatch (tile_m == 1)
constant bool  FC_mul_mv_id_bmap [[function_constant(FC_MUL_MV + 11)]];

// The 22-, 34-, 98-, 110- and 210-byte blocks leave every other one two bytes short of a word,
// and a dword read there is undefined on a card that requires natural alignment. The constant
// picks the pair of shorts for those cards, so every other one keeps the single read.
inline uint mv_ld_u32(device const void * p) {
    if (FC_mul_mv_align) {
        device const ushort * s = (device const ushort *) p;
        return (uint) s[0] | ((uint) s[1] << 16);
    }
    return *(device const uint *) p;
}

inline uint mv_ld_u32_b1(device const void * p) {
    if (FC_mul_mv_align) {
        device const uint8_t * b = (device const uint8_t *) p;
        return (uint) b[0] | ((uint) b[1] << 8) | ((uint) b[2] << 16) | ((uint) b[3] << 24);
    }
    return *(device const uint *) p;
}

inline uint2 mv_ld_u32x2(device const void * p) {
    if (FC_mul_mv_align) {
        device const ushort * s = (device const ushort *) p;
        return uint2((uint) s[0] | ((uint) s[1] << 16), (uint) s[2] | ((uint) s[3] << 16));
    }
    return *(device const uint2 *) p;
}

constant short FC_mul_mv_nsg  [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_ne12 [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2   [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3   [[function_constant(FC_MUL_MV + 4)]];
constant short FC_mul_mv_nw   [[function_constant(FC_MUL_MV + 5)]];
constant bool  FC_mul_mv_row4 [[function_constant(FC_MUL_MV + 6)]];
constant bool  FC_mul_mv_row8 [[function_constant(FC_MUL_MV + 7)]];

inline float block_q_n_dot_y(device const block_q1_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + il / 8;
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];

    float acc = 0.0f;

    acc += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc += select(0.0f, yl[ 1], bool(b0 & 0x02));
    acc += select(0.0f, yl[ 2], bool(b0 & 0x04));
    acc += select(0.0f, yl[ 3], bool(b0 & 0x08));
    acc += select(0.0f, yl[ 4], bool(b0 & 0x10));
    acc += select(0.0f, yl[ 5], bool(b0 & 0x20));
    acc += select(0.0f, yl[ 6], bool(b0 & 0x40));
    acc += select(0.0f, yl[ 7], bool(b0 & 0x80));

    acc += select(0.0f, yl[ 8], bool(b1 & 0x01));
    acc += select(0.0f, yl[ 9], bool(b1 & 0x02));
    acc += select(0.0f, yl[10], bool(b1 & 0x04));
    acc += select(0.0f, yl[11], bool(b1 & 0x08));
    acc += select(0.0f, yl[12], bool(b1 & 0x10));
    acc += select(0.0f, yl[13], bool(b1 & 0x20));
    acc += select(0.0f, yl[14], bool(b1 & 0x40));
    acc += select(0.0f, yl[15], bool(b1 & 0x80));

    return qb_curr->d * (2.0f * acc - sumy);
}

inline float block_q_n_dot_y(device const block_q2_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + (il / 4);
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];
    const uint8_t b2 = qs[2];
    const uint8_t b3 = qs[3];

    // Accumulate where low bit is set (bits 0,2,4,6 of each byte)
    float acc_lo = 0.0f;
    acc_lo += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc_lo += select(0.0f, yl[ 1], bool(b0 & 0x04));
    acc_lo += select(0.0f, yl[ 2], bool(b0 & 0x10));
    acc_lo += select(0.0f, yl[ 3], bool(b0 & 0x40));
    acc_lo += select(0.0f, yl[ 4], bool(b1 & 0x01));
    acc_lo += select(0.0f, yl[ 5], bool(b1 & 0x04));
    acc_lo += select(0.0f, yl[ 6], bool(b1 & 0x10));
    acc_lo += select(0.0f, yl[ 7], bool(b1 & 0x40));
    acc_lo += select(0.0f, yl[ 8], bool(b2 & 0x01));
    acc_lo += select(0.0f, yl[ 9], bool(b2 & 0x04));
    acc_lo += select(0.0f, yl[10], bool(b2 & 0x10));
    acc_lo += select(0.0f, yl[11], bool(b2 & 0x40));
    acc_lo += select(0.0f, yl[12], bool(b3 & 0x01));
    acc_lo += select(0.0f, yl[13], bool(b3 & 0x04));
    acc_lo += select(0.0f, yl[14], bool(b3 & 0x10));
    acc_lo += select(0.0f, yl[15], bool(b3 & 0x40));

    // Accumulate where high bit is set (bits 1,3,5,7 of each byte)
    float acc_hi = 0.0f;
    acc_hi += select(0.0f, yl[ 0], bool(b0 & 0x02));
    acc_hi += select(0.0f, yl[ 1], bool(b0 & 0x08));
    acc_hi += select(0.0f, yl[ 2], bool(b0 & 0x20));
    acc_hi += select(0.0f, yl[ 3], bool(b0 & 0x80));
    acc_hi += select(0.0f, yl[ 4], bool(b1 & 0x02));
    acc_hi += select(0.0f, yl[ 5], bool(b1 & 0x08));
    acc_hi += select(0.0f, yl[ 6], bool(b1 & 0x20));
    acc_hi += select(0.0f, yl[ 7], bool(b1 & 0x80));
    acc_hi += select(0.0f, yl[ 8], bool(b2 & 0x02));
    acc_hi += select(0.0f, yl[ 9], bool(b2 & 0x08));
    acc_hi += select(0.0f, yl[10], bool(b2 & 0x20));
    acc_hi += select(0.0f, yl[11], bool(b2 & 0x80));
    acc_hi += select(0.0f, yl[12], bool(b3 & 0x02));
    acc_hi += select(0.0f, yl[13], bool(b3 & 0x08));
    acc_hi += select(0.0f, yl[14], bool(b3 & 0x20));
    acc_hi += select(0.0f, yl[15], bool(b3 & 0x80));

    return qb_curr->d * (acc_lo + 2.0f * acc_hi - sumy);
}

// eighth-block twins: eight lanes per block, two low nibbles and two high each
inline float block_q_n_dot_y_o(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 2; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 2] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 3] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

inline float block_q_n_dot_y_o(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 2; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 2] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 3] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

inline float block_q_n_dot_y_o(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
           const uint32_t   qh = (uint32_t) ((device const ushort *) qb_curr->qh)[0] |
                              ((uint32_t) ((device const ushort *) qb_curr->qh)[1] << 16);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 3 + il/2);

    for (int i = 0; i < 2; i += 2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 2] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 3] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

inline float block_q_n_dot_y_o(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;
           const uint32_t   qh = (uint32_t) ((device const ushort *) qb_curr->qh)[0] |
                              ((uint32_t) ((device const ushort *) qb_curr->qh)[1] << 16);

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 4 + il/2);

    for (int i = 0; i < 2; i += 2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 2] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 3] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// quarter-block twins: four lanes fill the wave, so each one takes four low
// nibbles and four high instead of eight and eight
inline float block_q_n_dot_y_q(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 4; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 4] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 5] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

inline float block_q_n_dot_y_q(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 4; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 4] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 5] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

inline float block_q_n_dot_y_q(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = (uint32_t) ((device const ushort *) qb_curr->qh)[0] |
                              ((uint32_t) ((device const ushort *) qb_curr->qh)[1] << 16);

    for (int i = 0; i < 4; i += 2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 4] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 5] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

inline float block_q_n_dot_y_q(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = (uint32_t) ((device const ushort *) qb_curr->qh)[0] |
                              ((uint32_t) ((device const ushort *) qb_curr->qh)[1] << 16);

    for (int i = 0; i < 4; i += 2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 4] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 5] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

inline float block_q_n_dot_y(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

inline float block_q_n_dot_y(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = (uint32_t) ((device const ushort *) qb_curr->qh)[0] |
                              ((uint32_t) ((device const ushort *) qb_curr->qh)[1] << 16);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

inline float block_q_n_dot_y(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = (uint32_t) ((device const ushort *) qb_curr->qh)[0] |
                              ((uint32_t) ((device const ushort *) qb_curr->qh)[1] << 16);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}



template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    const short NW = FC_mul_mv_nw;

    if (FC_mul_mv_nsg == 1) {
        for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
            const float tot = simd_sum(sumf[row]);
            if (tiisg == 0) {
                dst_f32[r0 + row] = tot;
            }
        }
        return;
    }

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}




// wave64 reads the block eight bytes at a time: half the loads of the four-byte path, and
// eight of the sixty-four lanes cover one block instead of sixteen, so a simdgroup walks
// eight blocks at once. The four-byte kernel above stays for thirty-two lanes.
template<short nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_w64_wide_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);
    float sumf[nr0] = { 0.f };

    float yl[32];

    const short NG  = FC_mul_mv_nw/8;
    const short tid = tiisg%8;
    const short ix  = tiisg/8;
    const short ip  = tid/4;         // 0 or 1
    const short il  = tid%4;
    const short l0  = 8*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += NG) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 8; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            // eight bytes land aligned whenever the row stride is a multiple of eight; the
            // two-word fallback keeps the odd strides correct
            uint2 w1, w2, wh;
            if (FC_mul_mv_row8) {
                w1 = mv_ld_u32x2(q1);
                w2 = mv_ld_u32x2(q2);
                wh = mv_ld_u32x2(qh);
            } else {
                device const ushort * s1 = (device const ushort *) q1;
                device const ushort * s2 = (device const ushort *) q2;
                device const ushort * sh = (device const ushort *) qh;
                w1 = uint2((uint) s1[0] | ((uint) s1[1] << 16), (uint) s1[2] | ((uint) s1[3] << 16));
                w2 = uint2((uint) s2[0] | ((uint) s2[1] << 16), (uint) s2[2] | ((uint) s2[3] << 16));
                wh = uint2((uint) sh[0] | ((uint) sh[1] << 16), (uint) sh[2] | ((uint) sh[3] << 16));
            }

            FOR_UNROLL (short l = 0; l < 8; ++l) {
                const uint w = l < 4 ? 0 : 1;
                const short sft = 8*(l & 3);
                const uint8_t b1 = (uint8_t)((w ? w1.y : w1.x) >> sft);
                const uint8_t b2 = (uint8_t)((w ? w2.y : w2.x) >> sft);
                const uint8_t bh = (uint8_t)((w ? wh.y : wh.x) >> sft);

                sums[0] += yl[4*l + 0] * ((int8_t)((b1 & 0xF) | ((bh & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((b2 & 0xF) | ((bh & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((b1  >> 4) | ((bh & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((b2  >> 4) | ((bh & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q6_K_f32_w64_r4")]]
kernel void kernel_mul_mv_q6_K_f32_w64_r4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_w64_wide_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// q4_K on 64 lanes: sixteen of them cover a block instead of eight, so each holds half the
// activations and half the accumulator chains. The 32-lane kernel keeps its own decomposition
// in mul_mv.metal; this one exists because 246 registers left room for a single wavefront per
// SIMD and no way to hide a memory latency.
template<short nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    // 8 lanes per block: sixteen halved the blocks in flight, and that cost more in a
    // real model than the registers it saved
    const short NG = FC_mul_mv_nw/8;
    const short ix = tiisg/8;    // 0...NG-1
    const short it = tiisg%8;    // 0...7
    const short iq = it/4;       // 0 or 1
    const short ir = it%4;       // 0...3

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float     * y = (device const float      *) (src1 + offset1);

    float yl[16];
    float yh[16];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += NG) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+8] = y4[i+ 32]; sumy[1] += yl[i+8];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+8] = y4[i+160]; sumy[3] += yh[i+8];
        }

        device const uint4 * hp = (device const uint4 *) &x[ib];
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + (16 * (int) iq + 4 * (int) ir);

        const ushort shs = 16*iq;

        for (short row = 0; row < nr0; row++) {
            const uint4  hdr = *hp;
            const half2  dm  = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            sc16[0] = s0 & kmask1;
            sc16[1] = s2 & kmask1;
            sc16[2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc16[3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            // eight contiguous bytes per side: one vector load each, unrolled
            const ushort4 qv1 = *(device const ushort4 *)(q1);
            const ushort4 qv2 = *(device const ushort4 *)(q1 + 32);

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (qv1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (qv1[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (qv1[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (qv1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (qv2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (qv2[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (qv2[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (qv2[i] & 0xF000);
            }

            sumf[row] += dm[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dm[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            hp  = (device const uint4 *) ((device const char *) hp + args.nb01);
        }

        y4 += NG * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}


template<short nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_L4_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    // 8 lanes per block: sixteen halved the blocks in flight, and that cost more in a
    // real model than the registers it saved
    const short NG = FC_mul_mv_nw/4;
    const short ix = tiisg/4;
    const short it = tiisg%4;
    const short iq = it/2;
    const short ir = it%2;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float     * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float yh[32];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 16 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += NG) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 16; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+16] = y4[i+ 32]; sumy[1] += yl[i+16];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+16] = y4[i+160]; sumy[3] += yh[i+16];
        }

        device const uint4 * hp = (device const uint4 *) &x[ib];
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + (16 * (int) iq + 8 * (int) ir);

        const ushort shs = 16*iq;

        for (short row = 0; row < nr0; row++) {
            const uint4  hdr = *hp;
            const half2  dm  = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            sc16[0] = s0 & kmask1;
            sc16[1] = s2 & kmask1;
            sc16[2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc16[3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            // eight contiguous bytes per side: one vector load each, unrolled
            const ushort4 qa1 = *(device const ushort4 *)(q1);
            const ushort4 qb1 = *(device const ushort4 *)(q1 + 4);
            const ushort4 qa2 = *(device const ushort4 *)(q1 + 32);
            const ushort4 qb2 = *(device const ushort4 *)(q1 + 36);

            FOR_UNROLL (short k = 0; k < 8; ++k) {
                const short i = k;
                const ushort4 qv1 = k < 4 ? qa1 : qb1;
                const ushort4 qv2 = k < 4 ? qa2 : qb2;
                const short j = k & 3;
                acc1[0] += yl[2*i + 0] * (qv1[j] & 0x000F);
                acc1[1] += yl[2*i + 1] * (qv1[j] & 0x0F00);
                acc1[2] += yl[2*i + 16] * (qv1[j] & 0x00F0);
                acc1[3] += yl[2*i + 17] * (qv1[j] & 0xF000);
                acc2[0] += yh[2*i + 0] * (qv2[j] & 0x000F);
                acc2[1] += yh[2*i + 1] * (qv2[j] & 0x0F00);
                acc2[2] += yh[2*i + 16] * (qv2[j] & 0x00F0);
                acc2[3] += yh[2*i + 17] * (qv2[j] & 0xF000);
            }

            sumf[row] += dm[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dm[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            hp  = (device const uint4 *) ((device const char *) hp + args.nb01);
        }

        y4 += NG * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}


template<short nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_L16_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    // 8 lanes per block: sixteen halved the blocks in flight, and that cost more in a
    // real model than the registers it saved
    const short NG = FC_mul_mv_nw/16;
    const short ix = tiisg/16;
    const short it = tiisg%16;
    const short iq = it/8;
    const short ir = it%8;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float     * y = (device const float      *) (src1 + offset1);

    float yl[8];
    float yh[8];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 4 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += NG) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};

        for (short i = 0; i < 4; ++i) {
            yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
            yl[i+4] = y4[i+ 32]; sumy[1] += yl[i+4];
            yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
            yh[i+4] = y4[i+160]; sumy[3] += yh[i+4];
        }

        device const uint4 * hp = (device const uint4 *) &x[ib];
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + (16 * (int) iq + 2 * (int) ir);

        const ushort shs = 16*iq;

        for (short row = 0; row < nr0; row++) {
            const uint4  hdr = *hp;
            const half2  dm  = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            sc16[0] = s0 & kmask1;
            sc16[1] = s2 & kmask1;
            sc16[2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc16[3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            // eight contiguous bytes per side: one vector load each, unrolled
            const ushort2 qv1 = *(device const ushort2 *)(q1);
            const ushort2 qv2 = *(device const ushort2 *)(q1 + 32);

            FOR_UNROLL (short i = 0; i < 2; ++i) {
                acc1[0] += yl[2*i + 0] * (qv1[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (qv1[i] & 0x0F00);
                acc1[2] += yl[2*i + 4] * (qv1[i] & 0x00F0);
                acc1[3] += yl[2*i + 5] * (qv1[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (qv2[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (qv2[i] & 0x0F00);
                acc2[2] += yh[2*i + 4] * (qv2[i] & 0x00F0);
                acc2[3] += yh[2*i + 5] * (qv2[i] & 0xF000);
            }

            sumf[row] += dm[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dm[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            hp  = (device const uint4 *) ((device const char *) hp + args.nb01);
        }

        y4 += NG * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

// a few columns share one read of each block: sixteen lanes per block as above, the rows'
// quants and scales held in registers while the columns stream past them
template<int NR0, int NC>
void kernel_mul_mv_q4_K_f32_nc_w64_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short NG = FC_mul_mv_nw/16;
    const short ix = tiisg/16;
    const short it = tiisg%16;
    const short iq = it/8;
    const short ir = it%8;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y*NC;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);

    // a column past the end reads the last one and is not written
    device const float * yc[NC];
    FOR_UNROLL (short c = 0; c < NC; c++) {
        const int col = min(r1 + c, (int) args.ne11 - 1);
        yc[c] = (device const float *) (src1 + col*args.nb11 + i12*args.nb12 + i13*args.nb13) + ix * QK_K + 64 * iq + 4 * ir;
    }

    float sumf[NR0][NC];
    FOR_UNROLL (short row = 0; row < NR0; row++) {
        FOR_UNROLL (short c = 0; c < NC; c++) {
            sumf[row][c] = 0.f;
        }
    }

    const ushort shs = 16*iq;

    for (int ib = ix; ib < nb; ib += NG) {
        half2    dm [NR0];
        uint16_t sc [NR0][4];
        ushort2  qv1[NR0];
        ushort2  qv2[NR0];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_q4_K * xb = (device const block_q4_K *) ((device const char *) &x[ib] + row*args.nb01);
            const uint4 hdr = *(device const uint4 *) xb;
            dm[row] = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            sc[row][0] = s0 & kmask1;
            sc[row][1] = s2 & kmask1;
            sc[row][2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc[row][3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);

            device const uint16_t * q1 = (device const uint16_t *) xb->qs + (16 * (int) iq + 2 * (int) ir);
            qv1[row] = *(device const ushort2 *)(q1);
            qv2[row] = *(device const ushort2 *)(q1 + 32);
        }

        FOR_UNROLL (short c = 0; c < NC; c++) {
            float yl[8];
            float yh[8];
            float4 sumy = {0.f, 0.f, 0.f, 0.f};

            device const float * y4 = yc[c];
            for (short i = 0; i < 4; ++i) {
                yl[i+0] = y4[i+  0]; sumy[0] += yl[i+0];
                yl[i+4] = y4[i+ 32]; sumy[1] += yl[i+4];
                yh[i+0] = y4[i+128]; sumy[2] += yh[i+0];
                yh[i+4] = y4[i+160]; sumy[3] += yh[i+4];
            }
            yc[c] += NG * QK_K;

            FOR_UNROLL (short row = 0; row < NR0; row++) {
                thread const uint8_t * sc8 = (thread const uint8_t *) sc[row];

                float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                float4 acc2 = {0.f, 0.f, 0.f, 0.f};

                FOR_UNROLL (short i = 0; i < 2; ++i) {
                    acc1[0] += yl[2*i + 0] * (qv1[row][i] & 0x000F);
                    acc1[1] += yl[2*i + 1] * (qv1[row][i] & 0x0F00);
                    acc1[2] += yl[2*i + 4] * (qv1[row][i] & 0x00F0);
                    acc1[3] += yl[2*i + 5] * (qv1[row][i] & 0xF000);
                    acc2[0] += yh[2*i + 0] * (qv2[row][i] & 0x000F);
                    acc2[1] += yh[2*i + 1] * (qv2[row][i] & 0x0F00);
                    acc2[2] += yh[2*i + 4] * (qv2[row][i] & 0x00F0);
                    acc2[3] += yh[2*i + 5] * (qv2[row][i] & 0xF000);
                }

                sumf[row][c] += dm[row][0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                              (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                              (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                              (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                                dm[row][1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
            }
        }
    }

    FOR_UNROLL (short c = 0; c < NC; c++) {
        if (r1 + c >= args.ne11) {
            break;
        }
        device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)(r1 + c)*args.ne0;

        for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
            const float sum_all = simd_sum(sumf[row][c]);
            if (tiisg == 0) {
                dst_f32[first_row + row] = sum_all;
            }
        }
    }
}

#define Q4_K_MV_NC_W64(NR0, NC) \
[[host_name("kernel_mul_mv_q4_K_f32_c" #NC "_r" #NR0 "_w64")]] \
kernel void kernel_mul_mv_q4_K_f32_c##NC##_r##NR0##_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q4_K_f32_nc_w64_impl<NR0, NC>(args, src0, src1, dst, tgpig, tiisg, sgitg); \
}

Q4_K_MV_NC_W64(8, 2)

// q5_K with a few columns: the one-column 64-lane decomposition, each row's weights decoded
// once per block and applied to every column
template<int NR0, int NC>
void kernel_mul_mv_q5_K_f32_nc_w64_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y*NC;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short NG  = FC_mul_mv_nw/16;
    const short tid = tiisg%16;
    const short ix  = tiisg/16;
    const short iq  = tid/8;
    const short ir  = tid%8;

    const short l0 = 4*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    const ushort hsh = 2*iq;
    const ushort shs = 16*iq;

    device const float * yc[NC];
    FOR_UNROLL (short c = 0; c < NC; c++) {
        const int col = min(r1 + c, (int) args.ne11 - 1);
        yc[c] = (device const float *) (src1 + col*args.nb11 + i12*args.nb12 + i13*args.nb13) + y_offset;
    }

    float sumf[NR0][NC];
    FOR_UNROLL (short row = 0; row < NR0; row++) {
        FOR_UNROLL (short c = 0; c < NC; c++) {
            sumf[row][c] = 0.f;
        }
    }

    for (int i = ix; i < nb; i += NG) {
        float yl[NC][8], yh[NC][8];
        float4 sumy[NC];
        FOR_UNROLL (short c = 0; c < NC; c++) {
            device const float * y1 = yc[c] + i * QK_K;
            device const float * y2 = y1 + 128;
            sumy[c] = 0.f;
            for (short l = 0; l < 4; ++l) {
                yl[c][l+0] = y1[l+ 0]; sumy[c][0] += yl[c][l+0];
                yl[c][l+4] = y1[l+32]; sumy[c][1] += yl[c][l+4];
                yh[c][l+0] = y2[l+ 0]; sumy[c][2] += yh[c][l+0];
                yh[c][l+4] = y2[l+32]; sumy[c][3] += yh[c][l+4];
            }
        }

        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const uint4   * hp = (device const uint4 *) &x[i];

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            const uint4  hdr = *hp;
            const half2  dm  = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            uint16_t sc16[4];
            sc16[0] = s0 & kmask1;
            sc16[1] = s2 & kmask1;
            sc16[2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc16[3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);
            thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

            const uchar4 qv1 = as_type<uchar4>(*(device const uint *)(q1));
            const uchar4 qv2 = as_type<uchar4>(*(device const uint *)(q2));
            const uchar4 qvh = as_type<uchar4>((*(device const uint *)(qh) >> hsh) & 0x33333333u);

            float qa[4], qb[4], qc[4], qd[4];
            FOR_UNROLL (short l = 0; l < 4; ++l) {
                const uint8_t h = qvh[l];
                qa[l] = (qv1[l] & 0x0F) | ((h & 1) << 4);
                qb[l] = (qv1[l] >>   4) | ((h & 2) << 3);
                qc[l] = (qv2[l] & 0x0F) |  (h & 16);
                qd[l] = (qv2[l] >>   4) | ((h & 32) >> 1);
            }

            FOR_UNROLL (short c = 0; c < NC; c++) {
                float4 acc1 = {0.f, 0.f, 0.f, 0.f};
                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    acc1[0] += yl[c][l+0] * qa[l];
                    acc1[1] += yl[c][l+4] * qb[l];
                    acc1[2] += yh[c][l+0] * qc[l];
                    acc1[3] += yh[c][l+4] * qd[l];
                }
                sumf[row][c] += dm[0] * (sc8[0] * acc1[0] + sc8[1] * acc1[1] + sc8[4] * acc1[2] + sc8[5] * acc1[3]) -
                                dm[1] * (sumy[c][0] * sc8[2] + sumy[c][1] * sc8[3] + sumy[c][2] * sc8[6] + sumy[c][3] * sc8[7]);
            }

            q1 += args.nb01;
            qh += args.nb01;
            hp  = (device const uint4 *) ((device const char *) hp + args.nb01);
        }
    }

    FOR_UNROLL (short c = 0; c < NC; c++) {
        if (r1 + c >= args.ne11) {
            break;
        }
        device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)(r1 + c)*args.ne0;

        for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
            const float tot = simd_sum(sumf[row][c]);
            if (tiisg == 0) {
                dst_f32[first_row + row] = tot;
            }
        }
    }
}

#define QK_MV_NC_W64(T, NR0, NC) \
[[host_name("kernel_mul_mv_" #T "_f32_c" #NC "_r" #NR0 "_w64")]] \
kernel void kernel_mul_mv_##T##_f32_c##NC##_r##NR0##_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_##T##_f32_nc_w64_impl<NR0, NC>(args, src0, src1, dst, tgpig, tiisg, sgitg); \
}

QK_MV_NC_W64(q5_K, 2, 2)
QK_MV_NC_W64(q5_K, 4, 2)
QK_MV_NC_W64(q5_K, 8, 2)

[[host_name("kernel_mul_mv_q4_K_f32_w64")]]
kernel void kernel_mul_mv_q4_K_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_w64_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q3_K_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q3_K * x = (device const block_q3_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float yl[8];

    // block groups by real simd width: 4 on wave32, 8 on wave64. tid stays 0..7 so
    // ip/il never overflow the mm[4] mask table
    const short ng  = FC_mul_mv_nw/32;
    const short bg  = tiisg/32;
    const short tid = tiisg%32;
    const short ip  = tid/16;         // 0 or 1
    const short il  = 2*((tid%16)/8); // 0 or 2
    const short ir  = tid%8;
    const short l0  = 2*ir;

    // Possible masks for the high bit
    // the mask tables of the 32-lane kernel are sixteen registers alive for the whole loop;
    // this lane only ever reads one row of each, so they are derived instead of held
    const short msh = 2*(2*ip + il/2);
    const ushort hm0 = (ushort)(0x0001u << msh);
    const ushort hm1 = (ushort)(0x0100u << msh);
    const ushort hm2 = (ushort)(0x0002u << msh);
    const ushort hm3 = (ushort)(0x0200u << msh);

    // Possible masks for the low 2 bits
    const short qsh = 4*(il/2);
    const int qm0 = 0x0003 << qsh;
    const int qm1 = 0x0300 << qsh;
    const int qm2 = 0x000c << qsh;
    const int qm3 = 0x0c00 << qsh;


    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const float * y1 = yy + bg*QK_K + (int) y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = bg; i < nb; i += ng) {
        for (short l = 0; l < 2; ++l) {
            yl[l+0] = y1[l+ 0];
            yl[l+2] = y1[l+16];
            yl[l+4] = y1[l+32];
            yl[l+6] = y1[l+48];
        }

        // widen to int before the pointer math: short offsets into a device base miscompile on AMD
        device const uint16_t * q = (device const uint16_t *)(x[i].qs + (int) q_offset);
        device const uint16_t * h = (device const uint16_t *)(x[i].hmask + (int) l0);
        device const uint16_t * a = (device const uint16_t *)(x[i].scales);
        device const half * dh = &x[i].d;

        for (short row = 0; row < nr0; ++row) {
            const float d_all = (float)dh[0];

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            // q and h are read four contiguous shorts at a time in each half, so an aligned
            // stride turns each group into two words
            const ushort qa0 = q[0], qb0 = q[8], ha0 = h[0], hb0 = h[8];

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            {
                const int32_t qs = qa0;
                s1 += yl[0] * (qs & qm0);
                s2 += yl[1] * (qs & qm1);
                s3 += ((ha0 & hm0) ? 0.f : yl[0]) + ((ha0 & hm1) ? 0.f : yl[1]);
                s4 += yl[4] * (qs & qm2);
                s5 += yl[5] * (qs & qm3);
                s6 += ((ha0 & hm2) ? 0.f : yl[4]) + ((ha0 & hm3) ? 0.f : yl[5]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            {
                const int32_t qs = qb0;
                s1 += yl[2] * (qs & qm0);
                s2 += yl[3] * (qs & qm1);
                s3 += ((hb0 & hm0) ? 0.f : yl[2]) + ((hb0 & hm1) ? 0.f : yl[3]);
                s4 += yl[6] * (qs & qm2);
                s5 += yl[7] * (qs & qm3);
                s6 += ((hb0 & hm2) ? 0.f : yl[6]) + ((hb0 & hm3) ? 0.f : yl[7]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);

            q  += args.nb01/2;
            h  += args.nb01/2;
            a  += args.nb01/2;
            dh += args.nb01/2;
        }

        y1 += ng * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
            dst_f32[first_row + row] = sumf1[row];
        }
    }
}


[[host_name("kernel_mul_mv_q3_K_f32_w64")]]
kernel void kernel_mul_mv_q3_K_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_w64_impl<N_R0_Q3_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // a quarter of the activations per lane instead of all of them
    float yl[32];
    float sumf[nr0]={0.f};

    // block groups by real simd width: 4 on wave32, 8 on wave64
    const short nbi = FC_mul_mv_nw/8;

    // 8 lanes per block: the measured curve falls monotonically toward more blocks in flight
    const short ix = tiisg/8;
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16; // 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += nbi) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        // widen to int before the pointer math: short offsets into a device base miscompile on AMD
        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + (8 * (int) iq + (int) is);
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + (16 * (int) iq + 4 * (int) ir);
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            // the four shorts this lane reads are contiguous, so an aligned stride turns
            // them into two words
            ushort qw[4];
            if (FC_mul_mv_row8) {
                const uint2 t = *(device const uint2 *)qs;
                qw[0] = (ushort)(t.x); qw[1] = (ushort)(t.x >> 16);
                qw[2] = (ushort)(t.y); qw[3] = (ushort)(t.y >> 16);
            } else {
                qw[0] = qs[0]; qw[1] = qs[1]; qw[2] = qs[2]; qw[3] = qs[3];
            }

            for (short i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qw[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qw[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qw[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qw[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qw[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qw[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qw[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qw[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += nbi * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}



template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_L4_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // a quarter of the activations per lane instead of all of them
    float yl[64];
    float sumf[nr0]={0.f};

    // block groups by real simd width: 4 on wave32, 8 on wave64
    const short nbi = FC_mul_mv_nw/4;

    // 8 lanes per block: the measured curve falls monotonically toward more blocks in flight
    const short ix = tiisg/4;
    const short it = tiisg%4;
    const short iq = it/2;     // 0 or 1
    const short ir = it%2;
    const short is = (16*ir)/16; // 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 16 * ir;

    for (int ib = ix; ib < nb; ib += nbi) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 16; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+16] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+32] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+48] = y4[i+96]; sumy[3] += yl[i+24];
        }

        // widen to int before the pointer math: short offsets into a device base miscompile on AMD
        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + (8 * (int) iq + (int) is);
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + (16 * (int) iq + 8 * (int) ir);
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            // the four shorts this lane reads are contiguous, so an aligned stride turns
            // them into two words
            ushort qw[8];
            if (FC_mul_mv_row8) {
                const uint2 t = *(device const uint2 *)qs;
                qw[0] = (ushort)(t.x); qw[1] = (ushort)(t.x >> 16);
                qw[2] = (ushort)(t.y); qw[3] = (ushort)(t.y >> 16);
            } else {
                for (short k = 0; k < 8; ++k) qw[k] = qs[k];
            }

            for (short i = 0; i < 16; i += 2) {
                acc1[0] += yl[i+ 0] * (qw[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qw[i/2] & 0x0300);
                acc1[1] += yl[i+32] * (qw[i/2] & 0x000c);
                acc2[1] += yl[i+33] * (qw[i/2] & 0x0c00);
                acc1[2] += yl[i+32] * (qw[i/2] & 0x0030);
                acc2[2] += yl[i+33] * (qw[i/2] & 0x3000);
                acc1[3] += yl[i+48] * (qw[i/2] & 0x00c0);
                acc2[3] += yl[i+49] * (qw[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += nbi * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}



template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_L16_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // a quarter of the activations per lane instead of all of them
    float yl[16];
    float sumf[nr0]={0.f};

    // block groups by real simd width: 4 on wave32, 8 on wave64
    const short nbi = FC_mul_mv_nw/16;

    // 8 lanes per block: the measured curve falls monotonically toward more blocks in flight
    const short ix = tiisg/16;
    const short it = tiisg%16;
    const short iq = it/8;     // 0 or 1
    const short ir = it%8;
    const short is = (4*ir)/16; // 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 4 * ir;

    for (int ib = ix; ib < nb; ib += nbi) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 4; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 4] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+ 8] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+12] = y4[i+96]; sumy[3] += yl[i+24];
        }

        // widen to int before the pointer math: short offsets into a device base miscompile on AMD
        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + (8 * (int) iq + (int) is);
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + (16 * (int) iq + 2 * (int) ir);
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            // the two shorts this lane reads are contiguous, so an aligned stride reads them as one word
            ushort qw[2];
            if (FC_mul_mv_row8) {
                const uint t = *(device const uint *)qs;
                qw[0] = (ushort)(t); qw[1] = (ushort)(t >> 16);
            } else {
                for (short k = 0; k < 2; ++k) qw[k] = qs[k];
            }

            for (short i = 0; i < 4; i += 2) {
                acc1[0] += yl[i+ 0] * (qw[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qw[i/2] & 0x0300);
                acc1[1] += yl[i+4] * (qw[i/2] & 0x000c);
                acc2[1] += yl[i+ 5] * (qw[i/2] & 0x0c00);
                acc1[2] += yl[i+8] * (qw[i/2] & 0x0030);
                acc2[2] += yl[i+ 9] * (qw[i/2] & 0x3000);
                acc1[3] += yl[i+12] * (qw[i/2] & 0x00c0);
                acc2[3] += yl[i+13] * (qw[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += nbi * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}


[[host_name("kernel_mul_mv_q2_K_f32_w64")]]
kernel void kernel_mul_mv_q2_K_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_w64_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    // 16 lanes per block: four bytes per lane is what lets the three arrays be read
    // a word at a time, and it keeps four blocks in flight
    float yl[16];

    // 16 threads per block-group; scale the group count with the SIMD width so ip stays
    // in {0,1} on wave64 (NG = 2 on wave32, 4 on wave64).
    const short NG  = FC_mul_mv_nw/16;
    const short tid = tiisg%16;
    const short ix  = tiisg/16;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += NG) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 4; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            // the block is 210 bytes, so every other one sits two bytes off a word and a
            // card that requires natural alignment reads the wrong bytes; two shorts land
            // right on every block, and one word is fine where the row stride allows it
            uint w1 = 0, w2 = 0, wh = 0;
            if (FC_mul_mv_row8) {
                w1 = mv_ld_u32(q1);
                w2 = mv_ld_u32(q2);
                wh = mv_ld_u32(qh);
            } else if (FC_mul_mv_row4) {
                device const ushort * s1 = (device const ushort *) q1;
                device const ushort * s2 = (device const ushort *) q2;
                device const ushort * sh = (device const ushort *) qh;

                w1 = (uint) s1[0] | ((uint) s1[1] << 16);
                w2 = (uint) s2[0] | ((uint) s2[1] << 16);
                wh = (uint) sh[0] | ((uint) sh[1] << 16);
            }

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                const uint8_t b1 = (FC_mul_mv_row4 || FC_mul_mv_row8) ? (uint8_t)(w1 >> (8*l)) : q1[l];
                const uint8_t b2 = (FC_mul_mv_row4 || FC_mul_mv_row8) ? (uint8_t)(w2 >> (8*l)) : q2[l];
                const uint8_t bh = (FC_mul_mv_row4 || FC_mul_mv_row8) ? (uint8_t)(wh >> (8*l)) : qh[l];

                sums[0] += yl[4*l + 0] * ((int8_t)((b1 & 0xF) | ((bh & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((b2 & 0xF) | ((bh & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((b1  >> 4) | ((bh & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((b2  >> 4) | ((bh & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}



template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_L8_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    // 16 lanes per block: four bytes per lane is what lets the three arrays be read
    // a word at a time, and it keeps four blocks in flight
    float yl[32];

    // 16 threads per block-group; scale the group count with the SIMD width so ip stays
    // in {0,1} on wave64 (NG = 2 on wave32, 4 on wave64).
    const short NG  = FC_mul_mv_nw/8;
    const short tid = tiisg%8;
    const short ix  = tiisg/8;
    const short ip  = tid/4;         // 0 or 1
    const short il  = tid%4;
    const short l0  = 8*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += NG) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 8; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            // the block is 210 bytes, so every other one sits two bytes off a word and a
            // card that requires natural alignment reads the wrong bytes; two shorts land
            // right on every block, and one word is fine where the row stride allows it
            uint w1 = 0, w2 = 0, wh = 0;
            uint v1 = 0, v2 = 0, vh = 0;
            if (FC_mul_mv_row8) {
                w1 = mv_ld_u32(q1);
                w2 = mv_ld_u32(q2);
                wh = mv_ld_u32(qh);
                v1 = mv_ld_u32(q1 + 4);
                v2 = mv_ld_u32(q2 + 4);
                vh = mv_ld_u32(qh + 4);
            } else if (FC_mul_mv_row4) {
                device const ushort * s1 = (device const ushort *) q1;
                device const ushort * s2 = (device const ushort *) q2;
                device const ushort * sh = (device const ushort *) qh;

                w1 = (uint) s1[0] | ((uint) s1[1] << 16);
                w2 = (uint) s2[0] | ((uint) s2[1] << 16);
                wh = (uint) sh[0] | ((uint) sh[1] << 16);
            }

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                const uint8_t b1 = (FC_mul_mv_row4 || FC_mul_mv_row8) ? (uint8_t)((l < 4 ? w1 : v1) >> (8*(l&3))) : q1[l];
                const uint8_t b2 = (FC_mul_mv_row4 || FC_mul_mv_row8) ? (uint8_t)((l < 4 ? w2 : v2) >> (8*(l&3))) : q2[l];
                const uint8_t bh = (FC_mul_mv_row4 || FC_mul_mv_row8) ? (uint8_t)((l < 4 ? wh : vh) >> (8*(l&3))) : qh[l];

                sums[0] += yl[4*l + 0] * ((int8_t)((b1 & 0xF) | ((bh & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((b2 & 0xF) | ((bh & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((b1  >> 4) | ((bh & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((b2  >> 4) | ((bh & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}



template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_L32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr uint8_t kmask1 = 0x03;
    constexpr uint8_t kmask2 = 0x0C;
    constexpr uint8_t kmask3 = 0x30;
    constexpr uint8_t kmask4 = 0xC0;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    // 16 lanes per block: four bytes per lane is what lets the three arrays be read
    // a word at a time, and it keeps four blocks in flight
    float yl[8];

    // 16 threads per block-group; scale the group count with the SIMD width so ip stays
    // in {0,1} on wave64 (NG = 2 on wave32, 4 on wave64).
    const short NG  = FC_mul_mv_nw/32;
    const short tid = tiisg%32;
    const short ix  = tiisg/32;
    const short ip  = tid/16;         // 0 or 1
    const short il  = tid%16;
    const short l0  = 2*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    for (int i = ix; i < nb; i += NG) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        device const float * y = yy + i * QK_K + y_offset;

        for (short l = 0; l < 2; ++l) {
            yl[4*l + 0] = y[l +  0];
            yl[4*l + 1] = y[l + 32];
            yl[4*l + 2] = y[l + 64];
            yl[4*l + 3] = y[l + 96];
        }

        for (short row = 0; row < nr0; ++row) {
            float4 sums = {0.f, 0.f, 0.f, 0.f};

            // the block is 210 bytes, so every other one sits two bytes off a word and a
            // card that requires natural alignment reads the wrong bytes; two shorts land
            // right on every block, and one word is fine where the row stride allows it
            uint w1 = 0, w2 = 0, wh = 0;
            if (FC_mul_mv_row4) {
                device const ushort * s1 = (device const ushort *) q1;
                device const ushort * s2 = (device const ushort *) q2;
                device const ushort * sh = (device const ushort *) qh;

                w1 = (uint) s1[0];
                w2 = (uint) s2[0];
                wh = (uint) sh[0];
            }

            FOR_UNROLL (short l = 0; l < 4; ++l) {
                const uint8_t b1 = (FC_mul_mv_row4 || FC_mul_mv_row8) ? (uint8_t)(w1 >> (8*l)) : q1[l];
                const uint8_t b2 = (FC_mul_mv_row4 || FC_mul_mv_row8) ? (uint8_t)(w2 >> (8*l)) : q2[l];
                const uint8_t bh = (FC_mul_mv_row4 || FC_mul_mv_row8) ? (uint8_t)(wh >> (8*l)) : qh[l];

                sums[0] += yl[4*l + 0] * ((int8_t)((b1 & 0xF) | ((bh & kmask1) << 4)) - 32);
                sums[1] += yl[4*l + 1] * ((int8_t)((b2 & 0xF) | ((bh & kmask2) << 2)) - 32);
                sums[2] += yl[4*l + 2] * ((int8_t)((b1  >> 4) | ((bh & kmask3) << 0)) - 32);
                sums[3] += yl[4*l + 3] * ((int8_t)((b2  >> 4) | ((bh & kmask4) >> 2)) - 32);
            }

            sumf[row] += dh[0] * (sums[0] * sc[0] + sums[1] * sc[2] + sums[2] * sc[4] + sums[3] * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}


[[host_name("kernel_mul_mv_q6_K_f32_w64")]]
kernel void kernel_mul_mv_q6_K_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_w64_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const short NW = FC_mul_mv_nw;
    // four lanes per block, eight quants each: the sweep puts the minimum here, and
    // both sides still move in float4 and whole words
    constexpr short NQ = 8;
    // Blocks processed per iteration scales with the SIMD width; lane partitioning
    // within a block stays tied to QK8_0 so wave64 reads the right quants.
    const short NBI = NW*NQ/QK8_0;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int) row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(QK8_0/NQ);
    const short il = tiisg%(QK8_0/NQ);

    const int ib0 = sgitg*NBI + ix;

    float4 yl[NQ/4];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NBI) {
        device const float4 * yb4 = (device const float4 *) yb;

        FOR_UNROLL (short w = 0; w < NQ/4; ++w) {
            yl[w] = yb4[w];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;

            FOR_UNROLL (short w = 0; w < NQ/4; ++w) {
                const char4 q = as_type<char4>(mv_ld_u32(qs + 4*w));

                sumq += dot(float4(q.x, q.y, q.z, q.w), yl[w]);
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NBI*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}



template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_L8_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const short NW = FC_mul_mv_nw;
    // four lanes per block, eight quants each: the sweep puts the minimum here, and
    // both sides still move in float4 and whole words
    constexpr short NQ = 4;
    // Blocks processed per iteration scales with the SIMD width; lane partitioning
    // within a block stays tied to QK8_0 so wave64 reads the right quants.
    const short NBI = NW*NQ/QK8_0;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int) row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(QK8_0/NQ);
    const short il = tiisg%(QK8_0/NQ);

    const int ib0 = sgitg*NBI + ix;

    float4 yl[NQ/4];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NBI) {
        device const float4 * yb4 = (device const float4 *) yb;

        FOR_UNROLL (short w = 0; w < NQ/4; ++w) {
            yl[w] = yb4[w];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;

            FOR_UNROLL (short w = 0; w < NQ/4; ++w) {
                const char4 q = as_type<char4>(mv_ld_u32(qs + 4*w));

                sumq += dot(float4(q.x, q.y, q.z, q.w), yl[w]);
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NBI*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}



template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_L16_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const short NW = FC_mul_mv_nw;
    // four lanes per block, eight quants each: the sweep puts the minimum here, and
    // both sides still move in float4 and whole words
    constexpr short NQ = 2;
    // Blocks processed per iteration scales with the SIMD width; lane partitioning
    // within a block stays tied to QK8_0 so wave64 reads the right quants.
    const short NBI = NW*NQ/QK8_0;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int) row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(QK8_0/NQ);
    const short il = tiisg%(QK8_0/NQ);

    const int ib0 = sgitg*NBI + ix;

    float2 yl[1];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NBI) {
        

        yl[0] = float2(yb[0], yb[1]);

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;

            {
                const char2 q = as_type<char2>(*(device const ushort *)(qs));

                sumq += float(q.x) * yl[0].x + float(q.y) * yl[0].y;
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NBI*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}


[[host_name("kernel_mul_mv_q8_0_f32_w64")]]
kernel void kernel_mul_mv_q8_0_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q8_0_f32_w64_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_s_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_s * x = (device const block_iq2_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    // Two lanes share a 32-element block instead of one holding all of it: each keeps half
    // the activations, and the halves already carry different scales, so the simdgroup
    // reduction at the end adds them without extra work.
    // four lanes fill the wave: one group of eight per lane, one grid lookup each
    float yl[8];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    // reading the 1024-entry grid straight out of constant memory costs 8 divergent loads per
    // inner step; staging it once per threadgroup is what iq3_xxs already does
    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    {
        const int gid = FC_mul_mv_nw*sgitg + tiisg;
        const int gsz = FC_mul_mv_nw*FC_mul_mv_nsg;
        for (int i = gid; i < 1024; i += gsz) svalues[i] = iq2s_grid[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short ix = tiisg/4;
    const short hg = tiisg%4;

    device const float * y4 = y + 32 * ix + 8 * hg;

    for (int ib32 = ix; ib32 < nb32; ib32 += FC_mul_mv_nw/4) {
        for (short i = 0; i < 8; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K/8;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            const float dsc = hg < 2 ? db * (0.5f + (sc[0] & 0xf)) : db * (0.5f + (sc[0] >> 4));

            float sum = 0.f;
            {
                const short l = hg;
                //const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + (qs[l + 2*hf] | ((qh[0] << (8 - 4*hf - 2*l)) & 0x300)));
                //const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                // each grid entry is the eight bytes of this group, so one 64-bit read
                // replaces the eight byte reads the loop used to do
                // two 32-bit reads: RDNA2 has no native 64-bit shift, so a uint64 extract
                // is emulated and costs more than the byte reads it replaces
                const threadgroup uint32_t * p1 = (const threadgroup uint32_t *)(svalues + (qs[l] | ((qh[0] << (8 - 2*l)) & 0x300)));
                                const uint32_t g1a = p1[0], g1b = p1[1];
                const uint8_t s1 = signs[l];
                for (short j = 0; j < 8; ++j) {
                    const uint32_t w1 = j < 4 ? g1a : g1b;
                    const short sh = 8*(j & 3);
                    sum += yl[j] * (float)((w1 >> sh) & 0xFF) * select(1, -1, s1 & kmask_iq2xs[j]);
                }
            }
            sumf[row] += dsc * sum;

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 8 * FC_mul_mv_nw;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}


[[host_name("kernel_mul_mv_iq2_s_f32_w64")]]
kernel void kernel_mul_mv_iq2_s_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_w64_impl<N_R0_IQ2_S, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    // two lanes share the block: each folds half of its groups
    // four lanes fill the wave: one group of eight per lane, one grid lookup each
    float yl[8];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        const int gid = FC_mul_mv_nw*sgitg + tiisg;
        const int gsz = FC_mul_mv_nw*FC_mul_mv_nsg;
        for (int i = gid; i < 512; i += gsz) svalues[i] = iq3s_grid[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int   ix = tiisg/4;
    const short hg = tiisg%4;

    device const float * y4 = y + 32 * ix + 8 * hg;

    for (int ib32 = ix; ib32 < nb32; ib32 += FC_mul_mv_nw/4) {
        for (short i = 0; i < 8; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            {
                const short l = hg;
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 8 * FC_mul_mv_nw;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}


[[host_name("kernel_mul_mv_iq3_s_f32_w64")]]
kernel void kernel_mul_mv_iq3_s_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_w64_impl<N_R0_IQ3_S, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // two lanes share the block: each folds half of its groups
    // four lanes fill the wave: one group of eight per lane, one grid lookup each
    float yl[8];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 512);
    {
        const int gid = FC_mul_mv_nw*sgitg + tiisg;
        const int gsz = FC_mul_mv_nw*FC_mul_mv_nsg;
        for (int i = gid; i < 512; i += gsz) svalues[i] = iq2xs_grid[i];
        for (int i = gid; i < 128; i += gsz) ssigns[i] = ksigns_iq2xs[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int   ix = tiisg/4;
    const short hg = tiisg%4;

    device const float * y4 = y + 32 * ix + 8 * hg;

    for (int ib32 = ix; ib32 < nb32; ib32 += FC_mul_mv_nw/4) {
        for (short i = 0; i < 8; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum = 0;
            {
                const short l = hg;
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += (hg < 2 ? d1 : d2) * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 8 * FC_mul_mv_nw;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}


[[host_name("kernel_mul_mv_iq2_xs_f32_w64")]]
kernel void kernel_mul_mv_iq2_xs_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_w64_impl<N_R0_IQ2_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        const int gid = FC_mul_mv_nw*sgitg + tiisg;
        const int gsz = FC_mul_mv_nw*FC_mul_mv_nsg;
        for (int i = gid; i < 256; i += gsz) svalues[i] = iq2xxs_grid[i];
        for (int i = gid; i < 128; i += gsz) ssigns[i] = ksigns_iq2xs[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (first_row >= args.ne01) {
        return;
    }

    const int max_row = args.ne01 - first_row - 1;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = (uint64_t)        r1*args.nb11 + (i12           )*args.nb12 + (i13           )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    // two lanes share the block: each folds half of its groups
    // four lanes fill the wave: one group of eight per lane, one grid lookup each
    float yl[8];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    const int   ix = tiisg/4;
    const short hg = tiisg%4;

    device const float * y4 = y + 32 * ix + 8 * hg;

    for (int ib32 = ix; ib32 < nb32; ib32 += FC_mul_mv_nw/4) {
        for (short i = 0; i < 8; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            {
                const short l = hg;
                // one 32-bit read per half instead of eight byte reads; RDNA2 has no
                // native 64-bit shift, so two uint32 beat one uint64 here
                const threadgroup uint32_t * gp = (const threadgroup uint32_t *)(svalues + aux8[l]);
                const uint32_t ga = gp[0], gb = gp[1];
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    const uint32_t gw = j < 4 ? ga : gb;
                    sum += yl[j] * (float)((gw >> (8*(j & 3))) & 0xFF) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            const uint64_t step = row < max_row ? args.nb01 : 0;
            dh += step/2;
            q2 += step/2;
        }

        y4 += 8 * FC_mul_mv_nw;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}


[[host_name("kernel_mul_mv_iq2_xxs_f32_w64")]]
kernel void kernel_mul_mv_iq2_xxs_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xxs_f32_w64_impl<N_R0_IQ2_XXS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    // the block header is one word for all four groups, so splitting it across lanes
    // duplicates that read; one lane per block, with each grid entry read as a word
    float yl[32];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    threadgroup uint32_t * svalues = (threadgroup uint32_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        const int gid = FC_mul_mv_nw*sgitg + tiisg;
        const int gsz = FC_mul_mv_nw*FC_mul_mv_nsg;
        for (int i = gid; i < 256; i += gsz) svalues[i] = iq3xxs_grid[i];
        for (int i = gid; i < 128; i += gsz) ssigns[i] = ksigns_iq2xs[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int ix = tiisg;

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += FC_mul_mv_nw) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            const float db = dh[0];

            // the eight index bytes and the two halves of aux32 are contiguous, so the
            // whole block header comes in as three words instead of ten narrow reads
            const uint2 q3w = mv_ld_u32x2(q3);
            const uint32_t aux32 = mv_ld_u32(gas);

            thread const uint8_t * q3b = (thread const uint8_t *)&q3w;

            const float d = db * (0.5f + (aux32 >> 28));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                // each grid entry is four bytes, so one word read replaces four byte reads
                const uint32_t g1 = svalues[q3b[2*l+0]];
                const uint32_t g2 = svalues[q3b[2*l+1]];
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];

                for (short j = 0; j < 4; ++j) {
                    const short sh = 8*j;

                    sum[0] += yl[8*l + j + 0] * (float)((g1 >> sh) & 0xFF) * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    sum[1] += yl[8*l + j + 4] * (float)((g2 >> sh) & 0xFF) * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh  += args.nb01/2;
            q3  += args.nb01;
            gas += args.nb01/2;
        }

        y4 += 32 * FC_mul_mv_nw;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.5f;
        }
    }
}


[[host_name("kernel_mul_mv_iq3_xxs_f32_w64")]]
kernel void kernel_mul_mv_iq3_xxs_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_w64_impl<N_R0_IQ3_XXS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_s_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    // the 2048-entry grid is read from constant memory on every inner step, four divergent
    // loads per row; staging it once per threadgroup is what iq2_s already does
    threadgroup uint32_t * sgrid = (threadgroup uint32_t *)(shmem);
    {
        const int gid = FC_mul_mv_nw*sgitg + tiisg;
        const int gsz = FC_mul_mv_nw*FC_mul_mv_nsg;
        for (int i = gid; i < NGRID_IQ1S; i += gsz) sgrid[i] = iq1s_grid_gpu[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (first_row >= args.ne01) {
        return;
    }

    const int max_row = args.ne01 - first_row - 1;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = (uint64_t)        r1*args.nb11 + (i12           )*args.nb12 + (i13           )*args.nb13;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    // compute-bound: two lanes split the block, two grids each
    float yl[16];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    const short ix = tiisg/2;
    const short hf = tiisg%2;

    device const float * y4 = y + 32 * ix + 16 * hf;

    for (int ib32 = ix; ib32 < nb32; ib32 += FC_mul_mv_nw/2) {
        float sumy = 0;
        for (short i = 0; i < 16; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            // the four grids shift qh by 8, 5, 2 and -1; the last one is a right shift
            const short k1 = 2*hf;
            const short k2 = k1 + 1;
            const short a1 = 8 - 3*k1;
            const short a2 = 8 - 3*k2;

            const ushort h1 = a1 >= 0 ? (ushort)(qh[0] << a1) : (ushort)(qh[0] >> (-a1));
            const ushort h2 = a2 >= 0 ? (ushort)(qh[0] << a2) : (ushort)(qh[0] >> (-a2));

            threadgroup const uint8_t * grid1 = (threadgroup const uint8_t *)(sgrid + (qs[k1] | (h1 & 0x700)));
            threadgroup const uint8_t * grid2 = (threadgroup const uint8_t *)(sgrid + (qs[k2] | (h2 & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            const uint64_t step = row < max_row ? args.nb01 : 0;
            dh += step/2;
            qs += step;
            qh += step/2;
        }

        y4 += 16 * FC_mul_mv_nw;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}


[[host_name("kernel_mul_mv_iq1_s_f32_w64")]]
kernel void kernel_mul_mv_iq1_s_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_w64_impl<N_R0_IQ1_S, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_m_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    // the block splits cleanly in two: each half has its own qh, grids and scale
    float yl[16];
    float sumf[nr0]={0.f};

    const int nb32 = nb * (QK_K / 32);

    // the 2048-entry grid is read from constant memory on every inner step, four divergent
    // loads per row; staging it once per threadgroup is what iq2_s already does
    threadgroup uint32_t * sgrid = (threadgroup uint32_t *)(shmem);
    {
        const int gid = FC_mul_mv_nw*sgitg + tiisg;
        const int gsz = FC_mul_mv_nw*FC_mul_mv_nsg;
        for (int i = gid; i < NGRID_IQ1S; i += gsz) sgrid[i] = iq1s_grid_gpu[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short ix = tiisg/2;
    const short hf = tiisg%2;

    device const float * y4 = y + 32 * ix + 16 * hf;

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += FC_mul_mv_nw/2) {
        float2 sumy = {0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+ 8]; sumy[1] += yl[i+ 8];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short row = 0; row < nr0; row++) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

            // each grid entry is one word; reading it whole costs one bank access instead of four
            const uint32_t g1 = sgrid[qs[2*hf + 0] | ((qh[hf] << 8) & 0x700)];
            const uint32_t g2 = sgrid[qs[2*hf + 1] | ((qh[hf] << 4) & 0x700)];
            thread const uint8_t * grid1 = (thread const uint8_t *)&g1;
            thread const uint8_t * grid2 = (thread const uint8_t *)&g2;

            float sum = 0.f;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
            }
            const float delta = sumy[0] * (qh[hf] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[1] * (qh[hf] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[row] += (float)scale.f16 * (sum + delta) * (2*((sc[ib/2] >> (6*(ib%2) + 3*hf)) & 7) + 1);

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 16 * FC_mul_mv_nw;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}


[[host_name("kernel_mul_mv_iq1_m_f32_w64")]]
kernel void kernel_mul_mv_iq1_m_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_w64_impl<N_R0_IQ1_M, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_nl_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg & 15];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = (uint64_t)        r1*args.nb11 + (i12             )*args.nb12 + (i13             )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short NG = FC_mul_mv_nw/4;
    const short ix = tiisg/4;
    const short hl = tiisg%4;

    float4 yl[2];
    float sumf[NR0] = {0.f};

    int row_off[NR0];
    FOR_UNROLL (short row = 0; row < NR0; row++) {
        row_off[row] = (first_row + row < args.ne01) ? row * ns01 : 0;
    }

    device const float * yb = y + ix*QK4_NL;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += NG) {
        device const float4 * y4 = (device const float4 *) yb;
        yl[0] = y4[(int) hl    ];
        yl[1] = y4[(int) hl + 4];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row_off[row] + ib];
            const uint32_t w = mv_ld_u32(xb.qs + 4*(int)hl);
            const uchar4 lo = as_type<uchar4>( w       & 0x0f0f0f0fu);
            const uchar4 hi = as_type<uchar4>((w >> 4) & 0x0f0f0f0fu);

            const float4 qf1 = float4(shmem_f32[lo.x], shmem_f32[lo.y], shmem_f32[lo.z], shmem_f32[lo.w]);
            const float4 qf2 = float4(shmem_f32[hi.x], shmem_f32[hi.y], shmem_f32[hi.z], shmem_f32[hi.w]);

            const float4 acc = yl[0] * qf1 + yl[1] * qf2;
            sumf[row] += (float) xb.d * ((acc[0] + acc[1]) + (acc[2] + acc[3]));
        }

        yb += NG * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}



template<int NR0, typename args_t>
void kernel_mul_mv_iq4_nl_f32_L8_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg & 15];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = (uint64_t)        r1*args.nb11 + (i12             )*args.nb12 + (i13             )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short NG = FC_mul_mv_nw/8;
    const short ix = tiisg/8;
    const short hl = tiisg%8;

    float2 yl[2];
    float sumf[NR0] = {0.f};

    int row_off[NR0];
    FOR_UNROLL (short row = 0; row < NR0; row++) {
        row_off[row] = (first_row + row < args.ne01) ? row * ns01 : 0;
    }

    device const float * yb = y + ix*QK4_NL;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += NG) {
        device const float2 * y2 = (device const float2 *) yb;
        yl[0] = y2[(int) hl    ];
        yl[1] = y2[(int) hl + 8];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row_off[row] + ib];
            const uint32_t w = (uint32_t) (*(device const ushort *) (xb.qs + 2*(int)hl));

            const float2 qf1 = float2(shmem_f32[w & 0x0Fu], shmem_f32[(w >> 8) & 0x0Fu]);
            const float2 qf2 = float2(shmem_f32[(w >> 4) & 0x0Fu], shmem_f32[(w >> 12) & 0x0Fu]);

            const float2 acc = yl[0] * qf1 + yl[1] * qf2;
            sumf[row] += (float) xb.d * (acc[0] + acc[1]);
        }

        yb += NG * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}


[[host_name("kernel_mul_mv_iq4_nl_f32_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_xs_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg & 15];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = (uint64_t)        r1*args.nb11 + (i12             )*args.nb12 + (i13             )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short NG = FC_mul_mv_nw/32;
    const short ix = tiisg/32;      // 0...NG-1
    const short ib = (tiisg%32)/4;  // 0...7
    const short hl = tiisg%4;       // 0...3

    float4 yl[2];
    float sumf[NR0] = {0.f};

    int row_off[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        row_off[row] = (first_row + row < args.ne01) ? row * ns01 : 0;
    }

    device const float * yb = y + ix * QK_K + ib * 32;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += NG) {
        device const float4 * y4 = (device const float4 *) yb;
        yl[0] = y4[(int) hl    ];
        yl[1] = y4[(int) hl + 4];

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row_off[row] + ibl];
            const uint32_t w = *(device const uint32_t *) (xb.qs + 16*(int)ib + 4*(int)hl);
            const uchar4 lo = as_type<uchar4>( w       & 0x0f0f0f0fu);
            const uchar4 hi = as_type<uchar4>((w >> 4) & 0x0f0f0f0fu);

            const float4 qf1 = float4(shmem_f32[lo.x], shmem_f32[lo.y], shmem_f32[lo.z], shmem_f32[lo.w]);
            const float4 qf2 = float4(shmem_f32[hi.x], shmem_f32[hi.y], shmem_f32[hi.z], shmem_f32[hi.w]);

            const float4 acc1 = yl[0] * qf1 + yl[1] * qf2;

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float) xb.d * ls * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += NG * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}


// a few columns share one dequant of each block
template<int NR0, int NC>
void kernel_mul_mv_iq4_xs_f32_nc_w64_impl(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y*NC;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short NG = FC_mul_mv_nw/32;
    const short ix = tiisg/32;
    const short ib = (tiisg%32)/4;
    const short hl = tiisg%4;

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // a column past the end reads the last one and is not written
    device const float * yb[NC];
    FOR_UNROLL (short c = 0; c < NC; c++) {
        const int col = min(r1 + c, (int) args.ne11 - 1);
        yb[c] = (device const float *) (src1 + col*args.nb11 + i12*args.nb12 + i13*args.nb13) + ix * QK_K + ib * 32;
    }

    float4 yl[NC][2];
    float sumf[NR0][NC];
    FOR_UNROLL (short row = 0; row < NR0; row++) {
        FOR_UNROLL (short c = 0; c < NC; c++) {
            sumf[row][c] = 0.f;
        }
    }

    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += NG) {
        FOR_UNROLL (short c = 0; c < NC; c++) {
            device const float4 * y4 = (device const float4 *)yb[c];
            yl[c][0] = y4[hl    ];
            yl[c][1] = y4[hl + 4];
            yb[c] += NG * QK_K;
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            const uint32_t w = *(device const uint32_t *) (xb.qs + 16*ib + 4*hl);
            const uchar4 lo = as_type<uchar4>( w       & 0x0f0f0f0fu);
            const uchar4 hi = as_type<uchar4>((w >> 4) & 0x0f0f0f0fu);
            const float4 qf1 = float4(shmem_f32[lo.x], shmem_f32[lo.y], shmem_f32[lo.z], shmem_f32[lo.w]);
            const float4 qf2 = float4(shmem_f32[hi.x], shmem_f32[hi.y], shmem_f32[hi.z], shmem_f32[hi.w]);

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            const float dl = (float)xb.d * ls;

            FOR_UNROLL (short c = 0; c < NC; c++) {
                const float4 acc = yl[c][0] * qf1 + yl[c][1] * qf2;
                sumf[row][c] += dl * (acc[0] + acc[1] + acc[2] + acc[3]);
            }
        }
    }

    FOR_UNROLL (short c = 0; c < NC; c++) {
        if (r1 + c >= args.ne11) {
            break;
        }
        device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)(r1 + c)*args.ne0;

        for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
            const float sum_all = simd_sum(sumf[row][c]);
            if (tiisg == 0) {
                dst_f32[first_row + row] = sum_all;
            }
        }
    }
}

#define IQ4_XS_MV_NC_W64(NC) \
[[host_name("kernel_mul_mv_iq4_xs_f32_c" #NC "_w64")]] \
kernel void kernel_mul_mv_iq4_xs_f32_c##NC##_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, \
        device const char * src1, \
        device       char * dst, \
        threadgroup  char * shmem [[threadgroup(0)]], \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_iq4_xs_f32_nc_w64_impl<N_R0_IQ4_XS_NC_W64, NC>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
}

IQ4_XS_MV_NC_W64(2)
IQ4_XS_MV_NC_W64(3)

[[host_name("kernel_mul_mv_iq4_xs_f32_w64")]]
kernel void kernel_mul_mv_iq4_xs_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_w64_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    // four lanes per block instead of two: each one carries a single float4 of low
    // nibbles and one of high, which halves the vector cache
    const short NG = FC_mul_mv_nw/4;

    const short ix = tiisg/4;  // 0...NG-1
    const short hl = tiisg%4;  // 0...3

    shmem_f32[tiisg] = kvalues_mxfp4_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[2];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += NG) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[hl    ];
        yl[1] = y4[hl + 4];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 4*hl);

            float4 acc1 = yl[0]*float4(shmem_f32[q2[0] &  0x0F], shmem_f32[q2[1] &  0x0F], shmem_f32[q2[2] &  0x0F], shmem_f32[q2[3] &  0x0F]);
            float4 acc2 = yl[1]*float4(shmem_f32[q2[0] >> 4   ], shmem_f32[q2[1] >> 4   ], shmem_f32[q2[2] >> 4   ], shmem_f32[q2[3] >> 4   ]);

            acc1 += acc2;

            sumf[row] += e8m0_to_fp32(xb.e) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += NG * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}



template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_L2_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    // four lanes per block instead of two: each one carries a single float4 of low
    // nibbles and one of high, which halves the vector cache
    const short NG = FC_mul_mv_nw/2;

    const short ix = tiisg/2;
    const short hl = tiisg%2;

    shmem_f32[tiisg] = kvalues_mxfp4_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += NG) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[2*hl    ];
        yl[1] = y4[2*hl + 4];
        yl[2] = y4[2*hl + 1];
        yl[3] = y4[2*hl + 5];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 8*hl);

            float4 acc1 = yl[0]*float4(shmem_f32[q2[0] &  0x0F], shmem_f32[q2[1] &  0x0F], shmem_f32[q2[2] &  0x0F], shmem_f32[q2[3] &  0x0F]);
            float4 acc2 = yl[1]*float4(shmem_f32[q2[0] >> 4   ], shmem_f32[q2[1] >> 4   ], shmem_f32[q2[2] >> 4   ], shmem_f32[q2[3] >> 4   ]);
            acc1 += yl[2]*float4(shmem_f32[q2[4] &  0x0F], shmem_f32[q2[5] &  0x0F], shmem_f32[q2[6] &  0x0F], shmem_f32[q2[7] &  0x0F]);
            acc2 += yl[3]*float4(shmem_f32[q2[4] >> 4   ], shmem_f32[q2[5] >> 4   ], shmem_f32[q2[6] >> 4   ], shmem_f32[q2[7] >> 4   ]);


            acc1 += acc2;

            sumf[row] += e8m0_to_fp32(xb.e) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += NG * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}



template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_L8_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    // four lanes per block instead of two: each one carries a single float4 of low
    // nibbles and one of high, which halves the vector cache
    const short NG = FC_mul_mv_nw/8;

    const short ix = tiisg/8;
    const short hl = tiisg%8;

    shmem_f32[tiisg] = kvalues_mxfp4_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 yl[2];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += NG) {
        device const float4 * y4 = (device const float4 *) yb;

        device const float2 * y2 = (device const float2 *) yb;
        yl[0] = y2[hl    ];
        yl[1] = y2[hl + 8];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 2*hl);

            float2 acc1 = yl[0]*float2(shmem_f32[q2[0] &  0x0F], shmem_f32[q2[1] &  0x0F]);
            float2 acc2 = yl[1]*float2(shmem_f32[q2[0] >> 4   ], shmem_f32[q2[1] >> 4   ]);

            acc1 += acc2;

            sumf[row] += e8m0_to_fp32(xb.e) * (acc1[0] + acc1[1]);
        }

        yb += NG * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}


[[host_name("kernel_mul_mv_mxfp4_f32_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_w64_impl<N_R0_MXFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// NVFP4: 64-weight block with 4 UE4M3 scales (16 weights each) and 32 packed bytes (36 bytes total, 4-byte aligned).
// 8 lanes cover one block (1 aligned word = 8 weights per lane), decoded via VALU without LDS.
template<int NR0, typename args_t>
void kernel_mul_mv_nvfp4_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    (void) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t)first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = (uint64_t)       r1*args.nb11 + (i12             )*args.nb12 + (i13             )*args.nb13;

    device const block_nvfp4 * x = (device const block_nvfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_NVFP4;
    const int ns01 = args.nb01/args.nb00;

    const short NG = FC_mul_mv_nw/8;
    const short ix = tiisg/8;  // 0...NG-1
    const short hl = tiisg%8;  // 0...7
    const short sb = hl/2;     // sub-block 0...3
    const short hs = hl%2;     // word 0 or 1 within sub-block

    float4 yl[2];
    float sumf[NR0] = {0.f};

    int row_off[NR0];
    FOR_UNROLL (short row = 0; row < NR0; row++) {
        row_off[row] = (first_row + row < args.ne01) ? row * ns01 : 0;
    }

    device const float * yb = y + ix*QK_NVFP4 + sb*16;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += NG) {
        device const float4 * y4 = (device const float4 *) yb;
        yl[0] = y4[(int) hs    ];
        yl[1] = y4[(int) hs + 2];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_nvfp4 & xb = x[row_off[row] + ib];
            const uint32_t w = *(device const uint32_t *) (xb.qs + 4*(int)hl);
            const float2 acc2 = float2(yl[0].x, yl[0].z) * e2m1_pk2(w)
                              + float2(yl[0].y, yl[0].w) * e2m1_pk2(w >> 8)
                              + float2(yl[1].x, yl[1].z) * e2m1_pk2(w >> 4)
                              + float2(yl[1].y, yl[1].w) * e2m1_pk2(w >> 12);
            sumf[row] += ue4m3_to_fp32_s14(xb.d[(int) sb]) * (acc2.x + acc2.y);
        }

        yb += NG * QK_NVFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

// nvfp4 mat-vec with fused per-expert or per-tensor float scale
kernel void kernel_mul_mv_id_nvfp4_f32_w64_s(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char  * src0s,
        device const char  * src1,
        device       char  * dst,
        device const char  * ids,
        device const float * scales,
        constant int32_t   & per_expert,
        threadgroup  char  * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];
    if (FC_mul_mv_id_skip && i02 < 0) {
        return;
    }

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;
    device char * dst_cur = dst + ((int64_t) idx * args.ne0 + i12 * args.ne1 * args.ne0) * sizeof(float);

    const short NSG = FC_mul_mv_nsg;
    constexpr int NR0 = 4;
    const int first_row = ((int) tgpig.x * NSG + sgitg) * NR0;

    if (i02 == -1) {
        device float * dst_f32 = (device float *) dst_cur;
        if (tiisg < NR0 && first_row + tiisg < args.ne0) {
            dst_f32[first_row + tiisg] = 0.0f;
        }
        return;
    }

    (void) shmem;

    if (first_row >= args.ne01) {
        return;
    }

    device const block_nvfp4 * x = (device const block_nvfp4 *) (src0s + (uint64_t) i02 * args.nb02 + (uint64_t) first_row * args.nb01);
    device const float       * y = (device const float       *) (src1  + (uint64_t) i11 * args.nb11 + (uint64_t) i12 * args.nb12);

    const int nb   = args.ne00 / QK_NVFP4;
    const int ns01 = args.nb01 / args.nb00;

    const short NG = FC_mul_mv_nw / 8;
    const short ix = tiisg / 8;
    const short hl = tiisg % 8;
    const short sb = hl / 2;
    const short hs = hl % 2;

    float4 yl[2];
    float sumf[NR0] = {0.f};

    int row_off[NR0];
    FOR_UNROLL (short row = 0; row < NR0; row++) {
        row_off[row] = (first_row + row < args.ne01) ? row * ns01 : 0;
    }

    device const float * yb = y + ix*QK_NVFP4 + sb*16;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += NG) {
        device const float4 * y4 = (device const float4 *) yb;
        yl[0] = y4[(int) hs    ];
        yl[1] = y4[(int) hs + 2];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_nvfp4 & xb = x[row_off[row] + ib];
            const uint32_t w = *(device const uint32_t *) (xb.qs + 4 * (int) hl);
            const float2 acc2 = float2(yl[0].x, yl[0].z) * e2m1_pk2(w)
                              + float2(yl[0].y, yl[0].w) * e2m1_pk2(w >> 8)
                              + float2(yl[1].x, yl[1].z) * e2m1_pk2(w >> 4)
                              + float2(yl[1].y, yl[1].w) * e2m1_pk2(w >> 12);
            sumf[row] += ue4m3_to_fp32_s14(xb.d[(int) sb]) * (acc2.x + acc2.y);
        }

        yb += NG * QK_NVFP4;
    }

    const float sc = per_expert ? scales[i02] : scales[0];
    device float * dst_f32 = (device float *) dst_cur;
    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        const float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * sc;
        }
    }
}

[[host_name("kernel_mul_mv_nvfp4_f32_w64")]]
kernel void kernel_mul_mv_nvfp4_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_nvfp4_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    // one whole block per lane: the scale is read once instead of twice per block,
    // and twice as many blocks are in flight, which is what HBM2 wants
    const short NW = FC_mul_mv_nw;
    const short NQ = NW;   // one whole block per lane

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = tiisg;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[32]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short h = 0; h < 2; ++h) {
            device const float * yh = yb + 8*h;
            thread float * ylh = yl + 16*h;

            FOR_UNROLL (short i = 0; i < 8; i += 2) {
                sumy[h]   += yh[i +  0] + yh[i +  1] + yh[i + 16] + yh[i + 17];
                ylh[i + 0] = yh[i +  0];
                ylh[i + 1] = yh[i +  1]/256.f;
                ylh[i + 8] = yh[i + 16]/16.f;
                ylh[i + 9] = yh[i + 17]/4096.f;
            }
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_q_type * qb = ax[row] + ib;

            sumf[row] += block_q_n_dot_y(qb, sumy[0], yl,      0)
                       + block_q_n_dot_y(qb, sumy[1], yl + 16, 8);
        }

        yb += QK4_0 * NQ;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}
template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_w64_q_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    // one whole block per lane: the scale is read once instead of twice per block,
    // and twice as many blocks are in flight, which is what HBM2 wants
    const short NW = FC_mul_mv_nw;
    const short NQ = NW/4;   // four lanes per block

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = tiisg/4;
    const short il = (tiisg%4)*4;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[8]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 4; i += 2) {
            sumy     += yb[i + 0] + yb[i + 1] + yb[i + 16] + yb[i + 17];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;
            yl[i + 4] = yb[i + 16]/16.f;
            yl[i + 5] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y_q(ax[row] + ib, sumy, yl, il);
        }

        yb += QK4_0 * NQ;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}
template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_w64_o_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    // one whole block per lane: the scale is read once instead of twice per block,
    // and twice as many blocks are in flight, which is what HBM2 wants
    const short NW = FC_mul_mv_nw;
    const short NQ = NW/8;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = tiisg/8;
    const short il = (tiisg%8)*2;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[4]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 2; i += 2) {
            sumy     += yb[i + 0] + yb[i + 1] + yb[i + 16] + yb[i + 17];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;
            yl[i + 2] = yb[i + 16]/16.f;
            yl[i + 3] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y_o(ax[row] + ib, sumy, yl, il);
        }

        yb += QK4_0 * NQ;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}
template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_w64_h_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    // one whole block per lane: the scale is read once instead of twice per block,
    // and twice as many blocks are in flight, which is what HBM2 wants
    const short NW = FC_mul_mv_nw;
    const short NQ = NW/2;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = tiisg/2;
    const short il = (tiisg%2)*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy     += yb[i + 0] + yb[i + 1] + yb[i + 16] + yb[i + 17];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK4_0 * NQ;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const short NW  = FC_mul_mv_nw;

    const int nb = args.ne00/QK1_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q1_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q1_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    const short ix = (tiisg/8);
    const short il = (tiisg%8)*16;

    device const float * yb = y + ix*QK1_0 + il;

    for (int ib = ix; ib < nb; ib += NW/8) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK1_0 * (NW/8);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}


[[host_name("kernel_mul_mv_q4_0_f32_w64")]]
kernel void kernel_mul_mv_q4_0_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_w64")]]
kernel void kernel_mul_mv_q4_1_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_1, N_R0_Q4_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_w64")]]
kernel void kernel_mul_mv_q5_0_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_0, N_R0_Q5_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_w64")]]
kernel void kernel_mul_mv_q5_1_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_1, N_R0_Q5_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}



[[host_name("kernel_mul_mv_q4_0_f32_r8_w64")]]
kernel void kernel_mul_mv_q4_0_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_w64_q_impl<block_q4_0, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_r8_w64")]]
kernel void kernel_mul_mv_q4_1_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
     mul_vec_q_n_f32_w64_q_impl<block_q4_1, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_r8_w64")]]
kernel void kernel_mul_mv_q5_0_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_w64_q_impl<block_q5_0, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_r8_w64")]]
kernel void kernel_mul_mv_q5_1_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_w64_q_impl<block_q5_1, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_r8_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_xs_f32_r8_w64")]]
kernel void kernel_mul_mv_iq4_xs_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_r4_w64")]]
kernel void kernel_mul_mv_q8_0_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q8_0_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_r8_w64")]]
kernel void kernel_mul_mv_q8_0_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q8_0_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_qvk_q4_0_q4_0_q4_0_f32_w64")]]
kernel void kernel_mul_mv_qvk_q4_0_q4_0_q4_0_f32_w64(
        constant ggml_metal_kargs_mul_mv_qvk & args,
        device const char * wq,
        device const char * wv,
        device const char * wk,
        device const char * src,
        device       char * dst_q,
        device       char * dst_v,
        device       char * dst_k,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    // same decomposition the standalone q4_0 matvec settled on (eight lanes per
    // block, four rows), so fusing no longer costs the 64-lane path
    uint3 local = tgpig;

    if (local.x < args.nwg_q) {
        mul_vec_q_n_f32_w64_o_impl<block_q4_0, 4, constant ggml_metal_kargs_mul_mv &>(
            args.q, wq, src, dst_q, nullptr, local, tiisg, sgitg);
        return;
    }

    local.x -= args.nwg_q;
    if (local.x < args.nwg_v) {
        mul_vec_q_n_f32_w64_o_impl<block_q4_0, 4, constant ggml_metal_kargs_mul_mv &>(
            args.v, wv, src, dst_v, nullptr, local, tiisg, sgitg);
        return;
    }

    local.x -= args.nwg_v;
    mul_vec_q_n_f32_w64_o_impl<block_q4_0, 4, constant ggml_metal_kargs_mul_mv &>(
        args.k, wk, src, dst_k, nullptr, local, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq3_xxs_f32_r8_w64")]]
kernel void kernel_mul_mv_iq3_xxs_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q1_0_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const short NW  = FC_mul_mv_nw;

    const int nb = args.ne00/QK1_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q1_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q1_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    const short ix = (tiisg/8);
    const short il = (tiisg%8)*16;

    device const float * yb = y + ix*QK1_0 + il;

    for (int ib = ix; ib < nb; ib += NW/8) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK1_0 * (NW/8);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}


[[host_name("kernel_mul_mv_q1_0_f32_w64")]]
kernel void kernel_mul_mv_q1_0_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q1_0_f32_w64_impl<N_R0_Q1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_0_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const short NW  = FC_mul_mv_nw;

    const int nb = args.ne00/QK2_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q2_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    // group 64: 4 sub-blocks of 16 weights per Q2_0 block
    const short ix = (tiisg/4);
    const short il = (tiisg%4)*16;

    device const float * yb = y + ix*QK2_0 + il;

    for (int ib = ix; ib < nb; ib += NW/4) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK2_0 * (NW/4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}


[[host_name("kernel_mul_mv_q2_0_f32_w64")]]
kernel void kernel_mul_mv_q2_0_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_0_f32_w64_impl<N_R0_Q2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_r8_w64")]]
kernel void kernel_mul_mv_q2_K_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_r4_w64")]]
kernel void kernel_mul_mv_q6_K_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    // four lanes per block: sixteen bytes each, so qs and qh arrive as one uint4
    float yl[32], yh[32];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    // 8 threads per block-group; scale the group count with the SIMD width so iq stays
    // in {0,1} on wave64 (NG = 4 on wave32, 8 on wave64).
    const short NG  = FC_mul_mv_nw/4;
    const short tid = tiisg%4;
    const short ix  = tiisg/4;
    const short iq  = tid/2;
    const short ir  = tid%2;

    const short l0 = 16*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    // pre-shifting qh by this puts the four bits this lane wants at fixed positions
    // 0/1/4/5, so the masks below are constants and the selects become shifts
    const ushort hsh = 2*iq;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    // same header as q4_K: d, dmin and the 12 scales are the block's first 16 bytes, and 176
    // keeps every row 16-byte aligned, so one load covers what was two halves and three shorts
    const ushort shs = 16*iq;

    for (int i = ix; i < nb; i += NG) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const uint4  * hp = (device const uint4 *) &x[i];

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 16; ++l) {
            yl[l+ 0] = y1[l+ 0]; sumy[0] += yl[l+ 0];
            yl[l+16] = y1[l+32]; sumy[1] += yl[l+16];
            yh[l+ 0] = y2[l+ 0]; sumy[2] += yh[l+ 0];
            yh[l+16] = y2[l+32]; sumy[3] += yh[l+16];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            const uint4  hdr = *hp;
            const half2  dm  = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            sc16[0] = s0 & kmask1;
            sc16[1] = s2 & kmask1;
            sc16[2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc16[3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);

            float4 acc1 = {0.f};
            // sixteen bytes per lane: one uint4 each where the 32-wide kernel needed two loads
            const uint4 q1w = *(device const uint4 *)(q1);
            const uint4 q2w = *(device const uint4 *)(q2);
            const uint4 qhw = *(device const uint4 *)(qh);

            FOR_UNROLL (short w = 0; w < 4; ++w) {
                const uchar4 qv1 = as_type<uchar4>(q1w[w]);
                const uchar4 qv2 = as_type<uchar4>(q2w[w]);
                const uchar4 qvh = as_type<uchar4>((qhw[w] >> hsh) & 0x33333333u);

                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    const short    o  = 4*w + l;
                    const uint8_t  h  = qvh[l];
                    const uint8_t  v1 = qv1[l];
                    const uint8_t  v2 = qv2[l];

                    acc1[0] += yl[o+ 0] * (float) ((v1 & 0x0F) | ((h & 1) << 4));
                    acc1[1] += yl[o+16] * (float) ((v1 >>   4) | ((h & 2) << 3));
                    acc1[2] += yh[o+ 0] * (float) ((v2 & 0x0F) |  (h & 16));
                    acc1[3] += yh[o+16] * (float) ((v2 >>   4) | ((h & 32) >> 1));
                }
            }

            sumf[row] += dm[0] * (sc8[0] * acc1[0] +
                                  sc8[1] * acc1[1] +
                                  sc8[4] * acc1[2] +
                                  sc8[5] * acc1[3]) -
                         dm[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            hp  = (device const uint4 *) ((device const char *) hp + args.nb01);
        }

        y1 += NG * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_L8_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    // four lanes per block: sixteen bytes each, so qs and qh arrive as one uint4
    float yl[16], yh[16];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    // 8 threads per block-group; scale the group count with the SIMD width so iq stays
    // in {0,1} on wave64 (NG = 4 on wave32, 8 on wave64).
    const short NG  = FC_mul_mv_nw/8;
    const short tid = tiisg%8;
    const short ix  = tiisg/8;
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    // pre-shifting qh by this puts the four bits this lane wants at fixed positions
    // 0/1/4/5, so the masks below are constants and the selects become shifts
    const ushort hsh = 2*iq;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    // same header as q4_K: d, dmin and the 12 scales are the block's first 16 bytes, and 176
    // keeps every row 16-byte aligned, so one load covers what was two halves and three shorts
    const ushort shs = 16*iq;

    for (int i = ix; i < nb; i += NG) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const uint4  * hp = (device const uint4 *) &x[i];

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0]; sumy[0] += yl[l+ 0];
            yl[l+8] = y1[l+32]; sumy[1] += yl[l+8];
            yh[l+ 0] = y2[l+ 0]; sumy[2] += yh[l+ 0];
            yh[l+8] = y2[l+32]; sumy[3] += yh[l+8];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            const uint4  hdr = *hp;
            const half2  dm  = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            sc16[0] = s0 & kmask1;
            sc16[1] = s2 & kmask1;
            sc16[2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc16[3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);

            float4 acc1 = {0.f};
            // sixteen bytes per lane: one uint4 each where the 32-wide kernel needed two loads
            const uint2 q1w = *(device const uint2 *)(q1);
            const uint2 q2w = *(device const uint2 *)(q2);
            const uint2 qhw = *(device const uint2 *)(qh);

            FOR_UNROLL (short w = 0; w < 2; ++w) {
                const uchar4 qv1 = as_type<uchar4>(q1w[w]);
                const uchar4 qv2 = as_type<uchar4>(q2w[w]);
                const uchar4 qvh = as_type<uchar4>((qhw[w] >> hsh) & 0x33333333u);

                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    const short    o  = 4*w + l;
                    const uint8_t  h  = qvh[l];
                    const uint8_t  v1 = qv1[l];
                    const uint8_t  v2 = qv2[l];

                    acc1[0] += yl[o+ 0] * (float) ((v1 & 0x0F) | ((h & 1) << 4));
                    acc1[1] += yl[o+8] * (float) ((v1 >>   4) | ((h & 2) << 3));
                    acc1[2] += yh[o+ 0] * (float) ((v2 & 0x0F) |  (h & 16));
                    acc1[3] += yh[o+8] * (float) ((v2 >>   4) | ((h & 32) >> 1));
                }
            }

            sumf[row] += dm[0] * (sc8[0] * acc1[0] +
                                  sc8[1] * acc1[1] +
                                  sc8[4] * acc1[2] +
                                  sc8[5] * acc1[3]) -
                         dm[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            hp  = (device const uint4 *) ((device const char *) hp + args.nb01);
        }

        y1 += NG * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_L16_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    // four lanes per block: sixteen bytes each, so qs and qh arrive as one uint4
    float yl[8], yh[8];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    // 8 threads per block-group; scale the group count with the SIMD width so iq stays
    // in {0,1} on wave64 (NG = 4 on wave32, 8 on wave64).
    const short NG  = FC_mul_mv_nw/16;
    const short tid = tiisg%16;
    const short ix  = tiisg/16;
    const short iq  = tid/8;
    const short ir  = tid%8;

    const short l0 = 4*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    // pre-shifting qh by this puts the four bits this lane wants at fixed positions
    // 0/1/4/5, so the masks below are constants and the selects become shifts
    const ushort hsh = 2*iq;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    // same header as q4_K: d, dmin and the 12 scales are the block's first 16 bytes, and 176
    // keeps every row 16-byte aligned, so one load covers what was two halves and three shorts
    const ushort shs = 16*iq;

    for (int i = ix; i < nb; i += NG) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const uint4  * hp = (device const uint4 *) &x[i];

        device const float * y2 = y1 + 128;
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short l = 0; l < 4; ++l) {
            yl[l+ 0] = y1[l+ 0]; sumy[0] += yl[l+ 0];
            yl[l+4] = y1[l+32]; sumy[1] += yl[l+4];
            yh[l+ 0] = y2[l+ 0]; sumy[2] += yh[l+ 0];
            yh[l+4] = y2[l+32]; sumy[3] += yh[l+4];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uint8_t * q2 = q1 + 64;

            const uint4  hdr = *hp;
            const half2  dm  = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            sc16[0] = s0 & kmask1;
            sc16[1] = s2 & kmask1;
            sc16[2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc16[3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);

            float4 acc1 = {0.f};
            // sixteen bytes per lane: one uint4 each where the 32-wide kernel needed two loads
            const uint q1w0 = *(device const uint *)(q1);
            const uint q2w0 = *(device const uint *)(q2);
            const uint qhw0 = *(device const uint *)(qh);

            FOR_UNROLL (short w = 0; w < 1; ++w) {
                const uchar4 qv1 = as_type<uchar4>(q1w0);
                const uchar4 qv2 = as_type<uchar4>(q2w0);
                const uchar4 qvh = as_type<uchar4>((qhw0 >> hsh) & 0x33333333u);

                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    const short    o  = 4*w + l;
                    const uint8_t  h  = qvh[l];
                    const uint8_t  v1 = qv1[l];
                    const uint8_t  v2 = qv2[l];

                    acc1[0] += yl[o+ 0] * (float) ((v1 & 0x0F) | ((h & 1) << 4));
                    acc1[1] += yl[o+4] * (float) ((v1 >>   4) | ((h & 2) << 3));
                    acc1[2] += yh[o+ 0] * (float) ((v2 & 0x0F) |  (h & 16));
                    acc1[3] += yh[o+4] * (float) ((v2 >>   4) | ((h & 32) >> 1));
                }
            }

            sumf[row] += dm[0] * (sc8[0] * acc1[0] +
                                  sc8[1] * acc1[1] +
                                  sc8[4] * acc1[2] +
                                  sc8[5] * acc1[3]) -
                         dm[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            hp  = (device const uint4 *) ((device const char *) hp + args.nb01);
        }

        y1 += NG * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

// 32 lanes per super-block (NG = 2 on wave64): keeps all 64 lanes active when ne00 == 512 (nb == 2)
template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_L32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    (void) shmem;
    const short NSG = FC_mul_mv_nsg;
    const int nb = args.ne00 / QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * nr0;
    if (first_row >= args.ne01) {
        return;
    }

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) first_row * args.nb01 + (i12 / FC_mul_mv_r2) * args.nb02 + (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t offset1 = (uint64_t) r1        * args.nb11 + (i12               ) * args.nb12 + (i13               ) * args.nb13;

    device const block_q5_K * x  = (device const block_q5_K *) (src0 + offset0);
    device const float      * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };
    float yl[4], yh[4];

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short NG  = FC_mul_mv_nw / 32;
    const short tid = tiisg % 32;
    const short ix  = tiisg / 32;
    const short iq  = tid / 16;
    const short ir  = tid % 16;

    const int l0       = 2 * (int) ir;
    const int q_offset = 32 * (int) iq + l0;
    const int y_offset = 64 * (int) iq + l0;
    const ushort hsh   = 2 * iq;
    const ushort shs   = 16 * iq;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    device const float * y1 = yy + (int) ix * QK_K + y_offset;

    uint64_t row_off[nr0];
    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        row_off[row] = (first_row + row < args.ne01) ? (uint64_t) row * args.nb01 : 0;
    }

    for (int i = ix; i < nb; i += NG) {
        device const float * y2 = y1 + 128;
        float4 sumy = { 0.f, 0.f, 0.f, 0.f };
        for (short l = 0; l < 2; ++l) {
            yl[l + 0] = y1[l + 0];  sumy[0] += yl[l + 0];
            yl[l + 2] = y1[l + 32]; sumy[1] += yl[l + 2];
            yh[l + 0] = y2[l + 0];  sumy[2] += yh[l + 0];
            yh[l + 2] = y2[l + 32]; sumy[3] += yh[l + 2];
        }

        for (short row = 0; row < nr0; ++row) {
            device const char * row_base = (device const char *) &x[i] + row_off[row];
            device const block_q5_K * xb = (device const block_q5_K *) row_base;
            device const uint8_t * q1 = xb->qs + q_offset;
            device const uint8_t * q2 = q1 + 64;
            device const uint8_t * qh = xb->qh + l0;

            const uint4 hdr = *(device const uint4 *) row_base;
            const half2 dm  = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            sc16[0] = s0 & kmask1;
            sc16[1] = s2 & kmask1;
            sc16[2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc16[3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);

            const ushort q1s = *(device const ushort *) q1;
            const ushort q2s = *(device const ushort *) q2;
            const ushort qhs = (*(device const ushort *) qh >> hsh) & 0x3333u;

            float4 acc1 = { 0.f };
            FOR_UNROLL (short l = 0; l < 2; ++l) {
                const uint8_t h  = (uint8_t) (qhs >> (8 * l));
                const uint8_t v1 = (uint8_t) (q1s >> (8 * l));
                const uint8_t v2 = (uint8_t) (q2s >> (8 * l));

                acc1[0] += yl[l + 0] * (float) ((v1 & 0x0F) | ((h & 1) << 4));
                acc1[1] += yl[l + 2] * (float) ((v1 >>   4) | ((h & 2) << 3));
                acc1[2] += yh[l + 0] * (float) ((v2 & 0x0F) |  (h & 16));
                acc1[3] += yh[l + 2] * (float) ((v2 >>   4) | ((h & 32) >> 1));
            }

            sumf[row] += dm[0] * (sc8[0] * acc1[0] +
                                  sc8[1] * acc1[1] +
                                  sc8[4] * acc1[2] +
                                  sc8[5] * acc1[3]) -
                         dm[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        }

        y1 += NG * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;
    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q5_K_f32_w64")]]
kernel void kernel_mul_mv_q5_K_f32_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_r8_w64")]]
kernel void kernel_mul_mv_q5_K_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_r4_w64")]]
kernel void kernel_mul_mv_q5_K_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// entry points for the register sweep: rows per lane from one to eight

[[host_name("kernel_mul_mv_q4_0_f32_r1_w64")]]
kernel void kernel_mul_mv_q4_0_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_r2_w64")]]
kernel void kernel_mul_mv_q4_0_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_r4_w64")]]
kernel void kernel_mul_mv_q4_0_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_r1_w64")]]
kernel void kernel_mul_mv_q4_1_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_1, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_r2_w64")]]
kernel void kernel_mul_mv_q4_1_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_1, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_r4_w64")]]
kernel void kernel_mul_mv_q4_1_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_1, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_r1_w64")]]
kernel void kernel_mul_mv_q5_0_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_r2_w64")]]
kernel void kernel_mul_mv_q5_0_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_r4_w64")]]
kernel void kernel_mul_mv_q5_0_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_r1_w64")]]
kernel void kernel_mul_mv_q5_1_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_1, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_r2_w64")]]
kernel void kernel_mul_mv_q5_1_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_1, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_r4_w64")]]
kernel void kernel_mul_mv_q5_1_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_1, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_r1_w64")]]
kernel void kernel_mul_mv_q8_0_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q8_0_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_r2_w64")]]
kernel void kernel_mul_mv_q8_0_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q8_0_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q1_0_f32_r1_w64")]]
kernel void kernel_mul_mv_q1_0_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q1_0_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q1_0_f32_r2_w64")]]
kernel void kernel_mul_mv_q1_0_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q1_0_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q1_0_f32_r4_w64")]]
kernel void kernel_mul_mv_q1_0_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q1_0_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q1_0_f32_r8_w64")]]
kernel void kernel_mul_mv_q1_0_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q1_0_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_0_f32_r1_w64")]]
kernel void kernel_mul_mv_q2_0_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_0_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_0_f32_r2_w64")]]
kernel void kernel_mul_mv_q2_0_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_0_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_0_f32_r4_w64")]]
kernel void kernel_mul_mv_q2_0_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_0_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_0_f32_r8_w64")]]
kernel void kernel_mul_mv_q2_0_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_0_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_r1_w64")]]
kernel void kernel_mul_mv_q2_K_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_r2_w64")]]
kernel void kernel_mul_mv_q2_K_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_r4_w64")]]
kernel void kernel_mul_mv_q2_K_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q3_K_f32_r1_w64")]]
kernel void kernel_mul_mv_q3_K_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q3_K_f32_r2_w64")]]
kernel void kernel_mul_mv_q3_K_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q3_K_f32_r4_w64")]]
kernel void kernel_mul_mv_q3_K_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q3_K_f32_r8_w64")]]
kernel void kernel_mul_mv_q3_K_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_r1_w64")]]
kernel void kernel_mul_mv_q4_K_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_r2_w64")]]
kernel void kernel_mul_mv_q4_K_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_r4_w64")]]
kernel void kernel_mul_mv_q4_K_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_r8_w64")]]
kernel void kernel_mul_mv_q4_K_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_r1_w64")]]
kernel void kernel_mul_mv_q5_K_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_r2_w64")]]
kernel void kernel_mul_mv_q5_K_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_r1_w64")]]
kernel void kernel_mul_mv_q6_K_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_r2_w64")]]
kernel void kernel_mul_mv_q6_K_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_r8_w64")]]
kernel void kernel_mul_mv_q6_K_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_r1_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_r2_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_r4_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_r8_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq1_s_f32_r1_w64")]]
kernel void kernel_mul_mv_iq1_s_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq1_s_f32_r2_w64")]]
kernel void kernel_mul_mv_iq1_s_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq1_s_f32_r4_w64")]]
kernel void kernel_mul_mv_iq1_s_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq1_s_f32_r8_w64")]]
kernel void kernel_mul_mv_iq1_s_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq1_m_f32_r1_w64")]]
kernel void kernel_mul_mv_iq1_m_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq1_m_f32_r2_w64")]]
kernel void kernel_mul_mv_iq1_m_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq1_m_f32_r4_w64")]]
kernel void kernel_mul_mv_iq1_m_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq1_m_f32_r8_w64")]]
kernel void kernel_mul_mv_iq1_m_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_xxs_f32_r1_w64")]]
kernel void kernel_mul_mv_iq2_xxs_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xxs_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_xxs_f32_r2_w64")]]
kernel void kernel_mul_mv_iq2_xxs_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xxs_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_xxs_f32_r4_w64")]]
kernel void kernel_mul_mv_iq2_xxs_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xxs_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_xxs_f32_r8_w64")]]
kernel void kernel_mul_mv_iq2_xxs_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xxs_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_xs_f32_r1_w64")]]
kernel void kernel_mul_mv_iq2_xs_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_xs_f32_r2_w64")]]
kernel void kernel_mul_mv_iq2_xs_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_xs_f32_r4_w64")]]
kernel void kernel_mul_mv_iq2_xs_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_xs_f32_r8_w64")]]
kernel void kernel_mul_mv_iq2_xs_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_s_f32_r1_w64")]]
kernel void kernel_mul_mv_iq2_s_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_s_f32_r2_w64")]]
kernel void kernel_mul_mv_iq2_s_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_s_f32_r4_w64")]]
kernel void kernel_mul_mv_iq2_s_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq2_s_f32_r8_w64")]]
kernel void kernel_mul_mv_iq2_s_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq3_xxs_f32_r1_w64")]]
kernel void kernel_mul_mv_iq3_xxs_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq3_xxs_f32_r2_w64")]]
kernel void kernel_mul_mv_iq3_xxs_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq3_xxs_f32_r4_w64")]]
kernel void kernel_mul_mv_iq3_xxs_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq3_s_f32_r1_w64")]]
kernel void kernel_mul_mv_iq3_s_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq3_s_f32_r2_w64")]]
kernel void kernel_mul_mv_iq3_s_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq3_s_f32_r4_w64")]]
kernel void kernel_mul_mv_iq3_s_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq3_s_f32_r8_w64")]]
kernel void kernel_mul_mv_iq3_s_f32_r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_r1_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_r2_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_r4_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_xs_f32_r1_w64")]]
kernel void kernel_mul_mv_iq4_xs_f32_r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_xs_f32_r2_w64")]]
kernel void kernel_mul_mv_iq4_xs_f32_r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_xs_f32_r4_w64")]]
kernel void kernel_mul_mv_iq4_xs_f32_r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// cross sweep entry points for the 32-block family: lanes x rows per lane

[[host_name("kernel_mul_mv_q4_0_f32_L1r1_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L1r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q4_0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L1r2_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L1r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q4_0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L1r4_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L1r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q4_0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L1r8_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L1r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q4_0, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L2r1_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L2r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q4_0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L2r2_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L2r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q4_0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L2r4_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L2r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q4_0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L2r8_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L2r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q4_0, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L4r1_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L4r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L4r2_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L4r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L4r4_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L4r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L4r8_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L4r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_0, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L8r1_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q4_0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L8r2_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q4_0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L8r4_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q4_0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_0_f32_L8r8_w64")]]
kernel void kernel_mul_mv_q4_0_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q4_0, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L1r1_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L1r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q4_1, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L1r2_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L1r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q4_1, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L1r4_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L1r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q4_1, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L1r8_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L1r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q4_1, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L2r1_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L2r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q4_1, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L2r2_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L2r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q4_1, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L2r4_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L2r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q4_1, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L2r8_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L2r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q4_1, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L4r1_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L4r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_1, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L4r2_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L4r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_1, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L4r4_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L4r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_1, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L4r8_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L4r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q4_1, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L8r1_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q4_1, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L8r2_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q4_1, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L8r4_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q4_1, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_1_f32_L8r8_w64")]]
kernel void kernel_mul_mv_q4_1_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q4_1, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L1r1_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L1r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q5_0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L1r2_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L1r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q5_0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L1r4_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L1r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q5_0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L1r8_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L1r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q5_0, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L2r1_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L2r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q5_0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L2r2_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L2r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q5_0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L2r4_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L2r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q5_0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L2r8_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L2r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q5_0, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L4r1_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L4r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L4r2_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L4r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L4r4_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L4r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L4r8_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L4r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_0, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L8r1_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q5_0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L8r2_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q5_0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L8r4_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q5_0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_0_f32_L8r8_w64")]]
kernel void kernel_mul_mv_q5_0_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q5_0, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L1r1_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L1r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q5_1, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L1r2_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L1r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q5_1, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L1r4_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L1r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q5_1, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L1r8_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L1r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_impl<block_q5_1, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L2r1_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L2r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q5_1, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L2r2_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L2r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q5_1, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L2r4_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L2r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q5_1, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L2r8_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L2r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_h_impl<block_q5_1, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L4r1_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L4r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_1, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L4r2_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L4r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_1, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L4r4_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L4r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_1, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L4r8_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L4r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_q_impl<block_q5_1, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L8r1_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q5_1, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L8r2_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q5_1, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L8r4_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q5_1, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_1_f32_L8r8_w64")]]
kernel void kernel_mul_mv_q5_1_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    mul_vec_q_n_f32_w64_o_impl<block_q5_1, 8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L2r1_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L2r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_L2_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L2r2_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L2r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_L2_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L2r4_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L2r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_L2_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L2r8_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L2r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_L2_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L4r1_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L4r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L4r2_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L4r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L4r4_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L4r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L4r8_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L4r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L8r1_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_L8_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L8r2_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_L8_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L8r4_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_L8_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_mxfp4_f32_L8r8_w64")]]
kernel void kernel_mul_mv_mxfp4_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_L8_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_L4r1_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_L4r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_L4r2_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_L4r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_L4r4_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_L4r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_L4r8_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_L4r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_L8r1_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_L8_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_L8r2_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_L8_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_L8r4_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_L8_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_iq4_nl_f32_L8r8_w64")]]
kernel void kernel_mul_mv_iq4_nl_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_L8_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L8r1_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_L8_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L8r2_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_L8_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L8r4_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_L8_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L8r8_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_L8_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L16r1_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L16r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L16r2_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L16r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L16r4_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L16r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L16r8_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L16r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L32r1_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L32r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_L32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L32r2_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L32r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_L32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L32r4_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L32r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_L32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q6_K_f32_L32r8_w64")]]
kernel void kernel_mul_mv_q6_K_f32_L32r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_L32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L4r1_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L4r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_L4_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L4r2_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L4r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_L4_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L4r4_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L4r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_L4_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L4r8_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L4r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_L4_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L8r1_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L8r2_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L8r4_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L8r8_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L16r1_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L16r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_L16_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L16r2_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L16r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_L16_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L16r4_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L16r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_L16_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q2_K_f32_L16r8_w64")]]
kernel void kernel_mul_mv_q2_K_f32_L16r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_K_f32_L16_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L4r1_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L4r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_L4_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L4r2_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L4r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_L4_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L4r4_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L4r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_L4_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L4r8_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L4r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_L4_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L8r1_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L8r2_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L8r4_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L8r8_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L16r1_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L16r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_L16_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L16r2_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L16r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_L16_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L16r4_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L16r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_L16_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q4_K_f32_L16r8_w64")]]
kernel void kernel_mul_mv_q4_K_f32_L16r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q4_K_f32_L16_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L4r1_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L4r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L4r2_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L4r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L4r4_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L4r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L4r8_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L4r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L8r1_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_L8_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L8r2_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_L8_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L8r4_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_L8_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L8r8_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_L8_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L16r1_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L16r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_L16_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L16r2_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L16r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_L16_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L16r4_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L16r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_L16_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q8_0_f32_L16r8_w64")]]
kernel void kernel_mul_mv_q8_0_f32_L16r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_L16_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L4r1_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L4r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L4r2_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L4r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L4r4_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L4r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L4r8_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L4r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L8r1_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L8r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_L8_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L8r2_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L8r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_L8_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L8r4_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L8r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_L8_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L8r8_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L8r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_L8_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L16r1_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L16r1_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_L16_w64_impl<1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L16r2_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L16r2_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_L16_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L16r4_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L16r4_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_L16_w64_impl<4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32_L16r8_w64")]]
kernel void kernel_mul_mv_q5_K_f32_L16r8_w64(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0, device const char * src1, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q5_K_f32_L16_w64_impl<8, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

//
// expert matrix-vector multiplication
//
// Same wrapper as the one in mul_mv.metal, instantiated over the 64-lane implementations. The
// wrapper only resolves the expert and rebuilds the arguments, so keeping a copy here is what
// lets the expert path pick up the lane decompositions the sweep settled on.

typedef void (kernel_mul_mv_w64_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_w64_disp_t disp_fn>
void mmv_w64_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_w64_fn<kernel_mul_mv_q8_0_f32_w64_impl<N_R0_Q8_0>>) mul_mv_w64_disp_fn_t;

template<mul_mv_w64_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id_w64(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const uint32_t * bmap,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    int iid1;
    int idx;
    int32_t i02;

    if (FC_mul_mv_id_bmap) {
        const uint bi = tgpig.y;
        tgpig.y = 0;
        tgpig.z = 0;

        const uint32_t n_blks = bmap[0];
        if (bi >= n_blks) {
            return;
        }
        const uint32_t tag     = bmap[4 + 2 * bi + 0];
        const uint32_t r_start = bmap[4 + 2 * bi + 1];
        device const int32_t * sorted = (device const int32_t *) ids;

        if ((tag & 0x80000000u) != 0u) {
            if (tgpig.x != 0) {
                return;
            }
            const short  nr  = (short) ((tag >> 16) & 0x7FFFu);
            const ushort nth = ntg.x * ntg.y * ntg.z;
            for (short c = 0; c < nr; ++c) {
                const int f      = sorted[r_start + c];
                const int idx_c  = f % args.nei0;
                const int iid1_c = f / args.nei0;
                device float * dst_f32 = (device float *) (dst + ((int64_t) idx_c * args.ne0 + (int64_t) iid1_c * args.ne1 * args.ne0) * sizeof(float));
                for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
                    dst_f32[i0] = 0.0f;
                }
            }
            return;
        }

        const int f = sorted[r_start];
        iid1 = f / args.nei0;
        idx  = f % args.nei0;
        i02  = (int32_t) (tag & 0xFFFFu);
    } else {
        iid1 = tgpig.z/args.nei0;
        idx  = tgpig.z%args.nei0;

        tgpig.z = 0;

        i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

        if (FC_mul_mv_id_skip && i02 < 0) {
            return;
        }
    }

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    if (i02 == -1) {
        if (tgpig.x != 0 || tgpig.y != 0) {
            return;
        }
        device float * dst_f32 = (device float *) dst_cur;
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}

typedef decltype(kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q8_0_f32_w64_impl<N_R0_Q8_0>>>) kernel_mul_mv_id_w64_t;

template [[host_name("kernel_mul_mv_id_q4_0_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<mul_vec_q_n_f32_w64_o_impl<block_q4_0, 4>>>;
template [[host_name("kernel_mul_mv_id_q4_1_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<mul_vec_q_n_f32_w64_q_impl<block_q4_1, 4>>>;
template [[host_name("kernel_mul_mv_id_q5_0_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<mul_vec_q_n_f32_w64_q_impl<block_q5_0, N_R0_Q5_0>>>;
template [[host_name("kernel_mul_mv_id_q5_1_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<mul_vec_q_n_f32_w64_q_impl<block_q5_1, N_R0_Q5_1>>>;
template [[host_name("kernel_mul_mv_id_q8_0_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q8_0_f32_w64_impl<4>>>;
template [[host_name("kernel_mul_mv_id_q8_0_f32_L8_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q8_0_f32_L8_w64_impl<4>>>;
template [[host_name("kernel_mul_mv_id_q8_0_f32_L16_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q8_0_f32_L16_w64_impl<4>>>;
template [[host_name("kernel_mul_mv_id_mxfp4_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_mxfp4_f32_w64_impl<N_R0_MXFP4>>>;
template [[host_name("kernel_mul_mv_id_nvfp4_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_nvfp4_f32_w64_impl<4>>>;
template [[host_name("kernel_mul_mv_id_q2_K_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q2_K_f32_w64_impl<8>>>;
template [[host_name("kernel_mul_mv_id_q3_K_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q3_K_f32_w64_impl<8>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q4_K_f32_L16_w64_impl<4>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q5_K_f32_L16_w64_impl<2>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32_L32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q5_K_f32_L32_w64_impl<4>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32_L32r8_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q5_K_f32_L32_w64_impl<8>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q6_K_f32_w64_impl<4>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_iq1_s_f32_w64_impl<N_R0_IQ1_S>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32_r8_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_iq1_s_f32_w64_impl<8>>>;
template [[host_name("kernel_mul_mv_id_iq1_m_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_iq1_m_f32_w64_impl<N_R0_IQ1_M>>>;
template [[host_name("kernel_mul_mv_id_iq2_s_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_iq2_s_f32_w64_impl<N_R0_IQ2_S>>>;
template [[host_name("kernel_mul_mv_id_iq2_xs_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_iq2_xs_f32_w64_impl<N_R0_IQ2_XS>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_iq2_xxs_f32_w64_impl<N_R0_IQ2_XXS>>>;
template [[host_name("kernel_mul_mv_id_iq3_s_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_iq3_s_f32_w64_impl<N_R0_IQ3_S>>>;
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_iq3_xxs_f32_w64_impl<N_R0_IQ3_XXS>>>;
template [[host_name("kernel_mul_mv_id_iq4_nl_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_iq4_nl_f32_w64_impl<4>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_iq4_xs_f32_w64_impl<N_R0_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_q1_0_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q1_0_f32_w64_impl<N_R0_Q1_0>>>;
template [[host_name("kernel_mul_mv_id_q2_0_f32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q2_0_f32_w64_impl<N_R0_Q2_0>>>;

// Coalesced wave64 mat-vec for F32/F16/BF16 (ne00 % 4 == 0, 1 vec4 per lane = 256 elements per wave iter)
template<typename T0, short NR0, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_t_f32_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    using T04 = typename value_type_4<T0>::type;

    const short NSG = FC_mul_mv_nsg;
    const int r0 = (int) tgpig.x * NR0;
    if (r0 >= args.ne01) {
        return;
    }
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t offset1 = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    device const float4 * y4 = (device const float4 *) (src1 + offset1);

    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = min(r0 + (int) row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) rr * args.nb01 + (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
        ax4[row] = (device const T04 *) (src0 + offset0);
    }

    const int n4     = args.ne00 / 4;
    const int stride = NSG * 64;
    float sumf[NR0]  = { 0.f };

    int i = sgitg * 64 + tiisg;
    for (; i + 3 * stride < n4; i += 4 * stride) {
        const float4 y0 = y4[i + 0 * stride];
        const float4 y1 = y4[i + 1 * stride];
        const float4 y2 = y4[i + 2 * stride];
        const float4 y3 = y4[i + 3 * stride];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const T04 x0 = ax4[row][i + 0 * stride];
            const T04 x1 = ax4[row][i + 1 * stride];
            const T04 x2 = ax4[row][i + 2 * stride];
            const T04 x3 = ax4[row][i + 3 * stride];
            sumf[row] += dot(float4(x0), y0) + dot(float4(x1), y1) + dot(float4(x2), y2) + dot(float4(x3), y3);
        }
    }
    for (; i < n4; i += stride) {
        const float4 yv = y4[i];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[row] += dot(float4(ax4[row][i]), yv);
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;
    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

// Sub-wave mat-vec for short K (ne00 % 4 == 0): LANES lanes cooperate per row (no LDS, no barrier)
template<typename T0, short LANES, typename args_t>
void kernel_mul_mv_t_f32_sw_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    using T04 = typename value_type_4<T0>::type;
    constexpr short NR0 = 64 / LANES;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const int   row  = (int) tgpig.x * NR0 + (int) grp;
    const int   r1   = tgpig.y;
    const int   im   = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const int n4 = args.ne00 / 4;
    float sum = 0.0f;
    if (row < args.ne01) {
        const uint64_t offset0 = (uint64_t) row * args.nb01 + (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
        const uint64_t offset1 = (uint64_t) r1  * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
        device const T04    * x4 = (device const T04    *) (src0 + offset0);
        device const float4 * y4 = (device const float4 *) (src1 + offset1);
        for (int i = lane; i < n4; i += LANES) {
            sum += dot(float4(x4[i]), y4[i]);
        }
    }

    if (LANES >= 32) { sum += simd_shuffle_xor(sum, 16); }
    if (LANES >= 16) { sum += simd_shuffle_xor(sum, 8); }
    sum += simd_shuffle_xor(sum, 4);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 1);

    if (lane == 0 && row < args.ne01) {
        device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;
        dst_f32[row] = sum;
    }
}

template<typename T0, short LANES>
void mmv_sw_w64_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    (void) shmem;
    (void) tiitg;
    (void) sgitg;
    kernel_mul_mv_t_f32_sw_w64_impl<T0, LANES, ggml_metal_kargs_mul_mv>(args, src0, src1, dst, tgpig, tiisg);
}

#define DECL_MV_T_F32_W64(TNAME, T0) \
[[host_name("kernel_mul_mv_" #TNAME "_f32_r1_w64")]] \
kernel void kernel_mul_mv_##TNAME##_f32_r1_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, device const char * src1, device char * dst, \
        threadgroup char * shmem [[threadgroup(0)]], \
        uint3 tgpig[[threadgroup_position_in_grid]], ushort tiisg[[thread_index_in_simdgroup]], ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_t_f32_w64_impl<T0, 1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
} \
[[host_name("kernel_mul_mv_" #TNAME "_f32_r2_w64")]] \
kernel void kernel_mul_mv_##TNAME##_f32_r2_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, device const char * src1, device char * dst, \
        threadgroup char * shmem [[threadgroup(0)]], \
        uint3 tgpig[[threadgroup_position_in_grid]], ushort tiisg[[thread_index_in_simdgroup]], ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_t_f32_w64_impl<T0, 2, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
} \
[[host_name("kernel_mul_mv_" #TNAME "_f32_r4_w64")]] \
kernel void kernel_mul_mv_##TNAME##_f32_r4_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, device const char * src1, device char * dst, \
        threadgroup char * shmem [[threadgroup(0)]], \
        uint3 tgpig[[threadgroup_position_in_grid]], ushort tiisg[[thread_index_in_simdgroup]], ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_t_f32_w64_impl<T0, 4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); \
} \
[[host_name("kernel_mul_mv_" #TNAME "_f32_sw16_w64")]] \
kernel void kernel_mul_mv_##TNAME##_f32_sw16_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, device const char * src1, device char * dst, \
        uint3 tgpig[[threadgroup_position_in_grid]], ushort tiisg[[thread_index_in_simdgroup]]) { \
    kernel_mul_mv_t_f32_sw_w64_impl<T0, 16, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, tgpig, tiisg); \
} \
[[host_name("kernel_mul_mv_" #TNAME "_f32_sw32_w64")]] \
kernel void kernel_mul_mv_##TNAME##_f32_sw32_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, device const char * src1, device char * dst, \
        uint3 tgpig[[threadgroup_position_in_grid]], ushort tiisg[[thread_index_in_simdgroup]]) { \
    kernel_mul_mv_t_f32_sw_w64_impl<T0, 32, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, tgpig, tiisg); \
}

DECL_MV_T_F32_W64(f32, float)
DECL_MV_T_F32_W64(f16, half)
#if defined(GGML_METAL_HAS_BF16)
DECL_MV_T_F32_W64(bf16, bfloat)
#endif
DECL_MV_T_F32_W64(bf16e, bf16e)

#define DECL_MV_ID_T_F32_W64(TNAME, T0) \
template [[host_name("kernel_mul_mv_id_" #TNAME "_f32_w64")]]      kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_t_f32_w64_impl<T0, 2>>>; \
template [[host_name("kernel_mul_mv_id_" #TNAME "_f32_sw16_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_sw_w64_fn<T0, 16>>; \
template [[host_name("kernel_mul_mv_id_" #TNAME "_f32_sw32_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_sw_w64_fn<T0, 32>>;

DECL_MV_ID_T_F32_W64(f32, float)
DECL_MV_ID_T_F32_W64(f16, half)
#if defined(GGML_METAL_HAS_BF16)
DECL_MV_ID_T_F32_W64(bf16, bfloat)
#endif
DECL_MV_ID_T_F32_W64(bf16e, bf16e)

// Multi-projection wave64 mat-vec: 2..4 projections sharing src1 in one grid
[[host_name("kernel_mul_mv_multi_q8_0_f32_w64")]]
kernel void kernel_mul_mv_multi_q8_0_f32_w64(
        constant ggml_metal_kargs_mul_mv_multi & args,
        device const char * w0,
        device const char * w1,
        device const char * w2,
        device const char * w3,
        device const char * src,
        device       char * d0,
        device       char * d1,
        device       char * d2,
        device       char * d3,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    uint3 local = tgpig;
    if (local.x < args.nwg[0]) {
        kernel_mul_mv_q8_0_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args.m[0], w0, src, d0, nullptr, local, tiisg, sgitg);
    } else if (local.x < args.nwg[1]) {
        local.x -= args.nwg[0];
        kernel_mul_mv_q8_0_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args.m[1], w1, src, d1, nullptr, local, tiisg, sgitg);
    } else if (args.n_ops > 2 && local.x < args.nwg[2]) {
        local.x -= args.nwg[1];
        kernel_mul_mv_q8_0_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args.m[2], w2, src, d2, nullptr, local, tiisg, sgitg);
    } else if (args.n_ops > 3) {
        local.x -= args.nwg[2];
        kernel_mul_mv_q8_0_f32_w64_impl<2, constant ggml_metal_kargs_mul_mv &>(args.m[3], w3, src, d3, nullptr, local, tiisg, sgitg);
    }
}

#define DECL_MV_MULTI_T_W64(TNAME, T0) \
[[host_name("kernel_mul_mv_multi_" #TNAME "_f32_w64")]] \
kernel void kernel_mul_mv_multi_##TNAME##_f32_w64( \
        constant ggml_metal_kargs_mul_mv_multi & args, \
        device const char * w0, device const char * w1, device const char * w2, device const char * w3, \
        device const char * src, \
        device       char * d0, device       char * d1, device       char * d2, device       char * d3, \
        uint3  tgpig[[threadgroup_position_in_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], \
        ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    uint3 local = tgpig; \
    if (local.x < args.nwg[0]) { \
        kernel_mul_mv_t_f32_w64_impl<T0, 2, constant ggml_metal_kargs_mul_mv &>(args.m[0], w0, src, d0, nullptr, local, tiisg, sgitg); \
    } else if (local.x < args.nwg[1]) { \
        local.x -= args.nwg[0]; \
        kernel_mul_mv_t_f32_w64_impl<T0, 2, constant ggml_metal_kargs_mul_mv &>(args.m[1], w1, src, d1, nullptr, local, tiisg, sgitg); \
    } else if (args.n_ops > 2 && local.x < args.nwg[2]) { \
        local.x -= args.nwg[1]; \
        kernel_mul_mv_t_f32_w64_impl<T0, 2, constant ggml_metal_kargs_mul_mv &>(args.m[2], w2, src, d2, nullptr, local, tiisg, sgitg); \
    } else if (args.n_ops > 3) { \
        local.x -= args.nwg[2]; \
        kernel_mul_mv_t_f32_w64_impl<T0, 2, constant ggml_metal_kargs_mul_mv &>(args.m[3], w3, src, d3, nullptr, local, tiisg, sgitg); \
    } \
}

DECL_MV_MULTI_T_W64(f32, float)
DECL_MV_MULTI_T_W64(f16, half)
#if defined(GGML_METAL_HAS_BF16)
DECL_MV_MULTI_T_W64(bf16, bfloat)
#endif
DECL_MV_MULTI_T_W64(bf16e, bf16e)

// Sub-wave reduction across LANES lanes (16 or full wave64).
template<short LANES>
inline float w64_reduce_subwave(float s) {
    if (LANES == 64) {
        return simd_sum(s);
    }
    if (LANES >= 32) { s += simd_shuffle_xor(s, 16); }
    if (LANES >= 16) { s += simd_shuffle_xor(s, 8); }
    if (LANES >=  8) { s += simd_shuffle_xor(s, 4); }
    s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 1);
    return s;
}

// Fast wave64 Q4_K M=1 mat-vec (16 lanes/superblock, float4 y loads, register bitwise scales, uchar4 unpack).
// LANES=16 (sw16/sw16r8) gives 100% lane util for ne00=256/512; LANES=64 (fw16r*) splits K across 4 blocks/iter and reuses y across RPS rows.
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_q4_K_f32_sw_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    (void) shmem;
    (void) sgitg;

    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const int nb = args.ne00 / QK_K;

    const int first_row = (int) tgpig.x * NR0;
    if (first_row >= args.ne01) {
        return;
    }
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short iq   = sl / 8;
    const short ir   = sl % 8;
    const ushort shs = 16 * iq;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const block_q4_K * ax[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int rr = min(first_row + (int) rp * SUBS + (int) grp, args.ne01 - 1);
        ax[rp] = (device const block_q4_K *) (src0 + (uint64_t) rr * args.nb01 + off0_b);
    }

    device const float4 * y4 = (device const float4 *) (src1 + off1) + (int) ix * (QK_K / 4) + 16 * (int) iq + (int) ir;

    float sumf[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        sumf[rp] = 0.0f;
    }

    const int q_off = 32 * (int) iq + 4 * (int) ir;

    #pragma clang loop unroll(disable)
    for (int ib = ix; ib < nb; ib += NG) {
        const float4 y0 = y4[ 0];
        const float4 y1 = y4[ 8];
        const float4 y2 = y4[32];
        const float4 y3 = y4[40];

        const float sy0 = (y0.x + y0.y) + (y0.z + y0.w);
        const float sy1 = (y1.x + y1.y) + (y1.z + y1.w);
        const float sy2 = (y2.x + y2.y) + (y2.z + y2.w);
        const float sy3 = (y3.x + y3.y) + (y3.z + y3.w);

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            device const block_q4_K * xb = &ax[rp][ib];
            const uint4 hdr = *(device const uint4 *) xb;
            const half2 dm  = as_type<half2>(hdr.x);
            const float dm0 = (float) dm.x;
            const float dm1 = (float) dm.y;

            const uint s0 = hdr.y >> shs;
            const uint s2 = hdr.z >> shs;
            const uint s4 = hdr.w >> shs;

            const uint sc_lo = s0 & 0x3f3fu;
            const uint mn_lo = s2 & 0x3f3fu;
            const uint sc_hi = (s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2);
            const uint mn_hi = ((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2);

            device const uint8_t * q1 = xb->qs + q_off;
            const uint q1_u = *(device const uint *) (q1);
            const uint q2_u = *(device const uint *) (q1 + 64);

            const uchar4 u1a = as_type<uchar4>( q1_u       & 0x0f0f0f0fu);
            const uchar4 u1b = as_type<uchar4>((q1_u >> 4) & 0x0f0f0f0fu);
            const uchar4 u2a = as_type<uchar4>( q2_u       & 0x0f0f0f0fu);
            const uchar4 u2b = as_type<uchar4>((q2_u >> 4) & 0x0f0f0f0fu);

            sumf[rp] += dm0 * (dot(float4(u1a), y0) * (float) (sc_lo & 0xffu) +
                               dot(float4(u1b), y1) * (float) (sc_lo >> 8)    +
                               dot(float4(u2a), y2) * (float) (sc_hi & 0xffu) +
                               dot(float4(u2b), y3) * (float) (sc_hi >> 8))
                      - dm1 * (sy0 * (float) (mn_lo & 0xffu) +
                               sy1 * (float) (mn_lo >> 8)    +
                               sy2 * (float) (mn_hi & 0xffu) +
                               sy3 * (float) (mn_hi >> 8));
        }

        y4 += NG * (QK_K / 4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
        const int row = first_row + (int) rp * SUBS + (int) grp;
        if (lane == 0 && row < args.ne01) {
            dst_f32[row] = tot;
        }
    }
}

#define DECL_MV_Q4K_SW_W64(SFX, LANES, RPS) \
[[host_name("kernel_mul_mv_q4_K_f32_" #SFX "_w64")]] \
kernel void kernel_mul_mv_q4_K_f32_##SFX##_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, device const char * src1, device char * dst, \
        uint3 tgpig[[threadgroup_position_in_grid]], ushort tiisg[[thread_index_in_simdgroup]], ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q4_K_f32_sw_w64_impl<LANES, RPS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg); \
}

DECL_MV_Q4K_SW_W64(sw16,   16, 1)
DECL_MV_Q4K_SW_W64(sw16r8, 16, 2)
DECL_MV_Q4K_SW_W64(fw16r1, 64, 1)
DECL_MV_Q4K_SW_W64(fw16r2, 64, 2)
DECL_MV_Q4K_SW_W64(fw16r4, 64, 4)
DECL_MV_Q4K_SW_W64(fw16r8, 64, 8)

template [[host_name("kernel_mul_mv_id_q4_K_f32_sw16_w64")]]   kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q4_K_f32_sw_w64_impl<16, 1>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32_sw16r8_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q4_K_f32_sw_w64_impl<16, 2>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32_fw16r4_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q4_K_f32_sw_w64_impl<64, 4>>>;

// Fast wave64 Q5_K M=1 mat-vec (16 lanes/superblock, float4 y loads, register bitwise scales, uchar4 unpack).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_q5_K_f32_sw_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    (void) shmem;
    (void) sgitg;

    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const int nb = args.ne00 / QK_K;

    const int first_row = (int) tgpig.x * NR0;
    if (first_row >= args.ne01) {
        return;
    }
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short iq   = sl / 8;
    const short ir   = sl % 8;
    const ushort shs = 16 * iq;
    const ushort hsh = 2 * iq;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const block_q5_K * ax[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int rr = min(first_row + (int) rp * SUBS + (int) grp, args.ne01 - 1);
        ax[rp] = (device const block_q5_K *) (src0 + (uint64_t) rr * args.nb01 + off0_b);
    }

    device const float4 * y4 = (device const float4 *) (src1 + off1) + (int) ix * (QK_K / 4) + 16 * (int) iq + (int) ir;

    float sumf[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        sumf[rp] = 0.0f;
    }

    const int q_off  = 32 * (int) iq + 4 * (int) ir;
    const int qh_off = 4 * (int) ir;

    #pragma clang loop unroll(disable)
    for (int ib = ix; ib < nb; ib += NG) {
        const float4 y0 = y4[ 0];
        const float4 y1 = y4[ 8];
        const float4 y2 = y4[32];
        const float4 y3 = y4[40];

        const float sy0 = (y0.x + y0.y) + (y0.z + y0.w);
        const float sy1 = (y1.x + y1.y) + (y1.z + y1.w);
        const float sy2 = (y2.x + y2.y) + (y2.z + y2.w);
        const float sy3 = (y3.x + y3.y) + (y3.z + y3.w);

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            device const block_q5_K * xb = &ax[rp][ib];
            const uint4 hdr = *(device const uint4 *) xb;
            const half2 dm  = as_type<half2>(hdr.x);
            const float dm0 = (float) dm.x;
            const float dm1 = (float) dm.y;

            const uint s0 = hdr.y >> shs;
            const uint s2 = hdr.z >> shs;
            const uint s4 = hdr.w >> shs;

            const uint sc_lo = s0 & 0x3f3fu;
            const uint mn_lo = s2 & 0x3f3fu;
            const uint sc_hi = (s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2);
            const uint mn_hi = ((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2);

            device const uint8_t * q1 = xb->qs + q_off;
            const uint q1_u = *(device const uint *) (q1);
            const uint q2_u = *(device const uint *) (q1 + 64);
            const uint hw   = *(device const uint *) (xb->qh + qh_off) >> hsh;

            const uchar4 u1a = as_type<uchar4>(( q1_u       & 0x0f0f0f0fu) | ((hw << 4) & 0x10101010u));
            const uchar4 u1b = as_type<uchar4>(((q1_u >> 4) & 0x0f0f0f0fu) | ((hw << 3) & 0x10101010u));
            const uchar4 u2a = as_type<uchar4>(( q2_u       & 0x0f0f0f0fu) | ( hw       & 0x10101010u));
            const uchar4 u2b = as_type<uchar4>(((q2_u >> 4) & 0x0f0f0f0fu) | ((hw >> 1) & 0x10101010u));

            sumf[rp] += dm0 * (dot(float4(u1a), y0) * (float) (sc_lo & 0xffu) +
                               dot(float4(u1b), y1) * (float) (sc_lo >> 8)    +
                               dot(float4(u2a), y2) * (float) (sc_hi & 0xffu) +
                               dot(float4(u2b), y3) * (float) (sc_hi >> 8))
                      - dm1 * (sy0 * (float) (mn_lo & 0xffu) +
                               sy1 * (float) (mn_lo >> 8)    +
                               sy2 * (float) (mn_hi & 0xffu) +
                               sy3 * (float) (mn_hi >> 8));
        }

        y4 += NG * (QK_K / 4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
        const int row = first_row + (int) rp * SUBS + (int) grp;
        if (lane == 0 && row < args.ne01) {
            dst_f32[row] = tot;
        }
    }
}

#define DECL_MV_Q5K_SW_W64(SFX, LANES, RPS) \
[[host_name("kernel_mul_mv_q5_K_f32_" #SFX "_w64")]] \
kernel void kernel_mul_mv_q5_K_f32_##SFX##_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, device const char * src1, device char * dst, \
        uint3 tgpig[[threadgroup_position_in_grid]], ushort tiisg[[thread_index_in_simdgroup]], ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q5_K_f32_sw_w64_impl<LANES, RPS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg); \
}

DECL_MV_Q5K_SW_W64(sw16,   16, 1)
DECL_MV_Q5K_SW_W64(sw16r8, 16, 2)
DECL_MV_Q5K_SW_W64(fw16r1, 64, 1)
DECL_MV_Q5K_SW_W64(fw16r2, 64, 2)
DECL_MV_Q5K_SW_W64(fw16r4, 64, 4)

template [[host_name("kernel_mul_mv_id_q5_K_f32_sw16_w64")]]   kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q5_K_f32_sw_w64_impl<16, 1>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32_sw16r8_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q5_K_f32_sw_w64_impl<16, 2>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32_fw16r4_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q5_K_f32_sw_w64_impl<64, 4>>>;

// Fast wave64 Q6_K M=1 mat-vec (16 lanes/superblock, float4 y loads, uchar4 bitwise unpack).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_q6_K_f32_sw_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    (void) shmem;
    (void) sgitg;

    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const int nb = args.ne00 / QK_K;

    const int first_row = (int) tgpig.x * NR0;
    if (first_row >= args.ne01) {
        return;
    }
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short ip   = sl / 8;
    const short il   = sl % 8;
    const short l0   = 4 * il;
    const short is   = 8 * ip + l0 / 16;

    const int q_offset_l = 64 * (int) ip + (int) l0;
    const int q_offset_h = 32 * (int) ip + (int) l0;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const block_q6_K * ax[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int rr = min(first_row + (int) rp * SUBS + (int) grp, args.ne01 - 1);
        ax[rp] = (device const block_q6_K *) (src0 + (uint64_t) rr * args.nb01 + off0_b);
    }

    device const float4 * y4 = (device const float4 *) (src1 + off1) + (int) ix * (QK_K / 4) + 32 * (int) ip + (int) il;

    float sumf[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        sumf[rp] = 0.0f;
    }

    #pragma clang loop unroll(disable)
    for (int ib = ix; ib < nb; ib += NG) {
        const float4 y0 = y4[ 0];
        const float4 y1 = y4[ 8];
        const float4 y2 = y4[16];
        const float4 y3 = y4[24];

        const float sy0 = (y0.x + y0.y) + (y0.z + y0.w);
        const float sy1 = (y1.x + y1.y) + (y1.z + y1.w);
        const float sy2 = (y2.x + y2.y) + (y2.z + y2.w);
        const float sy3 = (y3.x + y3.y) + (y3.z + y3.w);

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            device const block_q6_K * xb = &ax[rp][ib];
            const uint w1 = mv_ld_u32(xb->ql + q_offset_l);
            const uint w2 = mv_ld_u32(xb->ql + q_offset_l + 32);
            const uint wh = mv_ld_u32(xb->qh + q_offset_h);

            const uchar4 u0 = as_type<uchar4>(( w1       & 0x0f0f0f0fu) | ((wh & 0x03030303u) << 4));
            const uchar4 u1 = as_type<uchar4>(( w2       & 0x0f0f0f0fu) | ((wh & 0x0c0c0c0cu) << 2));
            const uchar4 u2 = as_type<uchar4>(((w1 >> 4) & 0x0f0f0f0fu) | ( wh & 0x30303030u      ));
            const uchar4 u3 = as_type<uchar4>(((w2 >> 4) & 0x0f0f0f0fu) | ((wh & 0xc0c0c0c0u) >> 2));

            device const int8_t * sc = xb->scales + is;

            sumf[rp] += (float) xb->d * (
                (dot(float4(u0), y0) - 32.0f * sy0) * (float) sc[0] +
                (dot(float4(u1), y1) - 32.0f * sy1) * (float) sc[2] +
                (dot(float4(u2), y2) - 32.0f * sy2) * (float) sc[4] +
                (dot(float4(u3), y3) - 32.0f * sy3) * (float) sc[6]);
        }

        y4 += NG * (QK_K / 4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
        const int row = first_row + (int) rp * SUBS + (int) grp;
        if (lane == 0 && row < args.ne01) {
            dst_f32[row] = tot;
        }
    }
}

#define DECL_MV_Q6K_SW_W64(SFX, LANES, RPS) \
[[host_name("kernel_mul_mv_q6_K_f32_" #SFX "_w64")]] \
kernel void kernel_mul_mv_q6_K_f32_##SFX##_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, device const char * src1, device char * dst, \
        uint3 tgpig[[threadgroup_position_in_grid]], ushort tiisg[[thread_index_in_simdgroup]], ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_q6_K_f32_sw_w64_impl<LANES, RPS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg); \
}

DECL_MV_Q6K_SW_W64(sw16,   16, 1)
DECL_MV_Q6K_SW_W64(sw16r8, 16, 2)
DECL_MV_Q6K_SW_W64(fw16r1, 64, 1)
DECL_MV_Q6K_SW_W64(fw16r2, 64, 2)
DECL_MV_Q6K_SW_W64(fw16r4, 64, 4)
DECL_MV_Q6K_SW_W64(fw16r8, 64, 8)

template [[host_name("kernel_mul_mv_id_q6_K_f32_sw16_w64")]]   kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q6_K_f32_sw_w64_impl<16, 1>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32_sw16r8_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q6_K_f32_sw_w64_impl<16, 2>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32_fw16r4_w64")]] kernel kernel_mul_mv_id_w64_t kernel_mul_mv_id_w64<mmv_w64_fn<kernel_mul_mv_q6_K_f32_sw_w64_impl<64, 4>>>;

// --- Wave64 1-pass multi-row x multi-column mul_mv_ext (NR0 rows x r1ptg cols, 4 elems/lane) ---
// Each K-step loads 1 float4 of y per column ONCE and reuses it across NR0 rows;
// each row's weight is loaded and dequantized ONCE and reused across all r1ptg columns.

template<short r1ptg, short NR0>
kernel void kernel_mul_mv_ext_q6_K_f32_f64_w64_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int first_row = (int) tgpig.x * NR0;
    const int i11       = (int) tgpig.y * r1ptg;
    const int im        = (int) tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short ip     = tiisg >> 5;
    const short sub    = (tiisg >> 3) & 3;
    const short il     = tiisg & 7;
    const int   ql_off = 64 * (int) ip + 32 * (int) (sub & 1) + 4 * (int) il;
    const int   qh_off = 32 * (int) ip + 4 * (int) il;
    const ushort ql_sh = 4 * (sub >> 1);
    const ushort qh_sh = 2 * sub;
    const short sc_idx = 8 * ip + 2 * sub + (il >> 2);

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1_b = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const block_q6_K * ax[NR0];
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        const int rr = min(first_row + (int) r, args.ne01 - 1);
        ax[r] = (device const block_q6_K *) (src0 + (uint64_t) rr * args.nb01 + off0_b);
    }

    device const float4 * y_base[r1ptg];
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const int col = min(i11 + (int) c, args.ne11 - 1);
        y_base[c] = (device const float4 *) (src1 + (uint64_t) col * args.nb11 + off1_b);
    }

    float sumf[NR0][r1ptg];
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            sumf[r][c] = 0.0f;
        }
    }

    const int nb = args.ne00 / QK_K;
    int y_off = (int) tiisg;

    #pragma clang loop unroll(disable)
    for (int ib = 0; ib < nb; ++ib) {
        float4 yl[r1ptg];
        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            yl[c] = y_base[c][y_off];
        }

        FOR_UNROLL (short r = 0; r < NR0; ++r) {
            device const block_q6_K * xb = &ax[r][ib];
            const uint ql4 = (mv_ld_u32(xb->ql + ql_off) >> ql_sh) & 0x0f0f0f0fu;
            const uint qh4 = ((mv_ld_u32(xb->qh + qh_off) >> qh_sh) & 0x03030303u) << 4;
            const uchar4 u = as_type<uchar4>(ql4 | qh4);
            const float ds = (float) xb->d * (float) xb->scales[sc_idx];
            const float4 w = fma(float4(u), ds, -32.0f * ds);

            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[r][c] += dot(w, yl[c]);
            }
        }

        y_off += 64;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) i11 * args.ne0;
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        if (first_row + r < args.ne01) {
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                if (i11 + c < args.ne11) {
                    const float tot = simd_sum(sumf[r][c]);
                    if (tiisg == 0) {
                        dst_f32[(uint64_t) c * args.ne0 + (first_row + r)] = tot;
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mv_ext_q6_K_f32_f64_w64_disp<2, 4>) mul_mv_ext_f64_w64_t;

// Q6_K sub-wave16 multi-column mat-vec (4 rows/wave64, 16 lanes/superblock, zero redundant ql/qh loads).
template<short r1ptg>
kernel void kernel_mul_mv_ext_q6_K_f32_sw16_w64_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const short grp  = tiisg >> 4;
    const short lane = tiisg & 15;
    const short ip   = lane >> 3;
    const short il   = lane & 7;
    const short l0   = 4 * il;
    const short is   = 8 * ip + (il >> 2);

    const int q_offset_l = 64 * (int) ip + (int) l0;
    const int q_offset_h = 32 * (int) ip + (int) l0;

    const int row = (int) tgpig.x * 4 + (int) grp;
    const int i11 = (int) tgpig.y * r1ptg;
    const int im  = (int) tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const int rr = min(row, args.ne01 - 1);
    const uint64_t offset0 = (uint64_t) rr * args.nb01 + (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    device const block_q6_K * ax = (device const block_q6_K *) (src0 + offset0);

    device const float4 * y_base[r1ptg];
    const int y_init = 32 * (int) ip + (int) il;
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const int col = min(i11 + (int) c, args.ne11 - 1);
        const uint64_t off1 = (uint64_t) col * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
        y_base[c] = (device const float4 *) (src1 + off1) + y_init;
    }

    float sumf[r1ptg];
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        sumf[c] = 0.0f;
    }

    const int nb = args.ne00 / QK_K;

    #pragma clang loop unroll(disable)
    for (int ib = 0; ib < nb; ++ib) {
        device const block_q6_K * xb = &ax[ib];
        const uint w1 = mv_ld_u32(xb->ql + q_offset_l);
        const uint w2 = mv_ld_u32(xb->ql + q_offset_l + 32);
        const uint wh = mv_ld_u32(xb->qh + q_offset_h);
        const float d = (float) xb->d;
        device const int8_t * sc = xb->scales + is;

        {
            const uchar4 u0 = as_type<uchar4>((w1 & 0x0f0f0f0fu) | ((wh & 0x03030303u) << 4));
            const uchar4 u1 = as_type<uchar4>((w2 & 0x0f0f0f0fu) | ((wh & 0x0c0c0c0cu) << 2));
            const float d0 = d * (float) sc[0];
            const float d1 = d * (float) sc[2];
            const float4 wa = fma(float4(u0), d0, -32.0f * d0);
            const float4 wb = fma(float4(u1), d1, -32.0f * d1);
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[c] += dot(wa, y_base[c][0]) + dot(wb, y_base[c][8]);
            }
        }
        {
            const uchar4 u2 = as_type<uchar4>(((w1 >> 4) & 0x0f0f0f0fu) | ( wh & 0x30303030u      ));
            const uchar4 u3 = as_type<uchar4>(((w2 >> 4) & 0x0f0f0f0fu) | ((wh & 0xc0c0c0c0u) >> 2));
            const float d2 = d * (float) sc[4];
            const float d3 = d * (float) sc[6];
            const float4 wc = fma(float4(u2), d2, -32.0f * d2);
            const float4 wd = fma(float4(u3), d3, -32.0f * d3);
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[c] += dot(wc, y_base[c][16]) + dot(wd, y_base[c][24]);
                y_base[c] += QK_K / 4;
            }
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) i11 * args.ne0;
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const float tot = w64_reduce_subwave<16>(sumf[c]);
        if (lane == 0 && row < args.ne01 && i11 + c < args.ne11) {
            dst_f32[(uint64_t) c * args.ne0 + row] = tot;
        }
    }
}

#define DECL_EXT_Q6K_F64_W64(R1) \
template [[host_name("kernel_mul_mv_ext_q6_K_f32_sw16_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q6_K_f32_sw16_w64_disp<R1>; \
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r0_2_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q6_K_f32_f64_w64_disp<R1, 2>; \
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r0_4_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q6_K_f32_f64_w64_disp<R1, 4>; \
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r0_8_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q6_K_f32_f64_w64_disp<R1, 8>;

DECL_EXT_Q6K_F64_W64(2)
DECL_EXT_Q6K_F64_W64(3)
DECL_EXT_Q6K_F64_W64(4)
DECL_EXT_Q6K_F64_W64(5)
DECL_EXT_Q6K_F64_W64(6)
DECL_EXT_Q6K_F64_W64(7)
DECL_EXT_Q6K_F64_W64(8)

// Q4_K M=2..4: sub-wave16 (4 rows/wave64, 16 lanes/row, zero redundant hdr/qs loads).
template<short r1ptg>
kernel void kernel_mul_mv_ext_q4_K_f32_sw16_w64_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const short grp  = tiisg >> 4;
    const short lane = tiisg & 15;
    const short iq   = lane >> 3;
    const short ir   = lane & 7;
    const ushort shs = 16 * iq;

    const int row = (int) tgpig.x * 4 + (int) grp;
    const int i11 = (int) tgpig.y * r1ptg;
    const int im  = (int) tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const int rr = min(row, args.ne01 - 1);
    const uint64_t offset0 = (uint64_t) rr * args.nb01 + (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    device const block_q4_K * ax = (device const block_q4_K *) (src0 + offset0);

    device const float4 * y_base[r1ptg];
    const int y_init = 16 * (int) iq + (int) ir;
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const int col = min(i11 + (int) c, args.ne11 - 1);
        const uint64_t off1 = (uint64_t) col * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
        y_base[c] = (device const float4 *) (src1 + off1) + y_init;
    }

    float sumf[r1ptg];
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        sumf[c] = 0.0f;
    }

    const int nb = args.ne00 / QK_K;
    const int q_off = 32 * (int) iq + 4 * (int) ir;

    #pragma clang loop unroll(disable)
    for (int ib = 0; ib < nb; ++ib) {
        device const block_q4_K * xb = &ax[ib];
        const uint4 hdr = *(device const uint4 *) xb;
        const half2 dm  = as_type<half2>(hdr.x);
        const float dm0 = (float) dm.x;
        const float dm1 = (float) dm.y;

        const uint s0 = hdr.y >> shs;
        const uint s2 = hdr.z >> shs;
        const uint s4 = hdr.w >> shs;

        const uint sc_lo = s0 & 0x3f3fu;
        const uint mn_lo = s2 & 0x3f3fu;
        const uint sc_hi = (s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2);
        const uint mn_hi = ((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2);

        device const uint8_t * q1 = xb->qs + q_off;
        {
            const uint q1_u = *(device const uint *) (q1);
            const uchar4 u1a = as_type<uchar4>( q1_u       & 0x0f0f0f0fu);
            const uchar4 u1b = as_type<uchar4>((q1_u >> 4) & 0x0f0f0f0fu);
            const float4 wa = fma(float4(u1a), dm0 * (float) (sc_lo & 0xffu), -(dm1 * (float) (mn_lo & 0xffu)));
            const float4 wb = fma(float4(u1b), dm0 * (float) (sc_lo >> 8),    -(dm1 * (float) (mn_lo >> 8)));
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[c] += dot(wa, y_base[c][0]) + dot(wb, y_base[c][8]);
            }
        }
        {
            const uint q2_u = *(device const uint *) (q1 + 64);
            const uchar4 u2a = as_type<uchar4>( q2_u       & 0x0f0f0f0fu);
            const uchar4 u2b = as_type<uchar4>((q2_u >> 4) & 0x0f0f0f0fu);
            const float4 wc = fma(float4(u2a), dm0 * (float) (sc_hi & 0xffu), -(dm1 * (float) (mn_hi & 0xffu)));
            const float4 wd = fma(float4(u2b), dm0 * (float) (sc_hi >> 8),    -(dm1 * (float) (mn_hi >> 8)));
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[c] += dot(wc, y_base[c][32]) + dot(wd, y_base[c][40]);
                y_base[c] += QK_K / 4;
            }
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) i11 * args.ne0;
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const float tot = w64_reduce_subwave<16>(sumf[c]);
        if (lane == 0 && row < args.ne01 && i11 + c < args.ne11) {
            dst_f32[(uint64_t) c * args.ne0 + row] = tot;
        }
    }
}

// Q4_K M=5..8 (and small ne01): 64 lanes/superblock, NR0 rows x r1ptg cols.
template<short r1ptg, short NR0>
kernel void kernel_mul_mv_ext_q4_K_f32_f64_w64_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int first_row = (int) tgpig.x * NR0;
    const int i11       = (int) tgpig.y * r1ptg;
    const int im        = (int) tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short is    = tiisg >> 3;
    const short il    = tiisg & 7;
    const int   q_off = 32 * (int) (is >> 1) + 4 * (int) il;
    const ushort q_sh = 4 * (is & 1);
    const ushort b_sh = 8 * (is & 3);
    const bool  is_hi = is >= 4;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1_b = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const block_q4_K * ax[NR0];
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        const int rr = min(first_row + (int) r, args.ne01 - 1);
        ax[r] = (device const block_q4_K *) (src0 + (uint64_t) rr * args.nb01 + off0_b);
    }

    device const float4 * y_base[r1ptg];
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const int col = min(i11 + (int) c, args.ne11 - 1);
        y_base[c] = (device const float4 *) (src1 + (uint64_t) col * args.nb11 + off1_b);
    }

    float sumf[NR0][r1ptg];
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            sumf[r][c] = 0.0f;
        }
    }

    const int nb = args.ne00 / QK_K;
    int y_off = (int) tiisg;

    #pragma clang loop unroll(disable)
    for (int ib = 0; ib < nb; ++ib) {
        float4 yl[r1ptg];
        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            yl[c] = y_base[c][y_off];
        }

        FOR_UNROLL (short r = 0; r < NR0; ++r) {
            device const block_q4_K * xb = &ax[r][ib];
            const uint4 hdr = *(device const uint4 *) xb;
            const half2 dm  = as_type<half2>(hdr.x);

            const uint b0 = (hdr.y >> b_sh) & 0xffu;
            const uint b1 = (hdr.z >> b_sh) & 0xffu;
            const uint b2 = (hdr.w >> b_sh) & 0xffu;

            const uint sc = select(b0 & 0x3fu, (b2 & 0x0fu) | ((b0 & 0xc0u) >> 2), is_hi);
            const uint mn = select(b1 & 0x3fu, (b2 >> 4)    | ((b1 & 0xc0u) >> 2), is_hi);

            const uint q = (*(device const uint *) (xb->qs + q_off) >> q_sh) & 0x0f0f0f0fu;
            const uchar4 u = as_type<uchar4>(q);
            const float4 w = fma(float4(u), (float) dm.x * (float) sc, -((float) dm.y * (float) mn));

            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[r][c] += dot(w, yl[c]);
            }
        }

        y_off += 64;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) i11 * args.ne0;
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        if (first_row + r < args.ne01) {
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                if (i11 + c < args.ne11) {
                    const float tot = simd_sum(sumf[r][c]);
                    if (tiisg == 0) {
                        dst_f32[(uint64_t) c * args.ne0 + (first_row + r)] = tot;
                    }
                }
            }
        }
    }
}

#define DECL_EXT_Q4K_SW_W64(R1) \
template [[host_name("kernel_mul_mv_ext_q4_K_f32_sw16_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q4_K_f32_sw16_w64_disp<R1>; \
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r0_2_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q4_K_f32_f64_w64_disp<R1, 2>; \
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r0_4_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q4_K_f32_f64_w64_disp<R1, 4>;

#define DECL_EXT_Q4K_ALL_W64(R1) \
DECL_EXT_Q4K_SW_W64(R1) \
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r0_8_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q4_K_f32_f64_w64_disp<R1, 8>;

#define DECL_EXT_Q4K_F64_W64(R1) \
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r0_2_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q4_K_f32_f64_w64_disp<R1, 2>; \
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r0_4_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q4_K_f32_f64_w64_disp<R1, 4>;

DECL_EXT_Q4K_SW_W64(2)
DECL_EXT_Q4K_SW_W64(3)
DECL_EXT_Q4K_SW_W64(4)
DECL_EXT_Q4K_ALL_W64(5)
DECL_EXT_Q4K_ALL_W64(6)
DECL_EXT_Q4K_F64_W64(7)
DECL_EXT_Q4K_F64_W64(8)

// Q5_K sub-wave16 multi-column mat-vec (4 rows/wave64, 16 lanes/row, zero redundant hdr/qh/qs loads).
template<short r1ptg>
kernel void kernel_mul_mv_ext_q5_K_f32_sw16_w64_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const short grp  = tiisg >> 4;
    const short lane = tiisg & 15;
    const short iq   = lane >> 3;
    const short ir   = lane & 7;
    const ushort shs = 16 * iq;
    const ushort hsh = 2 * iq;

    const int row = (int) tgpig.x * 4 + (int) grp;
    const int i11 = (int) tgpig.y * r1ptg;
    const int im  = (int) tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const int rr = min(row, args.ne01 - 1);
    const uint64_t offset0 = (uint64_t) rr * args.nb01 + (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    device const block_q5_K * ax = (device const block_q5_K *) (src0 + offset0);

    device const float4 * y_base[r1ptg];
    const int y_init = 16 * (int) iq + (int) ir;
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const int col = min(i11 + (int) c, args.ne11 - 1);
        const uint64_t off1 = (uint64_t) col * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
        y_base[c] = (device const float4 *) (src1 + off1) + y_init;
    }

    float sumf[r1ptg];
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        sumf[c] = 0.0f;
    }

    const int nb     = args.ne00 / QK_K;
    const int q_off  = 32 * (int) iq + 4 * (int) ir;
    const int qh_off = 4 * (int) ir;

    #pragma clang loop unroll(disable)
    for (int ib = 0; ib < nb; ++ib) {
        device const block_q5_K * xb = &ax[ib];
        const uint4 hdr = *(device const uint4 *) xb;
        const half2 dm  = as_type<half2>(hdr.x);
        const float dm0 = (float) dm.x;
        const float dm1 = (float) dm.y;

        const uint s0 = hdr.y >> shs;
        const uint s2 = hdr.z >> shs;
        const uint s4 = hdr.w >> shs;

        const uint sc_lo = s0 & 0x3f3fu;
        const uint mn_lo = s2 & 0x3f3fu;
        const uint sc_hi = (s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2);
        const uint mn_hi = ((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2);

        device const uint8_t * q1 = xb->qs + q_off;
        const uint hw = *(device const uint *) (xb->qh + qh_off) >> hsh;
        {
            const uint q1_u = *(device const uint *) (q1);
            const uchar4 u1a = as_type<uchar4>(( q1_u       & 0x0f0f0f0fu) | ((hw << 4) & 0x10101010u));
            const uchar4 u1b = as_type<uchar4>(((q1_u >> 4) & 0x0f0f0f0fu) | ((hw << 3) & 0x10101010u));
            const float4 wa = fma(float4(u1a), dm0 * (float) (sc_lo & 0xffu), -(dm1 * (float) (mn_lo & 0xffu)));
            const float4 wb = fma(float4(u1b), dm0 * (float) (sc_lo >> 8),    -(dm1 * (float) (mn_lo >> 8)));
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[c] += dot(wa, y_base[c][0]) + dot(wb, y_base[c][8]);
            }
        }
        {
            const uint q2_u = *(device const uint *) (q1 + 64);
            const uchar4 u2a = as_type<uchar4>(( q2_u       & 0x0f0f0f0fu) | ( hw       & 0x10101010u));
            const uchar4 u2b = as_type<uchar4>(((q2_u >> 4) & 0x0f0f0f0fu) | ((hw >> 1) & 0x10101010u));
            const float4 wc = fma(float4(u2a), dm0 * (float) (sc_hi & 0xffu), -(dm1 * (float) (mn_hi & 0xffu)));
            const float4 wd = fma(float4(u2b), dm0 * (float) (sc_hi >> 8),    -(dm1 * (float) (mn_hi >> 8)));
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[c] += dot(wc, y_base[c][32]) + dot(wd, y_base[c][40]);
                y_base[c] += QK_K / 4;
            }
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) i11 * args.ne0;
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const float tot = w64_reduce_subwave<16>(sumf[c]);
        if (lane == 0 && row < args.ne01 && i11 + c < args.ne11) {
            dst_f32[(uint64_t) c * args.ne0 + row] = tot;
        }
    }
}

// Q5_K 1-pass multi-row x multi-column mat-vec (64 lanes/superblock, NR0 rows x r1ptg cols).
template<short r1ptg, short NR0>
kernel void kernel_mul_mv_ext_q5_K_f32_f64_w64_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int first_row = (int) tgpig.x * NR0;
    const int i11       = (int) tgpig.y * r1ptg;
    const int im        = (int) tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short is     = tiisg >> 3;
    const short il     = tiisg & 7;
    const int   q_off  = 32 * (int) (is >> 1) + 4 * (int) il;
    const int   qh_off = 4 * (int) il;
    const ushort q_sh  = 4 * (is & 1);
    const ushort b_sh  = 8 * (is & 3);
    const bool  is_hi  = is >= 4;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1_b = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const block_q5_K * ax[NR0];
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        const int rr = min(first_row + (int) r, args.ne01 - 1);
        ax[r] = (device const block_q5_K *) (src0 + (uint64_t) rr * args.nb01 + off0_b);
    }

    device const float4 * y_base[r1ptg];
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const int col = min(i11 + (int) c, args.ne11 - 1);
        y_base[c] = (device const float4 *) (src1 + (uint64_t) col * args.nb11 + off1_b);
    }

    float sumf[NR0][r1ptg];
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            sumf[r][c] = 0.0f;
        }
    }

    const int nb = args.ne00 / QK_K;
    int y_off = (int) tiisg;

    #pragma clang loop unroll(disable)
    for (int ib = 0; ib < nb; ++ib) {
        float4 yl[r1ptg];
        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            yl[c] = y_base[c][y_off];
        }

        FOR_UNROLL (short r = 0; r < NR0; ++r) {
            device const block_q5_K * xb = &ax[r][ib];
            const uint4 hdr = *(device const uint4 *) xb;
            const half2 dm  = as_type<half2>(hdr.x);

            const uint b0 = (hdr.y >> b_sh) & 0xffu;
            const uint b1 = (hdr.z >> b_sh) & 0xffu;
            const uint b2 = (hdr.w >> b_sh) & 0xffu;

            const uint sc = select(b0 & 0x3fu, (b2 & 0x0fu) | ((b0 & 0xc0u) >> 2), is_hi);
            const uint mn = select(b1 & 0x3fu, (b2 >> 4)    | ((b1 & 0xc0u) >> 2), is_hi);

            const uint h = ((*(device const uint *) (xb->qh + qh_off) >> is) & 0x01010101u) << 4;
            const uint q = ((*(device const uint *) (xb->qs + q_off) >> q_sh) & 0x0f0f0f0fu) | h;
            const uchar4 u = as_type<uchar4>(q);
            const float4 w = fma(float4(u), (float) dm.x * (float) sc, -((float) dm.y * (float) mn));

            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[r][c] += dot(w, yl[c]);
            }
        }

        y_off += 64;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) i11 * args.ne0;
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        if (first_row + r < args.ne01) {
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                if (i11 + c < args.ne11) {
                    const float tot = simd_sum(sumf[r][c]);
                    if (tiisg == 0) {
                        dst_f32[(uint64_t) c * args.ne0 + (first_row + r)] = tot;
                    }
                }
            }
        }
    }
}

#define DECL_EXT_Q5K_SW_W64(R1) \
template [[host_name("kernel_mul_mv_ext_q5_K_f32_sw16_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q5_K_f32_sw16_w64_disp<R1>; \
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r0_2_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q5_K_f32_f64_w64_disp<R1, 2>; \
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r0_4_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q5_K_f32_f64_w64_disp<R1, 4>;

#define DECL_EXT_Q5K_ALL_W64(R1) \
DECL_EXT_Q5K_SW_W64(R1) \
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r0_8_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q5_K_f32_f64_w64_disp<R1, 8>;

DECL_EXT_Q5K_SW_W64(2)
DECL_EXT_Q5K_SW_W64(3)
DECL_EXT_Q5K_SW_W64(4)
DECL_EXT_Q5K_SW_W64(5)
DECL_EXT_Q5K_SW_W64(6)
DECL_EXT_Q5K_ALL_W64(7)
DECL_EXT_Q5K_ALL_W64(8)

template<short r1ptg, short NR0>
kernel void kernel_mul_mv_ext_q8_0_f32_f64_w64_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int first_row = (int) tgpig.x * NR0;
    const int i11       = (int) tgpig.y * r1ptg;
    const int im        = (int) tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short ix     = tiisg >> 3;
    const short il     = tiisg & 7;
    const int   qs_off = 4 * (int) il;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1_b = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        const int rr = min(first_row + (int) r, args.ne01 - 1);
        ax[r] = (device const block_q8_0 *) (src0 + (uint64_t) rr * args.nb01 + off0_b);
    }

    device const float4 * y_base[r1ptg];
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const int col = min(i11 + (int) c, args.ne11 - 1);
        y_base[c] = (device const float4 *) (src1 + (uint64_t) col * args.nb11 + off1_b);
    }

    float sumf[NR0][r1ptg];
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            sumf[r][c] = 0.0f;
        }
    }

    const int nb = args.ne00 / QK8_0;
    int y_off = (int) tiisg;

    #pragma clang loop unroll(disable)
    for (int ib = ix; ib < nb; ib += 8) {
        float4 yl[r1ptg];
        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            yl[c] = y_base[c][y_off];
        }

        FOR_UNROLL (short r = 0; r < NR0; ++r) {
            device const block_q8_0 * xb = &ax[r][ib];
            const uint q  = mv_ld_u32(xb->qs + qs_off);
            const float d = (float) xb->d;
            const float4 w = fma(float4(as_type<uchar4>(q ^ 0x80808080u)), d, -128.0f * d);

            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[r][c] += dot(w, yl[c]);
            }
        }

        y_off += 64;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) i11 * args.ne0;
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        if (first_row + r < args.ne01) {
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                if (i11 + c < args.ne11) {
                    const float tot = simd_sum(sumf[r][c]);
                    if (tiisg == 0) {
                        dst_f32[(uint64_t) c * args.ne0 + (first_row + r)] = tot;
                    }
                }
            }
        }
    }
}

// Q8_0 sub-wave16 multi-column mat-vec (4 rows/wave64, 16 lanes/row = 2 blocks/iter) for short K.
template<short r1ptg>
kernel void kernel_mul_mv_ext_q8_0_f32_sw16_w64_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const short grp  = tiisg >> 4;
    const short lane = tiisg & 15;
    const short ix   = lane >> 3;
    const short il   = lane & 7;
    const int qs_off = 4 * (int) il;

    const int row = (int) tgpig.x * 4 + (int) grp;
    const int i11 = (int) tgpig.y * r1ptg;
    const int im  = (int) tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const int rr = min(row, args.ne01 - 1);
    const uint64_t offset0 = (uint64_t) rr * args.nb01 + (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    device const block_q8_0 * ax = (device const block_q8_0 *) (src0 + offset0);

    device const float4 * y_base[r1ptg];
    const uint64_t off1_b = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const int col = min(i11 + (int) c, args.ne11 - 1);
        y_base[c] = (device const float4 *) (src1 + (uint64_t) col * args.nb11 + off1_b);
    }

    float sumf[r1ptg];
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        sumf[c] = 0.0f;
    }

    const int nb = args.ne00 / QK8_0;
    int y_off = (int) lane;

    #pragma clang loop unroll(disable)
    for (int ib = ix; ib < nb; ib += 2) {
        device const block_q8_0 * xb = &ax[ib];
        const uint q  = mv_ld_u32(xb->qs + qs_off);
        const float d = (float) xb->d;
        const float4 w = fma(float4(as_type<uchar4>(q ^ 0x80808080u)), d, -128.0f * d);

        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            sumf[c] += dot(w, y_base[c][y_off]);
        }
        y_off += 16;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) i11 * args.ne0;
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const float tot = w64_reduce_subwave<16>(sumf[c]);
        if (lane == 0 && row < args.ne01 && i11 + c < args.ne11) {
            dst_f32[(uint64_t) c * args.ne0 + row] = tot;
        }
    }
}

#define DECL_EXT_Q8_0_F64_W64(R1) \
template [[host_name("kernel_mul_mv_ext_q8_0_f32_sw16_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q8_0_f32_sw16_w64_disp<R1>; \
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r0_2_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q8_0_f32_f64_w64_disp<R1, 2>; \
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r0_4_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q8_0_f32_f64_w64_disp<R1, 4>; \
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r0_8_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_q8_0_f32_f64_w64_disp<R1, 8>;

DECL_EXT_Q8_0_F64_W64(2)
DECL_EXT_Q8_0_F64_W64(3)
DECL_EXT_Q8_0_F64_W64(4)
DECL_EXT_Q8_0_F64_W64(5)
DECL_EXT_Q8_0_F64_W64(6)
DECL_EXT_Q8_0_F64_W64(7)
DECL_EXT_Q8_0_F64_W64(8)

// BF16 wave64 1-pass multi-row x multi-column mat-vec (4 bf16/lane = 256 elems/iter, 100% util at K=256).
template<short r1ptg, short NR0>
kernel void kernel_mul_mv_ext_bf16e_f32_f64_w64_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int first_row = (int) tgpig.x * NR0;
    const int i11       = (int) tgpig.y * r1ptg;
    const int im        = (int) tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1_b = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const uint2 * x4[NR0];
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        const int rr = min(first_row + (int) r, args.ne01 - 1);
        x4[r] = (device const uint2 *) (src0 + (uint64_t) rr * args.nb01 + off0_b);
    }

    device const float4 * y_base[r1ptg];
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const int col = min(i11 + (int) c, args.ne11 - 1);
        y_base[c] = (device const float4 *) (src1 + (uint64_t) col * args.nb11 + off1_b);
    }

    float sumf[NR0][r1ptg];
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            sumf[r][c] = 0.0f;
        }
    }

    const int n4 = args.ne00 / 4;

    #pragma clang loop unroll(disable)
    for (int k = tiisg; k < n4; k += 64) {
        float4 yl[r1ptg];
        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            yl[c] = y_base[c][k];
        }

        FOR_UNROLL (short r = 0; r < NR0; ++r) {
            const uint2 bw = x4[r][k];
            const float4 w = as_type<float4>(uint4(bw.x << 16, bw.x & 0xFFFF0000u, bw.y << 16, bw.y & 0xFFFF0000u));

            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                sumf[r][c] += dot(w, yl[c]);
            }
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) i11 * args.ne0;
    FOR_UNROLL (short r = 0; r < NR0; ++r) {
        if (first_row + r < args.ne01) {
            FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
                if (i11 + c < args.ne11) {
                    const float tot = simd_sum(sumf[r][c]);
                    if (tiisg == 0) {
                        dst_f32[(uint64_t) c * args.ne0 + (first_row + r)] = tot;
                    }
                }
            }
        }
    }
}

// BF16 sub-wave16 multi-column mat-vec (4 rows/wave64, 16 lanes/row = 64 elems/iter) for short K.
template<short r1ptg>
kernel void kernel_mul_mv_ext_bf16e_f32_sw16_w64_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const short grp  = tiisg >> 4;
    const short lane = tiisg & 15;

    const int row = (int) tgpig.x * 4 + (int) grp;
    const int i11 = (int) tgpig.y * r1ptg;
    const int im  = (int) tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const int rr = min(row, args.ne01 - 1);
    const uint64_t offset0 = (uint64_t) rr * args.nb01 + (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    device const uint2 * x4 = (device const uint2 *) (src0 + offset0);

    device const float4 * y_base[r1ptg];
    const uint64_t off1_b = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const int col = min(i11 + (int) c, args.ne11 - 1);
        y_base[c] = (device const float4 *) (src1 + (uint64_t) col * args.nb11 + off1_b);
    }

    float sumf[r1ptg];
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        sumf[c] = 0.0f;
    }

    const int n4 = args.ne00 / 4;

    #pragma clang loop unroll(disable)
    for (int k = lane; k < n4; k += 16) {
        const uint2 bw = x4[k];
        const float4 w = as_type<float4>(uint4(bw.x << 16, bw.x & 0xFFFF0000u, bw.y << 16, bw.y & 0xFFFF0000u));

        FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
            sumf[c] += dot(w, y_base[c][k]);
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) i11 * args.ne0;
    FOR_UNROLL (short c = 0; c < r1ptg; ++c) {
        const float tot = w64_reduce_subwave<16>(sumf[c]);
        if (lane == 0 && row < args.ne01 && i11 + c < args.ne11) {
            dst_f32[(uint64_t) c * args.ne0 + row] = tot;
        }
    }
}

#define DECL_EXT_BF16E_F64_W64(R1) \
template [[host_name("kernel_mul_mv_ext_bf16e_f32_sw16_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_bf16e_f32_sw16_w64_disp<R1>; \
template [[host_name("kernel_mul_mv_ext_bf16e_f32_r0_2_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_bf16e_f32_f64_w64_disp<R1, 2>; \
template [[host_name("kernel_mul_mv_ext_bf16e_f32_r0_4_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_bf16e_f32_f64_w64_disp<R1, 4>; \
template [[host_name("kernel_mul_mv_ext_bf16e_f32_r0_8_r1_" #R1 "_w64")]] kernel mul_mv_ext_f64_w64_t kernel_mul_mv_ext_bf16e_f32_f64_w64_disp<R1, 8>;

DECL_EXT_BF16E_F64_W64(2)
DECL_EXT_BF16E_F64_W64(3)
DECL_EXT_BF16E_F64_W64(4)
DECL_EXT_BF16E_F64_W64(5)
DECL_EXT_BF16E_F64_W64(6)
DECL_EXT_BF16E_F64_W64(7)
DECL_EXT_BF16E_F64_W64(8)

// --- Wave64 v2 IQ1_S and IQ2_XXS mat-vec / expert mat-vec ---
// Persistent row-block loop amortizes LDS grid staging; sub-wave decomposition avoids tail waste on K=2304.

inline float4 mv_sign4_w64(float4 v, uint s) {
    const uint4 m = uint4(s << 31, s << 30, s << 29, s << 28) & 0x80000000u;
    return as_type<float4>(as_type<uint4>(v) | m);
}

inline float mv_fma4_w64(float acc, float4 a, float4 b) {
    acc = fma(a.x, b.x, acc);
    acc = fma(a.y, b.y, acc);
    acc = fma(a.z, b.z, acc);
    return fma(a.w, b.w, acc);
}

typedef void (kernel_mul_mv_v2_w64_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        uint   ntg,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_v2_w64_disp_t disp_fn>
kernel void kernel_mul_mv_id_v2_w64(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        device const uint32_t * bmap,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tgpg  [[threadgroups_per_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort3 nth  [[threads_per_threadgroup]]) {
    int iid1;
    int idx;
    int32_t i02;

    if (FC_mul_mv_id_bmap) {
        const uint bi = tgpig.y;
        tgpig.y = 0;
        tgpig.z = 0;

        const uint32_t n_blks = bmap[0];
        if (bi >= n_blks) {
            return;
        }
        const uint32_t tag     = bmap[4 + 2 * bi + 0];
        const uint32_t r_start = bmap[4 + 2 * bi + 1];
        device const int32_t * sorted = (device const int32_t *) ids;

        if ((tag & 0x80000000u) != 0u) {
            if (tgpig.x != 0) {
                return;
            }
            const short  nr   = (short) ((tag >> 16) & 0x7FFFu);
            const ushort n_th = nth.x * nth.y * nth.z;
            for (short c = 0; c < nr; ++c) {
                const int f      = sorted[r_start + c];
                const int idx_c  = f % args.nei0;
                const int iid1_c = f / args.nei0;
                device float * dst_f32 = (device float *) (dst + ((int64_t) idx_c * args.ne0 + (int64_t) iid1_c * args.ne1 * args.ne0) * sizeof(float));
                for (int i0 = tiitg; i0 < args.ne0; i0 += n_th) {
                    dst_f32[i0] = 0.0f;
                }
            }
            return;
        }

        const int f = sorted[r_start];
        iid1 = f / args.nei0;
        idx  = f % args.nei0;
        i02  = (int32_t) (tag & 0xFFFFu);
    } else {
        iid1 = tgpig.z / args.nei0;
        idx  = tgpig.z % args.nei0;

        tgpig.z = 0;

        i02 = ((device const int32_t *) (ids + iid1 * args.nbi1))[idx];

        if (FC_mul_mv_id_skip && i02 < 0) {
            return;
        }
    }

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1 * args.ne0 + i2 * args.ne1 * args.ne0) * sizeof(float);

    if (i02 == -1) {
        if (tgpig.x != 0 || tgpig.y != 0) {
            return;
        }
        device float * dst_f32 = (device float *) dst_cur;
        const ushort n_th = nth.x * nth.y * nth.z;
        for (int i0 = tiitg; i0 < args.ne0; i0 += n_th) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    device const char * src0_cur = src0s + (uint64_t) i02 * args.nb02;
    device const char * src1_cur = src1  + (uint64_t) i11 * args.nb11 + (uint64_t) i12 * args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02,
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1,
        /*.ne12 =*/ 1,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12,
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(args0, src0_cur, src1_cur, dst_cur, shmem, tgpig, tgpg.x, tiisg, sgitg);
}

// IQ1_S v2: 16 lanes per super-block (2 lanes per 32-weight sub-block, burst prefetch, persistent row loop).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_iq1_s_f32_v2_l16_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        uint   ntg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const short NSG = FC_mul_mv_nsg;
    const int   nb  = args.ne00 / QK_K;

    threadgroup uint32_t * sgrid = (threadgroup uint32_t *) shmem;
    {
        const int gid = 64 * (int) sgitg + (int) tiisg;
        const int gsz = 64 * (int) NSG;
        for (int i = gid; i < NGRID_IQ1S; i += gsz) {
            sgrid[i] = iq1s_grid_gpu[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short ib   = sl / 2;
    const short hf   = sl % 2;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const float4 * y4_init = (device const float4 *) (src1 + off1) + (int) ix * (QK_K / 4) + 4 * (int) sl;
    device float        * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    const int nrb = (args.ne01 + (int) NSG * NR0 - 1) / ((int) NSG * NR0);
    const int qs_off = 2 + 4 * (int) ib + 2 * (int) hf;
    const int qh_off = 34 + 2 * (int) ib;
    const ushort qh_sh = 6 * hf;

    for (int r0 = (int) tgpig.x; r0 < nrb; r0 += (int) ntg) {
        const int first_row = (r0 * (int) NSG + (int) sgitg) * NR0;
        if (first_row >= args.ne01) {
            break;
        }

        const int row0   = first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / SUBS : 0;

        device const char * x_base = src0 + (uint64_t) rr0 * args.nb01 + off0_b;
        const uint64_t row_step    = (uint64_t) SUBS * args.nb01;

        float sumf[RPS];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            sumf[rp] = 0.0f;
        }

        device const float4 * y4 = y4_init;

        #pragma clang loop unroll(disable)
        for (int ibl = ix; ibl < nb; ibl += NG) {
            const float4 y0 = y4[0];
            const float4 y1 = y4[1];
            const float4 y2 = y4[2];
            const float4 y3 = y4[3];
            const float4 ys = (y0 + y1) + (y2 + y3);
            const float sumy = (ys.x + ys.y) + (ys.z + ys.w);

            device const char * xr = x_base + (uint64_t) ibl * sizeof(block_iq1_s);

            uint qs2_b[RPS];
            uint qh_b[RPS];
            half dh_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                qs2_b[rp] = *(device const ushort *) (xr + qs_off);
                qh_b[rp]  = *(device const ushort *) (xr + qh_off);
                dh_b[rp]  = *(device const half   *) xr;
                xr += (rp < max_rp) ? row_step : 0;
            }

            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint qs2 = qs2_b[rp];
                const uint qh  = qh_b[rp];
                const uint qhs = qh >> qh_sh;

                const uint g0 = sgrid[(qs2 & 0xFFu) | (( qhs       & 7u) << 8)];
                const uint g1 = sgrid[(qs2 >> 8)    | (((qhs >> 3) & 7u) << 8)];

                float sum = 0.0f;
                sum = mv_fma4_w64(sum, float4(as_type<uchar4>( g0       & 0x0F0F0F0Fu)), y0);
                sum = mv_fma4_w64(sum, float4(as_type<uchar4>((g0 >> 4) & 0x0F0F0F0Fu)), y1);
                sum = mv_fma4_w64(sum, float4(as_type<uchar4>( g1       & 0x0F0F0F0Fu)), y2);
                sum = mv_fma4_w64(sum, float4(as_type<uchar4>((g1 >> 4) & 0x0F0F0F0Fu)), y3);

                const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
                const float dl    = (float) dh_b[rp] * (float) (2 * ((qh >> 12) & 7) + 1);
                sumf[rp] = fma(dl, fma(sumy, delta, sum), sumf[rp]);
            }

            y4 += NG * (QK_K / 4);
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
            const int row = first_row + (int) rp * SUBS + (int) grp;
            if (lane == 0 && row < args.ne01) {
                dst_f32[row] = tot;
            }
        }
    }
}

// IQ2_XXS v2: 8 lanes per super-block (1 lane per 32-weight sub-block, uint2 sgrid, popcount + mv_sign4).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_iq2_xxs_f32_v2_l8_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        uint   ntg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 8;

    const short NSG = FC_mul_mv_nsg;
    const int   nb  = args.ne00 / QK_K;

    threadgroup uint2 * svalues2 = (threadgroup uint2 *) shmem;
    {
        const int gid = 64 * (int) sgitg + (int) tiisg;
        const int gsz = 64 * (int) NSG;
        for (int i = gid; i < 256; i += gsz) {
            svalues2[i] = as_type<uint2>(iq2xxs_grid[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 8;
    const short ib   = lane % 8;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const float4 * y4_init = (device const float4 *) (src1 + off1) + (int) ix * (QK_K / 4) + 8 * (int) ib;
    device float        * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    const int nrb = (args.ne01 + (int) NSG * NR0 - 1) / ((int) NSG * NR0);
    const int q_off = 2 + 8 * (int) ib;

    for (int r0 = (int) tgpig.x; r0 < nrb; r0 += (int) ntg) {
        const int first_row = (r0 * (int) NSG + (int) sgitg) * NR0;
        if (first_row >= args.ne01) {
            break;
        }

        const int row0   = first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / SUBS : 0;

        device const char * x_base = src0 + (uint64_t) rr0 * args.nb01 + off0_b;
        const uint64_t row_step    = (uint64_t) SUBS * args.nb01;

        float sumf[RPS];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            sumf[rp] = 0.0f;
        }

        device const float4 * y4 = y4_init;

        #pragma clang loop unroll(disable)
        for (int ibl = ix; ibl < nb; ibl += NG) {
            float4 yl[8];
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                yl[i] = y4[i];
            }

            device const char * xr = x_base + (uint64_t) ibl * sizeof(block_iq2_xxs);

            uint2 qw_b[RPS];
            half  dh_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                qw_b[rp] = mv_ld_u32x2(xr + q_off);
                dh_b[rp] = *(device const half *) xr;
                xr += (rp < max_rp) ? row_step : 0;
            }

            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint  idx   = qw_b[rp].x;
                const uint  aux32 = qw_b[rp].y;
                const float d     = (float) dh_b[rp] * (0.5f + (float) (aux32 >> 28));

                float sum = 0.0f;
                FOR_UNROLL (short l = 0; l < 4; ++l) {
                    const uint  g  = (idx >> (8 * l)) & 0xFFu;
                    const uint  s7 = (aux32 >> (7 * l)) & 127u;
                    const uint  s  = s7 | ((popcount(s7) & 1u) << 7);
                    const uint2 gv = svalues2[g];
                    sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(gv.x)), s),      yl[2 * l + 0]);
                    sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(gv.y)), s >> 4), yl[2 * l + 1]);
                }
                sumf[rp] = fma(d, sum, sumf[rp]);
            }

            y4 += NG * (QK_K / 4);
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
            const int row = first_row + (int) rp * SUBS + (int) grp;
            if (lane == 0 && row < args.ne01) {
                dst_f32[row] = tot * 0.25f;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_id_v2_w64<kernel_mul_mv_iq1_s_f32_v2_l16_w64_impl<16, 4>>) kernel_mul_mv_id_v2_w64_t;

#define DECL_MV_IQ_V2_W64(T, IMPL, SFX, LANES, RPS) \
[[host_name("kernel_mul_mv_" #T "_f32_" #SFX "_w64")]] \
kernel void kernel_mul_mv_##T##_f32_##SFX##_w64( \
        constant ggml_metal_kargs_mul_mv & args, \
        device const char * src0, device const char * src1, device char * dst, \
        threadgroup char * shmem [[threadgroup(0)]], \
        uint3 tgpig[[threadgroup_position_in_grid]], uint3 tgpg[[threadgroups_per_grid]], \
        ushort tiisg[[thread_index_in_simdgroup]], ushort sgitg[[simdgroup_index_in_threadgroup]]) { \
    kernel_mul_mv_##T##_f32_v2_##IMPL##_w64_impl<LANES, RPS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tgpg.x, tiisg, sgitg); \
} \
template [[host_name("kernel_mul_mv_id_" #T "_f32_" #SFX "_w64")]] kernel kernel_mul_mv_id_v2_w64_t kernel_mul_mv_id_v2_w64<kernel_mul_mv_##T##_f32_v2_##IMPL##_w64_impl<LANES, RPS>>;

DECL_MV_IQ_V2_W64(iq1_s,   l16, v2_sw16r4, 16, 4)
DECL_MV_IQ_V2_W64(iq1_s,   l16, v2_sw16r8, 16, 8)
DECL_MV_IQ_V2_W64(iq1_s,   l16, v2_sw32r8, 32, 4)
DECL_MV_IQ_V2_W64(iq2_xxs, l8,  v2_sw8r2,   8, 2)
DECL_MV_IQ_V2_W64(iq2_xxs, l8,  v2_sw8r4,   8, 4)
DECL_MV_IQ_V2_W64(iq2_xxs, l8,  v2_sw32r8, 32, 4)

// IQ3_S v2: 16 lanes per super-block (2 lanes per 32-weight sub-block, 2 KiB LDS iq3s_grid).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_iq3_s_f32_v2_l16_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        uint   ntg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const short NSG = FC_mul_mv_nsg;
    const int   nb  = args.ne00 / QK_K;

    threadgroup uint32_t * sgrid = (threadgroup uint32_t *) shmem;
    {
        const int gid = 64 * (int) sgitg + (int) tiisg;
        const int gsz = 64 * (int) NSG;
        for (int i = gid; i < 512; i += gsz) {
            sgrid[i] = iq3s_grid[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short ib   = sl / 2;
    const short hf   = sl % 2;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const float4 * y4_init = (device const float4 *) (src1 + off1) + (int) ix * (QK_K / 4) + 4 * (int) sl;
    device float        * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    const int nrb    = (args.ne01 + (int) NSG * NR0 - 1) / ((int) NSG * NR0);
    const int qs_off = 2 + 8 * (int) ib + 4 * (int) hf;
    const int qh_off = 66 + (int) ib;
    const int sg_off = 74 + 4 * (int) ib + 2 * (int) hf;
    const int sc_off = 106 + (int) (ib >> 1);
    const ushort qh_sh = 4 * hf;
    const ushort sc_sh = 4 * (ib & 1);

    for (int r0 = (int) tgpig.x; r0 < nrb; r0 += (int) ntg) {
        const int first_row = (r0 * (int) NSG + (int) sgitg) * NR0;
        if (first_row >= args.ne01) {
            break;
        }

        const int row0   = first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / SUBS : 0;

        device const char * x_base = src0 + (uint64_t) rr0 * args.nb01 + off0_b;
        const uint64_t row_step    = (uint64_t) SUBS * args.nb01;

        float sumf[RPS];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            sumf[rp] = 0.0f;
        }

        device const float4 * y4 = y4_init;

        #pragma clang loop unroll(disable)
        for (int ibl = ix; ibl < nb; ibl += NG) {
            const float4 y0 = y4[0];
            const float4 y1 = y4[1];
            const float4 y2 = y4[2];
            const float4 y3 = y4[3];

            device const char * xr = x_base + (uint64_t) ibl * sizeof(block_iq3_s);

            uint qs4_b[RPS];
            uint aux_b[RPS];
            half dh_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                qs4_b[rp] = mv_ld_u32(xr + qs_off);
                const uint qh = (uint) (*(device const uint8_t *) (xr + qh_off));
                const uint sc = (uint) (*(device const uint8_t *) (xr + sc_off));
                const uint sg = (uint) (*(device const ushort  *) (xr + sg_off));
                aux_b[rp] = qh | (sc << 8) | (sg << 16);
                dh_b[rp]  = *(device const half *) xr;
                xr += (rp < max_rp) ? row_step : 0;
            }

            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint qs4  = qs4_b[rp];
                const uint aux  = aux_b[rp];
                const uint qh_h = (aux >> qh_sh) & 0xFu;
                const uint sc_n = ((aux >> (8 + sc_sh)) & 0xFu);
                const uint s0   = (aux >> 16) & 0xFFu;
                const uint s1   = (aux >> 24);

                const uint g0 = sgrid[( qs4        & 0xFFu) | ((qh_h & 1u) << 8)];
                const uint g1 = sgrid[((qs4 >>  8) & 0xFFu) | ((qh_h & 2u) << 7)];
                const uint g2 = sgrid[((qs4 >> 16) & 0xFFu) | ((qh_h & 4u) << 6)];
                const uint g3 = sgrid[( qs4 >> 24         ) | ((qh_h & 8u) << 5)];

                float sum = 0.0f;
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g0)), s0     ), y0);
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g1)), s0 >> 4), y1);
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g2)), s1     ), y2);
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g3)), s1 >> 4), y3);

                const float dl = (float) dh_b[rp] * (float) (1u + 2u * sc_n);
                sumf[rp] = fma(dl, sum, sumf[rp]);
            }

            y4 += NG * (QK_K / 4);
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
            const int row = first_row + (int) rp * SUBS + (int) grp;
            if (lane == 0 && row < args.ne01) {
                dst_f32[row] = tot;
            }
        }
    }
}

// IQ2_S v2: 16 lanes per super-block (1 scale per lane, 8 KiB LDS iq2s_grid as uint2).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_iq2_s_f32_v2_l16_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        uint   ntg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const short NSG = FC_mul_mv_nsg;
    const int   nb  = args.ne00 / QK_K;

    threadgroup uint2 * sgrid = (threadgroup uint2 *) shmem;
    {
        const int gid = 64 * (int) sgitg + (int) tiisg;
        const int gsz = 64 * (int) NSG;
        for (int i = gid; i < 1024; i += gsz) {
            sgrid[i] = as_type<uint2>(iq2s_grid[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short ib   = sl / 2;
    const short hf   = sl % 2;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const float4 * y4_init = (device const float4 *) (src1 + off1) + (int) ix * (QK_K / 4) + 4 * (int) sl;
    device float        * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    const int nrb    = (args.ne01 + (int) NSG * NR0 - 1) / ((int) NSG * NR0);
    const int qs_off = 2  + 4 * (int) ib + 2 * (int) hf;
    const int sg_off = 34 + 4 * (int) ib + 2 * (int) hf;
    const int qh_off = 66 + (int) ib;
    const int sc_off = 74 + (int) ib;
    const ushort hf_sh = 4 * hf;

    for (int r0 = (int) tgpig.x; r0 < nrb; r0 += (int) ntg) {
        const int first_row = (r0 * (int) NSG + (int) sgitg) * NR0;
        if (first_row >= args.ne01) {
            break;
        }

        const int row0   = first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / SUBS : 0;

        device const char * x_base = src0 + (uint64_t) rr0 * args.nb01 + off0_b;
        const uint64_t row_step    = (uint64_t) SUBS * args.nb01;

        float sumf[RPS];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            sumf[rp] = 0.0f;
        }

        device const float4 * y4 = y4_init;

        #pragma clang loop unroll(disable)
        for (int ibl = ix; ibl < nb; ibl += NG) {
            const float4 y0 = y4[0];
            const float4 y1 = y4[1];
            const float4 y2 = y4[2];
            const float4 y3 = y4[3];

            device const char * xr = x_base + (uint64_t) ibl * sizeof(block_iq2_s);

            uint qsg_b[RPS];
            uint aux_b[RPS];
            half dh_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint qs2 = (uint) (*(device const ushort  *) (xr + qs_off));
                const uint sg2 = (uint) (*(device const ushort  *) (xr + sg_off));
                const uint qh  = (uint) (*(device const uint8_t *) (xr + qh_off));
                const uint sc  = (uint) (*(device const uint8_t *) (xr + sc_off));
                qsg_b[rp] = qs2 | (sg2 << 16);
                aux_b[rp] = qh  | (sc  << 8);
                dh_b[rp]  = *(device const half *) xr;
                xr += (rp < max_rp) ? row_step : 0;
            }

            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint qsg  = qsg_b[rp];
                const uint aux  = aux_b[rp];
                const uint qh_h = (aux >> hf_sh) & 0xFu;
                const uint sc_n = (aux >> (8 + hf_sh)) & 0xFu;
                const uint s0   = (qsg >> 16) & 0xFFu;
                const uint s1   = (qsg >> 24);

                const uint2 g0 = sgrid[( qsg       & 0xFFu) | (( qh_h       & 3u) << 8)];
                const uint2 g1 = sgrid[((qsg >> 8) & 0xFFu) | (((qh_h >> 2) & 3u) << 8)];

                float sum = 0.0f;
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g0.x)), s0     ), y0);
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g0.y)), s0 >> 4), y1);
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g1.x)), s1     ), y2);
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g1.y)), s1 >> 4), y3);

                const float dl = (float) dh_b[rp] * (0.5f + (float) sc_n);
                sumf[rp] = fma(dl, sum, sumf[rp]);
            }

            y4 += NG * (QK_K / 4);
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
            const int row = first_row + (int) rp * SUBS + (int) grp;
            if (lane == 0 && row < args.ne01) {
                dst_f32[row] = tot * 0.25f;
            }
        }
    }
}

// IQ3_XXS v2: 16 lanes per super-block (1 KiB LDS iq3xxs_grid, popcount sign parity).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_iq3_xxs_f32_v2_l16_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        uint   ntg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const short NSG = FC_mul_mv_nsg;
    const int   nb  = args.ne00 / QK_K;

    threadgroup uint32_t * sgrid = (threadgroup uint32_t *) shmem;
    {
        const int gid = 64 * (int) sgitg + (int) tiisg;
        const int gsz = 64 * (int) NSG;
        for (int i = gid; i < 256; i += gsz) {
            sgrid[i] = iq3xxs_grid[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short ib   = sl / 2;
    const short hf   = sl % 2;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const float4 * y4_init = (device const float4 *) (src1 + off1) + (int) ix * (QK_K / 4) + 4 * (int) sl;
    device float        * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    const int nrb     = (args.ne01 + (int) NSG * NR0 - 1) / ((int) NSG * NR0);
    const int qs_off  = 2  + 8 * (int) ib + 4 * (int) hf;
    const int gas_off = 66 + 4 * (int) ib;
    const ushort s_sh = 14 * hf;

    for (int r0 = (int) tgpig.x; r0 < nrb; r0 += (int) ntg) {
        const int first_row = (r0 * (int) NSG + (int) sgitg) * NR0;
        if (first_row >= args.ne01) {
            break;
        }

        const int row0   = first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / SUBS : 0;

        device const char * x_base = src0 + (uint64_t) rr0 * args.nb01 + off0_b;
        const uint64_t row_step    = (uint64_t) SUBS * args.nb01;

        float sumf[RPS];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            sumf[rp] = 0.0f;
        }

        device const float4 * y4 = y4_init;

        #pragma clang loop unroll(disable)
        for (int ibl = ix; ibl < nb; ibl += NG) {
            const float4 y0 = y4[0];
            const float4 y1 = y4[1];
            const float4 y2 = y4[2];
            const float4 y3 = y4[3];

            device const char * xr = x_base + (uint64_t) ibl * sizeof(block_iq3_xxs);

            uint qs4_b[RPS];
            uint aux_b[RPS];
            half dh_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                qs4_b[rp] = mv_ld_u32(xr + qs_off);
                aux_b[rp] = mv_ld_u32(xr + gas_off);
                dh_b[rp]  = *(device const half *) xr;
                xr += (rp < max_rp) ? row_step : 0;
            }

            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint qs4   = qs4_b[rp];
                const uint aux32 = aux_b[rp];
                const uint s7_0  = (aux32 >> (s_sh + 0)) & 127u;
                const uint s7_1  = (aux32 >> (s_sh + 7)) & 127u;
                const uint s0    = s7_0 | ((popcount(s7_0) & 1u) << 7);
                const uint s1    = s7_1 | ((popcount(s7_1) & 1u) << 7);

                const uint g0 = sgrid[ qs4        & 0xFFu];
                const uint g1 = sgrid[(qs4 >>  8) & 0xFFu];
                const uint g2 = sgrid[(qs4 >> 16) & 0xFFu];
                const uint g3 = sgrid[ qs4 >> 24         ];

                float sum = 0.0f;
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g0)), s0     ), y0);
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g1)), s0 >> 4), y1);
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g2)), s1     ), y2);
                sum = mv_fma4_w64(sum, mv_sign4_w64(float4(as_type<uchar4>(g3)), s1 >> 4), y3);

                const float dl = (float) dh_b[rp] * (0.5f + (float) (aux32 >> 28));
                sumf[rp] = fma(dl, sum, sumf[rp]);
            }

            y4 += NG * (QK_K / 4);
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
            const int row = first_row + (int) rp * SUBS + (int) grp;
            if (lane == 0 && row < args.ne01) {
                dst_f32[row] = tot * 0.5f;
            }
        }
    }
}

// IQ1_M v2: 16 lanes per super-block (2 lanes per 32-weight sub-block, 8 KiB LDS iq1s_grid_gpu).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_iq1_m_f32_v2_l16_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        uint   ntg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const short NSG = FC_mul_mv_nsg;
    const int   nb  = args.ne00 / QK_K;

    threadgroup uint32_t * sgrid = (threadgroup uint32_t *) shmem;
    {
        const int gid = 64 * (int) sgitg + (int) tiisg;
        const int gsz = 64 * (int) NSG;
        for (int i = gid; i < NGRID_IQ1S; i += gsz) {
            sgrid[i] = iq1s_grid_gpu[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short ib   = sl / 2;
    const short hf   = sl % 2;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const float4 * y4_init = (device const float4 *) (src1 + off1) + (int) ix * (QK_K / 4) + 4 * (int) sl;
    device float        * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    const int nrb    = (args.ne01 + (int) NSG * NR0 - 1) / ((int) NSG * NR0);
    const int qs_off = 4 * (int) ib + 2 * (int) hf;
    const int qh_off = 32 + 2 * (int) ib + (int) hf;
    const int sc_idx = (int) (ib >> 1);
    const ushort sc_sh = 6 * (ib & 1) + 3 * hf;

    for (int r0 = (int) tgpig.x; r0 < nrb; r0 += (int) ntg) {
        const int first_row = (r0 * (int) NSG + (int) sgitg) * NR0;
        if (first_row >= args.ne01) {
            break;
        }

        const int row0   = first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / SUBS : 0;

        device const char * x_base = src0 + (uint64_t) rr0 * args.nb01 + off0_b;
        const uint64_t row_step    = (uint64_t) SUBS * args.nb01;

        float sumf[RPS];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            sumf[rp] = 0.0f;
        }

        device const float4 * y4 = y4_init;

        #pragma clang loop unroll(disable)
        for (int ibl = ix; ibl < nb; ibl += NG) {
            const float4 y0 = y4[0];
            const float4 y1 = y4[1];
            const float4 y2 = y4[2];
            const float4 y3 = y4[3];
            const float4 ys0 = y0 + y1;
            const float4 ys1 = y2 + y3;
            const float sumy0 = (ys0.x + ys0.y) + (ys0.z + ys0.w);
            const float sumy1 = (ys1.x + ys1.y) + (ys1.z + ys1.w);

            device const char * xr = x_base + (uint64_t) ibl * sizeof(block_iq1_m);

            uint  q_b[RPS];
            float dl_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint qs2 = (uint) (*(device const ushort  *) (xr + qs_off));
                const uint qh  = (uint) (*(device const uint8_t *) (xr + qh_off));
                device const ushort * sc = (device const ushort *) (xr + 48);
                const ushort sc0 = sc[0], sc1 = sc[1], sc2 = sc[2], sc3 = sc[3];
                const ushort d_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
                const ushort sc_ib = sc_idx == 0 ? sc0 : (sc_idx == 1 ? sc1 : (sc_idx == 2 ? sc2 : sc3));
                q_b[rp]  = qs2 | (qh << 16);
                dl_b[rp] = (float) as_type<half>(d_u16) * (float) (2u * ((sc_ib >> sc_sh) & 7u) + 1u);
                xr += (rp < max_rp) ? row_step : 0;
            }

            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint q   = q_b[rp];
                const uint qh  = q >> 16;

                const uint g0 = sgrid[( q       & 0xFFu) | (( qh       & 7u) << 8)];
                const uint g1 = sgrid[((q >> 8) & 0xFFu) | (((qh >> 4) & 7u) << 8)];

                float sum = 0.0f;
                sum = mv_fma4_w64(sum, float4(as_type<uchar4>( g0       & 0x0F0F0F0Fu)), y0);
                sum = mv_fma4_w64(sum, float4(as_type<uchar4>((g0 >> 4) & 0x0F0F0F0Fu)), y1);
                sum = mv_fma4_w64(sum, float4(as_type<uchar4>( g1       & 0x0F0F0F0Fu)), y2);
                sum = mv_fma4_w64(sum, float4(as_type<uchar4>((g1 >> 4) & 0x0F0F0F0Fu)), y3);

                const float delta0 = (qh & 0x08u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
                const float delta1 = (qh & 0x80u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
                sumf[rp] = fma(dl_b[rp], fma(sumy1, delta1, fma(sumy0, delta0, sum)), sumf[rp]);
            }

            y4 += NG * (QK_K / 4);
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
            const int row = first_row + (int) rp * SUBS + (int) grp;
            if (lane == 0 && row < args.ne01) {
                dst_f32[row] = tot;
            }
        }
    }
}

// Q5_0 v2: 4 lanes per 32-weight block (8 weights/lane, 0 LDS, burst prefetch, persistent row loop).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_q5_0_f32_v2_l4_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * /*shmem*/,
        uint3  tgpig,
        uint   ntg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 4;

    const short NSG = FC_mul_mv_nsg;
    const int   nb  = args.ne00 / QK5_0;

    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 4;
    const short hl   = lane % 4;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const float4 * y4_init = (device const float4 *) (src1 + off1) + (int) ix * 8 + (int) hl;
    device float        * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    const int nrb    = (args.ne01 + (int) NSG * NR0 - 1) / ((int) NSG * NR0);
    const int qs_off = 6 + 4 * (int) hl;
    const ushort qh_lo_sh = 4 * hl;
    const ushort qh_hi_sh = 16 + 4 * hl;

    for (int r0 = (int) tgpig.x; r0 < nrb; r0 += (int) ntg) {
        const int first_row = (r0 * (int) NSG + (int) sgitg) * NR0;
        if (first_row >= args.ne01) {
            break;
        }

        const int row0   = first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / SUBS : 0;

        device const char * x_base = src0 + (uint64_t) rr0 * args.nb01 + off0_b;
        const uint64_t row_step    = (uint64_t) SUBS * args.nb01;

        float sumf[RPS];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            sumf[rp] = 0.0f;
        }

        device const float4 * y4 = y4_init;

        #pragma clang loop unroll(disable)
        for (int ibl = ix; ibl < nb; ibl += NG) {
            const float4 y_lo = y4[0];
            const float4 y_hi = y4[4];

            device const char * xr = x_base + (uint64_t) ibl * sizeof(block_q5_0);

            uint qs4_b[RPS];
            uint qh_b[RPS];
            half dh_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                qs4_b[rp] = mv_ld_u32(xr + qs_off);
                qh_b[rp]  = mv_ld_u32(xr + 2);
                dh_b[rp]  = *(device const half *) xr;
                xr += (rp < max_rp) ? row_step : 0;
            }

            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint qs4   = qs4_b[rp];
                const uint qh    = qh_b[rp];
                const uint qh_lo = (qh >> qh_lo_sh) & 0xFu;
                const uint qh_hi = (qh >> qh_hi_sh) & 0xFu;

                const float4 w_lo = float4(as_type<uchar4>( qs4       & 0x0F0F0F0Fu)) +
                    select(float4(-16.0f), float4(0.0f), bool4(qh_lo & 1u, qh_lo & 2u, qh_lo & 4u, qh_lo & 8u));
                const float4 w_hi = float4(as_type<uchar4>((qs4 >> 4) & 0x0F0F0F0Fu)) +
                    select(float4(-16.0f), float4(0.0f), bool4(qh_hi & 1u, qh_hi & 2u, qh_hi & 4u, qh_hi & 8u));

                float sum = mv_fma4_w64(0.0f, w_lo, y_lo);
                sum = mv_fma4_w64(sum, w_hi, y_hi);
                sumf[rp] = fma((float) dh_b[rp], sum, sumf[rp]);
            }

            y4 += NG * 8;
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
            const int row = first_row + (int) rp * SUBS + (int) grp;
            if (lane == 0 && row < args.ne01) {
                dst_f32[row] = tot;
            }
        }
    }
}

DECL_MV_IQ_V2_W64(iq3_s,   l16, v2_sw16r4, 16, 4)
DECL_MV_IQ_V2_W64(iq3_s,   l16, v2_sw16r8, 16, 8)
DECL_MV_IQ_V2_W64(iq3_s,   l16, v2_sw32r8, 32, 4)
DECL_MV_IQ_V2_W64(iq2_s,   l16, v2_sw16r4, 16, 4)
DECL_MV_IQ_V2_W64(iq2_s,   l16, v2_sw16r8, 16, 8)
DECL_MV_IQ_V2_W64(iq2_s,   l16, v2_sw32r8, 32, 4)
DECL_MV_IQ_V2_W64(iq3_xxs, l16, v2_sw16r4, 16, 4)
DECL_MV_IQ_V2_W64(iq3_xxs, l16, v2_sw16r8, 16, 8)
DECL_MV_IQ_V2_W64(iq3_xxs, l16, v2_sw32r8, 32, 4)
DECL_MV_IQ_V2_W64(iq1_m,   l16, v2_sw16r4, 16, 4)
DECL_MV_IQ_V2_W64(iq1_m,   l16, v2_sw16r8, 16, 8)
DECL_MV_IQ_V2_W64(iq1_m,   l16, v2_sw32r8, 32, 4)
DECL_MV_IQ_V2_W64(q5_0,    l4,  v2_sw8r4,   8, 4)
DECL_MV_IQ_V2_W64(q5_0,    l4,  v2_sw16r4, 16, 4)
DECL_MV_IQ_V2_W64(q5_0,    l4,  v2_sw32r8, 32, 4)

// MXFP4 v2: 4 lanes per 32-weight block (8 weights/lane, 0 LDS, branchless e2m1_pk2, burst prefetch).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_mxfp4_f32_v2_l4_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * /*shmem*/,
        uint3  tgpig,
        uint   ntg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 4;

    const short NSG = FC_mul_mv_nsg;
    const int   nb  = args.ne00 / QK_MXFP4;

    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 4;
    const short hl   = lane % 4;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const float4 * y4_init = (device const float4 *) (src1 + off1) + (int) ix * 8 + (int) hl;
    device float        * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    const int nrb    = (args.ne01 + (int) NSG * NR0 - 1) / ((int) NSG * NR0);
    const int qs_off = 1 + 4 * (int) hl;

    for (int r0 = (int) tgpig.x; r0 < nrb; r0 += (int) ntg) {
        const int first_row = (r0 * (int) NSG + (int) sgitg) * NR0;
        if (first_row >= args.ne01) {
            break;
        }

        const int row0   = first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / SUBS : 0;

        device const char * x_base = src0 + (uint64_t) rr0 * args.nb01 + off0_b;
        const uint64_t row_step    = (uint64_t) SUBS * args.nb01;

        float sumf[RPS];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            sumf[rp] = 0.0f;
        }

        device const float4 * y4 = y4_init;

        #pragma clang loop unroll(disable)
        for (int ibl = ix; ibl < nb; ibl += NG) {
            const float4 y_lo = y4[0];
            const float4 y_hi = y4[4];
            const float2 y0e  = float2(y_lo.x, y_lo.z);
            const float2 y0o  = float2(y_lo.y, y_lo.w);
            const float2 y1e  = float2(y_hi.x, y_hi.z);
            const float2 y1o  = float2(y_hi.y, y_hi.w);

            device const char * xr = x_base + (uint64_t) ibl * sizeof(block_mxfp4);

            uint    qs4_b[RPS];
            uint8_t exp_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                qs4_b[rp] = mv_ld_u32_b1(xr + qs_off);
                exp_b[rp] = *(device const uint8_t *) xr;
                xr += (rp < max_rp) ? row_step : 0;
            }

            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint    w    = qs4_b[rp];
                const uint8_t e    = exp_b[rp];
                const float2  acc2 = y0e * e2m1_pk2(w      )
                                   + y0o * e2m1_pk2(w >>  8)
                                   + y1e * e2m1_pk2(w >>  4)
                                   + y1o * e2m1_pk2(w >> 12);
                const float   s    = acc2.x + acc2.y;
                if (e <= 240u) {
                    sumf[rp] = fma(e8m0_to_fp32_s14(e), s, sumf[rp]);
                } else {
                    sumf[rp] = fma(e8m0_to_fp32(e), s * 16384.0f, sumf[rp]);
                }
            }

            y4 += NG * 8;
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
            const int row = first_row + (int) rp * SUBS + (int) grp;
            if (lane == 0 && row < args.ne01) {
                dst_f32[row] = tot;
            }
        }
    }
}

// Q2_K v2: 16 lanes per 256-weight super-block (16 weights/lane, 0 LDS, burst prefetch, factored y-sums).
template<short LANES, short RPS, typename args_t = ggml_metal_kargs_mul_mv>
void kernel_mul_mv_q2_K_f32_v2_l16_w64_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * /*shmem*/,
        uint3  tgpig,
        uint   ntg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const short NSG = FC_mul_mv_nsg;
    const int   nb  = args.ne00 / QK_K;

    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short bl   = lane % 16;
    const short iq   = bl / 8;
    const short ir   = bl % 8;
    const short is   = ir / 4;

    const uint64_t off0_b = (uint64_t) (i12 / FC_mul_mv_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_r3) * args.nb03;
    const uint64_t off1   = (uint64_t) r1 * args.nb11 + (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;

    device const float4 * y4_init = (device const float4 *) (src1 + off1) + (int) ix * 64 + 32 * (int) iq + (int) ir;
    device float        * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    const int    nrb    = (args.ne01 + (int) NSG * NR0 - 1) / ((int) NSG * NR0);
    const int    qs_off = 16 + 32 * (int) iq + 4 * (int) ir;
    const int    sc_off = 8 * (int) iq;
    const ushort sh_is  = 8 * is;

    for (int r0 = (int) tgpig.x; r0 < nrb; r0 += (int) ntg) {
        const int first_row = (r0 * (int) NSG + (int) sgitg) * NR0;
        if (first_row >= args.ne01) {
            break;
        }

        const int row0   = first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / SUBS : 0;

        device const char * x_base = src0 + (uint64_t) rr0 * args.nb01 + off0_b;
        const uint64_t row_step    = (uint64_t) SUBS * args.nb01;

        float sumf[RPS];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            sumf[rp] = 0.0f;
        }

        device const float4 * y4 = y4_init;

        #pragma clang loop unroll(disable)
        for (int ibl = ix; ibl < nb; ibl += NG) {
            const float4 y0 = y4[ 0];
            const float4 y1 = y4[ 8];
            const float4 y2 = y4[16];
            const float4 y3 = y4[24];
            const float sy0 = (y0.x + y0.y) + (y0.z + y0.w);
            const float sy1 = (y1.x + y1.y) + (y1.z + y1.w);
            const float sy2 = (y2.x + y2.y) + (y2.z + y2.w);
            const float sy3 = (y3.x + y3.y) + (y3.z + y3.w);

            device const char * xr = x_base + (uint64_t) ibl * sizeof(block_q2_K);

            uint qs4_b[RPS];
            uint scl_b[RPS];
            uint sch_b[RPS];
            uint dm_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                qs4_b[rp] = mv_ld_u32(xr + qs_off);
                scl_b[rp] = mv_ld_u32(xr + sc_off);
                sch_b[rp] = mv_ld_u32(xr + sc_off + 4);
                dm_b[rp]  = mv_ld_u32(xr + 80);
                xr += (rp < max_rp) ? row_step : 0;
            }

            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                const uint  q4    = qs4_b[rp];
                const uint  sc_lo = scl_b[rp];
                const uint  sc_hi = sch_b[rp];
                const half2 dm    = as_type<half2>(dm_b[rp]);

                const uint b0 = (sc_lo >> (sh_is +  0)) & 0xFFu;
                const uint b2 = (sc_lo >> (sh_is + 16)) & 0xFFu;
                const uint b4 = (sc_hi >> (sh_is +  0)) & 0xFFu;
                const uint b6 = (sc_hi >> (sh_is + 16)) & 0xFFu;

                const float p =
                    dot(float4(as_type<uchar4>( q4       & 0x03030303u)), y0) * (float) (b0 & 0xFu) +
                    dot(float4(as_type<uchar4>((q4 >> 2) & 0x03030303u)), y1) * (float) (b2 & 0xFu) +
                    dot(float4(as_type<uchar4>((q4 >> 4) & 0x03030303u)), y2) * (float) (b4 & 0xFu) +
                    dot(float4(as_type<uchar4>((q4 >> 6) & 0x03030303u)), y3) * (float) (b6 & 0xFu);
                const float m =
                    sy0 * (float) (b0 >> 4) +
                    sy1 * (float) (b2 >> 4) +
                    sy2 * (float) (b4 >> 4) +
                    sy3 * (float) (b6 >> 4);
                sumf[rp] = fma((float) dm.x, p, fma(-(float) dm.y, m, sumf[rp]));
            }

            y4 += NG * 64;
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const float tot = w64_reduce_subwave<LANES>(sumf[rp]);
            const int row = first_row + (int) rp * SUBS + (int) grp;
            if (lane == 0 && row < args.ne01) {
                dst_f32[row] = tot;
            }
        }
    }
}

DECL_MV_IQ_V2_W64(mxfp4,   l4,  v2_sw8r4,   8, 4)
DECL_MV_IQ_V2_W64(mxfp4,   l4,  v2_sw16r4, 16, 4)
DECL_MV_IQ_V2_W64(mxfp4,   l4,  v2_sw32r8, 32, 4)
DECL_MV_IQ_V2_W64(q2_K,    l16, v2_sw16r4, 16, 2)
DECL_MV_IQ_V2_W64(q2_K,    l16, v2_sw16r8, 16, 4)
DECL_MV_IQ_V2_W64(q2_K,    l16, v2_sw32r4, 32, 2)
