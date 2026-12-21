// Wave64 fused dense/shared-expert gate + up + GLU (SWIGLU / SWIGLU_OAI / SWIGLU_CLAMP) kernels.

#include "common.h"
#include "dequantize.h"

constant bool FC_dense_gu_align [[function_constant(FC_DENSE_GU_W64 + 0)]];

static inline uint dense_gu_ld_u32(device const void * p) {
    if (FC_dense_gu_align) {
        device const ushort * s = (device const ushort *) p;
        return (uint) s[0] | ((uint) s[1] << 16);
    }
    return *(device const uint *) p;
}

template<short LANES>
static inline float dense_gu_reduce_sw(float s) {
    if (LANES >= 64) { s += simd_shuffle_xor(s, 32); }
    if (LANES >= 32) { s += simd_shuffle_xor(s, 16); }
    if (LANES >= 16) { s += simd_shuffle_xor(s, 8); }
    if (LANES >=  8) { s += simd_shuffle_xor(s, 4); }
    s += simd_shuffle_xor(s, 2);
    s += simd_shuffle_xor(s, 1);
    return s;
}

// act: 0=swiglu, 1=swiglu_oai, 2=swiglu_clamp
static inline float dense_gu_apply_act(float g, float u, constant ggml_metal_kargs_dense_gu_w64 & args) {
    if (args.act == 0) {
        return (g / (1.0f + exp(-g))) * u;
    }
    if (args.act == 1) {
        const float gc = min(g, args.p1);
        const float uc = clamp(u, -args.p1, args.p1);
        return (gc / (1.0f + exp(-gc * args.p0))) * (1.0f + uc);
    }
    const float gc = min(g, args.p1);
    const float uc = clamp(u, -args.p1, args.p1);
    return (gc / (1.0f + exp(-gc))) * uc;
}

// --- Q8_0 ---
template<short LANES, short RPS>
static inline void dense_gu_q8_0_impl(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u,
        device const char * src1, device const float * scale, device char * dst,
        uint3 tgpig, ushort tiisg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 4;

    const int first_row = (int) tgpig.x * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 4;
    const short il   = lane % 4;
    const int   nb   = args.ne00 / QK8_0;
    const float sc   = args.has_scale != 0 ? scale[0] : 1.0f;

    device const block_q8_0 * ag[RPS];
    device const block_q8_0 * au[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int rr = min(first_row + (int) rp * SUBS + (int) grp, args.ne01 - 1);
        ag[rp] = (device const block_q8_0 *) (src0_g + (uint64_t) rr * args.nb01);
        au[rp] = (device const block_q8_0 *) (src0_u + (uint64_t) rr * args.up_nb01);
    }
    device const float4 * y4 = (device const float4 *) ((device const float *) src1 + (int) ix * QK8_0 + (int) il * 8);

    float sg[RPS], su[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) { sg[rp] = 0.0f; su[rp] = 0.0f; }

    #pragma clang loop unroll(disable)
    for (int ib = ix; ib < nb; ib += NG) {
        const float4 y0 = y4[0];
        const float4 y1 = y4[1];

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            device const int8_t * qs = ag[rp][ib].qs + (int) il * 8;
            const char4 q0 = as_type<char4>(dense_gu_ld_u32(qs + 0));
            const char4 q1 = as_type<char4>(dense_gu_ld_u32(qs + 4));
            sg[rp] += (float) ag[rp][ib].d * (dot(float4(q0.x, q0.y, q0.z, q0.w), y0) + dot(float4(q1.x, q1.y, q1.z, q1.w), y1));
        }
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            device const int8_t * qs = au[rp][ib].qs + (int) il * 8;
            const char4 q0 = as_type<char4>(dense_gu_ld_u32(qs + 0));
            const char4 q1 = as_type<char4>(dense_gu_ld_u32(qs + 4));
            su[rp] += (float) au[rp][ib].d * (dot(float4(q0.x, q0.y, q0.z, q0.w), y0) + dot(float4(q1.x, q1.y, q1.z, q1.w), y1));
        }

        y4 += NG * (QK8_0 / 4);
    }

    device float * pdst = (device float *) dst;
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int row = first_row + (int) rp * SUBS + (int) grp;
        const float tg = dense_gu_reduce_sw<LANES>(sg[rp]) * sc;
        const float tu = dense_gu_reduce_sw<LANES>(su[rp]) * sc;
        if (lane == 0 && row < args.ne01) {
            pdst[row] = dense_gu_apply_act(tg, tu, args);
        }
    }
}

[[host_name("kernel_dense_gu_q8_0_sw16_w64")]]
kernel void kernel_dense_gu_q8_0_sw16_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q8_0_impl<16, 1>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_q8_0_fw64r1_w64")]]
kernel void kernel_dense_gu_q8_0_fw64r1_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q8_0_impl<64, 1>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_q8_0_fw64r2_w64")]]
kernel void kernel_dense_gu_q8_0_fw64r2_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q8_0_impl<64, 2>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

// --- Q4_K ---
template<short LANES, short RPS>
static inline void dense_gu_q4_K_impl(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u,
        device const char * src1, device const float * scale, device char * dst,
        uint3 tgpig, ushort tiisg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const int first_row = (int) tgpig.x * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short iq   = sl / 8;
    const short ir   = sl % 8;
    const ushort shs = 16 * iq;
    const int   nb   = args.ne00 / QK_K;
    const float sc   = args.has_scale != 0 ? scale[0] : 1.0f;

    device const block_q4_K * ag[RPS];
    device const block_q4_K * au[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int rr = min(first_row + (int) rp * SUBS + (int) grp, args.ne01 - 1);
        ag[rp] = (device const block_q4_K *) (src0_g + (uint64_t) rr * args.nb01);
        au[rp] = (device const block_q4_K *) (src0_u + (uint64_t) rr * args.up_nb01);
    }
    device const float4 * y4 = (device const float4 *) src1 + (int) ix * (QK_K / 4) + 16 * (int) iq + (int) ir;
    const int q_off = 32 * (int) iq + 4 * (int) ir;

    float sg[RPS], su[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) { sg[rp] = 0.0f; su[rp] = 0.0f; }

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

        FOR_UNROLL (short k = 0; k < 2; ++k) {
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                device const block_q4_K * xb = k == 0 ? &ag[rp][ib] : &au[rp][ib];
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

                const float v = dm0 * (dot(float4(u1a), y0) * (float) (sc_lo & 0xffu) +
                                       dot(float4(u1b), y1) * (float) (sc_lo >> 8)    +
                                       dot(float4(u2a), y2) * (float) (sc_hi & 0xffu) +
                                       dot(float4(u2b), y3) * (float) (sc_hi >> 8))
                              - dm1 * (sy0 * (float) (mn_lo & 0xffu) +
                                       sy1 * (float) (mn_lo >> 8)    +
                                       sy2 * (float) (mn_hi & 0xffu) +
                                       sy3 * (float) (mn_hi >> 8));
                if (k == 0) { sg[rp] += v; } else { su[rp] += v; }
            }
        }

        y4 += NG * (QK_K / 4);
    }

    device float * pdst = (device float *) dst;
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int row = first_row + (int) rp * SUBS + (int) grp;
        const float tg = dense_gu_reduce_sw<LANES>(sg[rp]) * sc;
        const float tu = dense_gu_reduce_sw<LANES>(su[rp]) * sc;
        if (lane == 0 && row < args.ne01) {
            pdst[row] = dense_gu_apply_act(tg, tu, args);
        }
    }
}

[[host_name("kernel_dense_gu_q4_K_sw16_w64")]]
kernel void kernel_dense_gu_q4_K_sw16_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q4_K_impl<16, 1>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_q4_K_fw64r1_w64")]]
kernel void kernel_dense_gu_q4_K_fw64r1_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q4_K_impl<64, 1>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_q4_K_fw64r2_w64")]]
kernel void kernel_dense_gu_q4_K_fw64r2_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q4_K_impl<64, 2>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

// --- Q5_K ---
template<short LANES, short RPS>
static inline void dense_gu_q5_K_impl(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u,
        device const char * src1, device const float * scale, device char * dst,
        uint3 tgpig, ushort tiisg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const int first_row = (int) tgpig.x * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short iq   = sl / 8;
    const short ir   = sl % 8;
    const ushort shs = 16 * iq;
    const ushort hsh = 2 * iq;
    const int   nb   = args.ne00 / QK_K;
    const float sc   = args.has_scale != 0 ? scale[0] : 1.0f;

    device const block_q5_K * ag[RPS];
    device const block_q5_K * au[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int rr = min(first_row + (int) rp * SUBS + (int) grp, args.ne01 - 1);
        ag[rp] = (device const block_q5_K *) (src0_g + (uint64_t) rr * args.nb01);
        au[rp] = (device const block_q5_K *) (src0_u + (uint64_t) rr * args.up_nb01);
    }
    device const float4 * y4 = (device const float4 *) src1 + (int) ix * (QK_K / 4) + 16 * (int) iq + (int) ir;
    const int q_off  = 32 * (int) iq + 4 * (int) ir;
    const int qh_off = 4 * (int) ir;

    float sg[RPS], su[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) { sg[rp] = 0.0f; su[rp] = 0.0f; }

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

        FOR_UNROLL (short k = 0; k < 2; ++k) {
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                device const block_q5_K * xb = k == 0 ? &ag[rp][ib] : &au[rp][ib];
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

                const uint qh_u = (*(device const uint *) (xb->qh + qh_off) >> hsh) & 0x33333333u;
                const uint q1_u = *(device const uint *) (xb->qs + q_off);
                const uint q2_u = *(device const uint *) (xb->qs + q_off + 64);

                const uchar4 u1a = as_type<uchar4>(( q1_u       & 0x0f0f0f0fu) | ((qh_u & 0x01010101u) << 4));
                const uchar4 u1b = as_type<uchar4>(((q1_u >> 4) & 0x0f0f0f0fu) | ((qh_u & 0x02020202u) << 3));
                const uchar4 u2a = as_type<uchar4>(( q2_u       & 0x0f0f0f0fu) | ( qh_u & 0x10101010u      ));
                const uchar4 u2b = as_type<uchar4>(((q2_u >> 4) & 0x0f0f0f0fu) | ((qh_u & 0x20202020u) >> 1));

                const float v = dm0 * (dot(float4(u1a), y0) * (float) (sc_lo & 0xffu) +
                                       dot(float4(u1b), y1) * (float) (sc_lo >> 8)    +
                                       dot(float4(u2a), y2) * (float) (sc_hi & 0xffu) +
                                       dot(float4(u2b), y3) * (float) (sc_hi >> 8))
                              - dm1 * (sy0 * (float) (mn_lo & 0xffu) +
                                       sy1 * (float) (mn_lo >> 8)    +
                                       sy2 * (float) (mn_hi & 0xffu) +
                                       sy3 * (float) (mn_hi >> 8));
                if (k == 0) { sg[rp] += v; } else { su[rp] += v; }
            }
        }

        y4 += NG * (QK_K / 4);
    }

    device float * pdst = (device float *) dst;
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int row = first_row + (int) rp * SUBS + (int) grp;
        const float tg = dense_gu_reduce_sw<LANES>(sg[rp]) * sc;
        const float tu = dense_gu_reduce_sw<LANES>(su[rp]) * sc;
        if (lane == 0 && row < args.ne01) {
            pdst[row] = dense_gu_apply_act(tg, tu, args);
        }
    }
}

[[host_name("kernel_dense_gu_q5_K_sw16_w64")]]
kernel void kernel_dense_gu_q5_K_sw16_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q5_K_impl<16, 1>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_q5_K_fw64r1_w64")]]
kernel void kernel_dense_gu_q5_K_fw64r1_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q5_K_impl<64, 1>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_q5_K_fw64r2_w64")]]
kernel void kernel_dense_gu_q5_K_fw64r2_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q5_K_impl<64, 2>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

// --- Q6_K ---
template<short LANES, short RPS>
static inline void dense_gu_q6_K_impl(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u,
        device const char * src1, device const float * scale, device char * dst,
        uint3 tgpig, ushort tiisg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 16;

    const int first_row = (int) tgpig.x * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 16;
    const short sl   = lane % 16;
    const short ip   = sl / 8;
    const short il   = sl % 8;
    const short l0   = 4 * il;
    const short is   = 8 * ip + l0 / 16;
    const int   q_offset_l = 64 * (int) ip + (int) l0;
    const int   q_offset_h = 32 * (int) ip + (int) l0;
    const int   nb   = args.ne00 / QK_K;
    const float sc_g = args.has_scale != 0 ? scale[0] : 1.0f;

    device const block_q6_K * ag[RPS];
    device const block_q6_K * au[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int rr = min(first_row + (int) rp * SUBS + (int) grp, args.ne01 - 1);
        ag[rp] = (device const block_q6_K *) (src0_g + (uint64_t) rr * args.nb01);
        au[rp] = (device const block_q6_K *) (src0_u + (uint64_t) rr * args.up_nb01);
    }
    device const float4 * y4 = (device const float4 *) src1 + (int) ix * (QK_K / 4) + 32 * (int) ip + (int) il;

    float sg[RPS], su[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) { sg[rp] = 0.0f; su[rp] = 0.0f; }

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

        FOR_UNROLL (short k = 0; k < 2; ++k) {
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                device const block_q6_K * xb = k == 0 ? &ag[rp][ib] : &au[rp][ib];
                const uint w1 = dense_gu_ld_u32(xb->ql + q_offset_l);
                const uint w2 = dense_gu_ld_u32(xb->ql + q_offset_l + 32);
                const uint wh = dense_gu_ld_u32(xb->qh + q_offset_h);

                const uchar4 u0 = as_type<uchar4>(( w1       & 0x0f0f0f0fu) | ((wh & 0x03030303u) << 4));
                const uchar4 u1 = as_type<uchar4>(( w2       & 0x0f0f0f0fu) | ((wh & 0x0c0c0c0cu) << 2));
                const uchar4 u2 = as_type<uchar4>(((w1 >> 4) & 0x0f0f0f0fu) | ( wh & 0x30303030u      ));
                const uchar4 u3 = as_type<uchar4>(((w2 >> 4) & 0x0f0f0f0fu) | ((wh & 0xc0c0c0c0u) >> 2));

                device const int8_t * sc = xb->scales + is;

                const float v = (float) xb->d * (
                    (dot(float4(u0), y0) - 32.0f * sy0) * (float) sc[0] +
                    (dot(float4(u1), y1) - 32.0f * sy1) * (float) sc[2] +
                    (dot(float4(u2), y2) - 32.0f * sy2) * (float) sc[4] +
                    (dot(float4(u3), y3) - 32.0f * sy3) * (float) sc[6]);
                if (k == 0) { sg[rp] += v; } else { su[rp] += v; }
            }
        }

        y4 += NG * (QK_K / 4);
    }

    device float * pdst = (device float *) dst;
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int row = first_row + (int) rp * SUBS + (int) grp;
        const float tg = dense_gu_reduce_sw<LANES>(sg[rp]) * sc_g;
        const float tu = dense_gu_reduce_sw<LANES>(su[rp]) * sc_g;
        if (lane == 0 && row < args.ne01) {
            pdst[row] = dense_gu_apply_act(tg, tu, args);
        }
    }
}

[[host_name("kernel_dense_gu_q6_K_sw16_w64")]]
kernel void kernel_dense_gu_q6_K_sw16_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q6_K_impl<16, 1>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_q6_K_fw64r1_w64")]]
kernel void kernel_dense_gu_q6_K_fw64r1_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q6_K_impl<64, 1>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_q6_K_fw64r2_w64")]]
kernel void kernel_dense_gu_q6_K_fw64r2_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_q6_K_impl<64, 2>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

// --- IQ4_NL ---
template<short LANES, short RPS>
static inline void dense_gu_iq4_nl_impl(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u,
        device const char * src1, device const float * scale, device char * dst,
        threadgroup float * lut, uint3 tgpig, ushort tiisg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 4;

    const int first_row = (int) tgpig.x * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    if (tiisg < 16) {
        lut[tiisg] = kvalues_iq4nl_f[tiisg];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 4;
    const short hl   = lane % 4;
    const int   nb   = args.ne00 / QK4_NL;
    const float sc   = args.has_scale != 0 ? scale[0] : 1.0f;

    device const block_iq4_nl * ag[RPS];
    device const block_iq4_nl * au[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int rr = min(first_row + (int) rp * SUBS + (int) grp, args.ne01 - 1);
        ag[rp] = (device const block_iq4_nl *) (src0_g + (uint64_t) rr * args.nb01);
        au[rp] = (device const block_iq4_nl *) (src0_u + (uint64_t) rr * args.up_nb01);
    }
    device const float * yf = (device const float *) src1 + (int) ix * QK4_NL + (int) hl * 4;

    float sg[RPS], su[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) { sg[rp] = 0.0f; su[rp] = 0.0f; }

    #pragma clang loop unroll(disable)
    for (int ib = ix; ib < nb; ib += NG) {
        const float4 y0 = *(device const float4 *) (yf +  0);
        const float4 y1 = *(device const float4 *) (yf + 16);

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            device const block_iq4_nl & xb = ag[rp][ib];
            const uint32_t w = dense_gu_ld_u32(xb.qs + 4 * (int) hl);
            const uchar4 lo  = as_type<uchar4>( w       & 0x0f0f0f0fu);
            const uchar4 hi  = as_type<uchar4>((w >> 4) & 0x0f0f0f0fu);
            sg[rp] += (float) xb.d * (dot(float4(lut[lo.x], lut[lo.y], lut[lo.z], lut[lo.w]), y0) +
                                      dot(float4(lut[hi.x], lut[hi.y], lut[hi.z], lut[hi.w]), y1));
        }
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            device const block_iq4_nl & xb = au[rp][ib];
            const uint32_t w = dense_gu_ld_u32(xb.qs + 4 * (int) hl);
            const uchar4 lo  = as_type<uchar4>( w       & 0x0f0f0f0fu);
            const uchar4 hi  = as_type<uchar4>((w >> 4) & 0x0f0f0f0fu);
            su[rp] += (float) xb.d * (dot(float4(lut[lo.x], lut[lo.y], lut[lo.z], lut[lo.w]), y0) +
                                      dot(float4(lut[hi.x], lut[hi.y], lut[hi.z], lut[hi.w]), y1));
        }

        yf += NG * QK4_NL;
    }

    device float * pdst = (device float *) dst;
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int row = first_row + (int) rp * SUBS + (int) grp;
        const float tg = dense_gu_reduce_sw<LANES>(sg[rp]) * sc;
        const float tu = dense_gu_reduce_sw<LANES>(su[rp]) * sc;
        if (lane == 0 && row < args.ne01) {
            pdst[row] = dense_gu_apply_act(tg, tu, args);
        }
    }
}

[[host_name("kernel_dense_gu_iq4_nl_sw16_w64")]]
kernel void kernel_dense_gu_iq4_nl_sw16_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float lut[16];
    dense_gu_iq4_nl_impl<16, 1>(args, src0_g, src0_u, src1, scale, dst, lut, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_iq4_nl_fw64r1_w64")]]
kernel void kernel_dense_gu_iq4_nl_fw64r1_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float lut[16];
    dense_gu_iq4_nl_impl<64, 1>(args, src0_g, src0_u, src1, scale, dst, lut, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_iq4_nl_fw64r2_w64")]]
kernel void kernel_dense_gu_iq4_nl_fw64r2_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    threadgroup float lut[16];
    dense_gu_iq4_nl_impl<64, 2>(args, src0_g, src0_u, src1, scale, dst, lut, tgpig, tiisg);
}

// --- NVFP4 ---
template<short LANES, short RPS>
static inline void dense_gu_nvfp4_impl(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u,
        device const char * src1, device const float * scale, device char * dst,
        uint3 tgpig, ushort tiisg) {
    constexpr short SUBS = 64 / LANES;
    constexpr short NR0  = SUBS * RPS;
    constexpr short NG   = LANES / 8;

    const int first_row = (int) tgpig.x * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    const short grp  = tiisg / LANES;
    const short lane = tiisg % LANES;
    const short ix   = lane / 8;
    const short hl   = lane % 8;
    const short sb   = hl / 2;
    const short hs   = hl % 2;
    const int   nb   = args.ne00 / QK_NVFP4;
    const float sc   = args.has_scale != 0 ? scale[0] : 1.0f;

    device const block_nvfp4 * ag[RPS];
    device const block_nvfp4 * au[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int rr = min(first_row + (int) rp * SUBS + (int) grp, args.ne01 - 1);
        ag[rp] = (device const block_nvfp4 *) (src0_g + (uint64_t) rr * args.nb01);
        au[rp] = (device const block_nvfp4 *) (src0_u + (uint64_t) rr * args.up_nb01);
    }
    device const float * yf = (device const float *) src1 + (int) ix * QK_NVFP4 + (int) sb * 16 + (int) hs * 4;

    float sg[RPS], su[RPS];
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) { sg[rp] = 0.0f; su[rp] = 0.0f; }

    #pragma clang loop unroll(disable)
    for (int ib = ix; ib < nb; ib += NG) {
        const float4 y0 = *(device const float4 *) (yf + 0);
        const float4 y1 = *(device const float4 *) (yf + 8);

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            device const block_nvfp4 & xb = ag[rp][ib];
            const uint32_t w  = *(device const uint32_t *) (xb.qs + 4 * (int) hl);
            const float2   a0 = e2m1_pk2(w      );
            const float2   b0 = e2m1_pk2(w >>  8);
            const float2   a1 = e2m1_pk2(w >>  4);
            const float2   b1 = e2m1_pk2(w >> 12);
            const float    d  = ue4m3_to_fp32_s14(xb.d[(int) sb]);
            sg[rp] += d * (dot(float4(a0.x, b0.x, a0.y, b0.y), y0) + dot(float4(a1.x, b1.x, a1.y, b1.y), y1));
        }
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            device const block_nvfp4 & xb = au[rp][ib];
            const uint32_t w  = *(device const uint32_t *) (xb.qs + 4 * (int) hl);
            const float2   a0 = e2m1_pk2(w      );
            const float2   b0 = e2m1_pk2(w >>  8);
            const float2   a1 = e2m1_pk2(w >>  4);
            const float2   b1 = e2m1_pk2(w >> 12);
            const float    d  = ue4m3_to_fp32_s14(xb.d[(int) sb]);
            su[rp] += d * (dot(float4(a0.x, b0.x, a0.y, b0.y), y0) + dot(float4(a1.x, b1.x, a1.y, b1.y), y1));
        }

        yf += NG * QK_NVFP4;
    }

    device float * pdst = (device float *) dst;
    FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
        const int row = first_row + (int) rp * SUBS + (int) grp;
        const float tg = dense_gu_reduce_sw<LANES>(sg[rp]) * sc;
        const float tu = dense_gu_reduce_sw<LANES>(su[rp]) * sc;
        if (lane == 0 && row < args.ne01) {
            pdst[row] = dense_gu_apply_act(tg, tu, args);
        }
    }
}

[[host_name("kernel_dense_gu_nvfp4_sw16_w64")]]
kernel void kernel_dense_gu_nvfp4_sw16_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_nvfp4_impl<16, 1>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_nvfp4_fw64r1_w64")]]
kernel void kernel_dense_gu_nvfp4_fw64r1_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_nvfp4_impl<64, 1>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

[[host_name("kernel_dense_gu_nvfp4_fw64r2_w64")]]
kernel void kernel_dense_gu_nvfp4_fw64r2_w64(
        constant ggml_metal_kargs_dense_gu_w64 & args,
        device const char * src0_g, device const char * src0_u, device const char * src1,
        device const float * scale, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    dense_gu_nvfp4_impl<64, 2>(args, src0_g, src0_u, src1, scale, dst, tgpig, tiisg);
}

// --- Fused Qwen4 HC_UP_PRE_GATED: SCALE(1/hc) + SILU + MUL_MAT(w_up, lo) + DSV4_HC_PRE_GATED ---
// 1 wave64 per (channel e, token it): loads silu(lo * in_scale) into LDS, each 16-lane subwave
// computes dot(w_up[s*n_embd + e], lo_act) for stream s in 0..3, applies sigmoid(g_s) * xn[s,e],
// and reduces across the 4 streams via 2 shuffle_xors (zero gate buffer materialization).

static inline void hc_up_load_lo_act(
        constant ggml_metal_kargs_hc_up_pre_gated & args,
        device const char * src_lo,
        int it,
        ushort tiisg,
        threadgroup float * lo_act) {
    device const float * lp = (device const float *) (src_lo + (uint64_t) it * args.nb_lo1);
    for (int j = (int) tiisg; j < args.lr; j += 64) {
        const float v = lp[j] * args.in_scale;
        lo_act[j] = v / (1.0f + exp(-v));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

static inline void hc_up_finish_stream(
        constant ggml_metal_kargs_hc_up_pre_gated & args,
        device const char * src_xn,
        device       char * dst,
        int e, int it, short s, short lane,
        float g_part) {
    const float g = dense_gu_reduce_sw<16>(g_part);
    float vs = 0.0f;
    if (lane == 0) {
        const float xnv = *(device const float *) (src_xn + (uint64_t) it * args.nb_xn2 + (uint64_t) s * args.nb_xn1 + (uint64_t) e * sizeof(float));
        vs = xnv / (1.0f + exp(-g));
    }
    vs += simd_shuffle_xor(vs, 16);
    vs += simd_shuffle_xor(vs, 32);
    if (s == 0 && lane == 0) {
        *(device float *) (dst + (uint64_t) it * args.nb_d1 + (uint64_t) e * sizeof(float)) = vs * args.pre_scale;
    }
}

[[host_name("kernel_hc_up_pre_gated_q4_K_w64")]]
kernel void kernel_hc_up_pre_gated_q4_K_w64(
        constant ggml_metal_kargs_hc_up_pre_gated & args,
        device const char * w_up, device const char * src_lo, device const char * src_xn, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float lo_act[1024];
    const int e  = (int) tgpig.x;
    const int it = (int) tgpig.y;
    hc_up_load_lo_act(args, src_lo, it, tiisg, lo_act);

    const short s    = tiisg >> 4;
    const short lane = tiisg & 15;
    const short iq   = lane >> 3;
    const short ir   = lane & 7;
    const ushort shs = 16 * iq;
    const int q_off  = 32 * (int) iq + 4 * (int) ir;
    const int nb     = args.lr / QK_K;

    device const block_q4_K * row = (device const block_q4_K *) (w_up + (uint64_t) (s * args.n_embd + e) * args.nb_w1);
    threadgroup const float4 * y4 = (threadgroup const float4 *) lo_act + 16 * (int) iq + (int) ir;

    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const float4 y0 = y4[ 0];
        const float4 y1 = y4[ 8];
        const float4 y2 = y4[32];
        const float4 y3 = y4[40];

        const float sy0 = (y0.x + y0.y) + (y0.z + y0.w);
        const float sy1 = (y1.x + y1.y) + (y1.z + y1.w);
        const float sy2 = (y2.x + y2.y) + (y2.z + y2.w);
        const float sy3 = (y3.x + y3.y) + (y3.z + y3.w);

        device const block_q4_K * xb = &row[ib];
        const uint4 hdr = *(device const uint4 *) xb;
        const half2 dm  = as_type<half2>(hdr.x);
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

        sum += (float) dm.x * (dot(float4(u1a), y0) * (float) (sc_lo & 0xffu) +
                               dot(float4(u1b), y1) * (float) (sc_lo >> 8)    +
                               dot(float4(u2a), y2) * (float) (sc_hi & 0xffu) +
                               dot(float4(u2b), y3) * (float) (sc_hi >> 8))
             - (float) dm.y * (sy0 * (float) (mn_lo & 0xffu) +
                               sy1 * (float) (mn_lo >> 8)    +
                               sy2 * (float) (mn_hi & 0xffu) +
                               sy3 * (float) (mn_hi >> 8));
        y4 += QK_K / 4;
    }

    hc_up_finish_stream(args, src_xn, dst, e, it, s, lane, sum);
}

[[host_name("kernel_hc_up_pre_gated_q5_K_w64")]]
kernel void kernel_hc_up_pre_gated_q5_K_w64(
        constant ggml_metal_kargs_hc_up_pre_gated & args,
        device const char * w_up, device const char * src_lo, device const char * src_xn, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float lo_act[1024];
    const int e  = (int) tgpig.x;
    const int it = (int) tgpig.y;
    hc_up_load_lo_act(args, src_lo, it, tiisg, lo_act);

    const short s    = tiisg >> 4;
    const short lane = tiisg & 15;
    const short iq   = lane >> 3;
    const short ir   = lane & 7;
    const ushort shs = 16 * iq;
    const int q_off  = 32 * (int) iq + 4 * (int) ir;
    const int h_off  = 4 * (int) ir;
    const uchar hm1  = (uchar) (1u << (2 * (int) iq));
    const uchar hm2  = (uchar) (2u << (2 * (int) iq));
    const uchar hm3  = (uchar) (16u << (2 * (int) iq));
    const uchar hm4  = (uchar) (32u << (2 * (int) iq));
    const int nb     = args.lr / QK_K;

    device const block_q5_K * row = (device const block_q5_K *) (w_up + (uint64_t) (s * args.n_embd + e) * args.nb_w1);
    threadgroup const float4 * y4 = (threadgroup const float4 *) lo_act + 16 * (int) iq + (int) ir;

    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const float4 y0 = y4[ 0];
        const float4 y1 = y4[ 8];
        const float4 y2 = y4[32];
        const float4 y3 = y4[40];

        const float sy0 = (y0.x + y0.y) + (y0.z + y0.w);
        const float sy1 = (y1.x + y1.y) + (y1.z + y1.w);
        const float sy2 = (y2.x + y2.y) + (y2.z + y2.w);
        const float sy3 = (y3.x + y3.y) + (y3.z + y3.w);

        device const block_q5_K * xb = &row[ib];
        const uint4 hdr = *(device const uint4 *) xb;
        const half2 dm  = as_type<half2>(hdr.x);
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
        const uchar4 qh = *(device const uchar4 *) (xb->qh + h_off);

        const float4 u1a = float4(as_type<uchar4>( q1_u       & 0x0f0f0f0fu)) + select(float4(0.0f), float4(16.0f), (qh & hm1) != 0);
        const float4 u1b = float4(as_type<uchar4>((q1_u >> 4) & 0x0f0f0f0fu)) + select(float4(0.0f), float4(16.0f), (qh & hm2) != 0);
        const float4 u2a = float4(as_type<uchar4>( q2_u       & 0x0f0f0f0fu)) + select(float4(0.0f), float4(16.0f), (qh & hm3) != 0);
        const float4 u2b = float4(as_type<uchar4>((q2_u >> 4) & 0x0f0f0f0fu)) + select(float4(0.0f), float4(16.0f), (qh & hm4) != 0);

        sum += (float) dm.x * (dot(u1a, y0) * (float) (sc_lo & 0xffu) +
                               dot(u1b, y1) * (float) (sc_lo >> 8)    +
                               dot(u2a, y2) * (float) (sc_hi & 0xffu) +
                               dot(u2b, y3) * (float) (sc_hi >> 8))
             - (float) dm.y * (sy0 * (float) (mn_lo & 0xffu) +
                               sy1 * (float) (mn_lo >> 8)    +
                               sy2 * (float) (mn_hi & 0xffu) +
                               sy3 * (float) (mn_hi >> 8));
        y4 += QK_K / 4;
    }

    hc_up_finish_stream(args, src_xn, dst, e, it, s, lane, sum);
}

[[host_name("kernel_hc_up_pre_gated_q6_K_w64")]]
kernel void kernel_hc_up_pre_gated_q6_K_w64(
        constant ggml_metal_kargs_hc_up_pre_gated & args,
        device const char * w_up, device const char * src_lo, device const char * src_xn, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float lo_act[1024];
    const int e  = (int) tgpig.x;
    const int it = (int) tgpig.y;
    hc_up_load_lo_act(args, src_lo, it, tiisg, lo_act);

    const short s    = tiisg >> 4;
    const short lane = tiisg & 15;
    const short ip   = lane >> 3;
    const short il   = lane & 7;
    const short l0   = 4 * il;
    const short is   = 8 * ip + l0 / 16;
    const int q_offset_l = 64 * (int) ip + (int) l0;
    const int q_offset_h = 32 * (int) ip + (int) l0;
    const int nb     = args.lr / QK_K;

    device const block_q6_K * row = (device const block_q6_K *) (w_up + (uint64_t) (s * args.n_embd + e) * args.nb_w1);
    threadgroup const float4 * y4 = (threadgroup const float4 *) lo_act + 32 * (int) ip + (int) il;

    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const float4 y0 = y4[ 0];
        const float4 y1 = y4[ 8];
        const float4 y2 = y4[16];
        const float4 y3 = y4[24];

        const float sy0 = (y0.x + y0.y) + (y0.z + y0.w);
        const float sy1 = (y1.x + y1.y) + (y1.z + y1.w);
        const float sy2 = (y2.x + y2.y) + (y2.z + y2.w);
        const float sy3 = (y3.x + y3.y) + (y3.z + y3.w);

        device const block_q6_K * xb = &row[ib];
        const uint w1 = dense_gu_ld_u32(xb->ql + q_offset_l);
        const uint w2 = dense_gu_ld_u32(xb->ql + q_offset_l + 32);
        const uint wh = dense_gu_ld_u32(xb->qh + q_offset_h);

        const uchar4 u0 = as_type<uchar4>(( w1       & 0x0f0f0f0fu) | ((wh & 0x03030303u) << 4));
        const uchar4 u1 = as_type<uchar4>(( w2       & 0x0f0f0f0fu) | ((wh & 0x0c0c0c0cu) << 2));
        const uchar4 u2 = as_type<uchar4>(((w1 >> 4) & 0x0f0f0f0fu) | ( wh & 0x30303030u      ));
        const uchar4 u3 = as_type<uchar4>(((w2 >> 4) & 0x0f0f0f0fu) | ((wh & 0xc0c0c0c0u) >> 2));

        device const int8_t * sc = xb->scales + is;
        sum += (float) xb->d * (
            (dot(float4(u0), y0) - 32.0f * sy0) * (float) sc[0] +
            (dot(float4(u1), y1) - 32.0f * sy1) * (float) sc[2] +
            (dot(float4(u2), y2) - 32.0f * sy2) * (float) sc[4] +
            (dot(float4(u3), y3) - 32.0f * sy3) * (float) sc[6]);
        y4 += QK_K / 4;
    }

    hc_up_finish_stream(args, src_xn, dst, e, it, s, lane, sum);
}

[[host_name("kernel_hc_up_pre_gated_q8_0_w64")]]
kernel void kernel_hc_up_pre_gated_q8_0_w64(
        constant ggml_metal_kargs_hc_up_pre_gated & args,
        device const char * w_up, device const char * src_lo, device const char * src_xn, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float lo_act[1024];
    const int e  = (int) tgpig.x;
    const int it = (int) tgpig.y;
    hc_up_load_lo_act(args, src_lo, it, tiisg, lo_act);

    const short s    = tiisg >> 4;
    const short lane = tiisg & 15;
    const short ix   = lane >> 2;
    const short il   = lane & 3;
    const int nb     = args.lr / QK8_0;

    device const block_q8_0 * row = (device const block_q8_0 *) (w_up + (uint64_t) (s * args.n_embd + e) * args.nb_w1);
    threadgroup const float4 * y4 = (threadgroup const float4 *) (lo_act + (int) ix * QK8_0 + (int) il * 8);

    float sum = 0.0f;
    for (int ib = ix; ib < nb; ib += 4) {
        device const int8_t * qs = row[ib].qs + (int) il * 8;
        const char4 q0 = as_type<char4>(dense_gu_ld_u32(qs + 0));
        const char4 q1 = as_type<char4>(dense_gu_ld_u32(qs + 4));
        sum += (float) row[ib].d * (dot(float4(q0.x, q0.y, q0.z, q0.w), y4[0]) +
                                    dot(float4(q1.x, q1.y, q1.z, q1.w), y4[1]));
        y4 += 4 * (QK8_0 / 4);
    }

    hc_up_finish_stream(args, src_xn, dst, e, it, s, lane, sum);
}

template <typename T4>
static inline void hc_up_dense_impl(
        constant ggml_metal_kargs_hc_up_pre_gated & args,
        device const char * w_up, device const char * src_lo, device const char * src_xn, device char * dst,
        uint3 tgpig, ushort tiisg, threadgroup float * lo_act) {
    const int e  = (int) tgpig.x;
    const int it = (int) tgpig.y;
    hc_up_load_lo_act(args, src_lo, it, tiisg, lo_act);

    const short s    = tiisg >> 4;
    const short lane = tiisg & 15;
    const int n4     = args.lr >> 2;

    device const T4 * wp = (device const T4 *) (w_up + (uint64_t) (s * args.n_embd + e) * args.nb_w1);
    threadgroup const float4 * y4 = (threadgroup const float4 *) lo_act;

    float sum = 0.0f;
    for (int k = (int) lane; k < n4; k += 16) {
        sum += dot(float4(wp[k]), y4[k]);
    }

    hc_up_finish_stream(args, src_xn, dst, e, it, s, lane, sum);
}

[[host_name("kernel_hc_up_pre_gated_f32_w64")]]
kernel void kernel_hc_up_pre_gated_f32_w64(
        constant ggml_metal_kargs_hc_up_pre_gated & args,
        device const char * w_up, device const char * src_lo, device const char * src_xn, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float lo_act[1024];
    hc_up_dense_impl<float4>(args, w_up, src_lo, src_xn, dst, tgpig, tiisg, lo_act);
}

[[host_name("kernel_hc_up_pre_gated_f16_w64")]]
kernel void kernel_hc_up_pre_gated_f16_w64(
        constant ggml_metal_kargs_hc_up_pre_gated & args,
        device const char * w_up, device const char * src_lo, device const char * src_xn, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float lo_act[1024];
    hc_up_dense_impl<half4>(args, w_up, src_lo, src_xn, dst, tgpig, tiisg, lo_act);
}

[[host_name("kernel_hc_up_pre_gated_bf16e_w64")]]
kernel void kernel_hc_up_pre_gated_bf16e_w64(
        constant ggml_metal_kargs_hc_up_pre_gated & args,
        device const char * w_up, device const char * src_lo, device const char * src_xn, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float lo_act[1024];
    hc_up_dense_impl<bf16e4>(args, w_up, src_lo, src_xn, dst, tgpig, tiisg, lo_act);
}

// --- MiniMax MSA fused block scorer: GET_ROWS + MUL_MAT + ADD(pm) + POOL_2D(MAX) + ADD(bias) ---
// 1 wave64 per (block, token, head): 16 subwaves of 4 lanes score positions in parallel.

template<int KTYPE> // 0=f32, 1=f16, 2=q8_0
static inline void msa_block_score_impl(
        constant ggml_metal_kargs_msa_block_score & args,
        device const char    * ik,
        device const int32_t * psl,
        device const char    * iq,
        device const char    * pm_src,
        device const char    * bias_src,
        device       char    * dst,
        uint3  tgpig,
        ushort tiisg,
        threadgroup float    * sq) {
    const int b = (int) tgpig.x;
    const int t = (int) tgpig.y;
    const int h = (int) tgpig.z;
    if (b >= args.nblk || t >= args.T || h >= args.Hd) {
        return;
    }

    device const float * qptr = (device const float *) (iq + (uint64_t) t * args.nbq1 + (uint64_t) h * args.nbq2);
    for (int i = (int) tiisg; i < args.D; i += 64) {
        sq[i] = qptr[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const short row_sub = tiisg >> 2;
    const short lane4   = tiisg & 3;

    device const float * pm_row = (device const float *) (pm_src + (uint64_t) t * args.nbpm1);

    float best = -INFINITY;
    const int p_base = b * args.blk;
    const int n4     = args.D >> 2;
    const int nb_h   = args.D >> 4; // 16-element half-blocks for Q8_0

    for (int j = (int) row_sub; j < args.blk; j += 16) {
        const int   p  = p_base + j;
        const float pm = pm_row[p];
        if (pm > -INFINITY) {
            const int32_t slot = psl[p];
            if (slot >= 0 && slot < args.n_kv) {
                float acc = 0.0f;
                if (KTYPE == 2) {
                    device const block_q8_0 * row_k = (device const block_q8_0 *) (ik + (uint64_t) slot * args.nbk1);
                    for (int hb = (int) lane4; hb < nb_h; hb += 4) {
                        device const block_q8_0 * bk = row_k + (hb >> 1);
                        device const int8_t     * qs = bk->qs + ((hb & 1) << 4);
                        const char4 c0 = as_type<char4>(dense_gu_ld_u32(qs +  0));
                        const char4 c1 = as_type<char4>(dense_gu_ld_u32(qs +  4));
                        const char4 c2 = as_type<char4>(dense_gu_ld_u32(qs +  8));
                        const char4 c3 = as_type<char4>(dense_gu_ld_u32(qs + 12));
                        threadgroup const float4 * q4 = (threadgroup const float4 *) (sq + (hb << 4));
                        const float ld = dot(float4(c0), q4[0]) + dot(float4(c1), q4[1]) +
                                         dot(float4(c2), q4[2]) + dot(float4(c3), q4[3]);
                        acc += (float) bk->d * ld;
                    }
                } else if (KTYPE == 1) {
                    device const half4 * k4 = (device const half4 *) (ik + (uint64_t) slot * args.nbk1);
                    threadgroup const float4 * q4 = (threadgroup const float4 *) sq;
                    for (int c = (int) lane4; c < n4; c += 4) {
                        acc += dot(float4(k4[c]), q4[c]);
                    }
                } else {
                    device const float4 * k4 = (device const float4 *) (ik + (uint64_t) slot * args.nbk1);
                    threadgroup const float4 * q4 = (threadgroup const float4 *) sq;
                    for (int c = (int) lane4; c < n4; c += 4) {
                        acc += dot(k4[c], q4[c]);
                    }
                }
                acc += simd_shuffle_xor(acc, 2);
                acc += simd_shuffle_xor(acc, 1);
                if (lane4 == 0) {
                    best = max(best, acc + pm);
                }
            }
        }
    }

    best = simd_max(best);
    if (tiisg == 0) {
        device const float * bias_row = (device const float *) (bias_src + (uint64_t) t * args.nbb1);
        device       float * dst_row  = (device       float *) (dst      + (uint64_t) t * args.nb1 + (uint64_t) h * args.nb2);
        dst_row[b] = best + bias_row[b];
    }
}

[[host_name("kernel_msa_block_score_f32_w64")]]
kernel void kernel_msa_block_score_f32_w64(
        constant ggml_metal_kargs_msa_block_score & args,
        device const char * ik, device const int32_t * psl, device const char * iq,
        device const char * pm_src, device const char * bias_src, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float sq[256];
    msa_block_score_impl<0>(args, ik, psl, iq, pm_src, bias_src, dst, tgpig, tiisg, sq);
}

[[host_name("kernel_msa_block_score_f16_w64")]]
kernel void kernel_msa_block_score_f16_w64(
        constant ggml_metal_kargs_msa_block_score & args,
        device const char * ik, device const int32_t * psl, device const char * iq,
        device const char * pm_src, device const char * bias_src, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float sq[256];
    msa_block_score_impl<1>(args, ik, psl, iq, pm_src, bias_src, dst, tgpig, tiisg, sq);
}

[[host_name("kernel_msa_block_score_q8_0_w64")]]
kernel void kernel_msa_block_score_q8_0_w64(
        constant ggml_metal_kargs_msa_block_score & args,
        device const char * ik, device const int32_t * psl, device const char * iq,
        device const char * pm_src, device const char * bias_src, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup float sq[256];
    msa_block_score_impl<2>(args, ik, psl, iq, pm_src, bias_src, dst, tgpig, tiisg, sq);
}
