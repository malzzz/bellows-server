#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
// read the state from the recurrent cache row of each sequence, and write the new one back there,
// instead of going through a gathered copy and a copy back
constant bool  FC_gated_delta_net_rows [[function_constant(FC_GATED_DELTA_NET + 3)]];
constant bool  FC_gated_delta_net_fold [[function_constant(FC_GATED_DELTA_NET + 4)]];
// g and b arrive before their activations: b -> sigmoid(b), g -> a[h] * softplus(g + dt[h])
constant bool  FC_gated_delta_net_raw  [[function_constant(FC_GATED_DELTA_NET + 5)]];
// q and k arrive before their l2 norm
constant bool  FC_gated_delta_net_l2q  [[function_constant(FC_GATED_DELTA_NET + 6)]];
constant bool  FC_gated_delta_net_l2k  [[function_constant(FC_GATED_DELTA_NET + 7)]];
// replay of the pending tokens of each sequence before the new ones (see ggml_gated_delta_net_ext)
constant bool  FC_gated_delta_net_rep  [[function_constant(FC_GATED_DELTA_NET + 8)]];
// read pending replay inputs straight from the cache rows indexed by prows instead of gathered copies
constant bool  FC_gated_delta_net_prows [[function_constant(FC_GATED_DELTA_NET + 9)]];
static inline float gdn_sum32(float v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v,  8);
    v += simd_shuffle_xor(v,  4);
    v += simd_shuffle_xor(v,  2);
    v += simd_shuffle_xor(v,  1);
    return v;
}

// branchless softplus avoiding log(1 + exp(x)) cancellation for x << 0 without extra VGPRs
static inline float gdn_softplus(float x) {
    const float ex = exp(x);
    const float lo = fma(-0.5f * ex, ex, ex);
    return select(select(log(1.0f + ex), lo, x < -8.0f), x, x > 20.0f);
}


#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device const char * rows,
        device       char * sdst,
        device const char * gdt,
        device const char * ga,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        device const char * prows,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const float * s_ptr = FC_gated_delta_net_rows ?
        (device const float *) (s + ((device const int32_t *) rows)[i23]*args.s_nb1) + i21*S_v*S_v + i20*S_v :
        (device const float *) (s) + state_in_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + ((ulong) i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const char * b_ptr_c = b + i23*args.nb43 + i21*args.nb41;
    device const char * g_ptr_c = g + i23*args.nb33 + i21*args.nb31;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const ulong attn_size = (ulong) args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    const float g_dt = (FC_gated_delta_net_raw && G == 1) ? ((device const float *) gdt)[i21] : 0.0f;
    const float g_a  = FC_gated_delta_net_raw ? ((device const float *) ga)[i21] : 0.0f;

    // the K == 1 state, straight into the cache row when the copy after the op is folded in
    device float * dst_state1 = FC_gated_delta_net_fold ?
        (device float *) (sdst + i23*args.sd_nb1) + i21*S_v*S_v + i20*S_v :
        (device float *) (dst) + attn_size + state_out_base;

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];
        const ulong pr = FC_gated_delta_net_prows ? (ulong) ((device const int32_t *) prows)[i23] : (ulong) i23;

        device const char * pk_ptr  = pk  + pr*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + pr*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + pr*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            s_k = gdn_sum32(s_k);

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] += k_t[is]*d;
            }
        }

        if (args.keep) {
            device float * dst_state = dst_state1;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                dst_state[is] = ls[j];
            }
        }
    }

    for (int t = 0; t < args.ne22; t++) {
        device const float * b_ptr = (device const float *) b_ptr_c;
        device const float * g_ptr = (device const float *) g_ptr_c;

        float s_k = 0.0f;

        // l2 norms of this token's q and k rows, reduced over the lanes that hold them
        float k_n = 1.0f;
        float q_n = 1.0f;
        if (FC_gated_delta_net_l2k) {
            float kk = 0.0f;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const float kv = k_ptr[tx*NSG + j];
                kk += kv*kv;
            }
            k_n = 1.0f/sqrt(gdn_sum32(kk) + args.eps_k);
        }
        if (FC_gated_delta_net_l2q) {
            float qq = 0.0f;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const float qv = q_ptr[tx*NSG + j];
                qq += qv*qv;
            }
            q_n = 1.0f/sqrt(gdn_sum32(qq) + args.eps_q);
        }

        if (G == 1) {
            float g_val = g_ptr[0];
            if (FC_gated_delta_net_raw) {
                g_val = g_a * gdn_softplus(g_val + g_dt);
            }
            const float g_exp = exp(g_val);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            device const float * dt_h = FC_gated_delta_net_raw ? ((device const float *) gdt + (ulong) i21 * (ulong) G) : g_ptr;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                float gv = g_ptr[is];
                if (FC_gated_delta_net_raw) {
                    const float x = gv + dt_h[is];
                    gv = args.raw_mode ? ((1.0f / (1.0f + exp(x * g_a))) * args.raw_lb) : (g_a * gdn_softplus(x));
                }
                ls[j] *= exp(gv);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = gdn_sum32(s_k)*k_n;

        const float b_val = FC_gated_delta_net_raw ? 1 / (1 + exp(-b_ptr[0])) : b_ptr[0];
        const float d = (v_ptr[i20] - s_k)*b_val;
        const float d_k = d*k_n;

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d_k;

            y += ls[j]*q_ptr[is];
        }

        y = gdn_sum32(y)*q_n;

        if (tx == 0) {
            dst_attn[(ulong) t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr_c += args.nb42;
        g_ptr_c += args.nb32;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *) (dst) + attn_size + (uint)target_slot * state_size_per_snap + state_out_base;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        device float * dst_state = dst_state1;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

// LPR lanes share one row of the transposed state, EPL = S_v/LPR values each, so the two dot
// products per token reduce over log2(LPR) lanes instead of 32 and every lane reads its slice of
// q and k as whole vectors. A threadgroup of 128 threads covers 128/LPR rows.
template<short LPR>
static inline float gdn_sum_lpr(float v) {
    FOR_UNROLL (short o = LPR/2; o > 0; o /= 2) {
        v += simd_shuffle_xor(v, o);
    }
    return v;
}

template<short LPR>
kernel void kernel_gated_delta_net_lpr(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device const char * rows,
        device       char * sdst,
        device const char * gdt,
        device const char * ga,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        device const char * prows,
        uint3 tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K
    constexpr short EPL = 128/LPR; // S_v is 128 on this path
    constexpr short RPT = 128/LPR;

    const short sub = tiitg % LPR;
    const uint i23 = tgpig.z;
    const uint i21 = tgpig.y;
    const uint i20 = tgpig.x*RPT + tiitg/LPR;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const float4 * s_ptr = (device const float4 *) (FC_gated_delta_net_rows ?
        (device const float *) (s + ((device const int32_t *) rows)[i23]*args.s_nb1) + i21*S_v*S_v + i20*S_v :
        (device const float *) (s) + state_in_base) + sub*(EPL/4);

    float4 ls[EPL/4];
    FOR_UNROLL (short j = 0; j < EPL/4; j++) {
        ls[j] = s_ptr[j];
    }

    device float * dst_attn = (device float *) (dst) + ((ulong) i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const char * b_ptr_c = b + i23*args.nb43 + i21*args.nb41;
    device const char * g_ptr_c = g + i23*args.nb33 + i21*args.nb31;

    const ulong attn_size = (ulong) args.ne22 * args.ne21 * S_v * args.ne23;
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    const float g_dt = (FC_gated_delta_net_raw && G == 1) ? ((device const float *) gdt)[i21] : 0.0f;
    const float g_a  = FC_gated_delta_net_raw ? ((device const float *) ga)[i21] : 0.0f;
    device const float4 * dt4 = (FC_gated_delta_net_raw && G > 1)
        ? (device const float4 *) ((device const float *) gdt + (ulong) i21 * (ulong) G) + sub*(EPL/4)
        : nullptr;

    device float4 * ds1 = (device float4 *) (FC_gated_delta_net_fold ?
        (device float *) (sdst + i23*args.sd_nb1) + i21*S_v*S_v + i20*S_v :
        (device float *) (dst) + attn_size + state_out_base) + sub*(EPL/4);

    // replay: the same update as below for the pending tokens, without the attention output
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];
        const ulong pr = FC_gated_delta_net_prows ? (ulong) ((device const int32_t *) prows)[i23] : (ulong) i23;

        device const char * pk_ptr  = pk  + pr*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + pr*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + pr*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float4 * k4  = (device const float4 *) (pk_ptr + t*args.nb62) + sub*(EPL/4);
            device const float  * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            float4 kv[EPL/4];
            FOR_UNROLL (short j = 0; j < EPL/4; j++) {
                kv[j] = k4[j];
            }

            float s_k = 0.0f;
            if (G == 1) {
                const float g_exp = exp(g_t[0]);
                FOR_UNROLL (short j = 0; j < EPL/4; j++) {
                    ls[j] *= g_exp;
                    s_k += dot(ls[j], kv[j]);
                }
            } else {
                device const float4 * g4 = (device const float4 *) g_t + sub*(EPL/4);
                FOR_UNROLL (short j = 0; j < EPL/4; j++) {
                    ls[j] *= exp(g4[j]);
                    s_k += dot(ls[j], kv[j]);
                }
            }

            s_k = gdn_sum_lpr<LPR>(s_k);

            const float d = (v_t - s_k)*beta_t;
            FOR_UNROLL (short j = 0; j < EPL/4; j++) {
                ls[j] += kv[j]*d;
            }
        }

        if (args.keep) {
            FOR_UNROLL (short j = 0; j < EPL/4; j++) {
                ds1[j] = ls[j];
            }
        }
    }

    for (int t = 0; t < args.ne22; t++) {
        device const float * b_ptr = (device const float *) b_ptr_c;
        device const float * g_ptr = (device const float *) g_ptr_c;

        device const float4 * k4 = (device const float4 *) k_ptr + sub*(EPL/4);
        device const float4 * q4 = (device const float4 *) q_ptr + sub*(EPL/4);

        float4 kv[EPL/4];
        float4 qv[EPL/4];
        FOR_UNROLL (short j = 0; j < EPL/4; j++) {
            kv[j] = k4[j];
            qv[j] = q4[j];
        }

        float k_n = 1.0f;
        float q_n = 1.0f;
        if (FC_gated_delta_net_l2k) {
            float kk = 0.0f;
            FOR_UNROLL (short j = 0; j < EPL/4; j++) {
                kk += dot(kv[j], kv[j]);
            }
            k_n = 1.0f/sqrt(gdn_sum_lpr<LPR>(kk) + args.eps_k);
        }
        if (FC_gated_delta_net_l2q) {
            float qq = 0.0f;
            FOR_UNROLL (short j = 0; j < EPL/4; j++) {
                qq += dot(qv[j], qv[j]);
            }
            q_n = 1.0f/sqrt(gdn_sum_lpr<LPR>(qq) + args.eps_q);
        }

        float s_k = 0.0f;
        if (G == 1) {
            float g_val = g_ptr[0];
            if (FC_gated_delta_net_raw) {
                g_val = g_a * gdn_softplus(g_val + g_dt);
            }
            const float g_exp = exp(g_val);
            FOR_UNROLL (short j = 0; j < EPL/4; j++) {
                ls[j] *= g_exp;
                s_k += dot(ls[j], kv[j]);
            }
        } else {
            device const float4 * g4 = (device const float4 *) g_ptr + sub*(EPL/4);
            FOR_UNROLL (short j = 0; j < EPL/4; j++) {
                float4 gv = g4[j];
                if (FC_gated_delta_net_raw) {
                    const float4 x = gv + dt4[j];
                    if (args.raw_mode) {
                        gv = (1.0f / (1.0f + exp(x * g_a))) * args.raw_lb;
                    } else {
                        gv = float4(g_a * gdn_softplus(x.x), g_a * gdn_softplus(x.y), g_a * gdn_softplus(x.z), g_a * gdn_softplus(x.w));
                    }
                }
                ls[j] *= exp(gv);
                s_k += dot(ls[j], kv[j]);
            }
        }

        s_k = gdn_sum_lpr<LPR>(s_k)*k_n;

        const float b_val = FC_gated_delta_net_raw ? 1 / (1 + exp(-b_ptr[0])) : b_ptr[0];
        const float d_k = (v_ptr[i20] - s_k)*b_val*k_n;

        float y = 0.0f;
        FOR_UNROLL (short j = 0; j < EPL/4; j++) {
            ls[j] += kv[j]*d_k;
            y += dot(ls[j], qv[j]);
        }

        y = gdn_sum_lpr<LPR>(y)*q_n;

        if (sub == 0) {
            dst_attn[(ulong) t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr_c += args.nb42;
        g_ptr_c += args.nb32;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float4 * ds4 = (device float4 *) ((device float *) (dst) + attn_size + (uint)target_slot * state_size_per_snap + state_out_base) + sub*(EPL/4);
                FOR_UNROLL (short j = 0; j < EPL/4; j++) {
                    ds4[j] = ls[j];
                }
            }
        }
    }

    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        FOR_UNROLL (short j = 0; j < EPL/4; j++) {
            ds1[j] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_lpr<8>) kernel_gated_delta_net_lpr_t;

template [[host_name("kernel_gated_delta_net_f32_lpr4")]]  kernel kernel_gated_delta_net_lpr_t kernel_gated_delta_net_lpr<4>;
template [[host_name("kernel_gated_delta_net_f32_lpr8")]]  kernel kernel_gated_delta_net_lpr_t kernel_gated_delta_net_lpr<8>;
template [[host_name("kernel_gated_delta_net_f32_lpr16")]] kernel kernel_gated_delta_net_lpr_t kernel_gated_delta_net_lpr<16>;
template [[host_name("kernel_gated_delta_net_f32_lpr32")]] kernel kernel_gated_delta_net_lpr_t kernel_gated_delta_net_lpr<32>;

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

// Fused store of pending replay inputs (k, v, g, b) after gated_delta_net completes.
// Applies L2 norm to k when use_l2k != 0 and raw gate/beta activations when use_raw != 0.
// Grid: (max(H_k, H_v), n_st, n_seqs), block: 128 threads.
kernel void kernel_gdn_store_pending(
        constant ggml_metal_kargs_gdn_store_pend & args,
        device const char * src_k,
        device const char * src_v,
        device const char * src_g,
        device const char * src_b,
        device const char * gdt,
        device const char * ga,
        device       char * dst_k,
        device       char * dst_v,
        device       char * dst_g,
        device       char * dst_b,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        uint3    ntg[[threads_per_threadgroup]]) {
    const int h  = (int) tgpig.x;
    const int t  = (int) tgpig.y;
    const int ib = (int) tgpig.z;
    const ushort nt = (ushort) ntg.x;

    threadgroup float red[128];

    if (h < args.H_k) {
        device const float * sk = (device const float *) (src_k + (ulong) ib*args.nb_k3 + (ulong) t*args.nb_k2 + (ulong) h*args.nb_k1);
        device       float * dk = (device       float *) (dst_k + (ulong) ib*args.nb_dk3 + (ulong) t*args.nb_dk2 + (ulong) h*args.nb_dk1);

        if (args.use_l2k) {
            float kk = 0.0f;
            for (int i = tiitg; i < args.S_k; i += nt) {
                const float kv = sk[i];
                kk += kv * kv;
            }
            red[tiitg] = kk;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (ushort d = nt >> 1; d > 0; d >>= 1) {
                if (tiitg < d) {
                    red[tiitg] += red[tiitg + d];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float k_n = 1.0f / sqrt(red[0] + args.eps_k);
            for (int i = tiitg; i < args.S_k; i += nt) {
                dk[i] = sk[i] * k_n;
            }
        } else {
            for (int i = tiitg; i < args.S_k; i += nt) {
                dk[i] = sk[i];
            }
        }
    }

    if (h < args.H_v) {
        device const float * sv = (device const float *) (src_v + (ulong) ib*args.nb_v3 + (ulong) t*args.nb_v2 + (ulong) h*args.nb_v1);
        device       float * dv = (device       float *) (dst_v + (ulong) ib*args.nb_dv3 + (ulong) t*args.nb_dv2 + (ulong) h*args.nb_dv1);
        for (int i = tiitg; i < args.S_v; i += nt) {
            dv[i] = sv[i];
        }

        device const float * sg = (device const float *) (src_g + (ulong) ib*args.nb_g3 + (ulong) t*args.nb_g2 + (ulong) h*args.nb_g1);
        device       float * dg = (device       float *) (dst_g + (ulong) ib*args.nb_dg3 + (ulong) t*args.nb_dg2 + (ulong) h*args.nb_dg1);
        if (args.use_raw) {
            if (args.g0 == 1) {
                if (tiitg == 0) {
                    dg[0] = ((device const float *) ga)[h] * gdn_softplus(sg[0] + ((device const float *) gdt)[h]);
                }
            } else {
                const float a_h = ((device const float *) ga)[h];
                device const float * dt_h = (device const float *) gdt + (ulong) h * (ulong) args.g0;
                for (int i = tiitg; i < args.g0; i += nt) {
                    const float x = sg[i] + dt_h[i];
                    dg[i] = args.raw_mode ? ((1.0f / (1.0f + exp(x * a_h))) * args.raw_lb) : (a_h * gdn_softplus(x));
                }
            }
        } else {
            for (int i = tiitg; i < args.g0; i += nt) {
                dg[i] = sg[i];
            }
        }

        if (tiitg == 0) {
            const float bv = *(device const float *) (src_b + (ulong) ib*args.nb_b3 + (ulong) t*args.nb_b2 + (ulong) h*args.nb_b1);
            *(device float *) (dst_b + (ulong) ib*args.nb_db3 + (ulong) t*args.nb_db2 + (ulong) h*args.nb_db1) =
                args.use_raw ? 1.0f / (1.0f + exp(-bv)) : bv;
        }
    }
}

// ---- chunk-64 WY forward prefill (S = 128, G = 1, K = 1, T >= 64) ----------

struct gdn_chunk_scratch {
    device float * gc; // [B, H, NT, 64]
    device float * w;  // [B, H, NT, 64, 128]  A @ (beta * exp(gc) * K)
    device float * u;  // [B, H, NT, 64, 128]  A @ (beta * V), overwritten in-place by v_new
};

// Chunk stride padded by 64 floats (256 B) to avoid 4 KiB L2/HBM2 channel aliasing across chunks/heads.
constant ulong GDN_CHUNK_STRIDE  = 8256UL;
constant ulong GDN_CHUNK_STRIDE4 = 2064UL;

static inline gdn_chunk_scratch gdn_chunk_scratch_init(
        device char * dst, constant ggml_metal_kargs_gated_delta_net_chunk & args) {
    const ulong bh = (ulong) args.B * (ulong) args.H;
    const ulong nt = (ulong) args.NT;
    device float * p = (device float *) (dst + args.offs);
    gdn_chunk_scratch s;
    s.gc = p;
    s.w  = s.gc + bh * nt * 64UL;
    s.u  = s.w  + bh * nt * GDN_CHUNK_STRIDE;
    return s;
}

// Stage 1: per (chunk, K-head, seq) compute strict-lower K@K^T once, then for every V-head
// h with h % Hq == hq solve A = (I + L)^-1 in exact FP32 (kept in LDS, never written to global)
// and emit WY factors w = A @ (beta * exp(gc) * K) and u = A @ (beta * V).
// Grid: (Hq, NT, B), block: 256, LDS: 30,336 B (<= 32 KiB for 2 WGs/CU on Vega 20).
kernel void kernel_gated_delta_net_chunk_prep(
        constant ggml_metal_kargs_gated_delta_net_chunk & args,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * gdt,
        device const char * ga,
        device       char * dst,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint3  tpg  [[threadgroups_per_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int h0     = (int) tgpig.x;
    const int h_step = (int) tpg.x;
    const int hq     = h0 % args.Hq;
    const int c      = (int) tgpig.y;
    const int ib     = (int) tgpig.z;

    const int t0 = c * 64;
    const short nt = (short) min(64, args.T - t0);

    threadgroup float  * Ks     = shmem;               // [32][68] = 2176 floats (aliases A_s)
    threadgroup float  * A_s    = shmem;               // [64][68] = 4352 floats (16B aligned, end 4352)
    threadgroup float  * P_kk   = shmem + 4352;        // [2016]   = 2016 floats (end 6368)
    threadgroup float  * TMP    = shmem + 6368;        // [32][33] = 1056 floats (aliases X_slab)
    threadgroup float  * X_slab = shmem + 6368;        // [16][68] = 1088 floats (16B aligned, end 7456)
    threadgroup float4 * X_s4   = (threadgroup float4 *) X_slab;
    threadgroup float  * gc_s   = shmem + 7456;        // [64]     (end 7520)
    threadgroup float  * b_s    = shmem + 7520;        // [64]     (end 7584 = 30,336 B)

    device const char * k_base = k + (ulong) ib * args.nb13 + (ulong) hq * args.nb11;

    const short r4 = tiitg & 15;
    const short c4 = tiitg >> 4;
    const short r0 = r4 * 4;
    const short c0 = c4 * 4;

    const short ld_col4 = (tiitg & 7) * 4;
    const short ld_row  = tiitg >> 3; // 0..31

    float4 kk0 = float4(0.0f), kk1 = float4(0.0f), kk2 = float4(0.0f), kk3 = float4(0.0f);

    for (short d0 = 0; d0 < 128; d0 += 32) {
        float4 k_lo = float4(0.0f), k_hi = float4(0.0f);
        if (ld_row < nt) {
            k_lo = float4(*(device const packed_float4 *) ((device const float *) (k_base + (ulong) (t0 + ld_row) * args.nb12) + d0 + ld_col4));
        }
        if (ld_row + 32 < nt) {
            k_hi = float4(*(device const packed_float4 *) ((device const float *) (k_base + (ulong) (t0 + ld_row + 32) * args.nb12) + d0 + ld_col4));
        }
        Ks[(ld_col4 + 0) * 68 + ld_row]      = k_lo.x; Ks[(ld_col4 + 1) * 68 + ld_row]      = k_lo.y;
        Ks[(ld_col4 + 2) * 68 + ld_row]      = k_lo.z; Ks[(ld_col4 + 3) * 68 + ld_row]      = k_lo.w;
        Ks[(ld_col4 + 0) * 68 + ld_row + 32] = k_hi.x; Ks[(ld_col4 + 1) * 68 + ld_row + 32] = k_hi.y;
        Ks[(ld_col4 + 2) * 68 + ld_row + 32] = k_hi.z; Ks[(ld_col4 + 3) * 68 + ld_row + 32] = k_hi.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll_count(2)
        for (short d = 0; d < 32; ++d) {
            const float4 kr = *(threadgroup const float4 *) (Ks + d * 68 + r0);
            const float4 kc = *(threadgroup const float4 *) (Ks + d * 68 + c0);
            kk0 += kr * kc.x; kk1 += kr * kc.y; kk2 += kr * kc.z; kk3 += kr * kc.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float4 kk_arr[4] = { kk0, kk1, kk2, kk3 };
    FOR_UNROLL (short e = 0; e < 4; ++e) {
        const short s = c0 + e;
        if (s < r0 + 0) P_kk[((r0 + 0) * (r0 - 1)) / 2 + s] = kk_arr[e].x;
        if (s < r0 + 1) P_kk[((r0 + 1) * (r0 + 0)) / 2 + s] = kk_arr[e].y;
        if (s < r0 + 2) P_kk[((r0 + 2) * (r0 + 1)) / 2 + s] = kk_arr[e].z;
        if (s < r0 + 3) P_kk[((r0 + 3) * (r0 + 2)) / 2 + s] = kk_arr[e].w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const gdn_chunk_scratch sc = gdn_chunk_scratch_init(dst, args);
    const short tr = tiitg >> 4;
    const short tc = tiitg & 15;
    const short w_r0 = tr * 4;
    const short w_c0 = tc * 4;

    for (int h = h0; h < args.H; h += h_step) {
        device const char * g_base = g + (ulong) ib * args.nb33 + (ulong) h * args.nb31;
        device const char * b_base = b + (ulong) ib * args.nb43 + (ulong) h * args.nb41;
        device const char * v_base = v + (ulong) ib * args.nb23 + (ulong) h * args.nb21;
        const float g_dt = FC_gated_delta_net_raw ? ((device const float *) gdt)[h] : 0.0f;
        const float g_a  = FC_gated_delta_net_raw ? ((device const float *) ga)[h]  : 0.0f;

        if (tiitg < 64) {
            if ((short) tiitg < nt) {
                float gv = *(device const float *) (g_base + (ulong) (t0 + tiitg) * args.nb32);
                if (FC_gated_delta_net_raw) {
                    gv = g_a * gdn_softplus(gv + g_dt);
                }
                float bv = *(device const float *) (b_base + (ulong) (t0 + tiitg) * args.nb42);
                if (FC_gated_delta_net_raw) {
                    bv = 1.0f / (1.0f + exp(-bv));
                }
                gc_s[tiitg] = gv;
                b_s[tiitg]  = bv;
            } else {
                gc_s[tiitg] = 0.0f;
                b_s[tiitg]  = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg == 0) {
            float acc = 0.0f;
            for (short r = 0; r < nt; ++r) {
                acc += gc_s[r];
                gc_s[r] = acc;
            }
            for (short r = nt; r < 64; ++r) {
                gc_s[r] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong bhc = ((ulong) ib * (ulong) args.H + (ulong) h) * (ulong) args.NT + (ulong) c;
        if (tiitg < 64) {
            sc.gc[bhc * 64UL + tiitg] = gc_s[tiitg];
        }

        // build I + L in A_s[64][68]
        for (int i = tiitg; i < 4096; i += 256) {
            const short r = i >> 6;
            const short s = i & 63;
            float val = 0.0f;
            if (r < nt && s < r) {
                val = b_s[r] * exp(gc_s[r] - gc_s[s]) * P_kk[(r * (r - 1)) / 2 + s];
            } else if (r == s) {
                val = 1.0f;
            }
            A_s[r * 68 + s] = val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 1: invert four 16x16 diagonal blocks via forward substitution
        {
            float d16[16];
            const short blk = tiitg >> 6;
            const short col = tiitg & 63;
            const short b0  = blk * 16;
            if (col < 16) {
                FOR_UNROLL (short r = 0; r < 16; ++r) {
                    float sum = 0.0f;
                    FOR_UNROLL (short m = 0; m < 16; ++m) {
                        if (m < r) {
                            sum += A_s[(b0 + r) * 68 + (b0 + m)] * d16[m];
                        }
                    }
                    d16[r] = ((r == col) ? 1.0f : 0.0f) - sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (col < 16) {
                FOR_UNROLL (short r = 0; r < 16; ++r) {
                    if (r > col) {
                        A_s[(b0 + r) * 68 + (b0 + col)] = d16[r];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Step 2: two 16x16 off-diagonal blocks (1,0) and (3,2) = -D_cur * L * D_prev
        {
            float t10 = 0.0f;
            float t32 = 0.0f;
            for (short m = tc; m < 16; ++m) {
                t10 += A_s[(16 + tr) * 68 + m]      * A_s[m * 68 + tc];
                t32 += A_s[(48 + tr) * 68 + 32 + m] * A_s[(32 + m) * 68 + 32 + tc];
            }
            TMP[tr * 33 + tc]        = t10;
            TMP[(16 + tr) * 33 + tc] = t32;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float b10 = 0.0f;
            float b32 = 0.0f;
            for (short m = 0; m <= tr; ++m) {
                b10 -= A_s[(16 + tr) * 68 + 16 + m] * TMP[m * 33 + tc];
                b32 -= A_s[(48 + tr) * 68 + 48 + m] * TMP[(16 + m) * 33 + tc];
            }
            A_s[(16 + tr) * 68 + tc]      = b10;
            A_s[(48 + tr) * 68 + 32 + tc] = b32;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 3: 32x32 off-diagonal block (2..3, 0..1) = -D_23 * L_2301 * D_01
        FOR_UNROLL (short a = 0; a < 2; ++a) {
            const short r3 = tr + 16 * a;
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                const short c3 = tc + 16 * e;
                float sum = 0.0f;
                for (short m = c3; m < 32; ++m) {
                    sum += A_s[(32 + r3) * 68 + m] * A_s[m * 68 + c3];
                }
                TMP[r3 * 33 + c3] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short a = 0; a < 2; ++a) {
            const short r3 = tr + 16 * a;
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                const short c3 = tc + 16 * e;
                float sum = 0.0f;
                for (short m = 0; m <= r3; ++m) {
                    sum -= A_s[(32 + r3) * 68 + 32 + m] * TMP[m * 33 + c3];
                }
                A_s[(32 + r3) * 68 + c3] = sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // In-place transpose of lower-triangular A_s into A_T[m][r] (disjoint triangles) for float4 LDS reads
        for (int i = tiitg; i < 4096; i += 256) {
            const short r = i >> 6;
            const short s = i & 63;
            if (s < r) {
                const float v_rs = A_s[r * 68 + s];
                A_s[s * 68 + r] = v_rs;
                A_s[r * 68 + s] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 4: compute w = A @ (beta * exp(gc) * K) and u = A @ (beta * V) in 2 x 64-col slabs (4x4 float4 tile)
        device float4 * w4_out = (device float4 *) (sc.w + bhc * GDN_CHUNK_STRIDE);
        device float4 * u4_out = (device float4 *) (sc.u + bhc * GDN_CHUNK_STRIDE);

#pragma clang loop unroll(disable)
        for (short wu = 0; wu < 2; ++wu) {
            device const char * src_base = (wu == 0) ? k_base : v_base;
            const ulong src_nb2 = (wu == 0) ? args.nb12 : args.nb22;
            device float4 * dst4 = (wu == 0) ? w4_out : u4_out;

#pragma clang loop unroll(disable)
            for (short slab = 0; slab < 2; ++slab) {
                const short col_off = slab * 64 + w_c0;
                float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);

#pragma clang loop unroll(disable)
                for (short mb = 0; mb < 4; ++mb) {
                    const short m0 = mb * 16;
                    const short mr = m0 + tr;
                    float4 xv_in = float4(0.0f);
                    if (mr < nt) {
                        const float f = (wu == 0) ? (b_s[mr] * exp(gc_s[mr])) : b_s[mr];
                        xv_in = float4(*(device const packed_float4 *) ((device const float *) (src_base + (ulong) (t0 + mr) * src_nb2) + col_off)) * f;
                    }
                    X_s4[tr * 17 + tc] = xv_in;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (w_r0 + 3 >= m0 && w_r0 < nt) {
                        const short dlim = min((short) 16, (short) (w_r0 + 4 - m0));
#pragma clang loop unroll(disable)
                        for (short dm = 0; dm < dlim; ++dm) {
                            const float4 av = *(threadgroup const float4 *) (A_s + (m0 + dm) * 68 + w_r0);
                            const float4 xv = X_s4[dm * 17 + tc];
                            a0 += av.x * xv; a1 += av.y * xv; a2 += av.z * xv; a3 += av.w * xv;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                dst4[(w_r0 + 0) * 32 + slab * 16 + tc] = (w_r0 + 0 < nt) ? a0 : float4(0.0f);
                dst4[(w_r0 + 1) * 32 + slab * 16 + tc] = (w_r0 + 1 < nt) ? a1 : float4(0.0f);
                dst4[(w_r0 + 2) * 32 + slab * 16 + tc] = (w_r0 + 2 < nt) ? a2 : float4(0.0f);
                dst4[(w_r0 + 3) * 32 + slab * 16 + tc] = (w_r0 + 3 < nt) ? a3 : float4(0.0f);
            }
        }
    }
}

template<short BV> struct gdn_st_io;
template<> struct gdn_st_io<32> {
    using vec_t = float4;
    static inline float get(float4 v, short j) { return v[j]; }
    static inline void  set(thread float4 & v, short j, float x) { v[j] = x; }
};
template<> struct gdn_st_io<16> {
    using vec_t = float2;
    static inline float get(float2 v, short j) { return v[j]; }
    static inline void  set(thread float2 & v, short j, float x) { v[j] = x; }
};
template<> struct gdn_st_io<8> {
    using vec_t = float;
    static inline float get(float v, short) { return v; }
    static inline void  set(thread float & v, short, float x) { v = x; }
};

// Stage 2: inter-chunk state recurrence (the only serial-over-chunks stage).
// Computes v_new = u - w @ H (overwriting sc.u in-place), writes inter-chunk output
// o_inter = scale * exp(gc) * (Q @ H) directly to dst, and updates H = exp(g_last)*H + K^T @ (gs * v_new).
// No A^-1, M_qk, V, or beta traffic; <= 52 VGPRs -> 2 WGs/CU on Vega 20.
// Grid: (H, 128/BV, B), block: 256, LDS: 27,136 B (BV=32) or 23,040 B (BV=16).
template<short BV>
kernel void kernel_gated_delta_net_chunk_fwd_h_impl(
        constant ggml_metal_kargs_gated_delta_net_chunk & args,
        device const char * q,
        device const char * k,
        device const char * s,
        device       char * dst,
        device const char * rows,
        device       char * sdst,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        device const char * prows,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int   h  = (int) tgpig.x;
    const short v0 = (short) (tgpig.y * BV);
    const int   ib = (int) tgpig.z;
    const int   hq = h % args.Hq;

    // State ownership: ti in 0..31 (K-quad ti*4..ti*4+3 across 32 consecutive lanes for wave replay),
    //                  tj in 0..7  (V-quad tj*4..tj*4+3 for BV=32, or V-pair tj*2..tj*2+1 for BV=16).
    const short ti = tiitg & 31;
    const short tj = tiitg >> 5;
    const short k4_off = ti * 4;

    // Phase A tile ownership across 64 x BV (256 threads):
    //   m0 = (tiitg >> 3) * 2 in 0..62 (2 token rows)
    //   n0 = (tiitg & 7) * (BV/8)      (4 V-cols for BV=32, 2 V-cols for BV=16)
    const short m0 = (tiitg >> 3) * 2;
    const short n_idx = tiitg & 7;
    const short n0 = n_idx * (BV / 8);

    constexpr short H_STRIDE  = BV + 4; // 36 (BV=32) or 20 (BV=16), 16B aligned
    constexpr int   H_FLOATS  = 32 * H_STRIDE;
    constexpr int   VD_FLOATS = 64 * H_STRIDE;

    threadgroup float  * ge    = shmem + 0;
    threadgroup float  * gs    = shmem + 64;

    threadgroup float  * Hb    = shmem + 256;
    threadgroup float  * p1_W  = Hb + H_FLOATS;
    threadgroup float  * p1_Q  = p1_W + 2176;

    threadgroup float  * Vd    = shmem + 256;
    threadgroup float4 * Kraw4 = (threadgroup float4 *) (Vd + VD_FLOATS);

    const ulong head_stride = 128UL * 128UL;
    device const float * s_head = FC_gated_delta_net_rows
        ? (device const float *) (s + (ulong) ((device const int32_t *) rows)[ib] * args.s_nb1) + (ulong) h * head_stride
        : (device const float *) s + ((ulong) ib * (ulong) args.H + (ulong) h) * head_stride;

    const ulong attn_size = (ulong) args.T * (ulong) args.H * 128UL * (ulong) args.B;
    device float * ds_head = FC_gated_delta_net_fold
        ? (device float *) (sdst + (ulong) ib * args.sd_nb1) + (ulong) h * head_stride
        : (device float *) dst + attn_size + ((ulong) ib * (ulong) args.H + (ulong) h) * head_stride;

    using st_vec_t = typename gdn_st_io<BV>::vec_t;
    constexpr short VEC_N = BV / 8; // 4, 2, or 1

    st_vec_t hr0 = st_vec_t(0.0f), hr1 = st_vec_t(0.0f), hr2 = st_vec_t(0.0f), hr3 = st_vec_t(0.0f);
    FOR_UNROLL (short j = 0; j < VEC_N; ++j) {
        const float4 sv = float4(*(device const packed_float4 *) (s_head + (ulong) (v0 + tj * VEC_N + j) * 128UL + (ulong) k4_off));
        gdn_st_io<BV>::set(hr0, j, sv.x);
        gdn_st_io<BV>::set(hr1, j, sv.y);
        gdn_st_io<BV>::set(hr2, j, sv.z);
        gdn_st_io<BV>::set(hr3, j, sv.w);
    }

    // replay pending tokens in registers before chunk scan (32-lane sub-warp dot across K=128)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[ib];
        const ulong pr = FC_gated_delta_net_prows ? (ulong) ((device const int32_t *) prows)[ib] : (ulong) ib;

        device const char * pk_ptr  = pk  + pr * args.nb63 + (ulong) hq * args.nb61;
        device const char * pv_ptr  = pv  + pr * args.nb73 + (ulong) h  * args.nb71;
        device const char * pgb_ptr = pgb + pr * args.nb83 + (ulong) h  * args.nb81;

        for (int t = 0; t < n_r; ++t) {
            device const float * k_t = (device const float *) (pk_ptr + (ulong) t * args.nb62);
            device const float * v_t = (device const float *) (pv_ptr + (ulong) t * args.nb72);
            const float g_exp  = exp(*(device const float *) (pgb_ptr + (ulong) t * args.nb82));
            const float beta_t = *(device const float *) (pgb_ptr + (ulong) (args.n_pend + t) * args.nb82);

            const float4 kv = float4(*(device const packed_float4 *) (k_t + k4_off));
            hr0 *= g_exp; hr1 *= g_exp; hr2 *= g_exp; hr3 *= g_exp;

            st_vec_t sk = kv.x * hr0 + kv.y * hr1 + kv.z * hr2 + kv.w * hr3;
            FOR_UNROLL (short j = 0; j < VEC_N; ++j) {
                gdn_st_io<BV>::set(sk, j, gdn_sum_lpr<32>(gdn_st_io<BV>::get(sk, j)));
            }
            st_vec_t vt = st_vec_t(0.0f);
            FOR_UNROLL (short j = 0; j < VEC_N; ++j) {
                gdn_st_io<BV>::set(vt, j, v_t[v0 + tj * VEC_N + j]);
            }
            const st_vec_t d = (vt - sk) * beta_t;
            hr0 += kv.x * d; hr1 += kv.y * d; hr2 += kv.z * d; hr3 += kv.w * d;
        }

        if (args.keep) {
            FOR_UNROLL (short j = 0; j < VEC_N; ++j) {
                *(device packed_float4 *) (ds_head + (ulong) (v0 + tj * VEC_N + j) * 128UL + (ulong) k4_off) =
                    packed_float4(gdn_st_io<BV>::get(hr0, j), gdn_st_io<BV>::get(hr1, j),
                                  gdn_st_io<BV>::get(hr2, j), gdn_st_io<BV>::get(hr3, j));
            }
        }
    }

    const gdn_chunk_scratch sc = gdn_chunk_scratch_init(dst, args);
    device const char * q_base = q + (ulong) ib * args.nb03 + (ulong) hq * args.nb01;
    device const char * k_base = k + (ulong) ib * args.nb13 + (ulong) hq * args.nb11;

    device char * dst_base = dst + (((ulong) ib * (ulong) args.T * (ulong) args.H + (ulong) h) * 128UL) * sizeof(float);
    const ulong dst_t_stride = (ulong) args.H * 128UL * sizeof(float);
    const ulong bh_off = ((ulong) ib * (ulong) args.H + (ulong) h) * (ulong) args.NT;

    const short ld_col4 = (tiitg & 7) * 4;
    const short ld_row  = tiitg >> 3; // 0..31
    const short kr_c4   = (tiitg & 31) * 4;
    const short kr_r0   = tiitg >> 5; // 0..7
    const short kc4_idx = tiitg & 31;

    for (int c = 0; c < args.NT; ++c) {
        const int   t0 = c * 64;
        const short nt = (short) min(64, args.T - t0);
        const ulong bhc = bh_off + (ulong) c;

        device const float  * gc_ptr = sc.gc + bhc * 64UL;
        device const float4 * w4_ptr = (device const float4 *) (sc.w + bhc * GDN_CHUNK_STRIDE);
        device       char   * u_ptr  = (device char *) (sc.u + bhc * GDN_CHUNK_STRIDE);

        const float g_last = gc_ptr[nt - 1];
        if (tiitg < 64) {
            const bool live = (short) tiitg < nt;
            const float gv = live ? gc_ptr[tiitg] : g_last;
            ge[tiitg] = live ? exp(gv) : 0.0f;
            gs[tiitg] = live ? exp(g_last - gv) : 0.0f;
        }

        // Phase A: wh = w @ H and qh = Q @ H across 4 x 32-wide K-slabs
        st_vec_t wh0 = st_vec_t(0.0f), wh1 = st_vec_t(0.0f);
        st_vec_t qh0 = st_vec_t(0.0f), qh1 = st_vec_t(0.0f);

#pragma clang loop unroll(disable)
        for (short ks_i = 0; ks_i < 4; ++ks_i) {
            const short ks = ks_i * 32;
            if ((ti >> 3) == ks_i) {
                const short d4 = (ti & 7) * 4;
                *(threadgroup st_vec_t *) (Hb + (d4 + 0) * H_STRIDE + tj * VEC_N) = hr0;
                *(threadgroup st_vec_t *) (Hb + (d4 + 1) * H_STRIDE + tj * VEC_N) = hr1;
                *(threadgroup st_vec_t *) (Hb + (d4 + 2) * H_STRIDE + tj * VEC_N) = hr2;
                *(threadgroup st_vec_t *) (Hb + (d4 + 3) * H_STRIDE + tj * VEC_N) = hr3;
            }

            const short w_c4 = (ks + ld_col4) >> 2;
#pragma clang loop unroll(disable)
            for (short half_t = 0; half_t < 2; ++half_t) {
                const short rr = ld_row + half_t * 32;
                const float4 wv = w4_ptr[rr * 32 + w_c4];
                float4 qv = float4(0.0f);
                if (rr < nt) {
                    qv = float4(*(device const packed_float4 *) ((device const float *) (q_base + (ulong) (t0 + rr) * args.nb02) + ks + ld_col4));
                }
                p1_W[(ld_col4 + 0) * 68 + rr] = wv.x; p1_W[(ld_col4 + 1) * 68 + rr] = wv.y;
                p1_W[(ld_col4 + 2) * 68 + rr] = wv.z; p1_W[(ld_col4 + 3) * 68 + rr] = wv.w;
                p1_Q[(ld_col4 + 0) * 68 + rr] = qv.x; p1_Q[(ld_col4 + 1) * 68 + rr] = qv.y;
                p1_Q[(ld_col4 + 2) * 68 + rr] = qv.z; p1_Q[(ld_col4 + 3) * 68 + rr] = qv.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll_count(4)
            for (short d = 0; d < 32; ++d) {
                const st_vec_t hv = *(threadgroup const st_vec_t *) (Hb + d * H_STRIDE + n0);
                const float2   w2 = *(threadgroup const float2   *) (p1_W + d * 68 + m0);
                const float2   q2 = *(threadgroup const float2   *) (p1_Q + d * 68 + m0);
                wh0 += w2.x * hv; wh1 += w2.y * hv;
                qh0 += q2.x * hv; qh1 += q2.y * hv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write v_new = u - w @ H back to sc.u, write o_inter to dst, stage Vd = gs * v_new in LDS
        {
            const ulong u_off0 = ((ulong) (m0 + 0) * 128UL + (ulong) (v0 + n0)) * sizeof(float);
            const st_vec_t vn0 = (m0 + 0 < nt) ? (*(device const st_vec_t *) (u_ptr + u_off0) - wh0) : st_vec_t(0.0f);
            *(device st_vec_t *) (u_ptr + u_off0) = vn0;
            if (m0 + 0 < nt) {
                *(device st_vec_t *) (dst_base + (ulong) (t0 + m0 + 0) * dst_t_stride + (ulong) (v0 + n0) * sizeof(float)) =
                    (args.scale * ge[m0 + 0]) * qh0;
            }
            *(threadgroup st_vec_t *) (Vd + (m0 + 0) * H_STRIDE + n0) = vn0 * gs[m0 + 0];

            const ulong u_off1 = ((ulong) (m0 + 1) * 128UL + (ulong) (v0 + n0)) * sizeof(float);
            const st_vec_t vn1 = (m0 + 1 < nt) ? (*(device const st_vec_t *) (u_ptr + u_off1) - wh1) : st_vec_t(0.0f);
            *(device st_vec_t *) (u_ptr + u_off1) = vn1;
            if (m0 + 1 < nt) {
                *(device st_vec_t *) (dst_base + (ulong) (t0 + m0 + 1) * dst_t_stride + (ulong) (v0 + n0) * sizeof(float)) =
                    (args.scale * ge[m0 + 1]) * qh1;
            }
            *(threadgroup st_vec_t *) (Vd + (m0 + 1) * H_STRIDE + n0) = vn1 * gs[m0 + 1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase B: H = exp(g_last) * H + K^T @ Vd in 2 slabs of 32 tokens (2 vector LDS reads per 16 FMAs)
        const float el = exp(g_last);
        hr0 *= el; hr1 *= el; hr2 *= el; hr3 *= el;

#pragma clang loop unroll(disable)
        for (short slab = 0; slab < 2; ++slab) {
            const short r0 = slab * 32;
            const short ns = (short) min(32, max(0, (int) nt - (int) r0));
            if (ns > 0) {
#pragma clang loop unroll(disable)
                for (short u = 0; u < 4; u += 2) {
                    const short rr0 = kr_r0 + (u + 0) * 8;
                    const short rr1 = kr_r0 + (u + 1) * 8;
                    float4 kv0 = float4(0.0f), kv1 = float4(0.0f);
                    if (rr0 < ns) kv0 = float4(*(device const packed_float4 *) ((device const float *) (k_base + (ulong) (t0 + r0 + rr0) * args.nb12) + kr_c4));
                    if (rr1 < ns) kv1 = float4(*(device const packed_float4 *) ((device const float *) (k_base + (ulong) (t0 + r0 + rr1) * args.nb12) + kr_c4));
                    Kraw4[rr0 * 33 + kc4_idx] = kv0;
                    Kraw4[rr1 * 33 + kc4_idx] = kv1;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (ns == 32) {
#pragma clang loop unroll_count(4)
                    for (short r = 0; r < 32; ++r) {
                        const float4   kv = Kraw4[r * 33 + ti];
                        const st_vec_t vv = *(threadgroup const st_vec_t *) (Vd + (r0 + r) * H_STRIDE + tj * VEC_N);
                        hr0 += kv.x * vv;
                        hr1 += kv.y * vv;
                        hr2 += kv.z * vv;
                        hr3 += kv.w * vv;
                    }
                } else {
                    for (short r = 0; r < ns; ++r) {
                        const float4   kv = Kraw4[r * 33 + ti];
                        const st_vec_t vv = *(threadgroup const st_vec_t *) (Vd + (r0 + r) * H_STRIDE + tj * VEC_N);
                        hr0 += kv.x * vv;
                        hr1 += kv.y * vv;
                        hr2 += kv.z * vv;
                        hr3 += kv.w * vv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (!(FC_gated_delta_net_rep && args.keep)) {
        FOR_UNROLL (short j = 0; j < VEC_N; ++j) {
            *(device packed_float4 *) (ds_head + (ulong) (v0 + tj * VEC_N + j) * 128UL + (ulong) k4_off) =
                packed_float4(gdn_st_io<BV>::get(hr0, j), gdn_st_io<BV>::get(hr1, j),
                              gdn_st_io<BV>::get(hr2, j), gdn_st_io<BV>::get(hr3, j));
        }
    }
}

typedef decltype(kernel_gated_delta_net_chunk_fwd_h_impl<16>) kernel_gated_delta_net_chunk_fwd_h_t;

template [[host_name("kernel_gated_delta_net_chunk_fwd_h_8")]]  kernel kernel_gated_delta_net_chunk_fwd_h_t kernel_gated_delta_net_chunk_fwd_h_impl<8>;
template [[host_name("kernel_gated_delta_net_chunk_fwd_h_16")]] kernel kernel_gated_delta_net_chunk_fwd_h_t kernel_gated_delta_net_chunk_fwd_h_impl<16>;
template [[host_name("kernel_gated_delta_net_chunk_fwd_h_32")]] kernel kernel_gated_delta_net_chunk_fwd_h_t kernel_gated_delta_net_chunk_fwd_h_impl<32>;

// Stage 3: intra-chunk output accumulation O += tril(scale * exp(gc_r - gc_s) * (Q @ K^T)) @ v_new.
// 100% parallel across all (chunk, K-head, seq); shares Q @ K^T across all G = H / Hq V-heads.
// Grid: (Hq or H, NT, B), block: 256, LDS: 30,336 B (<= 32 KiB for 2 WGs/CU on Vega 20).
kernel void kernel_gated_delta_net_chunk_fwd_o(
        constant ggml_metal_kargs_gated_delta_net_chunk & args,
        device const char * q,
        device const char * k,
        device       char * dst,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint3  tpg  [[threadgroups_per_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int h0     = (int) tgpig.x;
    const int h_step = (int) tpg.x;
    const int hq     = h0 % args.Hq;
    const int c      = (int) tgpig.y;
    const int ib     = (int) tgpig.z;

    const int t0 = c * 64;
    const short nt = (short) min(64, args.T - t0);

    threadgroup float  * Ks       = shmem;               // [32][68] = 2176 floats
    threadgroup float  * Qs       = shmem + 2176;        // [32][68] = 2176 floats (end 4352)
    threadgroup float  * P_s      = shmem;               // [64][68] = 4352 floats (aliases Ks+Qs)
    threadgroup float  * P_qk_tri = shmem + 4352;        // [2080]   = 2080 floats (end 6432)
    threadgroup float  * V_s      = shmem + 6432;        // [16][68] = 1088 floats (16B aligned, end 7520)
    threadgroup float4 * V_s4     = (threadgroup float4 *) V_s;
    threadgroup float  * gc_s     = shmem + 7520;        // [64]     (end 7584 = 30,336 B)

    device const char * q_base = q + (ulong) ib * args.nb03 + (ulong) hq * args.nb01;
    device const char * k_base = k + (ulong) ib * args.nb13 + (ulong) hq * args.nb11;

    const short r4 = tiitg & 15;
    const short c4 = tiitg >> 4;
    const short r0 = r4 * 4;
    const short c0 = c4 * 4;

    const short ld_col4 = (tiitg & 7) * 4;
    const short ld_row  = tiitg >> 3;

    float4 qk0 = float4(0.0f), qk1 = float4(0.0f), qk2 = float4(0.0f), qk3 = float4(0.0f);

    for (short d0 = 0; d0 < 128; d0 += 32) {
        float4 k_lo = float4(0.0f), k_hi = float4(0.0f);
        float4 q_lo = float4(0.0f), q_hi = float4(0.0f);
        if (ld_row < nt) {
            k_lo = float4(*(device const packed_float4 *) ((device const float *) (k_base + (ulong) (t0 + ld_row) * args.nb12) + d0 + ld_col4));
            q_lo = float4(*(device const packed_float4 *) ((device const float *) (q_base + (ulong) (t0 + ld_row) * args.nb02) + d0 + ld_col4));
        }
        if (ld_row + 32 < nt) {
            k_hi = float4(*(device const packed_float4 *) ((device const float *) (k_base + (ulong) (t0 + ld_row + 32) * args.nb12) + d0 + ld_col4));
            q_hi = float4(*(device const packed_float4 *) ((device const float *) (q_base + (ulong) (t0 + ld_row + 32) * args.nb02) + d0 + ld_col4));
        }
        Ks[(ld_col4 + 0) * 68 + ld_row]      = k_lo.x; Ks[(ld_col4 + 1) * 68 + ld_row]      = k_lo.y;
        Ks[(ld_col4 + 2) * 68 + ld_row]      = k_lo.z; Ks[(ld_col4 + 3) * 68 + ld_row]      = k_lo.w;
        Qs[(ld_col4 + 0) * 68 + ld_row]      = q_lo.x; Qs[(ld_col4 + 1) * 68 + ld_row]      = q_lo.y;
        Qs[(ld_col4 + 2) * 68 + ld_row]      = q_lo.z; Qs[(ld_col4 + 3) * 68 + ld_row]      = q_lo.w;
        Ks[(ld_col4 + 0) * 68 + ld_row + 32] = k_hi.x; Ks[(ld_col4 + 1) * 68 + ld_row + 32] = k_hi.y;
        Ks[(ld_col4 + 2) * 68 + ld_row + 32] = k_hi.z; Ks[(ld_col4 + 3) * 68 + ld_row + 32] = k_hi.w;
        Qs[(ld_col4 + 0) * 68 + ld_row + 32] = q_hi.x; Qs[(ld_col4 + 1) * 68 + ld_row + 32] = q_hi.y;
        Qs[(ld_col4 + 2) * 68 + ld_row + 32] = q_hi.z; Qs[(ld_col4 + 3) * 68 + ld_row + 32] = q_hi.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll_count(2)
        for (short d = 0; d < 32; ++d) {
            const float4 kc = *(threadgroup const float4 *) (Ks + d * 68 + c0);
            const float4 qr = *(threadgroup const float4 *) (Qs + d * 68 + r0);
            qk0 += qr * kc.x; qk1 += qr * kc.y; qk2 += qr * kc.z; qk3 += qr * kc.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float4 qk_arr[4] = { qk0, qk1, qk2, qk3 };
    FOR_UNROLL (short e = 0; e < 4; ++e) {
        const short s = c0 + e;
        if (s <= r0 + 0) P_qk_tri[((r0 + 0) * (r0 + 1)) / 2 + s] = qk_arr[e].x;
        if (s <= r0 + 1) P_qk_tri[((r0 + 1) * (r0 + 2)) / 2 + s] = qk_arr[e].y;
        if (s <= r0 + 2) P_qk_tri[((r0 + 2) * (r0 + 3)) / 2 + s] = qk_arr[e].z;
        if (s <= r0 + 3) P_qk_tri[((r0 + 3) * (r0 + 4)) / 2 + s] = qk_arr[e].w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const gdn_chunk_scratch sc = gdn_chunk_scratch_init(dst, args);
    const ulong dst_t_stride = (ulong) args.H * 128UL * sizeof(float);
    const short tr  = tiitg >> 4;
    const short tc  = tiitg & 15;
    const short or0 = tr * 4;

    for (int h = h0; h < args.H; h += h_step) {
        const ulong bhc = ((ulong) ib * (ulong) args.H + (ulong) h) * (ulong) args.NT + (ulong) c;
        if (tiitg < 64) {
            gc_s[tiitg] = sc.gc[bhc * 64UL + tiitg];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // build transposed P_s[s][r] = M_qk[r, s] in [64][68] for coalesced float4 LDS reads
        for (int i = tiitg; i < 4096; i += 256) {
            const short r = i >> 6;
            const short s = i & 63;
            P_s[s * 68 + r] = (r < nt && s <= r)
                ? (args.scale * exp(gc_s[r] - gc_s[s]) * P_qk_tri[(r * (r + 1)) / 2 + s])
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float4 * vn4 = (device const float4 *) (sc.u + bhc * GDN_CHUNK_STRIDE);
        device char * dst_base = dst + (((ulong) ib * (ulong) args.T * (ulong) args.H + (ulong) h) * 128UL) * sizeof(float);

#pragma clang loop unroll(disable)
        for (short slab = 0; slab < 2; ++slab) {
            float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

#pragma clang loop unroll(disable)
            for (short mb = 0; mb < 4; ++mb) {
                const short m0 = mb * 16;
                const short mr = m0 + tr;
                V_s4[tr * 17 + tc] = (mr < nt) ? vn4[mr * 32 + slab * 16 + tc] : float4(0.0f);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (or0 >= m0 + 16 && or0 < nt) {
#pragma clang loop unroll_count(4)
                    for (short dm = 0; dm < 16; ++dm) {
                        const float4 pv = *(threadgroup const float4 *) (P_s + (m0 + dm) * 68 + or0);
                        const float4 vv = V_s4[dm * 17 + tc];
                        o0 += pv.x * vv; o1 += pv.y * vv; o2 += pv.z * vv; o3 += pv.w * vv;
                    }
                } else if (or0 + 3 >= m0 && or0 < nt) {
                    const short dlim = min((short) 16, (short) (or0 + 4 - m0));
                    for (short dm = 0; dm < dlim; ++dm) {
                        const float4 pv = *(threadgroup const float4 *) (P_s + (m0 + dm) * 68 + or0);
                        const float4 vv = V_s4[dm * 17 + tc];
                        o0 += pv.x * vv; o1 += pv.y * vv; o2 += pv.z * vv; o3 += pv.w * vv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (or0 + 0 < nt) *((device float4 *) (dst_base + (ulong) (t0 + or0 + 0) * dst_t_stride) + slab * 16 + tc) += o0;
            if (or0 + 1 < nt) *((device float4 *) (dst_base + (ulong) (t0 + or0 + 1) * dst_t_stride) + slab * 16 + tc) += o1;
            if (or0 + 2 < nt) *((device float4 *) (dst_base + (ulong) (t0 + or0 + 2) * dst_t_stride) + slab * 16 + tc) += o2;
            if (or0 + 3 < nt) *((device float4 *) (dst_base + (ulong) (t0 + or0 + 3) * dst_t_stride) + slab * 16 + tc) += o3;
        }
    }
}

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + ((ulong) i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (int t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif

// Backward of the gated delta rule, chunked as in flash-linear-attention (chunk_gated_delta_rule_bwd): chunks of 64
// tokens, the WY form of each chunk, the state at every chunk start, then the gradients from matrix products. Head
// size 128, f32 throughout. The state h of a chunk is S[i][j] (i over k, j over v); the cache layout is its transpose.

#define GDN_BT  64
#define GDN_S   128
#define GDN_P32 33  // a block of 32 columns, padded
#define GDN_P64 65
#define GDN_P16 132 // a row block of 16 x 128, padded

struct gdn_back_scratch {
    device float * gc; // [B*H][Tp]      cumulative log gate inside the chunk
    device float * dg; // [2][B*H][Tp]   d gc from the two halves of k
    device float * ai; // [B*H][NT][64*64] inverse of I + L
    device float * w;  // [B*H][Tp][S]   w, then -dw
    device float * u;  // [B*H][Tp][S]   u, then v_new
    device float * dv; // [B*H][Tp][S]   intra-chunk dv, then the full du
    device float * hs; // [B*H][NT][S*S] state at each chunk start
    device float * dh; // [B*H][NT][S*S] gradient of the state at each chunk end
};

static inline gdn_back_scratch gdn_back_scratch_of(constant ggml_metal_kargs_gated_delta_net_back & a, device char * dst) {
    const ulong bh = (ulong) a.B*a.H;
    const ulong tp = (ulong) a.NT*GDN_BT;
    gdn_back_scratch s;
    s.gc = (device float *) (dst + a.offs);
    s.dg = s.gc + bh*tp;
    s.ai = s.dg + 2*bh*tp;
    s.w  = s.ai + bh*a.NT*GDN_BT*GDN_BT;
    s.u  = s.w  + bh*tp*GDN_S;
    s.dv = s.u  + bh*tp*GDN_S;
    s.hs = s.dv + bh*tp*GDN_S;
    s.dh = s.hs + bh*a.NT*GDN_S*GDN_S;
    return s;
}

// one thread loads 8 consecutive values of a 64 x 32 block (row tiitg/4)
static inline void gdn_ld8(threadgroup float * dst, device const float * src, bool ok, ushort tiitg) {
    const short r = tiitg >> 2;
    const short c = (tiitg & 3)*8;
    float4 a = 0.0f, b = 0.0f;
    if (ok) {
        a = ((device const float4 *) (src + c))[0];
        b = ((device const float4 *) (src + c))[1];
    }
    threadgroup float * d = dst + r*GDN_P32 + c;
    d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w;
    d[4] = b.x; d[5] = b.y; d[6] = b.z; d[7] = b.w;
}

// one thread loads 8 consecutive values of a 16 x 128 block (row tiitg/16)
static inline void gdn_ld8_rows(threadgroup float * dst, device const float * src, bool ok, ushort tiitg) {
    const short r = tiitg >> 4;
    const short c = (tiitg & 15)*8;
    float4 a = 0.0f, b = 0.0f;
    if (ok) {
        a = ((device const float4 *) (src + c))[0];
        b = ((device const float4 *) (src + c))[1];
    }
    threadgroup float * d = dst + r*GDN_P16 + c;
    d[0] = a.x; d[1] = a.y; d[2] = a.z; d[3] = a.w;
    d[4] = b.x; d[5] = b.y; d[6] = b.z; d[7] = b.w;
}

// grid (NT, H, B): gc, L = strict_lower(beta_i k_i.k_j exp(gc_i - gc_j)), its inverse A = (I + L)^-1,
// w = A (beta exp(gc) k), u = A (beta v), and the intra-chunk dv = (scale k_i.q_j exp(gc_j - gc_i), i <= j) dO
kernel void kernel_gated_delta_net_back_prep(
        constant ggml_metal_kargs_gated_delta_net_back & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * grad,
        device       char * dst,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int c  = tgpig.x;
    const int h  = tgpig.y;
    const int ib = tgpig.z;
    const int hq = h % args.Hq;
    const int t0 = c*GDN_BT;
    const int nt = min(GDN_BT, args.T - t0);
    const ulong bh = (ulong) ib*args.H + h;
    const ulong tp = (ulong) args.NT*GDN_BT;

    const gdn_back_scratch sc = gdn_back_scratch_of(args, dst);

    threadgroup float * gcs = shmem;
    threadgroup float * bs  = gcs + 64;
    threadgroup float * tot = bs  + 64;
    threadgroup float * Am  = tot + 4;            // L, then A
    threadgroup float * Pm  = Am + 64*GDN_P64;
    threadgroup float * Xa  = Pm + 64*GDN_P64;
    threadgroup float * Xb  = Xa + 64*GDN_P32;

    {
        float gv = 0.0f;
        float bv = 0.0f;
        if (tiitg < nt) {
            gv = *(device const float *) (g + ib*args.nb33 + (t0 + tiitg)*args.nb32 + h*args.nb31);
            bv = *(device const float *) (b + ib*args.nb43 + (t0 + tiitg)*args.nb42 + h*args.nb41);
        }
        float ps = simd_prefix_inclusive_sum(gv);
        if (tiitg == 31) {
            tot[0] = ps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg < 64) {
            ps += sgitg == 1 ? tot[0] : 0.0f;
            gcs[tiitg] = ps;
            bs[tiitg]  = bv;
            sc.gc[bh*tp + t0 + tiitg] = ps;
        }
    }

    const bool lok = (int) (tiitg >> 2) < nt;
    device const float * krow = (device const float *) (k + ib*args.nb13 + (t0 + (tiitg >> 2))*args.nb12 + hq*args.nb11);
    device const float * qrow = (device const float *) (q + ib*args.nb03 + (t0 + (tiitg >> 2))*args.nb02 + hq*args.nb01);
    device const float * vrow = (device const float *) (v + ib*args.nb23 + (t0 + (tiitg >> 2))*args.nb22 + h*args.nb21);
    device const float * orow = (device const float *) grad + (((ulong) ib*args.T + t0 + (tiitg >> 2))*args.H + h)*GDN_S;

    // k k^T and k q^T over the head dimension
    const short tr = tiitg/16;
    const short tc = tiitg%16;
    float kk[4][4];
    float kq[4][4];
    FOR_UNROLL (short a = 0; a < 4; ++a) {
        FOR_UNROLL (short e = 0; e < 4; ++e) {
            kk[a][e] = 0.0f;
            kq[a][e] = 0.0f;
        }
    }
    for (short cb = 0; cb < GDN_S/32; ++cb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gdn_ld8(Xa, krow + cb*32, lok, tiitg);
        gdn_ld8(Xb, qrow + cb*32, lok, tiitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short x = 0; x < 32; ++x) {
            float ar[4], bk[4], bq[4];
            FOR_UNROLL (short a = 0; a < 4; ++a) {
                ar[a] = Xa[(tr + 16*a)*GDN_P32 + x];
                bk[a] = Xa[(tc + 16*a)*GDN_P32 + x];
                bq[a] = Xb[(tc + 16*a)*GDN_P32 + x];
            }
            FOR_UNROLL (short a = 0; a < 4; ++a) {
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    kk[a][e] += ar[a]*bk[e];
                    kq[a][e] += ar[a]*bq[e];
                }
            }
        }
    }
    FOR_UNROLL (short a = 0; a < 4; ++a) {
        FOR_UNROLL (short e = 0; e < 4; ++e) {
            const short r = tr + 16*a;
            const short s = tc + 16*e;
            Am[r*GDN_P64 + s] = r >  s ? bs[r]*kk[a][e]*exp(gcs[r] - gcs[s]) : 0.0f;
            Pm[r*GDN_P64 + s] = r <= s ? args.scale*kq[a][e]*exp(gcs[s] - gcs[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // (I + L)^-1 as in fla solve_tril: the four diagonal 16 x 16 blocks by forward substitution, then the blocks
    // below them from products of the blocks already known
    {
        const short d  = tiitg >> 6;
        const short j  = (tiitg >> 2) & 15;
        const short p  = tiitg & 3;
        const short o  = 16*d;
        for (short i = 1; i < 16; ++i) {
            float s = 0.0f;
            if (j < i) {
                for (short m = j + 1 + p; m < i; m += 4) {
                    s += Am[(o + i)*GDN_P64 + o + m]*Am[(o + m)*GDN_P64 + o + j];
                }
                s += p == 0 ? Am[(o + i)*GDN_P64 + o + j] : 0.0f;
            }
            s += simd_shuffle_xor(s, 1);
            s += simd_shuffle_xor(s, 2);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (j < i && p == 0) {
                Am[(o + i)*GDN_P64 + o + j] = -s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tiitg < 64) {
            Am[tiitg*GDN_P64 + tiitg] = 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // block (I, J) of Am; X* are 16 x 16 temporaries in Xa/Xb
        #define GDN_AB(I, J, i, j) Am[(16*(I) + (i))*GDN_P64 + 16*(J) + (j)]
        threadgroup float * X21 = Xa;
        threadgroup float * X32 = Xa + 256;
        threadgroup float * X43 = Xa + 512;
        threadgroup float * X31 = Xa + 768;
        threadgroup float * X42 = Xa + 1024;
        threadgroup float * X41 = Xa + 1280;
        threadgroup float * Tm  = Xb;          // 3 x 256
        const short i = tiitg >> 4;
        const short jj = tiitg & 15;

        // T = L_{n+1,n} A_nn, then A_{n+1,n} = -A_{n+1,n+1} T
        FOR_UNROLL (short n = 0; n < 3; ++n) {
            float s = 0.0f;
            for (short m = 0; m < 16; ++m) {
                s += GDN_AB(n + 1, n, i, m)*GDN_AB(n, n, m, jj);
            }
            Tm[n*256 + i*16 + jj] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short n = 0; n < 3; ++n) {
            float s = 0.0f;
            for (short m = 0; m < 16; ++m) {
                s += GDN_AB(n + 1, n + 1, i, m)*Tm[n*256 + m*16 + jj];
            }
            (n == 0 ? X21 : n == 1 ? X32 : X43)[i*16 + jj] = -s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // A_31 = -A_33 (L_31 A_11 + L_32 A_21), A_42 = -A_44 (L_42 A_22 + L_43 A_32)
        FOR_UNROLL (short n = 0; n < 2; ++n) {
            threadgroup const float * Xn = n == 0 ? X21 : X32;
            float s = 0.0f;
            for (short m = 0; m < 16; ++m) {
                s += GDN_AB(n + 2, n, i, m)*GDN_AB(n, n, m, jj) + GDN_AB(n + 2, n + 1, i, m)*Xn[m*16 + jj];
            }
            Tm[n*256 + i*16 + jj] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short n = 0; n < 2; ++n) {
            float s = 0.0f;
            for (short m = 0; m < 16; ++m) {
                s += GDN_AB(n + 2, n + 2, i, m)*Tm[n*256 + m*16 + jj];
            }
            (n == 0 ? X31 : X42)[i*16 + jj] = -s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // A_41 = -A_44 (L_41 A_11 + L_42 A_21 + L_43 A_31)
        {
            float s = 0.0f;
            for (short m = 0; m < 16; ++m) {
                s += GDN_AB(3, 0, i, m)*GDN_AB(0, 0, m, jj) + GDN_AB(3, 1, i, m)*X21[m*16 + jj] + GDN_AB(3, 2, i, m)*X31[m*16 + jj];
            }
            Tm[i*16 + jj] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float s = 0.0f;
            for (short m = 0; m < 16; ++m) {
                s += GDN_AB(3, 3, i, m)*Tm[m*16 + jj];
            }
            X41[i*16 + jj] = -s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        GDN_AB(1, 0, i, jj) = X21[i*16 + jj];
        GDN_AB(2, 1, i, jj) = X32[i*16 + jj];
        GDN_AB(3, 2, i, jj) = X43[i*16 + jj];
        GDN_AB(2, 0, i, jj) = X31[i*16 + jj];
        GDN_AB(3, 1, i, jj) = X42[i*16 + jj];
        GDN_AB(3, 0, i, jj) = X41[i*16 + jj];
        #undef GDN_AB
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    {
        device float * ao = sc.ai + (bh*args.NT + c)*GDN_BT*GDN_BT;
        for (short e = tiitg; e < GDN_BT*GDN_BT; e += 256) {
            ao[e] = Am[(e/64)*GDN_P64 + e%64];
        }
    }

    // w, u and the intra-chunk dv, 32 columns at a time: rows wr and wr + 32, columns wc + 8*e
    const short wr = tiitg/8;
    const short wc = tiitg%8;
    for (short cb = 0; cb < GDN_S/32; ++cb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gdn_ld8(Xa, krow + cb*32, lok, tiitg);
        gdn_ld8(Xb, vrow + cb*32, lok, tiitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const short r = tiitg >> 2;
            const float fk = bs[r]*exp(gcs[r]);
            FOR_UNROLL (short e = 0; e < 8; ++e) {
                Xa[r*GDN_P32 + (tiitg & 3)*8 + e] *= fk;
                Xb[r*GDN_P32 + (tiitg & 3)*8 + e] *= bs[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float aw[2][4] = { { 0.0f } };
        float au[2][4] = { { 0.0f } };
        for (short m = 0; m < 64; ++m) {
            const float a0 = Am[wr*GDN_P64 + m];
            const float a1 = Am[(wr + 32)*GDN_P64 + m];
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                const float xw = Xa[m*GDN_P32 + wc + 8*e];
                const float xu = Xb[m*GDN_P32 + wc + 8*e];
                aw[0][e] += a0*xw; aw[1][e] += a1*xw;
                au[0][e] += a0*xu; au[1][e] += a1*xu;
            }
        }
        FOR_UNROLL (short f = 0; f < 2; ++f) {
            const ulong row = (bh*tp + t0 + wr + 32*f)*GDN_S + cb*32 + wc;
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                sc.w[row + 8*e] = aw[f][e];
                sc.u[row + 8*e] = au[f][e];
            }
        }
    }
    for (short cb = 0; cb < GDN_S/32; ++cb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        gdn_ld8(Xa, orow + cb*32, lok, tiitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ad[2][4] = { { 0.0f } };
        for (short m = 0; m < 64; ++m) {
            const float p0 = Pm[wr*GDN_P64 + m];
            const float p1 = Pm[(wr + 32)*GDN_P64 + m];
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                const float x = Xa[m*GDN_P32 + wc + 8*e];
                ad[0][e] += p0*x; ad[1][e] += p1*x;
            }
        }
        FOR_UNROLL (short f = 0; f < 2; ++f) {
            const ulong row = (bh*tp + t0 + wr + 32*f)*GDN_S + cb*32 + wc;
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                sc.dv[row + 8*e] = ad[f][e];
            }
        }
    }
}

// grid (4, H, B), one block of 32 value columns each: the state at each chunk start, v_new = u - w h stored over u,
// h <- exp(gl) h + k^T (exp(gl - gc) v_new)
kernel void kernel_gated_delta_net_back_fwd_h(
        constant ggml_metal_kargs_gated_delta_net_back & args,
        device const char * k,
        device const char * s,
        device       char * dst,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int j0 = tgpig.x*32;
    const int h  = tgpig.y;
    const int ib = tgpig.z;
    const int hq = h % args.Hq;
    const ulong bh = (ulong) ib*args.H + h;
    const ulong tp = (ulong) args.NT*GDN_BT;

    const gdn_back_scratch sc = gdn_back_scratch_of(args, dst);

    threadgroup float * Hb  = shmem;              // 128 x 33
    threadgroup float * Xb  = Hb + 128*GDN_P32;   // 64 x 33, or 16 x 132
    threadgroup float * Vd  = Xb + 64*GDN_P32;    // 64 x 33
    threadgroup float * gcs = Vd + 64*GDN_P32;

    // the state: rows ti + 32*a, columns tj + 8*e of this block; v_new: rows vr, vr + 32, columns tj + 8*e
    const short ti = tiitg/8;
    const short tj = tiitg%8;
    float hr[4][4];
    {
        device const float * s0 = (device const float *) (s + ib*args.nb53 + h*args.nb52);
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                hr[a][e] = s0[(j0 + tj + 8*e)*GDN_S + ti + 32*a];
            }
        }
    }

    for (int c = 0; c < args.NT; ++c) {
        const int t0 = c*GDN_BT;
        const int nt = min(GDN_BT, args.T - t0);
        device float * hs = sc.hs + (bh*args.NT + c)*GDN_S*GDN_S;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                hs[(ti + 32*a)*GDN_S + j0 + tj + 8*e] = hr[a][e];
                Hb[(ti + 32*a)*GDN_P32 + tj + 8*e]    = hr[a][e];
            }
        }
        if (tiitg < 64) {
            gcs[tiitg] = sc.gc[bh*tp + t0 + tiitg];
        }

        float acc[2][4] = { { 0.0f } };
        for (short kb = 0; kb < GDN_S/32; ++kb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gdn_ld8(Xb, sc.w + (bh*tp + t0 + (tiitg >> 2))*GDN_S + kb*32, true, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short x = 0; x < 32; ++x) {
                const float w0 = Xb[ti*GDN_P32 + x];
                const float w1 = Xb[(ti + 32)*GDN_P32 + x];
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    const float hv = Hb[(kb*32 + x)*GDN_P32 + tj + 8*e];
                    acc[0][e] += w0*hv;
                    acc[1][e] += w1*hv;
                }
            }
        }
        const float gl = gcs[GDN_BT - 1];
        FOR_UNROLL (short f = 0; f < 2; ++f) {
            const short r = ti + 32*f;
            const float dec = exp(gl - gcs[r]);
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                device float * up = sc.u + (bh*tp + t0 + r)*GDN_S + j0 + tj + 8*e;
                const float vn = *up - acc[f][e];
                *up = vn;
                Vd[r*GDN_P32 + tj + 8*e] = vn*dec;
            }
        }

        const float eg = exp(gl);
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                hr[a][e] *= eg;
            }
        }
        device const float * krow = (device const float *) (k + ib*args.nb13 + hq*args.nb11);
        for (short rb = 0; rb < GDN_BT/16; ++rb) {
            const int r = rb*16 + (tiitg >> 4);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gdn_ld8_rows(Xb, (device const float *) ((device const char *) krow + (t0 + r)*args.nb12), r < nt, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short rr = 0; rr < 16; ++rr) {
                float kv[4], vv[4];
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    kv[a] = Xb[rr*GDN_P16 + ti + 32*a];
                    vv[a] = Vd[(rb*16 + rr)*GDN_P32 + tj + 8*a];
                }
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        hr[a][e] += kv[a]*vv[e];
                    }
                }
            }
        }
    }
}

// grid (4, H, B), backward over the chunks: dh at each chunk end, du = dv + exp(gl - gc) k dh stored over dv,
// dh <- exp(gl) dh + scale (exp(gc) q)^T dO - w^T du; the gradient of the initial state at the end
kernel void kernel_gated_delta_net_back_dhu(
        constant ggml_metal_kargs_gated_delta_net_back & args,
        device const char * q,
        device const char * k,
        device const char * grad,
        device       char * dst,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int j0 = tgpig.x*32;
    const int h  = tgpig.y;
    const int ib = tgpig.z;
    const int hq = h % args.Hq;
    const ulong bh = (ulong) ib*args.H + h;
    const ulong tp = (ulong) args.NT*GDN_BT;

    const gdn_back_scratch sc = gdn_back_scratch_of(args, dst);

    threadgroup float * Hb  = shmem;              // 128 x 33, then the q and w row blocks
    threadgroup float * Qb  = shmem;              // 16 x 132
    threadgroup float * Wb  = shmem + 16*GDN_P16; // 16 x 132
    threadgroup float * Kb  = Hb + 128*GDN_P32;   // 64 x 33
    threadgroup float * Dv  = Kb + 64*GDN_P32;    // 64 x 33
    threadgroup float * Do  = Dv + 64*GDN_P32;    // 64 x 33
    threadgroup float * gcs = Do + 64*GDN_P32;

    const short ti = tiitg/8;
    const short tj = tiitg%8;
    float dh[4][4];
    {
        device const float * dht = (device const float *) grad + (ulong) GDN_S*args.H*args.T*args.B + bh*GDN_S*GDN_S;
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                dh[a][e] = args.has_dht ? dht[(j0 + tj + 8*e)*GDN_S + ti + 32*a] : 0.0f;
            }
        }
    }

    device const float * kbase = (device const float *) (k + ib*args.nb13 + hq*args.nb11);
    device const float * qbase = (device const float *) (q + ib*args.nb03 + hq*args.nb01);

    for (int c = args.NT - 1; c >= 0; --c) {
        const int t0 = c*GDN_BT;
        const int nt = min(GDN_BT, args.T - t0);
        device float * dhs = sc.dh + (bh*args.NT + c)*GDN_S*GDN_S;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                dhs[(ti + 32*a)*GDN_S + j0 + tj + 8*e] = dh[a][e];
                Hb[(ti + 32*a)*GDN_P32 + tj + 8*e]     = dh[a][e];
            }
        }
        if (tiitg < 64) {
            gcs[tiitg] = sc.gc[bh*tp + t0 + tiitg];
        }

        float acc[2][4] = { { 0.0f } };
        for (short kb = 0; kb < GDN_S/32; ++kb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gdn_ld8(Kb, (device const float *) ((device const char *) kbase + (t0 + (tiitg >> 2))*args.nb12) + kb*32,
                    (int) (tiitg >> 2) < nt, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short x = 0; x < 32; ++x) {
                const float k0 = Kb[ti*GDN_P32 + x];
                const float k1 = Kb[(ti + 32)*GDN_P32 + x];
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    const float hv = Hb[(kb*32 + x)*GDN_P32 + tj + 8*e];
                    acc[0][e] += k0*hv;
                    acc[1][e] += k1*hv;
                }
            }
        }
        const float gl = gcs[GDN_BT - 1];
        FOR_UNROLL (short f = 0; f < 2; ++f) {
            const short r = ti + 32*f;
            const float dec = exp(gl - gcs[r]);
            const float qs  = args.scale*exp(gcs[r]);
            device const float * orow = (device const float *) grad + (((ulong) ib*args.T + t0 + r)*args.H + h)*GDN_S + j0;
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                device float * dvp = sc.dv + (bh*tp + t0 + r)*GDN_S + j0 + tj + 8*e;
                const float d2 = *dvp + acc[f][e]*dec;
                *dvp = d2;
                Dv[r*GDN_P32 + tj + 8*e] = d2;
                Do[r*GDN_P32 + tj + 8*e] = r < nt ? qs*orow[tj + 8*e] : 0.0f;
            }
        }

        const float eg = exp(gl);
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                dh[a][e] *= eg;
            }
        }
        for (short rb = 0; rb < GDN_BT/16; ++rb) {
            const int r = rb*16 + (tiitg >> 4);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gdn_ld8_rows(Qb, (device const float *) ((device const char *) qbase + (t0 + r)*args.nb02), r < nt, tiitg);
            gdn_ld8_rows(Wb, sc.w + (bh*tp + t0 + r)*GDN_S, true, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short rr = 0; rr < 16; ++rr) {
                float qv[4], wv[4], ov[4], dv[4];
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    qv[a] = Qb[rr*GDN_P16 + ti + 32*a];
                    wv[a] = Wb[rr*GDN_P16 + ti + 32*a];
                    ov[a] = Do[(rb*16 + rr)*GDN_P32 + tj + 8*a];
                    dv[a] = Dv[(rb*16 + rr)*GDN_P32 + tj + 8*a];
                }
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        dh[a][e] += qv[a]*ov[e] - wv[a]*dv[e];
                    }
                }
            }
        }
    }

    device float * ds = (device float *) dst + 2*(ulong) GDN_S*args.Hq*args.T*args.B + (ulong) GDN_S*args.H*args.T*args.B
                      + 2*(ulong) args.H*args.T*args.B + bh*GDN_S*GDN_S;
    FOR_UNROLL (short a = 0; a < 4; ++a) {
        FOR_UNROLL (short e = 0; e < 4; ++e) {
            ds[(j0 + tj + 8*e)*GDN_S + ti + 32*a] = dh[a][e];
        }
    }
}

// grid (2, NT, Hq*B), one half of the k dimension each, the value heads of a q/k head in turn: dq, the dk of the
// state path, -dw over w, and d gc of this half (fla chunk_bwd_kernel_dqkwg); dq and dk summed over the value heads
kernel void kernel_gated_delta_net_back_dqkwg(
        constant ggml_metal_kargs_gated_delta_net_back & args,
        device const char * q,
        device const char * k,
        device const char * grad,
        device       char * dst,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int kb = tgpig.x;
    const int c  = tgpig.y;
    const int hq = tgpig.z % args.Hq;
    const int ib = tgpig.z / args.Hq;
    const int t0 = c*GDN_BT;
    const int nt = min(GDN_BT, args.T - t0);
    const int k0 = kb*64;
    const ulong tp = (ulong) args.NT*GDN_BT;
    const ulong nbh = (ulong) args.B*args.H;

    const gdn_back_scratch sc = gdn_back_scratch_of(args, dst);

    // over the value blocks: dO, v_new, du (64 x 33 each), h and dh (64 rows of k x 33)
    threadgroup float * Do  = shmem;
    threadgroup float * Vn  = Do + 64*GDN_P32;
    threadgroup float * D2  = Vn + 64*GDN_P32;
    threadgroup float * Hk  = D2 + 64*GDN_P32;
    threadgroup float * Dk  = Hk + 64*GDN_P32;
    // after them: q, k of this half and the masked dO v_new^T (64 x 65 each)
    threadgroup float * Qk  = shmem;
    threadgroup float * Kk  = Qk + 64*GDN_P64;
    threadgroup float * Ds  = Kk + 64*GDN_P64;
    threadgroup float * gcs = Ds + 64*GDN_P64;
    threadgroup float * red = gcs + 64;

    const short tr = tiitg/16;
    const short tc = tiitg%16;

    device const float * qbase = (device const float *) (q + ib*args.nb03 + hq*args.nb01);
    device const float * kbase = (device const float *) (k + ib*args.nb13 + hq*args.nb11);

    float qs[4][4] = { { 0.0f } };
    float ks[4][4] = { { 0.0f } };

    for (int h = hq; h < args.H; h += args.Hq) {
        const ulong bh = (ulong) ib*args.H + h;
        device const float * hs  = sc.hs + (bh*args.NT + c)*GDN_S*GDN_S + (ulong) k0*GDN_S;
        device const float * dhs = sc.dh + (bh*args.NT + c)*GDN_S*GDN_S + (ulong) k0*GDN_S;
        const short lr = tiitg >> 2;
        device const float * orow = (device const float *) grad + (((ulong) ib*args.T + t0 + lr)*args.H + h)*GDN_S;

        float ds[4][4] = { { 0.0f } };
        float dq[4][4] = { { 0.0f } };
        float dk[4][4] = { { 0.0f } };
        float dw[4][4] = { { 0.0f } };
        float dgl = 0.0f;

        for (short vb = 0; vb < GDN_S/32; ++vb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (vb == 0 && tiitg < 64) {
                gcs[tiitg] = sc.gc[bh*tp + t0 + tiitg];
            }
            gdn_ld8(Do, orow + vb*32, lr < nt, tiitg);
            gdn_ld8(Vn, sc.u  + (bh*tp + t0 + lr)*GDN_S + vb*32, true, tiitg);
            gdn_ld8(D2, sc.dv + (bh*tp + t0 + lr)*GDN_S + vb*32, true, tiitg);
            gdn_ld8(Hk, hs  + lr*GDN_S + vb*32, true, tiitg);
            gdn_ld8(Dk, dhs + lr*GDN_S + vb*32, true, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short x = 0; x < 32; ++x) {
                float o[4], n[4], d[4], ns[4], hk[4], dh[4];
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    o[a]  = Do[(tr + 16*a)*GDN_P32 + x];
                    n[a]  = Vn[(tr + 16*a)*GDN_P32 + x];
                    d[a]  = D2[(tr + 16*a)*GDN_P32 + x];
                    ns[a] = Vn[(tc + 16*a)*GDN_P32 + x];
                    hk[a] = Hk[(tc + 16*a)*GDN_P32 + x];
                    dh[a] = Dk[(tc + 16*a)*GDN_P32 + x];
                }
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        ds[a][e] += o[a]*ns[e];
                        dq[a][e] += o[a]*hk[e];
                        dk[a][e] += n[a]*dh[e];
                        dw[a][e] += d[a]*hk[e];
                    }
                }
            }
            for (short e = tiitg; e < 64*32; e += 256) {
                dgl += Hk[(e/32)*GDN_P32 + e%32]*Dk[(e/32)*GDN_P32 + e%32];
            }
        }

        FOR_UNROLL (short a = 0; a < 4; ++a) {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                sc.w[(bh*tp + t0 + tr + 16*a)*GDN_S + k0 + tc + 16*e] = -dw[a][e];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const short r  = tiitg >> 2;
            const short c0 = (tiitg & 3)*16;
            const bool ok = r < nt;
            device const float * qr = (device const float *) ((device const char *) qbase + (t0 + r)*args.nb02) + k0 + c0;
            device const float * kr = (device const float *) ((device const char *) kbase + (t0 + r)*args.nb12) + k0 + c0;
            FOR_UNROLL (short e = 0; e < 16; ++e) {
                Qk[r*GDN_P64 + c0 + e] = ok ? qr[e] : 0.0f;
                Kk[r*GDN_P64 + c0 + e] = ok ? kr[e] : 0.0f;
            }
        }
        dgl = simd_sum(dgl);
        if (tiisg == 0) {
            red[sgitg] = dgl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float gl = gcs[GDN_BT - 1];
        float dg_last = 0.0f;
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            dg_last += red[i];
        }
        dg_last *= exp(gl);

        float part = 0.0f;
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            const short r = tr + 16*a;
            const float fq = exp(gcs[r])*args.scale;
            const float fk = exp(gl - gcs[r]);
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                const short s = tc + 16*e;
                dq[a][e] *= fq;
                dk[a][e] *= fk;
                part += dk[a][e]*Kk[r*GDN_P64 + s];
                Ds[r*GDN_P64 + s] = r >= s ? ds[a][e]*exp(gcs[r] - gcs[s])*args.scale : 0.0f;
            }
        }
        part = simd_sum(part);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiisg == 0) {
            red[sgitg] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            dg_last += red[i];
        }

        for (short x = 0; x < 64; ++x) {
            float dr[4], dc[4], kv[4], qv[4];
            FOR_UNROLL (short a = 0; a < 4; ++a) {
                dr[a] = Ds[(tr + 16*a)*GDN_P64 + x];
                dc[a] = Ds[x*GDN_P64 + tr + 16*a];
                kv[a] = Kk[x*GDN_P64 + tc + 16*a];
                qv[a] = Qk[x*GDN_P64 + tc + 16*a];
            }
            FOR_UNROLL (short a = 0; a < 4; ++a) {
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    dq[a][e] += dr[a]*kv[e];
                    dk[a][e] += dc[a]*qv[e];
                }
            }
        }

        FOR_UNROLL (short a = 0; a < 4; ++a) {
            const short r = tr + 16*a;
            float dgr = 0.0f;
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                const short s = tc + 16*e;
                dgr += dq[a][e]*Qk[r*GDN_P64 + s] - dk[a][e]*Kk[r*GDN_P64 + s];
                qs[a][e] += dq[a][e];
                ks[a][e] += dk[a][e];
            }
            dgr += simd_shuffle_xor(dgr, 1);
            dgr += simd_shuffle_xor(dgr, 2);
            dgr += simd_shuffle_xor(dgr, 4);
            dgr += simd_shuffle_xor(dgr, 8);
            if (tc == 0 && r < nt) {
                sc.dg[(kb*nbh + bh)*tp + t0 + r] = dgr + (r == nt - 1 ? dg_last : 0.0f);
            }
        }
    }

    device float * dqo = (device float *) dst;
    device float * dko = dqo + (ulong) GDN_S*args.Hq*args.T*args.B;
    FOR_UNROLL (short a = 0; a < 4; ++a) {
        const short r = tr + 16*a;
        if (r < nt) {
            const ulong row = (((ulong) ib*args.T + t0 + r)*args.Hq + hq)*GDN_S + k0;
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                dqo[row + tc + 16*e] = qs[a][e];
                dko[row + tc + 16*e] = ks[a][e];
            }
        }
    }
}

// grid (NT, Hq*B), the value heads of a q/k head in turn: the backward of w = A (beta exp(gc) k), u = A (beta v)
// and A = (I + L)^-1 (fla prepare_wy_repr_bwd), then d gc summed and turned into d g by the reverse cumsum
kernel void kernel_gated_delta_net_back_wy(
        constant ggml_metal_kargs_gated_delta_net_back & args,
        device const char * k,
        device const char * v,
        device const char * b,
        device       char * dst,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    const int c  = tgpig.x;
    const int hq = tgpig.y % args.Hq;
    const int ib = tgpig.y / args.Hq;
    const int t0 = c*GDN_BT;
    const int nt = min(GDN_BT, args.T - t0);
    const ulong tp = (ulong) args.NT*GDN_BT;
    const ulong nbh = (ulong) args.B*args.H;

    const gdn_back_scratch sc = gdn_back_scratch_of(args, dst);

    threadgroup float * Ai  = shmem;              // 64 x 65
    threadgroup float * Dm  = Ai + 64*GDN_P64;    // 64 x 65
    threadgroup float * X1  = Dm + 64*GDN_P64;    // 64 x 33
    threadgroup float * X2  = X1 + 64*GDN_P32;    // 64 x 33
    threadgroup float * Tm  = X1;                 // 64 x 65 over X1 and X2
    threadgroup float * gcs = X2 + 64*GDN_P32;
    threadgroup float * bs  = gcs + 64;
    threadgroup float * fac = bs  + 64;
    threadgroup float * dgr = fac + 64;
    threadgroup float * tot = dgr + 64;

    const short wr = tiitg/8;   // 64 x 32 blocks: rows wr, wr + 32, columns wc + 8*e
    const short wc = tiitg%8;
    const short tr = tiitg/16;  // 64 x 64: rows tr + 16*a, columns tc + 16*e
    const short tc = tiitg%16;
    const short lr = tiitg >> 2;

    device const float * kbase = (device const float *) (k + ib*args.nb13 + hq*args.nb11);
    device const float * krow  = (device const float *) ((device const char *) kbase + (t0 + lr)*args.nb12);

    device float * dvo = (device float *) dst + 2*(ulong) GDN_S*args.Hq*args.T*args.B;
    device float * dgo = dvo + (ulong) GDN_S*args.H*args.T*args.B;
    device float * dbo = dgo + (ulong) args.H*args.T*args.B;

    float dka[2][16] = { { 0.0f } };

    for (int h = hq; h < args.H; h += args.Hq) {
        const ulong bh = (ulong) ib*args.H + h;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            device const float * ai = sc.ai + (bh*args.NT + c)*GDN_BT*GDN_BT;
            for (short e = tiitg; e < GDN_BT*GDN_BT; e += 256) {
                Ai[(e/64)*GDN_P64 + e%64] = ai[e];
            }
        }
        if (tiitg < 64) {
            const float gv = sc.gc[bh*tp + t0 + tiitg];
            const float bv = tiitg < nt ? *(device const float *) (b + ib*args.nb43 + (t0 + tiitg)*args.nb42 + h*args.nb41) : 0.0f;
            gcs[tiitg] = gv;
            bs[tiitg]  = bv;
            fac[tiitg] = bv*exp(gv);
        }

        float dA[4][4] = { { 0.0f } };
        float dbp[2] = { 0.0f, 0.0f };
        float dgp[2] = { 0.0f, 0.0f };

        // w = A (beta exp(gc) k): dA = dw (beta exp(gc) k)^T, d(beta exp(gc) k) = A^T dw
        FOR_UNROLL (short cb = 0; cb < GDN_S/32; ++cb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gdn_ld8(X1, krow + cb*32, lr < nt, tiitg);
            gdn_ld8(X2, sc.w + (bh*tp + t0 + lr)*GDN_S + cb*32, true, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short x = 0; x < 32; ++x) {
                float dwr[4], kr[4];
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    dwr[a] = X2[(tr + 16*a)*GDN_P32 + x];
                    kr[a]  = X1[(tc + 16*a)*GDN_P32 + x];
                }
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        dA[a][e] += dwr[a]*kr[e];
                    }
                }
            }
            float t[2][4] = { { 0.0f } };
            for (short m = 0; m < 64; ++m) {
                const float a0 = Ai[m*GDN_P64 + wr];
                const float a1 = Ai[m*GDN_P64 + wr + 32];
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    const float x = X2[m*GDN_P32 + wc + 8*e];
                    t[0][e] += a0*x;
                    t[1][e] += a1*x;
                }
            }
            FOR_UNROLL (short f = 0; f < 2; ++f) {
                const short r = wr + 32*f;
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    const float kv = X1[r*GDN_P32 + wc + 8*e];
                    dka[f][cb*4 + e] += t[f][e]*fac[r];
                    dbp[f] += t[f][e]*kv*exp(gcs[r]);
                    dgp[f] += t[f][e]*kv*fac[r];
                }
            }
        }
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                dA[a][e] *= fac[tc + 16*e];
            }
        }

        // u = A (beta v): dA += du (beta v)^T, d(beta v) = A^T du
        {
            float dAv[4][4] = { { 0.0f } };
            device const float * vrow = (device const float *) (v + ib*args.nb23 + (t0 + lr)*args.nb22 + h*args.nb21);
            FOR_UNROLL (short cb = 0; cb < GDN_S/32; ++cb) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                gdn_ld8(X1, vrow + cb*32, lr < nt, tiitg);
                gdn_ld8(X2, sc.dv + (bh*tp + t0 + lr)*GDN_S + cb*32, true, tiitg);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (short x = 0; x < 32; ++x) {
                    float dur[4], vr[4];
                    FOR_UNROLL (short a = 0; a < 4; ++a) {
                        dur[a] = X2[(tr + 16*a)*GDN_P32 + x];
                        vr[a]  = X1[(tc + 16*a)*GDN_P32 + x];
                    }
                    FOR_UNROLL (short a = 0; a < 4; ++a) {
                        FOR_UNROLL (short e = 0; e < 4; ++e) {
                            dAv[a][e] += dur[a]*vr[e];
                        }
                    }
                }
                float t[2][4] = { { 0.0f } };
                for (short m = 0; m < 64; ++m) {
                    const float a0 = Ai[m*GDN_P64 + wr];
                    const float a1 = Ai[m*GDN_P64 + wr + 32];
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        const float x = X2[m*GDN_P32 + wc + 8*e];
                        t[0][e] += a0*x;
                        t[1][e] += a1*x;
                    }
                }
                FOR_UNROLL (short f = 0; f < 2; ++f) {
                    const short r = wr + 32*f;
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        dbp[f] += t[f][e]*X1[r*GDN_P32 + wc + 8*e];
                        if (r < nt) {
                            dvo[(((ulong) ib*args.T + t0 + r)*args.H + h)*GDN_S + cb*32 + wc + 8*e] = t[f][e]*bs[r];
                        }
                    }
                }
            }
            FOR_UNROLL (short a = 0; a < 4; ++a) {
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    const short r = tr + 16*a;
                    const short s = tc + 16*e;
                    Dm[r*GDN_P64 + s] = r > s ? dA[a][e] + dAv[a][e]*bs[s] : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // dL = -A^T dA A^T on the strictly lower part, times exp(gc_r - gc_s)
        {
            float t1[4][4] = { { 0.0f } };
            for (short x = 0; x < 64; ++x) {
                float dr[4], ar[4];
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    dr[a] = Dm[(tr + 16*a)*GDN_P64 + x];
                    ar[a] = Ai[(tc + 16*a)*GDN_P64 + x];
                }
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        t1[a][e] += dr[a]*ar[e];
                    }
                }
            }
            FOR_UNROLL (short a = 0; a < 4; ++a) {
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    Tm[(tr + 16*a)*GDN_P64 + tc + 16*e] = t1[a][e];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float t2[4][4] = { { 0.0f } };
            for (short x = 0; x < 64; ++x) {
                float ac[4], tv[4];
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    ac[a] = Ai[x*GDN_P64 + tr + 16*a];
                    tv[a] = Tm[x*GDN_P64 + tc + 16*a];
                }
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        t2[a][e] += ac[a]*tv[e];
                    }
                }
            }
            FOR_UNROLL (short a = 0; a < 4; ++a) {
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    const short r = tr + 16*a;
                    const short s = tc + 16*e;
                    Dm[r*GDN_P64 + s] = r > s ? -t2[a][e]*exp(gcs[r] - gcs[s]) : 0.0f;
                }
            }
        }

        // L = beta_r k_r.k_s (decay folded above): dk += beta_r dL k + dL^T (beta k), dbeta += (dL k) . k
        float kk[4][4] = { { 0.0f } };
        FOR_UNROLL (short cb = 0; cb < GDN_S/32; ++cb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            gdn_ld8(X1, krow + cb*32, lr < nt, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (short x = 0; x < 32; ++x) {
                float kr[4], kc[4];
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    kr[a] = X1[(tr + 16*a)*GDN_P32 + x];
                    kc[a] = X1[(tc + 16*a)*GDN_P32 + x];
                }
                FOR_UNROLL (short a = 0; a < 4; ++a) {
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        kk[a][e] += kr[a]*kc[e];
                    }
                }
            }
            float t[2][4]  = { { 0.0f } };
            float u2[2][4] = { { 0.0f } };
            for (short m = 0; m < 64; ++m) {
                const float d0 = Dm[wr*GDN_P64 + m];
                const float d1 = Dm[(wr + 32)*GDN_P64 + m];
                const float e0 = Dm[m*GDN_P64 + wr]*bs[m];
                const float e1 = Dm[m*GDN_P64 + wr + 32]*bs[m];
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    const float x = X1[m*GDN_P32 + wc + 8*e];
                    t[0][e]  += d0*x;
                    t[1][e]  += d1*x;
                    u2[0][e] += e0*x;
                    u2[1][e] += e1*x;
                }
            }
            FOR_UNROLL (short f = 0; f < 2; ++f) {
                const short r = wr + 32*f;
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    dbp[f] += t[f][e]*X1[r*GDN_P32 + wc + 8*e];
                    dka[f][cb*4 + e] += t[f][e]*bs[r] + u2[f][e];
                }
            }
        }

        // d gc: the A^T dw part, then rows minus columns of dL o (beta_r k_r.k_s), then what dqkwg left
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                const short r = tr + 16*a;
                const short s = tc + 16*e;
                Tm[r*GDN_P64 + s] = Dm[r*GDN_P64 + s]*kk[a][e]*bs[r];
            }
        }
        FOR_UNROLL (short f = 0; f < 2; ++f) {
            float x = dgp[f];
            x += simd_shuffle_xor(x, 1);
            x += simd_shuffle_xor(x, 2);
            x += simd_shuffle_xor(x, 4);
            float y = dbp[f];
            y += simd_shuffle_xor(y, 1);
            y += simd_shuffle_xor(y, 2);
            y += simd_shuffle_xor(y, 4);
            const short r = wr + 32*f;
            if (wc == 0) {
                dgr[r] = x;
                if (r < nt) {
                    dbo[((ulong) ib*args.T + t0 + r)*args.H + h] = y;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc = 0.0f;
        const short rr = GDN_BT - 1 - tiitg;
        if (tiitg < 64 && rr < nt) {
            acc = dgr[rr] + sc.dg[bh*tp + t0 + rr] + sc.dg[(nbh + bh)*tp + t0 + rr];
            for (short s = 0; s < 64; ++s) {
                acc += Tm[rr*GDN_P64 + s] - Tm[s*GDN_P64 + rr];
            }
        }
        float ps = simd_prefix_inclusive_sum(acc);
        if (tiitg == 31) {
            tot[0] = ps;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg < 64 && rr < nt) {
            ps += sgitg == 1 ? tot[0] : 0.0f;
            dgo[((ulong) ib*args.T + t0 + rr)*args.H + h] = ps;
        }
    }

    device float * dko = (device float *) dst + (ulong) GDN_S*args.Hq*args.T*args.B;
    FOR_UNROLL (short f = 0; f < 2; ++f) {
        const short r = wr + 32*f;
        if (r < nt) {
            device float * p = dko + (((ulong) ib*args.T + t0 + r)*args.Hq + hq)*GDN_S + wc;
            FOR_UNROLL (short cb = 0; cb < 4; ++cb) {
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    p[cb*32 + 8*e] += dka[f][cb*4 + e];
                }
            }
        }
    }
}
