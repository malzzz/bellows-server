#include "common.h"
#include "dequantize.h"

constant bool FC_fa_amd_has_bias_idx [[function_constant(FC_FLASH_ATTN_EXT_AMD + 0)]];

// Wave64 GQA-shared and multi-token packed decode/verify Flash Attention for AMD gfx906.
// Each threadgroup holds BQ query rows (1 row per SUBW-lane subwave, QR = 1) sharing one
// cooperative LDS-staged tile of BK keys/values. Plain K/V load loops and 4-key chunked
// Q.K scoring keep VGPR count low for high CU occupancy (th_max = 512..1024), while
// batched online softmax runs 1 exp2 per key in lanes [0..BK) with wave-uniform mask skip.

template <
    short DK, short DV, short BQ, short BK, short SUBW,
    typename k_t, short NKK, void (*deq_k)(device const k_t *, short, thread float4 &),
    typename v_t, short NKV, void (*deq_v)(device const v_t *, short, thread float4 &)>
kernel void kernel_flash_attn_ext_gqa_w64(
        constant ggml_metal_kargs_flash_attn_ext_w64_dec & args [[buffer(0)]],
        device const char * q         [[buffer(1)]],
        device const char * k         [[buffer(2)]],
        device const char * v         [[buffer(3)]],
        device const char * mask      [[buffer(4)]],
        device const char * sinks     [[buffer(5)]],
        device       char * dst       [[buffer(6)]],
        device const int  * idx       [[buffer(7)]],
        device const char * bias      [[buffer(8)]],
        device const char * bias_idxs [[buffer(9)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr short NW          = 64;
    constexpr short DK4         = DK / 4;
    constexpr short DV4         = DV / 4;
    constexpr short NT          = BQ * SUBW;
    constexpr short NCK         = (DK4 + SUBW - 1) / SUBW;
    constexpr short NCV         = (DV4 + SUBW - 1) / SUBW;
    constexpr bool  SINGLE_WAVE = (NT == 64);
    constexpr int   CHUNK       = (BK == 16) ? 64 : 32;
    constexpr float LOG2E       = 1.4426950408889634f;

    threadgroup half4 sK[BK * DK4];
    threadgroup half4 sV[BK * DV4];
    threadgroup int   sh_any[3];

    const short sw  = (short) (tiitg / SUBW);
    const short lch = (short) (tiitg % SUBW);
    constexpr short QTR     = SUBW / 4;
    // 4-key butterfly reduce-scatter cuts Q.K shuffles 3.3x-4x on SUBW=32 (dk=128/256/320).
    constexpr bool  USE_RS4 = (SUBW == 32);

    const bool has_sparse = args.n_kv_max_padded > 0;
    const bool has_mask   = args.has_mask != 0;

    const int ikv2 = (int) tgpig.y;
    const int iq3  = (int) tgpig.z / args.nwg;
    const int iwg  = (args.nwg == 1) ? 0 : ((int) tgpig.z % args.nwg);
    const int ikv3 = iq3 / args.n_kv_batch_div;

    int  iq1      = 0;
    int  iq2      = ikv2 * args.gqa;
    bool valid_sw = false;

    if (!has_sparse) {
        const int total_qg = args.ne01 * args.gqa;
        const int qg_base  = (int) tgpig.x * BQ;
        if (qg_base >= total_qg) {
            return;
        }
        const int qg = qg_base + sw;
        valid_sw = qg < total_qg;
        if (valid_sw) {
            iq1 = qg / args.gqa;
            iq2 = ikv2 * args.gqa + (qg % args.gqa);
        }
    } else {
        const int iq1_tok = (int) tgpig.x / args.n_q_tiles;
        const int g_tile  = (int) tgpig.x % args.n_q_tiles;
        const int g_base  = g_tile * BQ;
        if (g_base >= args.gqa) {
            return;
        }
        const int g = g_base + sw;
        valid_sw = g < args.gqa;
        iq1      = iq1_tok;
        if (valid_sw) {
            iq2 = ikv2 * args.gqa + g;
        }
    }

    // 192/128 models without QK-norm can exceed half range in unscaled Q.K; keep Q and dot in f32
    constexpr bool FP32_QK = (DK == 192 && DV == 128);
    using q_vec_t = typename conditional<FP32_QK, float4, half4>::type;

    q_vec_t myq[NCK];
    if (valid_sw) {
        device const float4 * q4 = (device const float4 *)
            (q + (uint64_t) iq1 * args.nb01 + (uint64_t) iq2 * args.nb02 + (uint64_t) iq3 * args.nb03);
        FOR_UNROLL (short c = 0; c < NCK; ++c) {
            const short ch = lch + c * SUBW;
            myq[c] = (DK4 % SUBW == 0 || ch < DK4) ? q_vec_t(q4[ch]) : q_vec_t(0);
        }
    } else {
        FOR_UNROLL (short c = 0; c < NCK; ++c) {
            myq[c] = q_vec_t(0);
        }
    }

    device const char * kp = k + (uint64_t) ikv2 * args.nb12 + (uint64_t) ikv3 * args.nb13;
    device const char * vp = v + (uint64_t) ikv2 * args.nb22 + (uint64_t) ikv3 * args.nb23;

    device const half * pm_sw = (has_mask && valid_sw)
        ? (device const half *) (mask + (uint64_t) iq1 * args.nb31
                                      + (uint64_t) (iq2 % args.ne32) * args.nb32
                                      + (uint64_t) (iq3 % args.ne33) * args.nb33)
        : nullptr;

    device const int * pidx = nullptr;
    if (has_sparse) {
        pidx = idx + ((int64_t) (iq3 % args.ne33) * args.ne32) * args.ne31 * args.n_kv_max_padded
                   + (int64_t) (iq1 % args.ne31) * args.n_kv_max_padded;
    }

    float4 acc[NCV];
    FOR_UNROLL (short c = 0; c < NCV; ++c) {
        acc[c] = float4(0.0f);
    }
    float m = -FLT_MAX / 2;
    float s = 0.0f;

    const int  n_kv   = has_sparse ? args.n_kv_max_padded : args.ne11;
    const bool cyclic = has_sparse || (has_mask && args.nwg > 1);

    int outer_start = 0;
    int outer_end   = n_kv;
    int outer_step  = max(1, n_kv);

    if (cyclic) {
        outer_start = iwg * CHUNK;
        outer_end   = n_kv;
        outer_step  = args.nwg * CHUNK;
    } else if (args.nwg > 1) {
        const int tiles_total = (n_kv + BK - 1) / BK;
        const int tiles_per   = (tiles_total + args.nwg - 1) / args.nwg;
        outer_start = iwg * tiles_per * BK;
        outer_end   = min(outer_start + tiles_per * BK, n_kv);
        outer_step  = max(1, outer_end - outer_start);
    }

    if (!SINGLE_WAVE && has_mask) {
        if (tiitg == 0) {
            sh_any[0] = 0;
            sh_any[1] = 0;
            sh_any[2] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int  slot        = 0;
    bool need_sync   = false;
    bool done_sparse = false;

    for (int jc = outer_start; jc < outer_end && !done_sparse; jc += outer_step) {
        if (has_sparse && pidx[jc] < 0) {
            break;
        }
        const int jc_end = cyclic ? min(jc + CHUNK, n_kv) : outer_end;

        for (int j0 = jc; j0 < jc_end; j0 += BK) {
            if (has_sparse && pidx[j0] < 0) {
                done_sparse = true;
                break;
            }

            const short t_my = USE_RS4
                ? (((lch & (QTR - 1)) < BK / 4) ? (short) (((lch & (QTR - 1)) << 2) + (lch / QTR)) : BK)
                : lch;
            const int  j_my    = j0 + t_my;
            const int  i11_my  = (t_my < BK && j_my < jc_end) ? (has_sparse ? pidx[j_my] : j_my) : -1;
            const bool k_my_ok = (i11_my >= 0) && (i11_my < args.ne11);

            float mv_my = 0.0f;
            bool  ok_my = valid_sw && k_my_ok;

            if (has_mask) {
                if (ok_my) {
                    mv_my = (float) pm_sw[i11_my];
                    ok_my = mv_my > -1e30f;
                } else {
                    mv_my = -INFINITY;
                }
                const bool wave_any = simd_max(ok_my ? 1.0f : 0.0f) > 0.0f;
                if (SINGLE_WAVE) {
                    if (!wave_any) {
                        continue;
                    }
                    if (need_sync) {
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    }
                } else {
                    const int next_slot = (slot == 2) ? 0 : (slot + 1);
                    if (tiisg == 0 && wave_any) {
                        sh_any[slot] = 1;
                    }
                    if (tiitg == 0) {
                        sh_any[next_slot] = 0;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const int any_tile = sh_any[slot];
                    slot = next_slot;
                    if (any_tile == 0) {
                        continue;
                    }
                }
            } else {
                if (!ok_my) {
                    mv_my = -INFINITY;
                }
                if (need_sync) {
                    if (SINGLE_WAVE) {
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                    } else {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            need_sync = true;

            const bool full_dense = !has_sparse && (j0 + BK <= jc_end);
            if (full_dense) {
                constexpr short K_ITERS = (BK * DK4 + NT - 1) / NT;
                constexpr short V_ITERS = (BK * DV4 + NT - 1) / NT;
                // Simultaneous K+V register staging hides HBM latency when each thread loads <=2 chunks;
                // exclude q4_0/turbo on dk=256 q16 (NT=512) to stay at th_max=512.
                constexpr bool  BURST_KV = (K_ITERS <= 2 && V_ITERS <= 2) &&
                    !(DK == 256 && BQ == 16 && (is_same<k_t, block_q4_0>::value || is_same<v_t, block_q4_0>::value || NKK > 8 || NKV > 8));
                device const char * kp0 = kp + (uint64_t) j0 * args.nb11;
                device const char * vp0 = vp + (uint64_t) j0 * args.nb21;
                if (BURST_KV) {
                    half4 tk[K_ITERS];
                    half4 tv_b[V_ITERS];
                    FOR_UNROLL (short u = 0; u < K_ITERS; ++u) {
                        const short c = (short) tiitg + u * NT;
                        if (BK * DK4 % NT == 0 || c < BK * DK4) {
                            const short jj = c / DK4;
                            const short ch = c % DK4;
                            device const k_t * kb = (device const k_t *) (kp0 + (uint64_t) jj * args.nb11);
                            float4 fv;
                            deq_k(kb + ch / NKK, ch % NKK, fv);
                            tk[u] = (half4) fv;
                        }
                    }
                    FOR_UNROLL (short u = 0; u < V_ITERS; ++u) {
                        const short c = (short) tiitg + u * NT;
                        if (BK * DV4 % NT == 0 || c < BK * DV4) {
                            const short jj = c / DV4;
                            const short ch = c % DV4;
                            device const v_t * vb = (device const v_t *) (vp0 + (uint64_t) jj * args.nb21);
                            float4 fv;
                            deq_v(vb + ch / NKV, ch % NKV, fv);
                            tv_b[u] = (half4) fv;
                        }
                    }
                    FOR_UNROLL (short u = 0; u < K_ITERS; ++u) {
                        const short c = (short) tiitg + u * NT;
                        if (BK * DK4 % NT == 0 || c < BK * DK4) {
                            sK[c] = tk[u];
                        }
                    }
                    FOR_UNROLL (short u = 0; u < V_ITERS; ++u) {
                        const short c = (short) tiitg + u * NT;
                        if (BK * DV4 % NT == 0 || c < BK * DV4) {
                            sV[c] = tv_b[u];
                        }
                    }
                } else {
                    FOR_UNROLL (short c = tiitg; c < BK * DK4; c += NT) {
                        const short jj = c / DK4;
                        const short ch = c % DK4;
                        device const k_t * kb = (device const k_t *) (kp0 + (uint64_t) jj * args.nb11);
                        float4 fv;
                        deq_k(kb + ch / NKK, ch % NKK, fv);
                        sK[c] = (half4) fv;
                    }
                    FOR_UNROLL (short c = tiitg; c < BK * DV4; c += NT) {
                        const short jj = c / DV4;
                        const short ch = c % DV4;
                        device const v_t * vb = (device const v_t *) (vp0 + (uint64_t) jj * args.nb21);
                        float4 fv;
                        deq_v(vb + ch / NKV, ch % NKV, fv);
                        sV[c] = (half4) fv;
                    }
                }
            } else {
                for (short c = tiitg; c < BK * DK4; c += NT) {
                    const short jj  = c / DK4;
                    const short ch  = c % DK4;
                    const int   j   = j0 + jj;
                    const int   i11 = (j < jc_end) ? (has_sparse ? pidx[j] : j) : -1;
                    float4 tv = float4(0.0f);
                    if (i11 >= 0 && i11 < args.ne11) {
                        device const k_t * kb = (device const k_t *) (kp + (uint64_t) i11 * args.nb11);
                        deq_k(kb + ch / NKK, ch % NKK, tv);
                    }
                    sK[c] = (half4) tv;
                }
                for (short c = tiitg; c < BK * DV4; c += NT) {
                    const short jj  = c / DV4;
                    const short ch  = c % DV4;
                    const int   j   = j0 + jj;
                    const int   i11 = (j < jc_end) ? (has_sparse ? pidx[j] : j) : -1;
                    float4 tv = float4(0.0f);
                    if (i11 >= 0 && i11 < args.ne11) {
                        device const v_t * vb = (device const v_t *) (vp + (uint64_t) i11 * args.nb21);
                        deq_v(vb + ch / NKV, ch % NKV, tv);
                    }
                    sV[c] = (half4) tv;
                }
            }

            if (SINGLE_WAVE) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Score 4 keys at a time (f32 for 192/128 outlier safety, packed half2 FMAs otherwise).
            float sc_my = -INFINITY;
            FOR_UNROLL (short t0 = 0; t0 < BK; t0 += 4) {
                float d0, d1, d2, d3;
                if (FP32_QK) {
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    FOR_UNROLL (short c = 0; c < NCK; ++c) {
                        const short ch = lch + c * SUBW;
                        if (DK4 % SUBW == 0 || ch < DK4) {
                            const float4 qv = float4(myq[c]);
                            p0 += dot(qv, float4(sK[(t0 + 0) * DK4 + ch]));
                            p1 += dot(qv, float4(sK[(t0 + 1) * DK4 + ch]));
                            p2 += dot(qv, float4(sK[(t0 + 2) * DK4 + ch]));
                            p3 += dot(qv, float4(sK[(t0 + 3) * DK4 + ch]));
                        }
                    }
                    d0 = p0; d1 = p1; d2 = p2; d3 = p3;
                } else {
                    half2 p0 = half2(0.0h), p1 = half2(0.0h), p2 = half2(0.0h), p3 = half2(0.0h);
                    FOR_UNROLL (short c = 0; c < NCK; ++c) {
                        const short ch = lch + c * SUBW;
                        if (DK4 % SUBW == 0 || ch < DK4) {
                            const half4 qv = half4(myq[c]);
                            const half4 k0 = sK[(t0 + 0) * DK4 + ch];
                            const half4 k1 = sK[(t0 + 1) * DK4 + ch];
                            const half4 k2 = sK[(t0 + 2) * DK4 + ch];
                            const half4 k3 = sK[(t0 + 3) * DK4 + ch];
                            p0 = fma(qv.xy, k0.xy, fma(qv.zw, k0.zw, p0));
                            p1 = fma(qv.xy, k1.xy, fma(qv.zw, k1.zw, p1));
                            p2 = fma(qv.xy, k2.xy, fma(qv.zw, k2.zw, p2));
                            p3 = fma(qv.xy, k3.xy, fma(qv.zw, k3.zw, p3));
                        }
                    }
                    d0 = (float) p0.x + (float) p0.y;
                    d1 = (float) p1.x + (float) p1.y;
                    d2 = (float) p2.x + (float) p2.y;
                    d3 = (float) p3.x + (float) p3.y;
                }
                if (USE_RS4) {
                    const bool b_hi = (lch & (SUBW / 2)) != 0;
                    d0 = (b_hi ? d2 : d0) + simd_shuffle_xor(b_hi ? d0 : d2, (ushort) (SUBW / 2));
                    d1 = (b_hi ? d3 : d1) + simd_shuffle_xor(b_hi ? d1 : d3, (ushort) (SUBW / 2));
                    const bool b_lo = (lch & (SUBW / 4)) != 0;
                    d0 = (b_lo ? d1 : d0) + simd_shuffle_xor(b_lo ? d0 : d1, (ushort) (SUBW / 4));
                    for (ushort o = 1; o < QTR; o <<= 1) {
                        d0 += simd_shuffle_xor(d0, o);
                    }
                    if ((lch & (QTR - 1)) == (t0 >> 2)) {
                        sc_my = d0 * args.scale;
                    }
                } else {
                    if (SUBW < NW) {
                        for (ushort o = 1; o < SUBW; o <<= 1) {
                            d0 += simd_shuffle_xor(d0, o);
                            d1 += simd_shuffle_xor(d1, o);
                            d2 += simd_shuffle_xor(d2, o);
                            d3 += simd_shuffle_xor(d3, o);
                        }
                    } else {
                        d0 = simd_sum(d0);
                        d1 = simd_sum(d1);
                        d2 = simd_sum(d2);
                        d3 = simd_sum(d3);
                    }
                    if (lch == t0 + 0) sc_my = d0 * args.scale;
                    if (lch == t0 + 1) sc_my = d1 * args.scale;
                    if (lch == t0 + 2) sc_my = d2 * args.scale;
                    if (lch == t0 + 3) sc_my = d3 * args.scale;
                }
            }

            float mv_val = mv_my;
            if (FC_fa_amd_has_bias_idx && ok_my) {
                const uint64_t q_flat = (uint64_t) iq3 * (uint64_t) args.ne01 + (uint64_t) iq1;
                device const float   * pb_cur  = (device const float   *) (bias      + q_flat * args.nb_b2 + (uint64_t) iq2 * args.nb_b1);
                device const int32_t * pbi_cur = (device const int32_t *) (bias_idxs + q_flat * args.nb_bi1);
                const int32_t bin = pbi_cur[i11_my];
                if (bin >= 0 && bin < args.n_bias_bins) {
                    mv_val += pb_cur[bin];
                }
            }

            float pp = ok_my
                ? ((args.logit_softcap != 0.0f ? args.logit_softcap * precise::tanh(sc_my) : sc_my) + mv_val)
                : -INFINITY;
            if (pp <= -1e30f) {
                pp = -INFINITY;
            }

            float m_pg = pp;
            if (SUBW < NW) {
                for (ushort o = 1; o < SUBW; o <<= 1) {
                    m_pg = max(m_pg, simd_shuffle_xor(m_pg, o));
                }
            } else {
                m_pg = simd_max(m_pg);
            }

            const bool  row_has = valid_sw && (m_pg > -1e30f);
            const float nm      = row_has ? max(m, m_pg) : m;
            const float corr    = (row_has && m > -1e30f) ? exp2((m - nm) * LOG2E) : (row_has ? 0.0f : 1.0f);
            const float w_my    = (row_has && pp > -1e30f) ? exp2((pp - nm) * LOG2E) : 0.0f;

            float psum = w_my;
            if (SUBW < NW) {
                for (ushort o = 1; o < SUBW; o <<= 1) {
                    psum += simd_shuffle_xor(psum, o);
                }
            } else {
                psum = simd_sum(psum);
            }

            if (row_has) {
                s = s * corr + psum;
                m = nm;
                FOR_UNROLL (short c = 0; c < NCV; ++c) {
                    acc[c] *= corr;
                }
            }

            if (simd_max(row_has ? 1.0f : 0.0f) > 0.0f) {
                const ushort sub_base = (ushort) (tiisg & ~(SUBW - 1));
                FOR_UNROLL (short t = 0; t < BK; ++t) {
                    const ushort lane_t = USE_RS4 ? (ushort) ((t & 3) * QTR + (t >> 2)) : (ushort) t;
                    const float  pt     = simd_shuffle(w_my, (ushort) (sub_base + lane_t));
                    FOR_UNROLL (short c = 0; c < NCV; ++c) {
                        const short ch = lch + c * SUBW;
                        if (DV4 % SUBW == 0 || ch < DV4) {
                            acc[c] = fma(pt, float4(sV[t * DV4 + ch]), acc[c]);
                        }
                    }
                }
            }
        }
    }

    if (!valid_sw) {
        return;
    }

    float scorr = 1.0f;
    if (args.has_sinks && (args.nwg == 1 || iwg == 0)) {
        const float sk = ((device const float *) sinks)[iq2];
        const float nm = max(m, sk);
        scorr = (m > -1e30f) ? exp2((m - nm) * LOG2E) : 0.0f;
        s     = s * scorr + exp2((sk - nm) * LOG2E);
        m     = nm;
    }

    const int64_t nrows = (int64_t) args.ne1 * args.ne2 * args.ne3;
    const int64_t rid   = (int64_t) iq3 * args.ne2 * args.ne1 + iq2 + (int64_t) iq1 * args.ne1;
    device float4 * dst4    = (device float4 *) dst;
    device float2 * part_sm = (device float2 *) ((device float *) dst + (uint64_t) nrows * (uint64_t) args.nwg * DV);

    if (args.nwg == 1) {
        const float inv = (s > 0.0f ? (1.0f / s) : 0.0f) * scorr;
        FOR_UNROLL (short c = 0; c < NCV; ++c) {
            const short ch = lch + c * SUBW;
            if (DV4 % SUBW == 0 || ch < DV4) {
                dst4[rid * DV4 + ch] = acc[c] * inv;
            }
        }
    } else {
        FOR_UNROLL (short c = 0; c < NCV; ++c) {
            const short ch = lch + c * SUBW;
            if (DV4 % SUBW == 0 || ch < DV4) {
                dst4[(rid * args.nwg + iwg) * DV4 + ch] = acc[c] * scorr;
            }
        }
        if (lch == 0) {
            part_sm[rid * args.nwg + iwg] = float2(s, m);
        }
    }
}

// Wave64 split-KV reduction (1 wave64 per output row, runtime nwg in 2..128, zero LDS).
kernel void kernel_flash_attn_ext_reduce_w64(
        constant ggml_metal_kargs_flash_attn_ext_reduce_w64 & args [[buffer(0)]],
        device const char * tmp [[buffer(1)]],
        device       char * dst [[buffer(2)]],
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint64_t rid = tgpig;
    if ((int64_t) rid >= args.nrows) {
        return;
    }

    const int    nwg  = args.nwg;
    const int    dv   = args.dv;
    const ushort lane = tiisg;
    constexpr float LOG2E = 1.4426950408889634f;

    device const float2 * part_sm = (device const float2 *)
        ((device const float *) tmp + (uint64_t) args.nrows * (uint64_t) nwg * (uint64_t) dv);

    const float2 sm0      = (lane < (ushort) nwg) ? part_sm[rid * (uint64_t) nwg + lane] : float2(0.0f, -INFINITY);
    const bool   valid0   = (lane < (ushort) nwg) && (sm0.x > 0.0f) && isfinite(sm0.y);
    const float  m0       = valid0 ? sm0.y : -INFINITY;

    const int    lane1    = (int) lane + 64;
    const float2 sm1      = (lane1 < nwg) ? part_sm[rid * (uint64_t) nwg + (uint64_t) lane1] : float2(0.0f, -INFINITY);
    const bool   valid1   = (lane1 < nwg) && (sm1.x > 0.0f) && isfinite(sm1.y);
    const float  m1       = valid1 ? sm1.y : -INFINITY;

    const float m_max = simd_max(max(m0, m1));
    const float ms0   = (valid0 && isfinite(m_max)) ? exp2((sm0.y - m_max) * LOG2E) : 0.0f;
    const float ms1   = (valid1 && isfinite(m_max)) ? exp2((sm1.y - m_max) * LOG2E) : 0.0f;
    const float denom = simd_sum(sm0.x * ms0 + sm1.x * ms1);
    const float inv   = denom > 0.0f ? (1.0f / denom) : 0.0f;
    const float w_lo  = ms0 * inv;
    const float w_hi  = ms1 * inv;

    device const float * part_o = (device const float *) tmp + rid * (uint64_t) nwg * (uint64_t) dv;
    device       float * dst_f  = (device       float *) dst + rid * (uint64_t) dv;

    const int n0 = min(nwg, 64);

    if (dv == 128) {
        device const float2 * po2 = (device const float2 *) part_o;
        device       float2 * d2  = (device       float2 *) dst_f;
        float2 acc = float2(0.0f);
        for (int sp = 0; sp < n0; ++sp) {
            const float w = simd_shuffle(w_lo, (ushort) sp);
            if (w > 0.0f) {
                acc = fma(w, po2[sp * 64 + lane], acc);
            }
        }
        for (int sp = 64; sp < nwg; ++sp) {
            const float w = simd_shuffle(w_hi, (ushort) (sp - 64));
            if (w > 0.0f) {
                acc = fma(w, po2[sp * 64 + lane], acc);
            }
        }
        d2[lane] = acc;
    } else if (dv == 256) {
        device const float4 * po4 = (device const float4 *) part_o;
        device       float4 * d4  = (device       float4 *) dst_f;
        float4 acc = float4(0.0f);
        for (int sp = 0; sp < n0; ++sp) {
            const float w = simd_shuffle(w_lo, (ushort) sp);
            if (w > 0.0f) {
                acc = fma(w, po4[sp * 64 + lane], acc);
            }
        }
        for (int sp = 64; sp < nwg; ++sp) {
            const float w = simd_shuffle(w_hi, (ushort) (sp - 64));
            if (w > 0.0f) {
                acc = fma(w, po4[sp * 64 + lane], acc);
            }
        }
        d4[lane] = acc;
    } else if (dv == 512) {
        device const float4 * po4 = (device const float4 *) part_o;
        device       float4 * d4  = (device       float4 *) dst_f;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        for (int sp = 0; sp < n0; ++sp) {
            const float w = simd_shuffle(w_lo, (ushort) sp);
            if (w > 0.0f) {
                acc0 = fma(w, po4[sp * 128 + lane],      acc0);
                acc1 = fma(w, po4[sp * 128 + lane + 64], acc1);
            }
        }
        for (int sp = 64; sp < nwg; ++sp) {
            const float w = simd_shuffle(w_hi, (ushort) (sp - 64));
            if (w > 0.0f) {
                acc0 = fma(w, po4[sp * 128 + lane],      acc0);
                acc1 = fma(w, po4[sp * 128 + lane + 64], acc1);
            }
        }
        d4[lane]      = acc0;
        d4[lane + 64] = acc1;
    } else if (dv == 64) {
        float acc = 0.0f;
        for (int sp = 0; sp < n0; ++sp) {
            const float w = simd_shuffle(w_lo, (ushort) sp);
            if (w > 0.0f) {
                acc = fma(w, part_o[sp * 64 + lane], acc);
            }
        }
        for (int sp = 64; sp < nwg; ++sp) {
            const float w = simd_shuffle(w_hi, (ushort) (sp - 64));
            if (w > 0.0f) {
                acc = fma(w, part_o[sp * 64 + lane], acc);
            }
        }
        dst_f[lane] = acc;
    } else {
        device const float2 * po2 = (device const float2 *) part_o;
        device       float2 * d2  = (device       float2 *) dst_f;
        const int dv2 = dv / 2;
        for (int d0 = 0; d0 < dv2; d0 += 64) {
            const int d = d0 + (int) lane;
            float2 acc = float2(0.0f);
            for (int sp = 0; sp < n0; ++sp) {
                const float w = simd_shuffle(w_lo, (ushort) sp);
                if (w > 0.0f && d < dv2) {
                    acc = fma(w, po2[sp * dv2 + d], acc);
                }
            }
            for (int sp = 64; sp < nwg; ++sp) {
                const float w = simd_shuffle(w_hi, (ushort) (sp - 64));
                if (w > 0.0f && d < dv2) {
                    acc = fma(w, po2[sp * dv2 + d], acc);
                }
            }
            if (d < dv2) {
                d2[d] = acc;
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_gqa_w64<128, 128, 8, 16, 32, half4, 1, dequantize_f16_t4, half4, 1, dequantize_f16_t4>) flash_attn_ext_gqa_w64_t;

#define FA_GQA_INST(dk, bq, bk, subw, nm, kt, nkk, dkf, vt, nkv, dvf) \
template [[host_name("kernel_flash_attn_ext_gqa_w64_dk" #dk "_q" #bq "_" nm)]] kernel flash_attn_ext_gqa_w64_t \
    kernel_flash_attn_ext_gqa_w64<dk, dk, bq, bk, subw, kt, nkk, dkf, vt, nkv, dvf>;

#define FA_GQA_ASYM(dk, dv, bq, bk, subw, nm, kt, nkk, dkf, vt, nkv, dvf) \
template [[host_name("kernel_flash_attn_ext_gqa_w64_dk" #dk "_dv" #dv "_q" #bq "_" nm)]] kernel flash_attn_ext_gqa_w64_t \
    kernel_flash_attn_ext_gqa_w64<dk, dv, bq, bk, subw, kt, nkk, dkf, vt, nkv, dvf>;

#define FA_GQA_STD_PAIR(nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST( 64,  4, 16, 16, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST( 64,  8, 16, 16, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST( 64, 16, 16, 16, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(128,  2, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(128,  4, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(128,  8, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(128, 16, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(256,  2, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(256,  4, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(256,  8, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(256, 16, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(512,  2,  8, 64, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(512,  4,  8, 64, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(512,  8,  8, 64, nm, kt, nkk, dkf, vt, nkv, dvf)

FA_GQA_STD_PAIR("kf16_vf16",   half4,      1, dequantize_f16_t4,     half4,      1, dequantize_f16_t4)
FA_GQA_STD_PAIR("kq8_0_vq8_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q8_0, 8, dequantize_q8_0_t4_h2)
FA_GQA_STD_PAIR("kq4_0_vq4_0", block_q4_0, 8, dequantize_q4_0_t4,    block_q4_0, 8, dequantize_q4_0_t4)
FA_GQA_STD_PAIR("kq8_0_vf16",  block_q8_0, 8, dequantize_q8_0_t4_h2, half4,      1, dequantize_f16_t4)
FA_GQA_STD_PAIR("kq4_0_vf16",  block_q4_0, 8, dequantize_q4_0_t4,    half4,      1, dequantize_f16_t4)
FA_GQA_STD_PAIR("kf16_vq8_0",  half4,      1, dequantize_f16_t4,     block_q8_0, 8, dequantize_q8_0_t4_h2)
FA_GQA_STD_PAIR("kf16_vq4_0",  half4,      1, dequantize_f16_t4,     block_q4_0, 8, dequantize_q4_0_t4)
FA_GQA_STD_PAIR("kq8_0_vq4_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q4_0, 8, dequantize_q4_0_t4)
FA_GQA_STD_PAIR("kq4_0_vq8_0", block_q4_0, 8, dequantize_q4_0_t4,    block_q8_0, 8, dequantize_q8_0_t4_h2)

// MLA asymmetric heads (576/512 and 320/256).
FA_GQA_ASYM(576, 512,  2,  8, 64, "kf16_vf16",   half4,      1, dequantize_f16_t4,     half4,      1, dequantize_f16_t4)
FA_GQA_ASYM(576, 512,  4,  8, 64, "kf16_vf16",   half4,      1, dequantize_f16_t4,     half4,      1, dequantize_f16_t4)
FA_GQA_ASYM(576, 512,  8,  8, 64, "kf16_vf16",   half4,      1, dequantize_f16_t4,     half4,      1, dequantize_f16_t4)
FA_GQA_ASYM(576, 512,  2,  8, 64, "kq8_0_vq8_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q8_0, 8, dequantize_q8_0_t4_h2)
FA_GQA_ASYM(576, 512,  4,  8, 64, "kq8_0_vq8_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q8_0, 8, dequantize_q8_0_t4_h2)
FA_GQA_ASYM(576, 512,  8,  8, 64, "kq8_0_vq8_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q8_0, 8, dequantize_q8_0_t4_h2)
FA_GQA_ASYM(320, 256,  2, 16, 32, "kf16_vf16",   half4,      1, dequantize_f16_t4,     half4,      1, dequantize_f16_t4)
FA_GQA_ASYM(320, 256,  4, 16, 32, "kf16_vf16",   half4,      1, dequantize_f16_t4,     half4,      1, dequantize_f16_t4)
FA_GQA_ASYM(320, 256,  8, 16, 32, "kf16_vf16",   half4,      1, dequantize_f16_t4,     half4,      1, dequantize_f16_t4)
FA_GQA_ASYM(320, 256, 16, 16, 32, "kf16_vf16",   half4,      1, dequantize_f16_t4,     half4,      1, dequantize_f16_t4)
FA_GQA_ASYM(320, 256,  2, 16, 32, "kq8_0_vq8_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q8_0, 8, dequantize_q8_0_t4_h2)
FA_GQA_ASYM(320, 256,  4, 16, 32, "kq8_0_vq8_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q8_0, 8, dequantize_q8_0_t4_h2)
FA_GQA_ASYM(320, 256,  8, 16, 32, "kq8_0_vq8_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q8_0, 8, dequantize_q8_0_t4_h2)
FA_GQA_ASYM(320, 256, 16, 16, 32, "kq8_0_vq8_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q8_0, 8, dequantize_q8_0_t4_h2)
// Asymmetric 192/128 heads (MiMo2 / DeepSeek-V2/V3): K and V are separate caches, so cover all 9 F16/Q8_0/Q4_0 pairs.
#define FA_GQA_ASYM_192_PAIR(nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_ASYM(192, 128,  2, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_ASYM(192, 128,  4, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_ASYM(192, 128,  8, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_ASYM(192, 128, 16, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf)

FA_GQA_ASYM_192_PAIR("kf16_vf16",   half4,      1, dequantize_f16_t4,     half4,      1, dequantize_f16_t4)
FA_GQA_ASYM_192_PAIR("kq8_0_vq8_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q8_0, 8, dequantize_q8_0_t4_h2)
FA_GQA_ASYM_192_PAIR("kq4_0_vq4_0", block_q4_0, 8, dequantize_q4_0_t4,    block_q4_0, 8, dequantize_q4_0_t4)
FA_GQA_ASYM_192_PAIR("kq8_0_vf16",  block_q8_0, 8, dequantize_q8_0_t4_h2, half4,      1, dequantize_f16_t4)
FA_GQA_ASYM_192_PAIR("kq4_0_vf16",  block_q4_0, 8, dequantize_q4_0_t4,    half4,      1, dequantize_f16_t4)
FA_GQA_ASYM_192_PAIR("kf16_vq8_0",  half4,      1, dequantize_f16_t4,     block_q8_0, 8, dequantize_q8_0_t4_h2)
FA_GQA_ASYM_192_PAIR("kf16_vq4_0",  half4,      1, dequantize_f16_t4,     block_q4_0, 8, dequantize_q4_0_t4)
FA_GQA_ASYM_192_PAIR("kq8_0_vq4_0", block_q8_0, 8, dequantize_q8_0_t4_h2, block_q4_0, 8, dequantize_q4_0_t4)
FA_GQA_ASYM_192_PAIR("kq4_0_vq8_0", block_q4_0, 8, dequantize_q4_0_t4,    block_q8_0, 8, dequantize_q8_0_t4_h2)
#undef FA_GQA_ASYM_192_PAIR

// TurboQuant KV pairs (dk 128, 256, 384, 512, 640).
#define FA_GQA_TURBO_PAIR(nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(128,  4, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(128,  8, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(128, 16, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(256,  4, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(256,  8, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(256, 16, 16, 32, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(384,  4,  8, 64, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(384,  8,  8, 64, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(512,  4,  8, 64, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(512,  8,  8, 64, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(640,  4,  8, 64, nm, kt, nkk, dkf, vt, nkv, dvf) \
    FA_GQA_INST(640,  8,  8, 64, nm, kt, nkk, dkf, vt, nkv, dvf)

FA_GQA_TURBO_PAIR("kq8_0_vturbo2",   block_q8_0,     8, dequantize_q8_0_t4_h2,  block_turbo2_0, 32, dequantize_turbo2_0_t4)
FA_GQA_TURBO_PAIR("kq8_0_vturbo3",   block_q8_0,     8, dequantize_q8_0_t4_h2,  block_turbo3_0, 32, dequantize_turbo3_0_t4)
FA_GQA_TURBO_PAIR("kq8_0_vturbo4",   block_q8_0,     8, dequantize_q8_0_t4_h2,  block_turbo4_0, 32, dequantize_turbo4_0_t4)
FA_GQA_TURBO_PAIR("kf16_vturbo2",    half4,          1, dequantize_f16_t4,      block_turbo2_0, 32, dequantize_turbo2_0_t4)
FA_GQA_TURBO_PAIR("kf16_vturbo3",    half4,          1, dequantize_f16_t4,      block_turbo3_0, 32, dequantize_turbo3_0_t4)
FA_GQA_TURBO_PAIR("kf16_vturbo4",    half4,          1, dequantize_f16_t4,      block_turbo4_0, 32, dequantize_turbo4_0_t4)
FA_GQA_TURBO_PAIR("kturbo2_vq8_0",   block_turbo2_0, 32, dequantize_turbo2_0_t4, block_q8_0,     8, dequantize_q8_0_t4_h2)
FA_GQA_TURBO_PAIR("kturbo2_vf16",    block_turbo2_0, 32, dequantize_turbo2_0_t4, half4,          1, dequantize_f16_t4)
FA_GQA_TURBO_PAIR("kturbo2_vturbo2", block_turbo2_0, 32, dequantize_turbo2_0_t4, block_turbo2_0, 32, dequantize_turbo2_0_t4)
FA_GQA_TURBO_PAIR("kturbo2_vturbo3", block_turbo2_0, 32, dequantize_turbo2_0_t4, block_turbo3_0, 32, dequantize_turbo3_0_t4)
FA_GQA_TURBO_PAIR("kturbo2_vturbo4", block_turbo2_0, 32, dequantize_turbo2_0_t4, block_turbo4_0, 32, dequantize_turbo4_0_t4)
FA_GQA_TURBO_PAIR("kturbo3_vq8_0",   block_turbo3_0, 32, dequantize_turbo3_0_t4, block_q8_0,     8, dequantize_q8_0_t4_h2)
FA_GQA_TURBO_PAIR("kturbo3_vf16",    block_turbo3_0, 32, dequantize_turbo3_0_t4, half4,          1, dequantize_f16_t4)
FA_GQA_TURBO_PAIR("kturbo3_vturbo2", block_turbo3_0, 32, dequantize_turbo3_0_t4, block_turbo2_0, 32, dequantize_turbo2_0_t4)
FA_GQA_TURBO_PAIR("kturbo3_vturbo3", block_turbo3_0, 32, dequantize_turbo3_0_t4, block_turbo3_0, 32, dequantize_turbo3_0_t4)
FA_GQA_TURBO_PAIR("kturbo3_vturbo4", block_turbo3_0, 32, dequantize_turbo3_0_t4, block_turbo4_0, 32, dequantize_turbo4_0_t4)
FA_GQA_TURBO_PAIR("kturbo4_vq8_0",   block_turbo4_0, 32, dequantize_turbo4_0_t4, block_q8_0,     8, dequantize_q8_0_t4_h2)
FA_GQA_TURBO_PAIR("kturbo4_vf16",    block_turbo4_0, 32, dequantize_turbo4_0_t4, half4,          1, dequantize_f16_t4)
FA_GQA_TURBO_PAIR("kturbo4_vturbo2", block_turbo4_0, 32, dequantize_turbo4_0_t4, block_turbo2_0, 32, dequantize_turbo2_0_t4)
FA_GQA_TURBO_PAIR("kturbo4_vturbo3", block_turbo4_0, 32, dequantize_turbo4_0_t4, block_turbo3_0, 32, dequantize_turbo3_0_t4)
FA_GQA_TURBO_PAIR("kturbo4_vturbo4", block_turbo4_0, 32, dequantize_turbo4_0_t4, block_turbo4_0, 32, dequantize_turbo4_0_t4)
FA_GQA_TURBO_PAIR("kq4_0_vturbo2",   block_q4_0,     8, dequantize_q4_0_t4,     block_turbo2_0, 32, dequantize_turbo2_0_t4)
FA_GQA_TURBO_PAIR("kq4_0_vturbo3",   block_q4_0,     8, dequantize_q4_0_t4,     block_turbo3_0, 32, dequantize_turbo3_0_t4)
FA_GQA_TURBO_PAIR("kq4_0_vturbo4",   block_q4_0,     8, dequantize_q4_0_t4,     block_turbo4_0, 32, dequantize_turbo4_0_t4)
FA_GQA_TURBO_PAIR("kturbo2_vq4_0",   block_turbo2_0, 32, dequantize_turbo2_0_t4, block_q4_0,     8, dequantize_q4_0_t4)
FA_GQA_TURBO_PAIR("kturbo3_vq4_0",   block_turbo3_0, 32, dequantize_turbo3_0_t4, block_q4_0,     8, dequantize_q4_0_t4)
FA_GQA_TURBO_PAIR("kturbo4_vq4_0",   block_turbo4_0, 32, dequantize_turbo4_0_t4, block_q4_0,     8, dequantize_q4_0_t4)

#undef FA_GQA_TURBO_PAIR
#undef FA_GQA_STD_PAIR
#undef FA_GQA_ASYM
#undef FA_GQA_INST
