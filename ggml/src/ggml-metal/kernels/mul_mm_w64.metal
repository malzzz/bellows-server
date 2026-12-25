// The manual GEMM written for a 64-wide simdgroup. The one in mul_mm.metal splits every wave
// into two virtual 32-lane halves so its tile offsets hold on both widths; here a wave is one
// tile, so the lane mapping differs and the two cannot share a file: a change to either width
// stays on its own side.
//
// Same threadgroup shape as the 32-lane path (same thread count, same 8 KiB of A and B, same
// accumulators per lane), so only the lane-to-output mapping and the tile offsets move. Each
// wave owns 32 columns instead of 16, which drops the column index to a lane id and removes
// the divide from the inner loop.

#include "common.h"
#include "dequantize.h"

constant bool  FC_mul_mm_bc_inp        [[function_constant(FC_MUL_MM + 0)]];
constant bool  FC_mul_mm_bc_out        [[function_constant(FC_MUL_MM + 1)]];
constant short FC_mul_mm_ne12          [[function_constant(FC_MUL_MM + 2)]];
constant short FC_mul_mm_ne13          [[function_constant(FC_MUL_MM + 3)]];
constant short FC_mul_mm_r2            [[function_constant(FC_MUL_MM + 4)]];
constant short FC_mul_mm_r3            [[function_constant(FC_MUL_MM + 5)]];
constant bool  FC_mul_mm_manual        [[function_constant(FC_MUL_MM + 6)]];
constant bool  FC_mul_mm_narrow        [[function_constant(FC_MUL_MM + 7)]];
constant bool  FC_mul_mm_double_buffer [[function_constant(FC_MUL_MM + 8)]];
constant bool  FC_mul_mm_acc_f32       [[function_constant(FC_MUL_MM + 9)]];
constant bool  FC_mul_mm_bmap_def      [[function_constant(FC_MUL_MM + 14)]];
constant bool  FC_mul_mm_bmap = is_function_constant_defined(FC_mul_mm_bmap_def) && FC_mul_mm_bmap_def;
constant bool  FC_mul_mm_c9_off_def    [[function_constant(FC_MUL_MM + 15)]];
constant bool  FC_mul_mm_c9_off = is_function_constant_defined(FC_mul_mm_c9_off_def) && FC_mul_mm_c9_off_def;
constant bool  FC_mul_mm_adaptive_def  [[function_constant(FC_MUL_MM + 16)]];
constant bool  FC_mul_mm_adaptive = is_function_constant_defined(FC_mul_mm_adaptive_def) && FC_mul_mm_adaptive_def;
constant bool  FC_mul_mm_c7_xor_def    [[function_constant(FC_MUL_MM + 17)]];
constant bool  FC_mul_mm_c7_xor = !is_function_constant_defined(FC_mul_mm_c7_xor_def) || FC_mul_mm_c7_xor_def;
constant bool  FC_mul_mm_c7_f64_def    [[function_constant(FC_MUL_MM + 18)]];
constant bool  FC_mul_mm_c7_f64 = is_function_constant_defined(FC_mul_mm_c7_f64_def) && FC_mul_mm_c7_f64_def;
constant short FC_mul_mm_c7_swz_def    [[function_constant(FC_MUL_MM + 19)]];
constant short FC_mul_mm_c7_swz = is_function_constant_defined(FC_mul_mm_c7_swz_def) ? FC_mul_mm_c7_swz_def : 0;
constant bool  FC_mul_mm_c7_lut_def    [[function_constant(FC_MUL_MM + 20)]];
constant bool  FC_mul_mm_c7_lut = is_function_constant_defined(FC_mul_mm_c7_lut_def) && FC_mul_mm_c7_lut_def;
constant bool  FC_mul_mm_c7_bpre_def   [[function_constant(FC_MUL_MM + 21)]];
constant bool  FC_mul_mm_c7_bpre = is_function_constant_defined(FC_mul_mm_c7_bpre_def) && FC_mul_mm_c7_bpre_def;

// NLR rows and NCC columns of the output per lane. NCC 4 with 8 lanes per row block gives a
// wave 32 columns, which is what keeps the accumulator count equal to the 32-lane path.
template<
    typename S0, typename S0_4x4, typename S0_8x8,
    typename S1, typename S1_2x4, typename S1_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T0, typename T0_4x4, typename T1, typename T1_2x4, short NLR = 4>
kernel void kernel_mul_mm_w64(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    constexpr int NR0 = 64;
    constexpr short NCC = 4;

    const int NR1 = FC_mul_mm_narrow ? 32 : 64;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0  = ((short)tiitg/NL0)       < nr0 ? ((short)tiitg/NL0)       : nr0 - 1;
    const short lr1  = ((short)tiitg/NL1)       < nr1 ? ((short)tiitg/NL1)       : nr1 - 1;
    const short lr1b = ((short)tiitg/NL1 + 32)  < nr1 ? ((short)tiitg/NL1 + 32)  : nr1 - 1;

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    device const T1 * yb = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1b)
        + args.nb10*iy);

    // one wave, one tile: the row block is the low three bits of the lane and the column is the
    // high three, so a wave covers 8 rows by 8 columns of the 8x8 blocks it reads
    const short lane = tiitg % 64;
    const short lr   = lane % 8;
    const short lc   = lane / 8;

    // NLR 4 splits the wave grid two by two over rows and columns; NLR 8 gives each wave all
    // 64 rows and half the columns
    float acc[NLR][NCC];
    for (short i = 0; i < NLR; i++) { for (short j = 0; j < NCC; j++) { acc[i][j] = 0.f; } }

    // NLR 8 runs 128 threads: all load A, each loads two columns of B
    const bool loadA = NLR == 8 || tiitg < 128;

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        const short db = FC_mul_mm_double_buffer ? ((loop_k/NK) & 1) : 0;
        threadgroup S0 * sa = (threadgroup S0 *)(shmem + db*8192);
        threadgroup S1 * sb = (threadgroup S1 *)(shmem + db*8192 + 4096);

        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            if (!FC_mul_mm_double_buffer) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // no need for dequantization
            for (short i = 0; loadA && i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // row-major within the 8x8 block so (k, k+1) pairs sit contiguous for the
                // packed-half2 compute loop below
                *(sa + 64*ib + 8*lx + ly) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else if (is_same<bf16e4x4, block_q>::value && FC_mul_mm_bc_inp) {
            if (!FC_mul_mm_double_buffer) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (short i = 0; loadA && i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*lx + ly) = loop_k + 16*il + i < args.ne00
                    ? (S0) as_type<float>((uint) *((device const ushort *) x + i) << 16) : (S0) 0;
            }
        } else {
            S0_4x4 temp_a;
            if (loadA) {
                if (has_dequantize_words<block_q>()) {
                    if (FC_mul_mm_c9_off) {
                        dequantize_words_legacy(x, il, temp_a);
                    } else {
                        dequantize_words(x, il, temp_a);
                    }
                } else {
                    dequantize_func(x, il, temp_a);
                }
            }

            if (!FC_mul_mm_double_buffer) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const short sy = (tiitg/NL0)/8;
            const short lx = (tiitg/NL0)%8;

            // the row-major 8x8 layout leaves each group of 4 contiguous, so the 16 scalar
            // stores collapse into 4 vector ones
            const short ib0 = 8*(2*il0    ) + sy;
            const short ib1 = 8*(2*il0 + 1) + sy;

            if (loadA) {
                *(threadgroup vec<S0, 4> *)(sa + 64*ib0 + 8*lx + 0) = temp_a[0];
                *(threadgroup vec<S0, 4> *)(sa + 64*ib0 + 8*lx + 4) = temp_a[1];
                *(threadgroup vec<S0, 4> *)(sa + 64*ib1 + 8*lx + 0) = temp_a[2];
                *(threadgroup vec<S0, 4> *)(sa + 64*ib1 + 8*lx + 4) = temp_a[3];
            }
        }

        {
            constexpr short ncb = 8;

            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;
            const short ly = (tiitg/NL1)%8;

            const short ib = ncb*sx + sy;

            if (FC_mul_mm_bc_inp) {
                for (short i = 0; i < 8; ++i) {
                    *(sb + 64*ib + 8*ly + i) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
                }
                if (NLR == 8) {
                    for (short i = 0; i < 8; ++i) {
                        *(sb + 64*(ib + 4) + 8*ly + i) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) yb + i) : 0;
                    }
                }
            } else {
                *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
                if (NLR == 8) {
                    *(threadgroup S1_2x4 *)(sb + 64*(ib + 4) + 8*ly) = (S1_2x4)(*((device T1_2x4 *) yb));
                }
            }
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y  += NK;
        yb += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const S0 * lsma = (sa + (NLR == 8 ? 0 : 4*64*(sgitg % 2)));
        threadgroup const S1 * lsmb = (sb + 4*64*(NLR == 8 ? sgitg : sgitg/2));

        // packed rank-1 updates on (k, k+1) pairs, flushed to float once per NK. The
        // accumulator is half for weights; attention products overflow it, so those use float.
        if (FC_mul_mm_acc_f32) {
            vec<float,2> pacc[NLR][NCC];
            for (short rr = 0; rr < NLR; rr++) { for (short cc = 0; cc < NCC; cc++) { pacc[rr][cc] = 0; } }

            for (short ik = 0; ik < NK/8; ik++) {
                FOR_UNROLL (short k = 0; k < 8; k += 2) {
                    vec<S0,2> av[NLR];
                    vec<S1,2> bv[NCC];
                    for (short rr = 0; rr < NLR; rr++) {
                        av[rr] = *(threadgroup const vec<S0,2> *)(lsma + 64*rr + 8*lr + k);
                    }
                    for (short cc = 0; cc < NCC; cc++) {
                        bv[cc] = *(threadgroup const vec<S1,2> *)(lsmb + 64*cc + 8*lc + k);
                    }
                    for (short rr = 0; rr < NLR; rr++) {
                        for (short cc = 0; cc < NCC; cc++) {
                            // mul+add: no bfloat2 fma() overload; fast math contracts it anyway
                            pacc[rr][cc] = vec<float,2>(av[rr])*vec<float,2>(bv[cc]) + pacc[rr][cc];
                        }
                    }
                }

                lsma += 8*64;
                lsmb += 8*64;
            }

            for (short rr = 0; rr < NLR; rr++) {
                for (short cc = 0; cc < NCC; cc++) {
                    acc[rr][cc] += (float) pacc[rr][cc][0] + (float) pacc[rr][cc][1];
                }
            }
        } else {
            vec<S0,2> pacc[NLR][NCC];

            // the first block writes its product, so the accumulators need no zeroing pass
            FOR_UNROLL (short k = 0; k < 8; k += 2) {
                vec<S0,2> av[NLR];
                vec<S1,2> bv[NCC];
                for (short rr = 0; rr < NLR; rr++) {
                    av[rr] = *(threadgroup const vec<S0,2> *)(lsma + 64*rr + 8*lr + k);
                }
                for (short cc = 0; cc < NCC; cc++) {
                    bv[cc] = *(threadgroup const vec<S1,2> *)(lsmb + 64*cc + 8*lc + k);
                }
                for (short rr = 0; rr < NLR; rr++) {
                    for (short cc = 0; cc < NCC; cc++) {
                        const vec<S0,2> p = vec<S0,2>(av[rr])*vec<S0,2>(bv[cc]);
                        pacc[rr][cc] = k == 0 ? p : p + pacc[rr][cc];
                    }
                }
            }
            lsma += 8*64;
            lsmb += 8*64;

            for (short ik = 1; ik < NK/8; ik++) {
                // bv is the small side, so widening only it halves its reads for four extra
                // registers instead of NLR times four
                if (NLR == 8) {
                    FOR_UNROLL (short k = 0; k < 8; k += 4) {
                        vec<S1,4> bv[NCC];
                        for (short cc = 0; cc < NCC; cc++) {
                            bv[cc] = *(threadgroup const vec<S1,4> *)(lsmb + 64*cc + 8*lc + k);
                        }
                        FOR_UNROLL (short h = 0; h < 2; h++) {
                            vec<S0,2> av[NLR];
                            for (short rr = 0; rr < NLR; rr++) {
                                av[rr] = *(threadgroup const vec<S0,2> *)(lsma + 64*rr + 8*lr + k + 2*h);
                            }
                            for (short rr = 0; rr < NLR; rr++) {
                                for (short cc = 0; cc < NCC; cc++) {
                                    const vec<S0,2> b2 = h == 0 ? vec<S0,2>(bv[cc].xy) : vec<S0,2>(bv[cc].zw);
                                    pacc[rr][cc] = vec<S0,2>(av[rr])*b2 + pacc[rr][cc];
                                }
                            }
                        }
                    }
                } else {
                    FOR_UNROLL (short k = 0; k < 8; k += 2) {
                        vec<S0,2> av[NLR];
                        vec<S1,2> bv[NCC];
                        for (short rr = 0; rr < NLR; rr++) {
                            av[rr] = *(threadgroup const vec<S0,2> *)(lsma + 64*rr + 8*lr + k);
                        }
                        for (short cc = 0; cc < NCC; cc++) {
                            bv[cc] = *(threadgroup const vec<S1,2> *)(lsmb + 64*cc + 8*lc + k);
                        }
                        for (short rr = 0; rr < NLR; rr++) {
                            for (short cc = 0; cc < NCC; cc++) {
                                pacc[rr][cc] = vec<S0,2>(av[rr])*vec<S0,2>(bv[cc]) + pacc[rr][cc];
                            }
                        }
                    }
                }

                lsma += 8*64;
                lsmb += 8*64;
            }

            for (short rr = 0; rr < NLR; rr++) {
                for (short cc = 0; cc < NCC; cc++) {
                    acc[rr][cc] += (float) pacc[rr][cc][0] + (float) pacc[rr][cc][1];
                }
            }
        }
    }

    const int base_row = r0 + (NLR == 8 ? 0 : 32*(sgitg & 1));
    const int base_col = r1 + 32*(NLR == 8 ? sgitg : (sgitg >> 1));

    device float * Dbase = (device float *) dst + im*(int64_t)args.ne1*args.ne0;

    for (short rr = 0; rr < NLR; rr++) {
        for (short cc = 0; cc < NCC; cc++) {
            const int row = base_row + 8*rr + lr;
            const int col = base_col + lc + 8*cc;
            if (row < args.ne0 && col < args.ne1) {
                Dbase[row + (int64_t)col*args.ne0] = is_same<block_q, block_nvfp4>::value ? acc[rr][cc]*64.0f : acc[rr][cc];
            }
        }
    }
}

typedef decltype(kernel_mul_mm_w64<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_w64_t;

// The expert GEMM, same treatment as kernel_mul_mm_w64 above: one wave owns a tile instead of
// two virtual 32-lane halves, so a wave covers 32 columns and the column index falls out of the
// lane id. The dispatch already hands this kernel 128 threads flat, which is two whole waves.
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4, short NLR = 4, short NCC = 4>
kernel void kernel_mul_mm_id_w64(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 4096);

    constexpr int NR0 = 64;
    constexpr int NR1 = (NLR == 8 ? 2 : 1) * (8 * NCC);

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NCC == 2 ? (NK/4) : (NK/8);

    const int r0 = (FC_mul_mm_bmap ? tgpig.x : tgpig.y)*NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    int   im;
    short nr1;
    int   id_base;

    if (FC_mul_mm_bmap) {
        const uint32_t n_blks = tpe_u32[0];
        if (tgpig.y >= n_blks) {
            return;
        }
        const uint32_t tag     = tpe_u32[4 + 2*tgpig.y + 0];
        const uint32_t r_start = tpe_u32[4 + 2*tgpig.y + 1];
        nr1 = (short) ((tag >> 16) & 0x7FFFu);

        if ((tag & 0x80000000u) != 0u) {
            const short nr0  = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
            const short lane = tiitg % 64;
            for (short j = (short) sgitg; j < nr1; j += 2) {
                const int f   = ids_i32[r_start + j];
                const int ide = f % args.ne20;
                const int idt = f / args.ne20;
                device float * D = (device float *) dst + r0 + (int64_t) ide*args.ne0 + (int64_t) idt*args.ne1*args.ne0;
                if (lane < nr0) {
                    D[lane] = 0.0f;
                }
            }
            return;
        }

        im      = (int) (tag & 0xFFFFu);
        id_base = (int) r_start;
    } else {
        im = tgpig.z; // expert
        const int r1 = tgpig.x*NR1;
        const int32_t neh1 = tpe_u32[im];
        if (r1 >= neh1) {
            return;
        }
        nr1     = (neh1 - r1 < NR1) ? (neh1 - r1) : NR1;
        id_base = im*args.ne21 + r1;
    }

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    // a thread shouldn't load data outside of the matrix
    const short lr0  = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1  = ((short)tiitg/NL1)      < nr1 ? ((short)tiitg/NL1)      : nr1 - 1;
    const short lr1b = ((short)tiitg/NL1 + 32) < nr1 ? ((short)tiitg/NL1 + 32) : nr1 - 1;

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int id  = ids_i32[id_base + lr1];
    const int idb = NLR == 8 ? ids_i32[id_base + lr1b] : 0;

    // int, not short: the AMD Metal compiler miscompiles device address math
    // built from short indices with ids-derived dynamic bases (reads zeros/junk
    // for every token with id >= 256, i.e. token index >= 128)
    const int i11 = (id % args.ne20) % args.ne11;
    const int i12 = (id / args.ne20);
    const int i13 = 0;

    const int i11b = (idb % args.ne20) % args.ne11;
    const int i12b = (idb / args.ne20);

    const uint64_t offset0 = im*args.nb02 + i13*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = (NCC == 2 ? 4 : 8)*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);

    device const T1 * yb = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12b
        + args.nb11*i11b
        + args.nb10*iy);

    const short lane = tiitg % 64;
    const short lr   = lane % 8; // row within an 8-row block of sa
    const short lc   = lane / 8; // column within the wave's 8-column group

    // an expert narrower than the tile leaves whole waves on padding columns; they still
    // load and hit the barriers, they just skip the products
    const bool sg_live = NLR != 8 || 32*sgitg < nr1;

    float acc[NLR][NCC];
    for (short i = 0; i < NLR; i++) { for (short j = 0; j < NCC; j++) { acc[i][j] = 0.f; } }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // row-major within the 8x8 block so (k, k+1) pairs sit contiguous
                *(sa + 64*ib + 8*lx + ly) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : (S0) 0;
            }
        } else if (is_same<bf16e4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*lx + ly) = loop_k + 16*il + i < args.ne00
                    ? (S0) as_type<float>((uint) *((device const ushort *) x + i) << 16) : (S0) 0;
            }
        } else {
            S0_4x4 temp_a;
            if (has_dequantize_words<block_q>()) {
                if (FC_mul_mm_c9_off) {
                    dequantize_words_legacy(x, il, temp_a);
                } else {
                    dequantize_words(x, il, temp_a);
                }
            } else {
                dequantize_func(x, il, temp_a);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            const short sy = (tiitg/NL0)/8;
            const short lx = (tiitg/NL0)%8;

            const short ib0 = 8*(2*il0    ) + sy;
            const short ib1 = 8*(2*il0 + 1) + sy;

            *(threadgroup vec<S0, 4> *)(sa + 64*ib0 + 8*lx + 0) = temp_a[0];
            *(threadgroup vec<S0, 4> *)(sa + 64*ib0 + 8*lx + 4) = temp_a[1];
            *(threadgroup vec<S0, 4> *)(sa + 64*ib1 + 8*lx + 0) = temp_a[2];
            *(threadgroup vec<S0, 4> *)(sa + 64*ib1 + 8*lx + 4) = temp_a[3];
        }

        if (NCC == 2) {
            const short k_chunk = tiitg % 8;
            const short sx = k_chunk / 2;
            const short kh = (k_chunk % 2) * 4;
            const short col = tiitg / 8;
            const short sy = col / 8;
            const short ly = col % 8;
            const short ib = 2*sx + sy;

            if (FC_mul_mm_bc_inp) {
                for (short i = 0; i < 4; ++i) {
                    *(sb + 64*ib + 8*ly + kh + i) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
                }
            } else {
                *(threadgroup vec<S1, 4> *)(sb + 64*ib + 8*ly + kh) = vec<S1, 4>(*((device const vec<T1, 4> *) y));
            }
        } else {
            constexpr short ncb = NLR == 8 ? 8 : 4;

            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;
            const short ly = (tiitg/NL1)%8;

            const short ib = ncb*sx + sy;

            const bool colb = NLR == 8 && (short)tiitg/NL1 + 32 < nr1;

            if (FC_mul_mm_bc_inp) {
                for (short i = 0; i < 8; ++i) {
                    *(sb + 64*ib + 8*ly + i) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
                }
                if (colb) {
                    for (short i = 0; i < 8; ++i) {
                        *(sb + 64*(ib + 4) + 8*ly + i) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) yb + i) : 0;
                    }
                }
            } else {
                *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
                if (colb) {
                    *(threadgroup S1_2x4 *)(sb + 64*(ib + 4) + 8*ly) = (S1_2x4)(*((device T1_2x4 *) yb));
                }
            }
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y  += NK;
        yb += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const S0 * lsma = (sa + (NLR == 8 ? 0 : 4*64*(sgitg % 2)));
        threadgroup const S1 * lsmb = (sb + (NLR == 8 ? 4*64*sgitg : 0));

        constexpr short bstride = (NLR == 8 ? 8 : (NCC == 2 ? 2 : 4))*64;

        if (sg_live) {
            // packed rank-1 updates on (k, k+1) pairs, flushed to float once per NK
            if (FC_mul_mm_acc_f32) {
                vec<float,2> pacc[NLR][NCC];
                for (short rr = 0; rr < NLR; rr++) {
                    for (short cc = 0; cc < NCC; cc++) {
                        pacc[rr][cc] = 0;
                    }
                }

                for (short ik = 0; ik < NK/8; ik++) {
                    FOR_UNROLL (short k = 0; k < 8; k += 2) {
                        vec<S0,2> av[NLR];
                        vec<S1,2> bv[NCC];
                        for (short rr = 0; rr < NLR; rr++) {
                            av[rr] = *(threadgroup const vec<S0,2> *)(lsma + 64*rr + 8*lr + k);
                        }
                        for (short cc = 0; cc < NCC; cc++) {
                            bv[cc] = *(threadgroup const vec<S1,2> *)(lsmb + 64*cc + 8*lc + k);
                        }
                        for (short rr = 0; rr < NLR; rr++) {
                            for (short cc = 0; cc < NCC; cc++) {
                                pacc[rr][cc] = vec<float,2>(av[rr])*vec<float,2>(bv[cc]) + pacc[rr][cc];
                            }
                        }
                    }

                    lsma += 8*64;
                    lsmb += bstride;
                }

                for (short rr = 0; rr < NLR; rr++) {
                    for (short cc = 0; cc < NCC; cc++) {
                        acc[rr][cc] += (float) pacc[rr][cc][0] + (float) pacc[rr][cc][1];
                    }
                }
            } else if (NLR == 8) {
                vec<S0,2> pacc[NLR][NCC];

                // first block writes its product directly to keep NLR==8 within 512-thread VGPR budget
                FOR_UNROLL (short k = 0; k < 8; k += 2) {
                    vec<S0,2> av[NLR];
                    vec<S1,2> bv[NCC];
                    for (short rr = 0; rr < NLR; rr++) {
                        av[rr] = *(threadgroup const vec<S0,2> *)(lsma + 64*rr + 8*lr + k);
                    }
                    for (short cc = 0; cc < NCC; cc++) {
                        bv[cc] = *(threadgroup const vec<S1,2> *)(lsmb + 64*cc + 8*lc + k);
                    }
                    for (short rr = 0; rr < NLR; rr++) {
                        for (short cc = 0; cc < NCC; cc++) {
                            const vec<S0,2> p = vec<S0,2>(av[rr])*vec<S0,2>(bv[cc]);
                            pacc[rr][cc] = k == 0 ? p : p + pacc[rr][cc];
                        }
                    }
                }
                lsma += 8*64;
                lsmb += bstride;

                for (short ik = 1; ik < NK/8; ik++) {
                    FOR_UNROLL (short k = 0; k < 8; k += 4) {
                        vec<S1,4> bv[NCC];
                        for (short cc = 0; cc < NCC; cc++) {
                            bv[cc] = *(threadgroup const vec<S1,4> *)(lsmb + 64*cc + 8*lc + k);
                        }
                        FOR_UNROLL (short h = 0; h < 2; h++) {
                            vec<S0,2> av[NLR];
                            for (short rr = 0; rr < NLR; rr++) {
                                av[rr] = *(threadgroup const vec<S0,2> *)(lsma + 64*rr + 8*lr + k + 2*h);
                            }
                            for (short rr = 0; rr < NLR; rr++) {
                                for (short cc = 0; cc < NCC; cc++) {
                                    const vec<S0,2> b2 = h == 0 ? vec<S0,2>(bv[cc].xy) : vec<S0,2>(bv[cc].zw);
                                    pacc[rr][cc] = vec<S0,2>(av[rr])*b2 + pacc[rr][cc];
                                }
                            }
                        }
                    }

                    lsma += 8*64;
                    lsmb += bstride;
                }

                for (short rr = 0; rr < NLR; rr++) {
                    for (short cc = 0; cc < NCC; cc++) {
                        acc[rr][cc] += (float) pacc[rr][cc][0] + (float) pacc[rr][cc][1];
                    }
                }
            } else if (FC_mul_mm_adaptive && NCC == 2 && nr1 <= 8) {
                vec<S0,2> pacc0[NLR];
                for (short rr = 0; rr < NLR; rr++) {
                    pacc0[rr] = 0;
                }
                for (short ik = 0; ik < NK/8; ik++) {
                    FOR_UNROLL (short k = 0; k < 8; k += 2) {
                        const vec<S1,2> bv0 = *(threadgroup const vec<S1,2> *)(lsmb + 8*lc + k);
                        for (short rr = 0; rr < NLR; rr++) {
                            const vec<S0,2> av = *(threadgroup const vec<S0,2> *)(lsma + 64*rr + 8*lr + k);
                            pacc0[rr] = vec<S0,2>(av)*vec<S0,2>(bv0) + pacc0[rr];
                        }
                    }
                    lsma += 8*64;
                    lsmb += bstride;
                }
                for (short rr = 0; rr < NLR; rr++) {
                    acc[rr][0] += (float) pacc0[rr][0] + (float) pacc0[rr][1];
                }
            } else if (FC_mul_mm_adaptive && NCC == 4 && nr1 <= 16) {
                vec<S0,2> pacc2[NLR][2];
                for (short rr = 0; rr < NLR; rr++) {
                    pacc2[rr][0] = 0;
                    pacc2[rr][1] = 0;
                }
                for (short ik = 0; ik < NK/8; ik++) {
                    FOR_UNROLL (short k = 0; k < 8; k += 2) {
                        const vec<S1,2> bv0 = *(threadgroup const vec<S1,2> *)(lsmb +  0 + 8*lc + k);
                        const vec<S1,2> bv1 = *(threadgroup const vec<S1,2> *)(lsmb + 64 + 8*lc + k);
                        for (short rr = 0; rr < NLR; rr++) {
                            const vec<S0,2> av = *(threadgroup const vec<S0,2> *)(lsma + 64*rr + 8*lr + k);
                            pacc2[rr][0] = vec<S0,2>(av)*vec<S0,2>(bv0) + pacc2[rr][0];
                            pacc2[rr][1] = vec<S0,2>(av)*vec<S0,2>(bv1) + pacc2[rr][1];
                        }
                    }
                    lsma += 8*64;
                    lsmb += bstride;
                }
                for (short rr = 0; rr < NLR; rr++) {
                    acc[rr][0] += (float) pacc2[rr][0][0] + (float) pacc2[rr][0][1];
                    acc[rr][1] += (float) pacc2[rr][1][0] + (float) pacc2[rr][1][1];
                }
            } else {
                vec<S0,2> pacc[NLR][NCC];
                for (short rr = 0; rr < NLR; rr++) {
                    for (short cc = 0; cc < NCC; cc++) {
                        pacc[rr][cc] = 0;
                    }
                }

                for (short ik = 0; ik < NK/8; ik++) {
                    FOR_UNROLL (short k = 0; k < 8; k += 2) {
                        vec<S0,2> av[NLR];
                        vec<S1,2> bv[NCC];
                        for (short rr = 0; rr < NLR; rr++) {
                            av[rr] = *(threadgroup const vec<S0,2> *)(lsma + 64*rr + 8*lr + k);
                        }
                        for (short cc = 0; cc < NCC; cc++) {
                            bv[cc] = *(threadgroup const vec<S1,2> *)(lsmb + 64*cc + 8*lc + k);
                        }
                        for (short rr = 0; rr < NLR; rr++) {
                            for (short cc = 0; cc < NCC; cc++) {
                                pacc[rr][cc] = vec<S0,2>(av[rr])*vec<S0,2>(bv[cc]) + pacc[rr][cc];
                            }
                        }
                    }

                    lsma += 8*64;
                    lsmb += bstride;
                }

                for (short rr = 0; rr < NLR; rr++) {
                    for (short cc = 0; cc < NCC; cc++) {
                        acc[rr][cc] += (float) pacc[rr][cc][0] + (float) pacc[rr][cc][1];
                    }
                }
            }
        }
    }

    // the scatter reuses the whole threadgroup buffer, so a 64-column tile goes out in two
    // passes of 32
    for (short p = 0; p < (NLR == 8 ? 2 : 1); p++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + (NLR == 8 ? 0 : 32*(sgitg & 1));

        if (sg_live && (NLR != 8 || sgitg == p)) {
            for (short rr = 0; rr < NLR; rr++) {
                for (short cc = 0; cc < NCC; cc++) {
                    temp_str[(8*rr + lr) + (lc + 8*cc)*NR0] = is_same<block_q, block_nvfp4>::value ? acc[rr][cc]*64.0f : acc[rr][cc];
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short j = sgitg; j < (NCC == 2 ? 16 : 32) && j + 32*p < nr1; j += 2) {
            const int id = ids_i32[id_base + 32*p + j];

            // int, not short: the AMD Metal compiler miscompiles device address math
            // built from short indices with ids-derived dynamic bases
            const int ide = id % args.ne20;
            const int idt = id / args.ne20;

            device float  * D  = (device float  *) dst + r0 + (int64_t) ide*args.ne0 + (int64_t) idt*args.ne1*args.ne0;
            device float4 * D4 = (device float4 *) D;

            threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
            threadgroup float4 * C4 = (threadgroup float4 *) C;

            int i = lane;
            for (; i < nr0/4; i += 64) {
                *(D4 + i) = *(C4 + i);
            }

            i = (4*(nr0/4)) + lane;
            for (; i < nr0; i += 64) {
                *(D + i) = *(C + i);
            }
        }
    }
}

typedef decltype(kernel_mul_mm_id_w64<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_id_w64_t;


template [[host_name("kernel_mul_mm_f16_f32_w_w64")]]     kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4, 8>;
template [[host_name("kernel_mul_mm_q5_0_f32_w_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_q5_1_f32_w_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_q8_0_f32_w_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_pq2_0_f32_w_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0,   8,     dequantize_pq2_0,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_ptq1_0_f32_w_w64")]]  kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0,  8,     dequantize_ptq1_0,  float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_q2_K_f32_w_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_q3_K_f32_w_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_q5_K_f32_w_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_q6_K_f32_w_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_q4_0_f32_w_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_q4_1_f32_w_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_mxfp4_f32_w_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_nvfp4_f32_w_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4_s6,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_iq4_nl_f32_w_w64")]]  kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_iq4_xs_f32_w_w64")]]  kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_iq3_s_f32_w_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_iq2_s_f32_w_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32_w_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs,   QK_NL, dequantize_iq3_xxs,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_iq2_xs_f32_w_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,   QK_NL, dequantize_iq2_xs,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32_w_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs,   QK_NL, dequantize_iq2_xxs,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_iq1_m_f32_w_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_iq1_s_f32_w_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_q4_K_f32_w_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_f32_f32_w64")]]     kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_f16_f32_w64")]]     kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_bf16_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_bf16e_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   bf16e4x4,      1,     dequantize_bf16e,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q1_0_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q2_0_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_pq2_0_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0, 8,     dequantize_pq2_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_ptq1_0_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0, 8,     dequantize_ptq1_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_0_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_1_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_0_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_1_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q8_0_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_mxfp4_f32_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_nvfp4_f32_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4_s6,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q2_K_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q3_K_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_K_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_K_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q6_K_f32_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32_w64")]] kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xs_f32_w64")]]  kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32_w64")]] kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq3_s_f32_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_s_f32_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq1_s_f32_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq1_m_f32_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq4_nl_f32_w64")]]  kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq4_xs_f32_w64")]]  kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tq2_0_f32_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_f32_f16_w64")]]     kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_f16_f16_w64")]]     kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_q1_0_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q2_0_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_pq2_0_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0, 8,     dequantize_pq2_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_ptq1_0_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0, 8,     dequantize_ptq1_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_0_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_1_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_0_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_1_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q8_0_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_mxfp4_f16_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_nvfp4_f16_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4_s6,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q2_K_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q3_K_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_K_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_K_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q6_K_f16_w64")]]    kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_xxs_f16_w64")]] kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_xs_f16_w64")]]  kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq3_xxs_f16_w64")]] kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq3_s_f16_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_s_f16_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq1_s_f16_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq1_m_f16_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq4_nl_f16_w64")]]  kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq4_xs_f16_w64")]]  kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tq2_0_f16_w64")]]   kernel mul_mm_w64_t kernel_mul_mm_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  half, half2x4>;
// end
template [[host_name("kernel_mul_mm_id_f32_f32_w64")]]     kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_f16_f32_w64")]]     kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_bf16_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_id_bf16e_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   bf16e4x4,      1,     dequantize_bf16e,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q1_0_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q2_0_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_pq2_0_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0, 8,     dequantize_pq2_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_ptq1_0_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0, 8,     dequantize_ptq1_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_0_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_1_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_0_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_1_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q8_0_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_mxfp4_f32_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4_s6,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q2_K_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q3_K_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_K_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_K_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q6_K_f32_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32_w64")]] kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32_w64")]] kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tq2_0_f32_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_f16_f32_w_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_q4_0_f32_w_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_q4_1_f32_w_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_q5_0_f32_w_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_q5_1_f32_w_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_q8_0_f32_w_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_mxfp4_f32_w_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32_w_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4_s6,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_q2_K_f32_w_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_q3_K_f32_w_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_q4_K_f32_w_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_q5_K_f32_w_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_q6_K_f32_w_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32_w_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32_w_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32_w_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs,   QK_NL, dequantize_iq3_xxs,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32_w_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,   QK_NL, dequantize_iq2_xs,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32_w_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs,   QK_NL, dequantize_iq2_xxs,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32_w_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32_w_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32_w_w64")]] kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32_w_w64")]] kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4, 8>;
template [[host_name("kernel_mul_mm_id_f32_f16_w64")]]     kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_f16_f16_w64")]]     kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_id_q1_0_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q2_0_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_pq2_0_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0, 8,     dequantize_pq2_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_ptq1_0_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0, 8,     dequantize_ptq1_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_0_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_1_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_0_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_1_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q8_0_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_mxfp4_f16_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_nvfp4_f16_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4_s6,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q2_K_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q3_K_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_K_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_K_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q6_K_f16_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f16_w64")]] kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f16_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f16_w64")]] kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq3_s_f16_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_s_f16_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq1_s_f16_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq1_m_f16_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f16_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f16_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tq2_0_f16_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  half, half2x4>;
// narrow TM=16 (NLR=4, NCC=2) wave64 MoE tiles
template [[host_name("kernel_mul_mm_id_f32_f32_n_w64")]]     kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_f16_f32_n_w64")]]     kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4, 4, 2>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_bf16_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4, 4, 2>;
#endif
template [[host_name("kernel_mul_mm_id_bf16e_f32_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   bf16e4x4,      1,     dequantize_bf16e,   float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q1_0_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q2_0_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_pq2_0_f32_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0,   8,     dequantize_pq2_0,   float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_ptq1_0_f32_n_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0,  8,     dequantize_ptq1_0,  float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q4_0_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q4_1_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q5_0_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q5_1_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q8_0_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_mxfp4_f32_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4_s6,float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q2_K_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q3_K_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q4_K_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q5_K_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_q6_K_f32_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32_n_w64")]] kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32_n_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32_n_w64")]] kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32_n_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32_n_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_tq2_0_f32_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  float, float2x4, 4, 2>;
template [[host_name("kernel_mul_mm_id_f32_f16_n_w64")]]     kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_f16_f16_n_w64")]]     kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q1_0_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q2_0_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_pq2_0_f16_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0,   8,     dequantize_pq2_0,   float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_ptq1_0_f16_n_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0,  8,     dequantize_ptq1_0,  float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q4_0_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q4_1_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q5_0_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q5_1_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q8_0_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_mxfp4_f16_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_nvfp4_f16_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4_s6,float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q2_K_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q3_K_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q4_K_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q5_K_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_q6_K_f16_n_w64")]]    kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f16_n_w64")]] kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f16_n_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f16_n_w64")]] kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_iq3_s_f16_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_iq2_s_f16_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_iq1_s_f16_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_iq1_m_f16_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f16_n_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f16_n_w64")]]  kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half,  half2x4,  4, 2>;
template [[host_name("kernel_mul_mm_id_tq2_0_f16_n_w64")]]   kernel mul_mm_id_w64_t kernel_mul_mm_id_w64<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  half,  half2x4,  4, 2>;

// ============================================================================
// C7 BK=64 wave64 tiled GEMM (conflict-free uint4 LDS + pair dequant + L2 swizzle)
// ============================================================================

static inline uint4 c7_bf16_u4_to_h8(uint4 w) {
    const half2 h0 = half2(as_type<float>((w.x & 0xFFFFu) << 16), as_type<float>(w.x & 0xFFFF0000u));
    const half2 h1 = half2(as_type<float>((w.y & 0xFFFFu) << 16), as_type<float>(w.y & 0xFFFF0000u));
    const half2 h2 = half2(as_type<float>((w.z & 0xFFFFu) << 16), as_type<float>(w.z & 0xFFFF0000u));
    const half2 h3 = half2(as_type<float>((w.w & 0xFFFFu) << 16), as_type<float>(w.w & 0xFFFF0000u));
    return uint4(as_type<uint>(h0), as_type<uint>(h1), as_type<uint>(h2), as_type<uint>(h3));
}

static inline uint4 c7_f32_f8_to_h8(device const float4 * p) {
    const half4 h0 = half4(p[0]);
    const half4 h1 = half4(p[1]);
    return uint4(as_type<uint2>(h0), as_type<uint2>(h1));
}

template <typename S, typename S_4x4>
static inline void c7_store_u4_16(threadgroup uint4 * base, int row, int k_chunk, int stride_u4, bool use_xor, thread const S_4x4 & t) {
    const int c0 = 2 * k_chunk;
    const int c1 = c0 + 1;
    const int sw = use_xor ? (row & 7) : 0;
    base[row * stride_u4 + (c0 ^ sw)] = uint4(as_type<uint2>(t[0]), as_type<uint2>(t[1]));
    base[row * stride_u4 + (c1 ^ sw)] = uint4(as_type<uint2>(t[2]), as_type<uint2>(t[3]));
}

template <typename S1, typename T1>
static inline void c7_fetch_b16(device const T1 * y, thread uint4 & b0, thread uint4 & b1) {
    const vec<S1, 4> h0 = vec<S1, 4>(*(device const vec<T1, 4> *) (y +  0));
    const vec<S1, 4> h1 = vec<S1, 4>(*(device const vec<T1, 4> *) (y +  4));
    const vec<S1, 4> h2 = vec<S1, 4>(*(device const vec<T1, 4> *) (y +  8));
    const vec<S1, 4> h3 = vec<S1, 4>(*(device const vec<T1, 4> *) (y + 12));
    b0 = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
    b1 = uint4(as_type<uint2>(h2), as_type<uint2>(h3));
}

template <typename S1, typename T1>
static inline uint4 c7_fetch_b8(device const T1 * y) {
    const vec<S1, 4> h0 = vec<S1, 4>(*(device const vec<T1, 4> *) (y + 0));
    const vec<S1, 4> h1 = vec<S1, 4>(*(device const vec<T1, 4> *) (y + 4));
    return uint4(as_type<uint2>(h0), as_type<uint2>(h1));
}

static inline void c7_store_b16_u4(threadgroup uint4 * sb4, int col, int k_chunk, int stride_u4, bool use_xor, uint4 b0, uint4 b1) {
    const int c0 = 2 * k_chunk;
    const int c1 = c0 + 1;
    const int sw = use_xor ? (col & 7) : 0;
    sb4[col * stride_u4 + (c0 ^ sw)] = b0;
    sb4[col * stride_u4 + (c1 ^ sw)] = b1;
}

template <typename S0, short NLR, short NCC>
static inline void c7_mma_half_u4(
        threadgroup const uint4 * lsma,
        threadgroup const uint4 * lsmb,
        short c_start,
        short c_count,
        short stride_u4,
        bool  use_xor,
        short lr,
        short lc,
        thread float (&acc)[NLR][NCC]) {
    vec<S0, 2> pacc[NLR][NCC];
    FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
        FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
            pacc[rr][cc] = vec<S0, 2>(0);
        }
    }

    #pragma clang loop unroll(disable)
    for (short i = 0; i < c_count; ++i) {
        const short c    = c_start + i;
        const short sw_b = use_xor ? (c ^ lc) : c;
        const short sw_a = use_xor ? (c ^ lr) : c;

        uint4 bv[NCC];
        FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
            bv[cc] = lsmb[cc * (8 * stride_u4) + sw_b];
        }

        FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
            const uint4 av = lsma[rr * (8 * stride_u4) + sw_a];
            const vec<S0, 2> a0 = as_type<vec<S0, 2>>(av.x);
            const vec<S0, 2> a1 = as_type<vec<S0, 2>>(av.y);
            const vec<S0, 2> a2 = as_type<vec<S0, 2>>(av.z);
            const vec<S0, 2> a3 = as_type<vec<S0, 2>>(av.w);

            FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
                pacc[rr][cc] = fma(a0, as_type<vec<S0, 2>>(bv[cc].x), pacc[rr][cc]);
            }
            FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
                pacc[rr][cc] = fma(a1, as_type<vec<S0, 2>>(bv[cc].y), pacc[rr][cc]);
            }
            FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
                pacc[rr][cc] = fma(a2, as_type<vec<S0, 2>>(bv[cc].z), pacc[rr][cc]);
            }
            FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
                pacc[rr][cc] = fma(a3, as_type<vec<S0, 2>>(bv[cc].w), pacc[rr][cc]);
            }
        }
    }

    FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
        FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
            acc[rr][cc] += (float) pacc[rr][cc][0] + (float) pacc[rr][cc][1];
        }
    }
}

template <typename S0, typename S1, short NLR, short NCC>
static inline void c7_mma_f32_bk64(
        threadgroup const uint4 * lsma,
        threadgroup const uint4 * lsmb,
        short stride_u4,
        bool  use_xor,
        short lr,
        short lc,
        thread float (&acc)[NLR][NCC]) {
    vec<float, 2> pacc[NLR][NCC];
    FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
        FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
            pacc[rr][cc] = vec<float, 2>(0.0f);
        }
    }

    #pragma clang loop unroll(disable)
    for (short c = 0; c < 8; ++c) {
        const short sw_b = use_xor ? (c ^ lc) : c;
        const short sw_a = use_xor ? (c ^ lr) : c;

        uint4 bv[NCC];
        FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
            bv[cc] = lsmb[cc * (8 * stride_u4) + sw_b];
        }

        FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
            const uint4 av = lsma[rr * (8 * stride_u4) + sw_a];
            const vec<float, 2> a0 = vec<float, 2>(as_type<vec<S0, 2>>(av.x));
            const vec<float, 2> a1 = vec<float, 2>(as_type<vec<S0, 2>>(av.y));
            const vec<float, 2> a2 = vec<float, 2>(as_type<vec<S0, 2>>(av.z));
            const vec<float, 2> a3 = vec<float, 2>(as_type<vec<S0, 2>>(av.w));

            FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
                pacc[rr][cc] = fma(a0, vec<float, 2>(as_type<vec<S1, 2>>(bv[cc].x)), pacc[rr][cc]);
                pacc[rr][cc] = fma(a1, vec<float, 2>(as_type<vec<S1, 2>>(bv[cc].y)), pacc[rr][cc]);
                pacc[rr][cc] = fma(a2, vec<float, 2>(as_type<vec<S1, 2>>(bv[cc].z)), pacc[rr][cc]);
                pacc[rr][cc] = fma(a3, vec<float, 2>(as_type<vec<S1, 2>>(bv[cc].w)), pacc[rr][cc]);
            }
        }
    }

    FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
        FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
            acc[rr][cc] += pacc[rr][cc][0] + pacc[rr][cc][1];
        }
    }
}

template <
    typename S0, typename S0_4x4,
    typename S1,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T1,
    short NR0, short NR1, short NLR, short NCC, short NSG>
kernel void kernel_mul_mm_w64_bk64(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {

    constexpr int BK    = 64;
    constexpr int NTG   = 64 * NSG;
    constexpr int A_TPR = NTG / NR0; // 4 (16 elems/thr) or 2 (32 elems/thr)
    constexpr int B_TPC = NTG / NR1; // 4 (16 elems/thr) or 2 (32 elems/thr)

    const bool  use_xor   = FC_mul_mm_c7_xor;
    const bool  b_preload = FC_mul_mm_c7_bpre;
    const short stride_u4 = use_xor ? 8 : 9;

    threadgroup uint4 * sa4    = (threadgroup uint4 *) shmem;
    threadgroup uint4 * sb4    = sa4 + NR0 * (int) stride_u4;
    threadgroup half2 * lut_h2 = (threadgroup half2 *) (sb4 + NR1 * (int) stride_u4);

    if (FC_mul_mm_c7_lut && c7_uses_iq4nl_lut<block_q>()) {
        for (ushort idx = tiitg; idx < 256; idx += NTG) {
            lut_h2[idx] = half2((half) kvalues_iq4nl_f[idx & 15], (half) kvalues_iq4nl_f[idx >> 4]);
        }
    }

    int tx = (int) tgpig.x;
    int ty = (int) tgpig.y;
    if (FC_mul_mm_c7_swz > 0) {
        // X-strip L2 swizzle: sweep strips of sw columns along M so 64 CUs reuse both A and B
        const int gx = (args.ne1 + NR1 - 1) / NR1;
        const int sw = (int) FC_mul_mm_c7_swz;
        if (gx > sw) {
            const int gy  = (args.ne0 + NR0 - 1) / NR0;
            const int lin = ty * gx + tx;
            const int bsz = sw * gy;
            const int grp = lin / bsz;
            const int x0  = grp * sw;
            const int gw  = min(sw, gx - x0);
            const int rem = lin - grp * bsz;
            ty = rem / gw;
            tx = x0 + (rem - ty * gw);
        }
    }

    const int im = (int) tgpig.z;
    const int r0 = ty * NR0;
    const int r1 = tx * NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    const short a_row = (short) (tiitg / A_TPR);
    const short a_c   = (short) (tiitg % A_TPR);
    const short lr0   = a_row < nr0 ? a_row : (nr0 - 1);

    const short b_col = (short) (tiitg / B_TPC);
    const short b_c   = (short) (tiitg % B_TPC);
    const short lr1   = b_col < nr1 ? b_col : (nr1 - 1);

    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;
    const uint64_t offset0 = (uint64_t) (i12 / FC_mul_mm_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mm_r3) * args.nb03;

    short il;
    int   x_blk_off;
    if (A_TPR == 4) {
        il        = a_c % nl;
        x_blk_off = a_c / nl;
    } else if (c7_pair_is_kquant<block_q>()) {
        il        = a_c;
        x_blk_off = 0;
    } else {
        const short k0_chunk = 2 * a_c;
        il        = k0_chunk % nl;
        x_blk_off = k0_chunk / nl;
    }

    device const block_q * x = (device const block_q *) (src0 + args.nb01 * (uint64_t) (r0 + lr0) + offset0) + x_blk_off;

    const int iy = (B_TPC == 4 ? 16 : 32) * (int) b_c;
    device const T1 * y = (device const T1 *) (src1
        + args.nb13 * (uint64_t) i13
        + args.nb12 * (uint64_t) i12
        + args.nb11 * (uint64_t) (r1 + lr1)
        + args.nb10 * (uint64_t) iy);

    const short lane   = (short) (tiitg & 63);
    const short lr     = lane & 7;
    const short lc     = lane >> 3;
    const short wave_r = (NR0 == 8 * NLR) ? 0 : (short) ((8 * NLR) * (sgitg & 1));
    const short wave_c = (NR1 == 8 * NCC) ? 0 : (short) ((8 * NCC) * (NR0 == 8 * NLR ? sgitg : (sgitg >> 1)));

    threadgroup const uint4 * lsma4 = sa4 + (wave_r + lr) * stride_u4;
    threadgroup const uint4 * lsmb4 = sb4 + (wave_c + lc) * stride_u4;

    float acc[NLR][NCC];
    FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
        FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
            acc[rr][cc] = 0.0f;
        }
    }

    if (FC_mul_mm_c7_lut && c7_uses_iq4nl_lut<block_q>()) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += BK) {
        uint4 b0, b1, b2, b3;
        if (b_preload) {
            if (B_TPC == 4) {
                c7_fetch_b16<S1>(y, b0, b1);
            } else {
                c7_fetch_b16<S1>(y,      b0, b1);
                c7_fetch_b16<S1>(y + 16, b2, b3);
            }
        }

        if (A_TPR == 4) {
            if (is_same<block_q, half4x4>::value) {
                device const uint4 * x4 = (device const uint4 *) x;
                const uint4 a0 = x4[0], a1 = x4[1];
                if (loop_k > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const int c0 = 2 * a_c;
                const int sw = use_xor ? (a_row & 7) : 0;
                sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
                sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
            } else if (is_same<block_q, bf16e4x4>::value) {
                device const uint4 * x4 = (device const uint4 *) x;
                const uint4 a0 = c7_bf16_u4_to_h8(x4[0]);
                const uint4 a1 = c7_bf16_u4_to_h8(x4[1]);
                if (loop_k > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const int c0 = 2 * a_c;
                const int sw = use_xor ? (a_row & 7) : 0;
                sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
                sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
            } else if (is_same<block_q, float4x4>::value) {
                device const float4 * xf = (device const float4 *) x;
                const uint4 a0 = c7_f32_f8_to_h8(xf + 0);
                const uint4 a1 = c7_f32_f8_to_h8(xf + 2);
                if (loop_k > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const int c0 = 2 * a_c;
                const int sw = use_xor ? (a_row & 7) : 0;
                sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
                sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
            } else {
                S0_4x4 temp_a;
                if (FC_mul_mm_c7_lut && c7_uses_iq4nl_lut<block_q>()) {
                    dequantize_c7_16_lut(x, il, lut_h2, temp_a);
                } else if (has_dequantize_words<block_q>()) {
                    dequantize_words(x, il, temp_a);
                } else {
                    dequantize_func(x, il, temp_a);
                }
                if (loop_k > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                c7_store_u4_16<S0>(sa4, a_row, a_c, stride_u4, use_xor, temp_a);
            }
        } else {
            if (is_same<block_q, half4x4>::value) {
                device const uint4 * x4 = (device const uint4 *) x;
                const uint4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
                if (loop_k > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const int c0 = 4 * a_c;
                const int sw = use_xor ? (a_row & 7) : 0;
                sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
                sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
                sa4[a_row * stride_u4 + ((c0 + 2) ^ sw)] = a2;
                sa4[a_row * stride_u4 + ((c0 + 3) ^ sw)] = a3;
            } else if (is_same<block_q, bf16e4x4>::value) {
                device const uint4 * x4 = (device const uint4 *) x;
                const uint4 a0 = c7_bf16_u4_to_h8(x4[0]);
                const uint4 a1 = c7_bf16_u4_to_h8(x4[1]);
                const uint4 a2 = c7_bf16_u4_to_h8(x4[2]);
                const uint4 a3 = c7_bf16_u4_to_h8(x4[3]);
                if (loop_k > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const int c0 = 4 * a_c;
                const int sw = use_xor ? (a_row & 7) : 0;
                sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
                sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
                sa4[a_row * stride_u4 + ((c0 + 2) ^ sw)] = a2;
                sa4[a_row * stride_u4 + ((c0 + 3) ^ sw)] = a3;
            } else if (is_same<block_q, float4x4>::value) {
                device const float4 * xf = (device const float4 *) x;
                const uint4 a0 = c7_f32_f8_to_h8(xf + 0);
                const uint4 a1 = c7_f32_f8_to_h8(xf + 2);
                const uint4 a2 = c7_f32_f8_to_h8(xf + 4);
                const uint4 a3 = c7_f32_f8_to_h8(xf + 6);
                if (loop_k > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const int c0 = 4 * a_c;
                const int sw = use_xor ? (a_row & 7) : 0;
                sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
                sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
                sa4[a_row * stride_u4 + ((c0 + 2) ^ sw)] = a2;
                sa4[a_row * stride_u4 + ((c0 + 3) ^ sw)] = a3;
            } else {
                S0_4x4 ta0, ta1;
                if (has_c7_dequant_pair<block_q>() && (!c7_uses_iq4nl_lut<block_q>() || FC_mul_mm_c7_lut)) {
                    dequantize_c7_pair(x, il, lut_h2, ta0, ta1);
                } else if (nl == 1) {
                    dequantize_func(x + 0, 0, ta0);
                    dequantize_func(x + 1, 0, ta1);
                } else if (has_dequantize_words<block_q>()) {
                    dequantize_words(x, il, ta0);
                    dequantize_words(x, il + (c7_pair_is_kquant<block_q>() ? 2 : 1), ta1);
                } else {
                    dequantize_func(x, il, ta0);
                    dequantize_func(x, il + (c7_pair_is_kquant<block_q>() ? 2 : 1), ta1);
                }
                if (loop_k > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (c7_pair_is_kquant<block_q>()) {
                    c7_store_u4_16<S0>(sa4, a_row, a_c,     stride_u4, use_xor, ta0);
                    c7_store_u4_16<S0>(sa4, a_row, a_c + 2, stride_u4, use_xor, ta1);
                } else {
                    c7_store_u4_16<S0>(sa4, a_row, 2 * a_c,     stride_u4, use_xor, ta0);
                    c7_store_u4_16<S0>(sa4, a_row, 2 * a_c + 1, stride_u4, use_xor, ta1);
                }
            }
        }

        if (!b_preload) {
            if (B_TPC == 4) {
                c7_fetch_b16<S1>(y, b0, b1);
            } else {
                c7_fetch_b16<S1>(y,      b0, b1);
                c7_fetch_b16<S1>(y + 16, b2, b3);
            }
        }

        if (B_TPC == 4) {
            c7_store_b16_u4(sb4, b_col, b_c, stride_u4, use_xor, b0, b1);
        } else {
            c7_store_b16_u4(sb4, b_col, 2 * b_c,     stride_u4, use_xor, b0, b1);
            c7_store_b16_u4(sb4, b_col, 2 * b_c + 1, stride_u4, use_xor, b2, b3);
        }

        if (nl <= 4) {
            x += 4 / nl;
        } else {
            il = (il + 4) & (nl - 1);
            x += (il < 4) ? 1 : 0;
        }
        y += BK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (FC_mul_mm_acc_f32) {
            c7_mma_f32_bk64<S0, S1, NLR, NCC>(lsma4, lsmb4, stride_u4, use_xor, lr, lc, acc);
        } else if (FC_mul_mm_c7_f64 && !is_same<block_q, block_nvfp4>::value) {
            c7_mma_half_u4<S0, NLR, NCC>(lsma4, lsmb4, 0, 8, stride_u4, use_xor, lr, lc, acc);
        } else {
            c7_mma_half_u4<S0, NLR, NCC>(lsma4, lsmb4, 0, 4, stride_u4, use_xor, lr, lc, acc);
            c7_mma_half_u4<S0, NLR, NCC>(lsma4, lsmb4, 4, 4, stride_u4, use_xor, lr, lc, acc);
        }
    }

    const int base_row = r0 + (int) wave_r;
    const int base_col = r1 + (int) wave_c;
    device float * Dbase = (device float *) dst + (int64_t) im * args.ne1 * args.ne0;

    FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
        FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
            const int row = base_row + 8 * rr + lr;
            const int col = base_col + 8 * cc + lc;
            if (row < args.ne0 && col < args.ne1) {
                Dbase[row + (int64_t) col * args.ne0] = is_same<block_q, block_nvfp4>::value ? acc[rr][cc] * 64.0f : acc[rr][cc];
            }
        }
    }
}

typedef decltype(kernel_mul_mm_w64_bk64<half, half4x4, half, half4x4, 1, dequantize_f16, float, 64, 64, 4, 4, 4>) mul_mm_w64_bk64_t;
typedef decltype(kernel_mul_mm_w64_bk64<half, half4x4, half, half4x4, 1, dequantize_f16, half,  64, 64, 4, 4, 4>) mul_mm_w64_bk64_f16_t;

// C7 MoE BK=64 kernel: 128 threads (2 waves), pair-amortized 32-elem A dequant, conflict-free uint4 LDS
template <
    typename S0, typename S0_4x4,
    typename S1,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T1,
    short NLR, short NCC>
kernel void kernel_mul_mm_id_w64_bk64(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void) tiisg;

    constexpr int BK    = 64;
    constexpr int NR0   = 64;
    constexpr int NR1   = 8 * NCC; // 16 (TM16), 32 (TM32)
    constexpr int NTG   = 128;
    constexpr int B_TPC = NTG / NR1; // 8 (TM16), 4 (TM32)

    const int r0 = (FC_mul_mm_bmap ? (int) tgpig.x : (int) tgpig.y) * NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) htpe;
    device const int32_t  * ids_i32 = (device const int32_t  *) hids;

    int   im;
    short nr1;
    int   id_base;

    if (FC_mul_mm_bmap) {
        const uint32_t n_blks = tpe_u32[0];
        if (tgpig.y >= n_blks) {
            return;
        }
        const uint32_t tag     = tpe_u32[4 + 2 * tgpig.y + 0];
        const uint32_t r_start = tpe_u32[4 + 2 * tgpig.y + 1];
        nr1 = (short) ((tag >> 16) & 0x7FFFu);

        if ((tag & 0x80000000u) != 0u) {
            const short nr0  = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
            const short lane = (short) (tiitg & 63);
            for (short j = (short) sgitg; j < nr1; j += 2) {
                const int f   = ids_i32[r_start + j];
                const int ide = f % args.ne20;
                const int idt = f / args.ne20;
                device float * D = (device float *) dst + r0 + (int64_t) ide * args.ne0 + (int64_t) idt * args.ne1 * args.ne0;
                if (lane < nr0) {
                    D[lane] = 0.0f;
                }
            }
            return;
        }

        im      = (int) (tag & 0xFFFFu);
        id_base = (int) r_start;
    } else {
        im = (int) tgpig.z;
        const int r1 = (int) tgpig.x * NR1;
        const int32_t neh1 = tpe_u32[im];
        if (r1 >= neh1) {
            return;
        }
        nr1     = (neh1 - r1 < NR1) ? (neh1 - r1) : NR1;
        id_base = im * args.ne21 + r1;
    }

    const bool  use_xor   = FC_mul_mm_c7_xor;
    const bool  b_preload = FC_mul_mm_c7_bpre;
    const short stride_u4 = use_xor ? 8 : 9;

    threadgroup uint4 * sa4    = (threadgroup uint4 *) shmem;
    threadgroup uint4 * sb4    = sa4 + NR0 * (int) stride_u4;
    threadgroup half2 * lut_h2 = (threadgroup half2 *) (sb4 + NR1 * (int) stride_u4);

    if (FC_mul_mm_c7_lut && c7_uses_iq4nl_lut<block_q>()) {
        for (ushort idx = tiitg; idx < 256; idx += NTG) {
            lut_h2[idx] = half2((half) kvalues_iq4nl_f[idx & 15], (half) kvalues_iq4nl_f[idx >> 4]);
        }
    }

    const short nr0   = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short a_row = (short) (tiitg >> 1);
    const short a_c   = (short) (tiitg & 1);
    const short lr0   = a_row < nr0 ? a_row : (nr0 - 1);

    const short b_col = (short) (tiitg / B_TPC);
    const short b_c   = (short) (tiitg % B_TPC);
    const short lr1   = b_col < nr1 ? b_col : (nr1 - 1);

    const int id  = ids_i32[id_base + lr1];
    const int i11 = (id % args.ne20) % args.ne11;
    const int i12 = (id / args.ne20);

    const uint64_t offset0 = (uint64_t) im * args.nb02;
    short il;
    int   x_blk_off;
    if (c7_pair_is_kquant<block_q>()) {
        il        = a_c;
        x_blk_off = 0;
    } else {
        const short k0_chunk = 2 * a_c;
        il        = k0_chunk % nl;
        x_blk_off = k0_chunk / nl;
    }

    device const block_q * x = (device const block_q *) (src0 + args.nb01 * (uint64_t) (r0 + lr0) + offset0) + x_blk_off;

    const int iy = (B_TPC == 8 ? 8 : 16) * (int) b_c;
    device const T1 * y = (device const T1 *) (src1
        + args.nb12 * (uint64_t) i12
        + args.nb11 * (uint64_t) i11
        + args.nb10 * (uint64_t) iy);

    const short lane   = (short) (tiitg & 63);
    const short lr     = lane & 7;
    const short lc     = lane >> 3;
    const short wave_r = (short) (32 * (sgitg & 1));

    threadgroup const uint4 * lsma4 = sa4 + (wave_r + lr) * stride_u4;
    threadgroup const uint4 * lsmb4 = sb4 + lc * stride_u4;

    float acc[NLR][NCC];
    FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
        FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
            acc[rr][cc] = 0.0f;
        }
    }

    if (FC_mul_mm_c7_lut && c7_uses_iq4nl_lut<block_q>()) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += BK) {
        uint4 b0, b1;
        if (b_preload) {
            if (B_TPC == 8) {
                b0 = c7_fetch_b8<S1>(y);
            } else {
                c7_fetch_b16<S1>(y, b0, b1);
            }
        }

        if (is_same<block_q, half4x4>::value) {
            device const uint4 * x4 = (device const uint4 *) x;
            const uint4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
            if (loop_k > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const int c0 = 4 * a_c;
            const int sw = use_xor ? (a_row & 7) : 0;
            sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
            sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
            sa4[a_row * stride_u4 + ((c0 + 2) ^ sw)] = a2;
            sa4[a_row * stride_u4 + ((c0 + 3) ^ sw)] = a3;
        } else if (is_same<block_q, bf16e4x4>::value) {
            device const uint4 * x4 = (device const uint4 *) x;
            const uint4 a0 = c7_bf16_u4_to_h8(x4[0]);
            const uint4 a1 = c7_bf16_u4_to_h8(x4[1]);
            const uint4 a2 = c7_bf16_u4_to_h8(x4[2]);
            const uint4 a3 = c7_bf16_u4_to_h8(x4[3]);
            if (loop_k > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const int c0 = 4 * a_c;
            const int sw = use_xor ? (a_row & 7) : 0;
            sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
            sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
            sa4[a_row * stride_u4 + ((c0 + 2) ^ sw)] = a2;
            sa4[a_row * stride_u4 + ((c0 + 3) ^ sw)] = a3;
        } else if (is_same<block_q, float4x4>::value) {
            device const float4 * xf = (device const float4 *) x;
            const uint4 a0 = c7_f32_f8_to_h8(xf + 0);
            const uint4 a1 = c7_f32_f8_to_h8(xf + 2);
            const uint4 a2 = c7_f32_f8_to_h8(xf + 4);
            const uint4 a3 = c7_f32_f8_to_h8(xf + 6);
            if (loop_k > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const int c0 = 4 * a_c;
            const int sw = use_xor ? (a_row & 7) : 0;
            sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
            sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
            sa4[a_row * stride_u4 + ((c0 + 2) ^ sw)] = a2;
            sa4[a_row * stride_u4 + ((c0 + 3) ^ sw)] = a3;
        } else {
            S0_4x4 ta0, ta1;
            if (has_c7_dequant_pair<block_q>() && (!c7_uses_iq4nl_lut<block_q>() || FC_mul_mm_c7_lut)) {
                dequantize_c7_pair(x, il, lut_h2, ta0, ta1);
            } else if (nl == 1) {
                dequantize_func(x + 0, 0, ta0);
                dequantize_func(x + 1, 0, ta1);
            } else if (has_dequantize_words<block_q>()) {
                dequantize_words(x, il, ta0);
                dequantize_words(x, il + (c7_pair_is_kquant<block_q>() ? 2 : 1), ta1);
            } else {
                dequantize_func(x, il, ta0);
                dequantize_func(x, il + (c7_pair_is_kquant<block_q>() ? 2 : 1), ta1);
            }

            if (loop_k > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (c7_pair_is_kquant<block_q>()) {
                c7_store_u4_16<S0>(sa4, a_row, a_c,     stride_u4, use_xor, ta0);
                c7_store_u4_16<S0>(sa4, a_row, a_c + 2, stride_u4, use_xor, ta1);
            } else {
                c7_store_u4_16<S0>(sa4, a_row, 2 * a_c,     stride_u4, use_xor, ta0);
                c7_store_u4_16<S0>(sa4, a_row, 2 * a_c + 1, stride_u4, use_xor, ta1);
            }
        }

        if (!b_preload) {
            if (B_TPC == 8) {
                b0 = c7_fetch_b8<S1>(y);
            } else {
                c7_fetch_b16<S1>(y, b0, b1);
            }
        }

        if (B_TPC == 8) {
            const int sw = use_xor ? (b_col & 7) : 0;
            sb4[b_col * stride_u4 + (b_c ^ sw)] = b0;
        } else {
            c7_store_b16_u4(sb4, b_col, b_c, stride_u4, use_xor, b0, b1);
        }

        if (nl <= 4) {
            x += 4 / nl;
        } else {
            il = (il + 4) & (nl - 1);
            x += (il < 4) ? 1 : 0;
        }
        y += BK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (FC_mul_mm_acc_f32) {
            c7_mma_f32_bk64<S0, S1, NLR, NCC>(lsma4, lsmb4, stride_u4, use_xor, lr, lc, acc);
        } else if (FC_mul_mm_adaptive && NCC == 2 && nr1 <= 8) {
            const short n_sub = (FC_mul_mm_c7_f64 && !is_same<block_q, block_nvfp4>::value) ? 1 : 2;
            for (short sub = 0; sub < n_sub; ++sub) {
                vec<S0, 2> pacc0[NLR];
                FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
                    pacc0[rr] = vec<S0, 2>(0);
                }
                const short c_lo  = sub * 4;
                const short c_cnt = n_sub == 1 ? 8 : 4;
                #pragma clang loop unroll(disable)
                for (short i = 0; i < c_cnt; ++i) {
                    const short c    = c_lo + i;
                    const uint4 bv0  = lsmb4[use_xor ? (c ^ lc) : c];
                    const short sw_a = use_xor ? (c ^ lr) : c;
                    const vec<S0, 2> b0v = as_type<vec<S0, 2>>(bv0.x);
                    const vec<S0, 2> b1v = as_type<vec<S0, 2>>(bv0.y);
                    const vec<S0, 2> b2v = as_type<vec<S0, 2>>(bv0.z);
                    const vec<S0, 2> b3v = as_type<vec<S0, 2>>(bv0.w);
                    FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
                        const uint4 av = lsma4[rr * (8 * stride_u4) + sw_a];
                        pacc0[rr] = fma(as_type<vec<S0, 2>>(av.x), b0v, pacc0[rr]);
                        pacc0[rr] = fma(as_type<vec<S0, 2>>(av.y), b1v, pacc0[rr]);
                        pacc0[rr] = fma(as_type<vec<S0, 2>>(av.z), b2v, pacc0[rr]);
                        pacc0[rr] = fma(as_type<vec<S0, 2>>(av.w), b3v, pacc0[rr]);
                    }
                }
                FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
                    acc[rr][0] += (float) pacc0[rr][0] + (float) pacc0[rr][1];
                }
            }
        } else if (FC_mul_mm_adaptive && NCC == 4 && nr1 <= 16) {
            const short n_sub = (FC_mul_mm_c7_f64 && !is_same<block_q, block_nvfp4>::value) ? 1 : 2;
            for (short sub = 0; sub < n_sub; ++sub) {
                vec<S0, 2> pacc2[NLR][2];
                FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
                    pacc2[rr][0] = vec<S0, 2>(0);
                    pacc2[rr][1] = vec<S0, 2>(0);
                }
                const short c_lo  = sub * 4;
                const short c_cnt = n_sub == 1 ? 8 : 4;
                #pragma clang loop unroll(disable)
                for (short i = 0; i < c_cnt; ++i) {
                    const short c    = c_lo + i;
                    const short sw_b = use_xor ? (c ^ lc) : c;
                    const short sw_a = use_xor ? (c ^ lr) : c;
                    const uint4 bv0  = lsmb4[0 * (8 * stride_u4) + sw_b];
                    const uint4 bv1  = lsmb4[1 * (8 * stride_u4) + sw_b];
                    FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
                        const uint4 av = lsma4[rr * (8 * stride_u4) + sw_a];
                        pacc2[rr][0] = fma(as_type<vec<S0, 2>>(av.x), as_type<vec<S0, 2>>(bv0.x), pacc2[rr][0]);
                        pacc2[rr][1] = fma(as_type<vec<S0, 2>>(av.x), as_type<vec<S0, 2>>(bv1.x), pacc2[rr][1]);
                        pacc2[rr][0] = fma(as_type<vec<S0, 2>>(av.y), as_type<vec<S0, 2>>(bv0.y), pacc2[rr][0]);
                        pacc2[rr][1] = fma(as_type<vec<S0, 2>>(av.y), as_type<vec<S0, 2>>(bv1.y), pacc2[rr][1]);
                        pacc2[rr][0] = fma(as_type<vec<S0, 2>>(av.z), as_type<vec<S0, 2>>(bv0.z), pacc2[rr][0]);
                        pacc2[rr][1] = fma(as_type<vec<S0, 2>>(av.z), as_type<vec<S0, 2>>(bv1.z), pacc2[rr][1]);
                        pacc2[rr][0] = fma(as_type<vec<S0, 2>>(av.w), as_type<vec<S0, 2>>(bv0.w), pacc2[rr][0]);
                        pacc2[rr][1] = fma(as_type<vec<S0, 2>>(av.w), as_type<vec<S0, 2>>(bv1.w), pacc2[rr][1]);
                    }
                }
                FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
                    acc[rr][0] += (float) pacc2[rr][0][0] + (float) pacc2[rr][0][1];
                    acc[rr][1] += (float) pacc2[rr][1][0] + (float) pacc2[rr][1][1];
                }
            }
        } else if (FC_mul_mm_c7_f64 && !is_same<block_q, block_nvfp4>::value) {
            c7_mma_half_u4<S0, NLR, NCC>(lsma4, lsmb4, 0, 8, stride_u4, use_xor, lr, lc, acc);
        } else {
            c7_mma_half_u4<S0, NLR, NCC>(lsma4, lsmb4, 0, 4, stride_u4, use_xor, lr, lc, acc);
            c7_mma_half_u4<S0, NLR, NCC>(lsma4, lsmb4, 4, 4, stride_u4, use_xor, lr, lc, acc);
        }
    }

    // Reuse shmem for coalesced scatter store (16 cols = 4 KiB, 32 cols = 8 KiB)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float * temp_str = ((threadgroup float *) shmem) + 32 * (sgitg & 1);

    FOR_UNROLL (short rr = 0; rr < NLR; ++rr) {
        FOR_UNROLL (short cc = 0; cc < NCC; ++cc) {
            temp_str[(8 * rr + lr) + (lc + 8 * cc) * NR0] = is_same<block_q, block_nvfp4>::value ? acc[rr][cc] * 64.0f : acc[rr][cc];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = (short) sgitg; j < NR1 && j < nr1; j += 2) {
        const int id_out = ids_i32[id_base + j];
        const int ide    = id_out % args.ne20;
        const int idt    = id_out / args.ne20;

        device float  * D  = (device float  *) dst + r0 + (int64_t) ide * args.ne0 + (int64_t) idt * args.ne1 * args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j * NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = lane;
        for (; i < nr0 / 4; i += 64) {
            *(D4 + i) = *(C4 + i);
        }
        i = (4 * (nr0 / 4)) + lane;
        for (; i < nr0; i += 64) {
            *(D + i) = *(C + i);
        }
    }
}

typedef decltype(kernel_mul_mm_id_w64_bk64<half, half4x4, half, half4x4, 1, dequantize_f16, float, 4, 4>) mul_mm_id_w64_bk64_t;
typedef decltype(kernel_mul_mm_id_w64_bk64<half, half4x4, half, half4x4, 1, dequantize_f16, half,  4, 4>) mul_mm_id_w64_bk64_f16_t;

// Full wave64 C7 BK=64 coverage across all 29 F32-src1 types and 16 common F16-src1 types
#define INST_MM_BK64_F32(tname, bq, nl, dq) \
    template [[host_name("kernel_mul_mm_" #tname "_f32_bk64_w64")]]     kernel mul_mm_w64_bk64_t    kernel_mul_mm_w64_bk64<half, half4x4, half, bq, nl, dq, float,  64, 64, 4, 4, 4>; \
    template [[host_name("kernel_mul_mm_" #tname "_f32_bk64n_w64")]]    kernel mul_mm_w64_bk64_t    kernel_mul_mm_w64_bk64<half, half4x4, half, bq, nl, dq, float,  64, 32, 4, 4, 2>; \
    template [[host_name("kernel_mul_mm_" #tname "_f32_bk64m_w64")]]    kernel mul_mm_w64_bk64_t    kernel_mul_mm_w64_bk64<half, half4x4, half, bq, nl, dq, float, 128, 64, 8, 4, 4>; \
    template [[host_name("kernel_mul_mm_id_" #tname "_f32_bk64_w64")]]  kernel mul_mm_id_w64_bk64_t kernel_mul_mm_id_w64_bk64<half, half4x4, half, bq, nl, dq, float, 4, 4>; \
    template [[host_name("kernel_mul_mm_id_" #tname "_f32_bk64n_w64")]] kernel mul_mm_id_w64_bk64_t kernel_mul_mm_id_w64_bk64<half, half4x4, half, bq, nl, dq, float, 4, 2>;

#define INST_MM_BK64_F16(tname, bq, nl, dq) \
    template [[host_name("kernel_mul_mm_" #tname "_f16_bk64_w64")]]     kernel mul_mm_w64_bk64_f16_t    kernel_mul_mm_w64_bk64<half, half4x4, half, bq, nl, dq, half,  64, 64, 4, 4, 4>; \
    template [[host_name("kernel_mul_mm_" #tname "_f16_bk64n_w64")]]    kernel mul_mm_w64_bk64_f16_t    kernel_mul_mm_w64_bk64<half, half4x4, half, bq, nl, dq, half,  64, 32, 4, 4, 2>; \
    template [[host_name("kernel_mul_mm_" #tname "_f16_bk64m_w64")]]    kernel mul_mm_w64_bk64_f16_t    kernel_mul_mm_w64_bk64<half, half4x4, half, bq, nl, dq, half, 128, 64, 8, 4, 4>; \
    template [[host_name("kernel_mul_mm_id_" #tname "_f16_bk64_w64")]]  kernel mul_mm_id_w64_bk64_f16_t kernel_mul_mm_id_w64_bk64<half, half4x4, half, bq, nl, dq, half, 4, 4>; \
    template [[host_name("kernel_mul_mm_id_" #tname "_f16_bk64n_w64")]] kernel mul_mm_id_w64_bk64_f16_t kernel_mul_mm_id_w64_bk64<half, half4x4, half, bq, nl, dq, half, 4, 2>;

INST_MM_BK64_F32(f32,     float4x4,      1,     dequantize_f32)
INST_MM_BK64_F32(f16,     half4x4,       1,     dequantize_f16)
INST_MM_BK64_F32(bf16e,   bf16e4x4,      1,     dequantize_bf16e)
INST_MM_BK64_F32(q1_0,    block_q1_0,    8,     dequantize_q1_0)
INST_MM_BK64_F32(q2_0,    block_q2_0,    4,     dequantize_q2_0)
INST_MM_BK64_F32(pq2_0,   block_pq2_0,   8,     dequantize_pq2_0)
INST_MM_BK64_F32(ptq1_0,  block_ptq1_0,  8,     dequantize_ptq1_0)
INST_MM_BK64_F32(q4_0,    block_q4_0,    2,     dequantize_q4_0)
INST_MM_BK64_F32(q4_1,    block_q4_1,    2,     dequantize_q4_1)
INST_MM_BK64_F32(q5_0,    block_q5_0,    2,     dequantize_q5_0)
INST_MM_BK64_F32(q5_1,    block_q5_1,    2,     dequantize_q5_1)
INST_MM_BK64_F32(q8_0,    block_q8_0,    2,     dequantize_q8_0)
INST_MM_BK64_F32(mxfp4,   block_mxfp4,   2,     dequantize_mxfp4)
INST_MM_BK64_F32(nvfp4,   block_nvfp4,   4,     dequantize_nvfp4_s6)
INST_MM_BK64_F32(q2_K,    block_q2_K,    QK_NL, dequantize_q2_K)
INST_MM_BK64_F32(q3_K,    block_q3_K,    QK_NL, dequantize_q3_K)
INST_MM_BK64_F32(q4_K,    block_q4_K,    QK_NL, dequantize_q4_K)
INST_MM_BK64_F32(q5_K,    block_q5_K,    QK_NL, dequantize_q5_K)
INST_MM_BK64_F32(q6_K,    block_q6_K,    QK_NL, dequantize_q6_K)
INST_MM_BK64_F32(iq2_xxs, block_iq2_xxs, QK_NL, dequantize_iq2_xxs)
INST_MM_BK64_F32(iq2_xs,  block_iq2_xs,  QK_NL, dequantize_iq2_xs)
INST_MM_BK64_F32(iq3_xxs, block_iq3_xxs, QK_NL, dequantize_iq3_xxs)
INST_MM_BK64_F32(iq3_s,   block_iq3_s,   QK_NL, dequantize_iq3_s)
INST_MM_BK64_F32(iq2_s,   block_iq2_s,   QK_NL, dequantize_iq2_s)
INST_MM_BK64_F32(iq1_s,   block_iq1_s,   QK_NL, dequantize_iq1_s)
INST_MM_BK64_F32(iq1_m,   block_iq1_m,   QK_NL, dequantize_iq1_m)
INST_MM_BK64_F32(iq4_nl,  block_iq4_nl,  2,     dequantize_iq4_nl)
INST_MM_BK64_F32(iq4_xs,  block_iq4_xs,  QK_NL, dequantize_iq4_xs)
INST_MM_BK64_F32(tq2_0,   block_tq2_0,   QK_NL, dequantize_tq2_0)

INST_MM_BK64_F16(f32,     float4x4,      1,     dequantize_f32)
INST_MM_BK64_F16(f16,     half4x4,       1,     dequantize_f16)
INST_MM_BK64_F16(q4_0,    block_q4_0,    2,     dequantize_q4_0)
INST_MM_BK64_F16(q4_1,    block_q4_1,    2,     dequantize_q4_1)
INST_MM_BK64_F16(q5_0,    block_q5_0,    2,     dequantize_q5_0)
INST_MM_BK64_F16(q5_1,    block_q5_1,    2,     dequantize_q5_1)
INST_MM_BK64_F16(q8_0,    block_q8_0,    2,     dequantize_q8_0)
INST_MM_BK64_F16(mxfp4,   block_mxfp4,   2,     dequantize_mxfp4)
INST_MM_BK64_F16(nvfp4,   block_nvfp4,   4,     dequantize_nvfp4_s6)
INST_MM_BK64_F16(q2_K,    block_q2_K,    QK_NL, dequantize_q2_K)
INST_MM_BK64_F16(q3_K,    block_q3_K,    QK_NL, dequantize_q3_K)
INST_MM_BK64_F16(q4_K,    block_q4_K,    QK_NL, dequantize_q4_K)
INST_MM_BK64_F16(q5_K,    block_q5_K,    QK_NL, dequantize_q5_K)
INST_MM_BK64_F16(q6_K,    block_q6_K,    QK_NL, dequantize_q6_K)
INST_MM_BK64_F16(iq4_nl,  block_iq4_nl,  2,     dequantize_iq4_nl)
INST_MM_BK64_F16(iq4_xs,  block_iq4_xs,  QK_NL, dequantize_iq4_xs)

#undef INST_MM_BK64_F32
#undef INST_MM_BK64_F16
