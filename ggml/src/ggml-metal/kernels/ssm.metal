#include "common.h"

constant bool FC_ssm_conv_silu [[function_constant(FC_SSM_CONV + 1)]];
constant int  FC_ssm_conv_nc    [[function_constant(FC_SSM_CONV + 2)]];
constant bool FC_ssm_conv_bias [[function_constant(FC_SSM_CONV + 3)]];

// ref: ggml.c:ggml_compute_forward_ssm_conv_f32
kernel void kernel_ssm_conv_f32_f32(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = tgpig.x;
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    const int64_t nc  = FC_ssm_conv_nc;
  //const int64_t ncs = args.ne00;
  //const int64_t nr  = args.ne01;
  //const int64_t n_t = args.ne1;
  //const int64_t n_s = args.ne2;

    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);
    device       float * x = (device       float *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = 0.0f;

    FOR_UNROLL (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

kernel void kernel_ssm_conv_f32_f32_4(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = tgpig.x;
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    const int64_t nc  = FC_ssm_conv_nc;
  //const int64_t ncs = args.ne00;
  //const int64_t nr  = args.ne01;
  //const int64_t n_t = args.ne1;
  //const int64_t n_s = args.ne2;

    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);
    device       float  * x = (device       float  *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = 0.0f;

    FOR_UNROLL (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

constant short FC_ssm_conv_bs   [[function_constant(FC_SSM_CONV + 0)]];

// Batched version: each threadgroup processes multiple tokens for better efficiency
// Thread layout: each thread handles one token, threadgroup covers BATCH_SIZE tokens
kernel void kernel_ssm_conv_f32_f32_decode(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    if (ir >= args.ne01) {
        return;
    }
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    const int64_t nc = args.ne10;

    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);
    device       float * x = (device       float *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = 0.0f;

    for (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    x[0] = sumf;
}

kernel void kernel_ssm_conv_f32_f32_decode_4(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    if (ir >= args.ne01) {
        return;
    }
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    const int64_t nc = args.ne10;

    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);
    device       float  * x = (device       float  *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = 0.0f;

    for (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    x[0] = sumf;
}

kernel void kernel_ssm_conv_f32_f32_res(
        constant ggml_metal_kargs_ssm_conv_res & args,
        device const void * src0,
        device const void * src1,
        device const void * res1,
        device const void * res2,
        device       void * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    if (ir >= args.ne01) {
        return;
    }
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;
    const int64_t nc = args.ne10;

    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);

    float sumf = 0.0f;
    for (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    const uint64_t off = (uint64_t) ((i3 * args.ne1 + i2) * args.ne0 + ir) * sizeof(float);
    float out = (sumf + *(device const float *) ((device const char *) res1 + off)) * args.scale;
    if (args.has_res2) {
        out += *(device const float *) ((device const char *) res2 + off);
    }
    *(device float *) ((device char *) dst + off) = out;
}

kernel void kernel_ssm_conv_f32_f32_res_4(
        constant ggml_metal_kargs_ssm_conv_res & args,
        device const void * src0,
        device const void * src1,
        device const void * res1,
        device const void * res2,
        device       void * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    if (ir >= args.ne01) {
        return;
    }
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;
    const int64_t nc = args.ne10;

    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);

    float sumf = 0.0f;
    for (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    const uint64_t off = (uint64_t) ((i3 * args.ne1 + i2) * args.ne0 + ir) * sizeof(float);
    float out = (sumf + *(device const float *) ((device const char *) res1 + off)) * args.scale;
    if (args.has_res2) {
        out += *(device const float *) ((device const char *) res2 + off);
    }
    *(device float *) ((device char *) dst + off) = out;
}

// fused short-conv for small T (1..8): reads past+cur, stores state (single or rollback slots), applies conv + residual + scale [+ residual2]
kernel void kernel_convolve_decode_f32(
        constant ggml_metal_kargs_conv_decode & args,
        device const void * past,
        device const void * cur,
        device const void * weight,
        device const void * res1,
        device const void * res2,
        device       void * cell,
        device       void * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    if (ir >= args.ne01) {
        return;
    }
    const int64_t i3    = tgpig.z;
    const int64_t nc    = args.nc;
    const int32_t n_tok = args.n_tok;

    device const float * p       = (device const float *) ((device const char *) past   + (uint64_t) i3 * args.past_nb2 + (uint64_t) ir * args.past_nb1);
    device const char  * c       = (device const char  *) cur  + (uint64_t) i3 * args.cur_nb2 + (uint64_t) ir * args.cur_nb1;
    device const float * w       = (device const float *) ((device const char *) weight + (uint64_t) ir * args.w_nb1);
    device       char  * st_base = (device       char  *) cell + (uint64_t) i3 * args.cell_nb_seq + (uint64_t) ir * args.cell_nb_ch;

    if (nc == 4) {
        // register sliding window avoids private-memory spills on gfx906
        float s0 = p[0];
        float s1 = p[1];
        float s2 = p[2];
        const float w0 = w[0];
        const float w1 = w[1];
        const float w2 = w[2];
        const float w3 = w[3];

        for (int32_t t = 0; t < n_tok; ++t) {
            const float s3 = *(device const float *) (c + (uint64_t) t * args.cur_nb0);
            const float sumf = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;

            const uint64_t off = (uint64_t) ((i3 * n_tok + t) * args.ne01 + ir) * sizeof(float);
            float out = (sumf + *(device const float *) ((device const char *) res1 + off)) * args.scale;
            if (args.has_res2) {
                out += *(device const float *) ((device const char *) res2 + off);
            }
            *(device float *) ((device char *) dst + off) = out;

            s0 = s1;
            s1 = s2;
            s2 = s3;

            const int32_t sl = n_tok - 1 - t;
            if (sl < args.n_slots) {
                device float * st = (device float *) (st_base + (uint64_t) sl * args.cell_nb_slot);
                st[0] = s0;
                st[1] = s1;
                st[2] = s2;
            }
        }
        return;
    }

    float sv[24];
    for (int64_t k = 0; k < nc - 1; ++k) {
        sv[k] = p[k];
    }
    for (int32_t t = 0; t < n_tok; ++t) {
        sv[nc - 1 + t] = *(device const float *) (c + (uint64_t) t * args.cur_nb0);
    }

    // write shifted history after reading past, so in-place past == cell stays race-free
    for (int32_t sl = 0; sl < args.n_slots; ++sl) {
        device float * st = (device float *) (st_base + (uint64_t) sl * args.cell_nb_slot);
        for (int64_t k = 0; k < nc - 1; ++k) {
            st[k] = sv[n_tok - sl + k];
        }
    }

    float cw[16];
    for (int64_t k = 0; k < nc; ++k) {
        cw[k] = w[k];
    }

    for (int32_t t = 0; t < n_tok; ++t) {
        float sumf = 0.0f;
        for (int64_t k = 0; k < nc; ++k) {
            sumf += sv[t + k] * cw[k];
        }

        const uint64_t off = (uint64_t) ((i3 * n_tok + t) * args.ne01 + ir) * sizeof(float);
        float out = (sumf + *(device const float *) ((device const char *) res1 + off)) * args.scale;
        if (args.has_res2) {
            out += *(device const float *) ((device const char *) res2 + off);
        }
        *(device float *) ((device char *) dst + off) = out;
    }
}

// fused decode/verify short-conv + optional bias + silu for small T (1..16):
// reads past (or cache via rows) + cur, writes shifted state (single or rollback slots), outputs silu(conv [+ bias])
kernel void kernel_convolve_silu_decode_f32(
        constant ggml_metal_kargs_conv_silu_decode & args,
        device const void * past,
        device const void * cur,
        device const void * weight,
        device const void * bias,
        device const void * rows,
        device       void * cell,
        device       void * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    if (ir >= args.ne01) {
        return;
    }
    const int64_t i3    = tgpig.z;
    const int64_t nc    = args.nc;
    const int32_t n_tok = args.n_tok;

    const int64_t p_row = args.has_rows ? (int64_t) ((device const int32_t *) rows)[i3] : i3;
    device const float * p       = (device const float *) ((device const char *) past   + (uint64_t) p_row * args.past_nb2 + (uint64_t) ir * args.past_nb1);
    device const char  * c       = (device const char  *) cur + (uint64_t) i3 * args.cur_nb2 + (uint64_t) ir * args.cur_nb1;
    device const float * w       = (device const float *) ((device const char *) weight + (uint64_t) ir * args.w_nb1);
    const        float   b       = args.has_bias ? ((device const float *) bias)[ir] : 0.0f;
    device       char  * st_base = (device       char  *) cell + (uint64_t) i3 * args.cell_nb_seq + (uint64_t) ir * args.cell_nb_ch;

    if (nc == 4) {
        // register sliding window avoids private-memory spills on gfx906 and completes all past reads before writing cell
        float s0 = p[0];
        float s1 = p[1];
        float s2 = p[2];
        const float w0 = w[0];
        const float w1 = w[1];
        const float w2 = w[2];
        const float w3 = w[3];

        for (int32_t t = 0; t < n_tok; ++t) {
            const float s3 = *(device const float *) (c + (uint64_t) t * args.cur_nb0);
            const float sumf = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3 + b;

            const uint64_t off = (uint64_t) ((i3 * n_tok + t) * args.ne01 + ir) * sizeof(float);
            *(device float *) ((device char *) dst + off) = sumf / (1.0f + exp(-sumf));

            s0 = s1;
            s1 = s2;
            s2 = s3;

            const int32_t sl = n_tok - 1 - t;
            if (sl < args.n_slots) {
                device float * st = (device float *) (st_base + (uint64_t) sl * args.cell_nb_slot);
                st[0] = s0;
                st[1] = s1;
                st[2] = s2;
            }
        }
        return;
    }

    float sv[24];
    for (int64_t k = 0; k < nc - 1; ++k) {
        sv[k] = p[k];
    }
    for (int32_t t = 0; t < n_tok; ++t) {
        sv[nc - 1 + t] = *(device const float *) (c + (uint64_t) t * args.cur_nb0);
    }

    // write shifted history after reading past, so in-place past == cell stays race-free
    for (int32_t sl = 0; sl < args.n_slots; ++sl) {
        device float * st = (device float *) (st_base + (uint64_t) sl * args.cell_nb_slot);
        for (int64_t k = 0; k < nc - 1; ++k) {
            st[k] = sv[n_tok - sl + k];
        }
    }

    float cw[16];
    for (int64_t k = 0; k < nc; ++k) {
        cw[k] = w[k];
    }

    for (int32_t t = 0; t < n_tok; ++t) {
        float sumf = b;
        for (int64_t k = 0; k < nc; ++k) {
            sumf += sv[t + k] * cw[k];
        }
        const uint64_t off = (uint64_t) ((i3 * n_tok + t) * args.ne01 + ir) * sizeof(float);
        *(device float *) ((device char *) dst + off) = sumf / (1.0f + exp(-sumf));
    }
}

// fused replay short-conv + state update + silu for small T (1..16):
// gathers n_conv columns from channel-major history using win_cols, appends x, writes tail back to hist_dst,
// and computes silu(ssm_conv) directly in registers with coalesced channel-major reads and writes.
kernel void kernel_convolve_silu_replay_f32(
        constant ggml_metal_kargs_conv_silu_replay & args,
        device const void * hist,
        device const void * win_cols,
        device const void * x,
        device const void * weight,
        device       void * hist_dst,
        device       void * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ic = (int64_t) tgpig.x * ntg.x + tpitg.x;
    if (ic >= args.channels) {
        return;
    }
    const int64_t ib     = tgpig.z;
    const int32_t n_conv = args.n_conv;
    const int32_t n_tok  = args.n_tok;
    const int32_t n_dst  = args.n_dst;
    const int32_t nc     = n_conv + 1;

    device const char    * h_base = (device const char    *) hist     + (uint64_t) ib * args.hist_nb2;
    device const int32_t * cols   = (device const int32_t *) ((device const char *) win_cols + (uint64_t) ib * args.cols_nb1);
    device const char    * x_base = (device const char    *) x        + (uint64_t) ib * args.x_nb2;

    float sv[24];
    for (int32_t k = 0; k < n_conv; ++k) {
        const int32_t col = cols[k];
        sv[k] = (col >= 0 && col < args.n_hist)
            ? ((device const float *) (h_base + (uint64_t) col * args.hist_nb1))[ic]
            : 0.0f;
    }
    for (int32_t t = 0; t < n_tok; ++t) {
        sv[n_conv + t] = ((device const float *) (x_base + (uint64_t) t * args.x_nb1))[ic];
    }

    // write updated history after all hist reads finish, so in-place hist_dst == hist is race-free
    device char * dh_base = (device char *) hist_dst + (uint64_t) ib * args.dst_h_nb2;
    const int32_t off_dst = n_conv + n_tok - n_dst;
    for (int32_t j = 0; j < n_dst; ++j) {
        ((device float *) (dh_base + (uint64_t) j * args.dst_h_nb1))[ic] = sv[off_dst + j];
    }

    device const float * w = (device const float *) ((device const char *) weight + (uint64_t) ic * args.w_nb1);
    float cw[16];
    for (int32_t k = 0; k < nc; ++k) {
        cw[k] = w[k];
    }

    for (int32_t t = 0; t < n_tok; ++t) {
        float sumf = 0.0f;
        for (int32_t k = 0; k < nc; ++k) {
            sumf += sv[t + k] * cw[k];
        }
        const uint64_t off = (uint64_t) ((ib * n_tok + t) * args.channels + ic) * sizeof(float);
        *(device float *) ((device char *) dst + off) = sumf / (1.0f + exp(-sumf));
    }
}

// fused dynamic-tap short-conv for small T (1..8, nc == 4): static conv + per-head dynamic taps + residual + scale
kernel void kernel_convolve_dyn_decode_f32(
        constant ggml_metal_kargs_conv_dyn_decode & args,
        device const void * past,
        device const void * cur,
        device const void * weight,
        device const void * dyn,
        device const void * res1,
        device       void * cell,
        device       void * dst,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    if (ir >= args.ne01) {
        return;
    }
    const int64_t i3    = tgpig.z;
    const int32_t n_tok = args.n_tok;
    const int64_t ih    = ir / args.head_dim;

    device const float * p       = (device const float *) ((device const char *) past   + (uint64_t) i3 * args.past_nb2 + (uint64_t) ir * args.past_nb1);
    device const char  * c       = (device const char  *) cur  + (uint64_t) i3 * args.cur_nb2 + (uint64_t) ir * args.cur_nb1;
    device const float * w       = (device const float *) ((device const char *) weight + (uint64_t) ir * args.w_nb1);
    device const char  * d_base  = (device const char  *) dyn  + (uint64_t) ih * args.dyn_nb1;
    device       char  * st_base = (device       char  *) cell + (uint64_t) i3 * args.cell_nb_seq + (uint64_t) ir * args.cell_nb_ch;

    float s0 = p[0];
    float s1 = p[1];
    float s2 = p[2];
    const float w0 = w[0];
    const float w1 = w[1];
    const float w2 = w[2];
    const float w3 = w[3];

    for (int32_t t = 0; t < n_tok; ++t) {
        const float s3 = *(device const float *) (c + (uint64_t) t * args.cur_nb0);
        device const float * d = (device const float *) (d_base + (uint64_t) (i3 * n_tok + t) * args.dyn_nb2);

        // dynamic tap lag k weights window element (3 - k)
        float sumf = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
        sumf += s3 * d[0];
        sumf += s2 * d[1];
        sumf += s1 * d[2];
        sumf += s0 * d[3];

        const uint64_t off = (uint64_t) ((i3 * n_tok + t) * args.ne01 + ir) * sizeof(float);
        const float r1 = *(device const float *) ((device const char *) res1 + off);
        *(device float *) ((device char *) dst + off) = (r1 + sumf) * args.scale;

        s0 = s1;
        s1 = s2;
        s2 = s3;

        const int32_t sl = n_tok - 1 - t;
        if (sl < args.n_slots) {
            device float * st = (device float *) (st_base + (uint64_t) sl * args.cell_nb_slot);
            st[0] = s0;
            st[1] = s1;
            st[2] = s2;
        }
    }
}

// Fused decode variants: apply SiLU to the conv output in-register, so the
// graph's following silu op is dropped (no extra dispatch, no intermediate).
kernel void kernel_ssm_conv_f32_f32_decode_silu(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        device const  void * bias,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    if (ir >= args.ne01) {
        return;
    }
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    const int64_t nc = args.ne10;

    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);
    device       float * x = (device       float *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = FC_ssm_conv_bias ? ((device const float *) bias)[ir] : 0.0f;

    for (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    x[0] = sumf / (1.0f + exp(-sumf));
}

kernel void kernel_ssm_conv_f32_f32_decode_silu_4(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        device const  void * bias,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int64_t ir = (int64_t) tgpig.x * ntg.x + tpitg.x;
    if (ir >= args.ne01) {
        return;
    }
    const int64_t i2 = tgpig.y;
    const int64_t i3 = tgpig.z;

    const int64_t nc = args.ne10;

    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);
    device       float  * x = (device       float  *) ((device       char *) dst  + ir*args.nb0  + i2*args.nb1  + i3*args.nb2);

    float sumf = FC_ssm_conv_bias ? ((device const float *) bias)[ir] : 0.0f;

    for (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    x[0] = sumf / (1.0f + exp(-sumf));
}


// Batched version: each threadgroup processes multiple tokens for better efficiency
// Thread layout: each thread handles one token, threadgroup covers BATCH_SIZE tokens

kernel void kernel_ssm_conv_f32_f32_batched(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        device const  void * bias,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    // tgpig.x = row index (ir)
    // tgpig.y = batch of tokens (i2_base / BATCH_SIZE)
    // tgpig.z = sequence index (i3)
    // tpitg.x = thread within batch (0..BATCH_SIZE-1)
    const short BATCH_SIZE = FC_ssm_conv_bs;

    const int64_t ir      = tgpig.x;
    const int64_t i2_base = tgpig.y * BATCH_SIZE;
    const int64_t i3      = tgpig.z;
    const int64_t i2_off  = tpitg.x;
    const int64_t i2      = i2_base + i2_off;

    const int64_t nc  = FC_ssm_conv_nc;  // conv kernel size (typically 4)
    const int64_t n_t = args.ne1;   // number of tokens

    // Bounds check for partial batches at the end
    if (i2 >= n_t) {
        return;
    }

    // Load conv weights (shared across all tokens for this row)
    device const float * c = (device const float *) ((device const char *) src1 + ir*args.nb11);

    // Load source for this specific token
    device const float * s = (device const float *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);

    // Output location for this token
    device float * x = (device float *) ((device char *) dst + ir*args.nb0 + i2*args.nb1 + i3*args.nb2);

    float sumf = FC_ssm_conv_bias ? ((device const float *) bias)[ir] : 0.0f;
    FOR_UNROLL (int64_t i0 = 0; i0 < nc; ++i0) {
        sumf += s[i0] * c[i0];
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

kernel void kernel_ssm_conv_f32_f32_batched_4(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        device const  void * bias,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    // tgpig.x = row index (ir)
    // tgpig.y = batch of tokens (i2_base / BATCH_SIZE)
    // tgpig.z = sequence index (i3)
    // tpitg.x = thread within batch (0..BATCH_SIZE-1)
    const short BATCH_SIZE = FC_ssm_conv_bs;

    const int64_t ir      = tgpig.x;
    const int64_t i2_base = tgpig.y * BATCH_SIZE;
    const int64_t i3      = tgpig.z;
    const int64_t i2_off  = tpitg.x;
    const int64_t i2      = i2_base + i2_off;

    const int64_t nc  = FC_ssm_conv_nc;  // conv kernel size (typically 4)
    const int64_t n_t = args.ne1;   // number of tokens

    // Bounds check for partial batches at the end
    if (i2 >= n_t) {
        return;
    }

    // Load conv weights (shared across all tokens for this row)
    device const float4 * c = (device const float4 *) ((device const char *) src1 + ir*args.nb11);

    // Load source for this specific token
    device const float4 * s = (device const float4 *) ((device const char *) src0 + ir*args.nb01 + i2*args.nb00 + i3*args.nb02);

    // Output location for this token
    device float * x = (device float *) ((device char *) dst + ir*args.nb0 + i2*args.nb1 + i3*args.nb2);

    float sumf = FC_ssm_conv_bias ? ((device const float *) bias)[ir] : 0.0f;
    FOR_UNROLL (int64_t i0 = 0; i0 < nc/4; ++i0) {
        sumf += dot(s[i0], c[i0]);
    }

    x[0] = FC_ssm_conv_silu ? sumf/(1.0f + exp(-sumf)) : sumf;
}

// ref: ggml.c:ggml_compute_forward_ssm_scan_f32, Mamba-2 part
// Optimized version: reduces redundant memory loads by having one thread load shared values
// TAIL == false is the whole-sequence / decode path: token_offset folds away at compile time.
template<bool TAIL>
kernel void kernel_ssm_scan_impl(
        constant ggml_metal_kargs_ssm_scan & args,
        device const void * src0,
        device const void * src1,
        device const void * src2,
        device const void * src3,
        device const void * src4,
        device const void * src5,
        device const void * src6,
        device      float * dst,
        threadgroup float * shared [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  ntpsg[[threads_per_simdgroup]],
        ushort  sgptg[[simdgroups_per_threadgroup]],
        uint3    tgpg[[threadgroups_per_grid]]) {
    const short NW = ntpsg;

    // Shared memory layout:
    // [0..sgptg*NW-1]: partial sums for reduction (existing)
    // [sgptg*NW..sgptg*NW+sgptg-1]: pre-computed x_dt values for each token in batch
    // [sgptg*NW+sgptg..sgptg*NW+2*sgptg-1]: pre-computed dA values for each token in batch
    threadgroup float * shared_sums = shared;
    threadgroup float * shared_x_dt = shared + sgptg * NW;
    threadgroup float * shared_dA   = shared + sgptg * NW + sgptg;

    shared_sums[tpitg.x] = 0.0f;

    const int32_t i0 = tpitg.x;
    const int32_t i1 = tgpig.x;
    const int32_t ir = tgpig.y; // current head
    const int32_t i3 = tgpig.z; // current seq

    const int32_t nc  = args.d_state;
    const int32_t nr  = args.d_inner;
    const int32_t nh  = args.n_head;
    const int32_t ng  = args.n_group;
    const int32_t n_t = args.n_seq_tokens;
    const int32_t n_s = args.n_seqs;
    const int32_t K   = args.K;
    const int32_t n_t_total = TAIL ? args.n_seq_tokens_total : n_t;
    const int32_t t_off     = TAIL ? args.token_offset       : 0;

    const int32_t s_off = args.s_off;

    device const int32_t * ids = (device const int32_t *) src6;

    device       float * s_buff  = (device       float *) ((device       char *) dst  + ir*args.nb02 +      i3*args.nb03 + s_off);
    device const float * s0_buff = t_off != 0 ?
        s_buff :
        (device const float *) ((device const char *) src0 + ir*args.nb02 + ids[i3]*args.nb03);

    const int32_t i = i0 + i1*nc;
    const int32_t g = ir / (nh / ng); // repeat_interleave

    float s0 = s0_buff[i];
    float s  = 0.0f;

    device const float * A = (device const float *) ((device const char *) src3 + ir*args.nb31); // {ne30, nh}

    const float A0 = A[i0%args.ne30];

    device const float * x  = (device const float *)((device const char *) src1 + i1*args.nb10 + ir*args.nb11 + t_off*args.nb12 + i3*args.nb13); // {dim, nh, nt, ns}
    device const float * dt = (device const float *)((device const char *) src2 + ir*args.nb20 + t_off*args.nb21 + i3*args.nb22);                 // {nh, nt, ns}
    device const float * B  = (device const float *)((device const char *) src4 + g*args.nb41 + t_off*args.nb42 + i3*args.nb43);                  // {d_state, ng, nt, ns}
    device const float * C  = (device const float *)((device const char *) src5 + g*args.nb51 + t_off*args.nb52 + i3*args.nb53);                  // {d_state, ng, nt, ns}

    device float * y = dst + (i1 + ir*nr + t_off*nh*nr + i3*(n_t_total*nh*nr)); // {dim, nh, nt, ns}

    for (int i2 = 0; i2 < n_t; i2 += sgptg) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pre-compute x_dt and dA for this batch of tokens
        // Only first sgptg threads do the loads and expensive math
        if (i0 < sgptg && i2 + i0 < n_t) {
            // ns12 and ns21 are element strides (nb12/nb10, nb21/nb20)
            device const float * x_t  = x  + i0 * args.ns12;
            device const float * dt_t = dt + i0 * args.ns21;

            const float dt0  = dt_t[0];
            const float dtsp = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
            shared_x_dt[i0] = x_t[0] * dtsp;
            shared_dA[i0]   = dtsp;  // Store dtsp, compute exp(dtsp * A0) per-thread since A0 varies
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < sgptg && i2 + t < n_t; t++) {
            const float x_dt = shared_x_dt[t];
            const float dA   = exp(shared_dA[t] * A0);

            s = (s0 * dA) + (B[i0] * x_dt);

            const float sumf = simd_sum(s * C[i0]);

            if (tiisg == 0) {
                shared_sums[t*NW + sgitg] = sumf;
            }

            // recurse
            s0 = s;

            const int32_t slot = n_t - 1 - (i2 + t);
            if (slot > 0 && slot < K) {
                device float * s_snapshot = (device float *) ((device char *) s_buff + (int64_t) slot*n_s*args.nb03);
                s_snapshot[i] = s;
            }

            B  += args.ns42;
            C  += args.ns52;
        }

        // Advance pointers for next batch
        x  += sgptg * args.ns12;
        dt += sgptg * args.ns21;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sumf = simd_sum(shared_sums[sgitg*NW + tiisg]);

        if (tiisg == 0 && i2 + sgitg < n_t) {
            y[sgitg*nh*nr] = sumf;
        }

        y += sgptg*nh*nr;
    }

    s_buff[i] = s;
}

typedef decltype(kernel_ssm_scan_impl<false>) kernel_ssm_scan_t;

template [[host_name("kernel_ssm_scan_f32")]]      kernel kernel_ssm_scan_t kernel_ssm_scan_impl<false>;
template [[host_name("kernel_ssm_scan_f32_tail")]] kernel kernel_ssm_scan_t kernel_ssm_scan_impl<true>;

// Chunked SSD SSM scan via Metal simdgroup MMatrix Multiply-Accumulate (simdgroup_float8x8) fast path.
// One threadgroup per (head, sequence) and tokens are processed in chunks.
// C*B^T computed in each chunk one time and reused across the head_dim channel tiles.
kernel void kernel_ssm_scan_ssd_mma_f32(
        constant ggml_metal_kargs_ssm_scan & args,
        device const void * src0,
        device const void * src1,
        device const void * src2,
        device const void * src3,
        device const void * src4,
        device const void * src5,
        device const void * src6,
        device      float * dst,
        threadgroup float * shared [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    constexpr short CS  = OP_SSM_SCAN_SSD_CS;
    constexpr short TC  = 8; // Tile Count of each edge in a simdgroup 8x8 tile
    constexpr short HD  = OP_SSM_SCAN_SSD_HD;
    constexpr short NSG = OP_SSM_SCAN_SSD_NSG;

    // acs/exp(acs)/state-decay vectors, dtX[CS][HD], four private SAM row tiles [8][CS],
    // and two 8x8 scratch tiles per simdgroup. Total: 26.75 KiB.
    threadgroup float * shared_acs         = shared;
    threadgroup float * shared_exp_acs     = shared + CS;
    threadgroup float * shared_state_decay = shared + 2*CS;
    threadgroup float * shared_dtx         = shared + 3*CS;
    threadgroup float * shared_sam         = shared + 3*CS + CS*HD;
    threadgroup float * sam_rows    = shared_sam + sgitg*TC*CS;
    threadgroup float * shared_tile = shared_sam + NSG*TC*CS;
    threadgroup float * tile0       = shared_tile + sgitg*2*TC*TC;
    threadgroup float * tile1       = tile0 + TC*TC;

    const int32_t ir = tgpig.y; // current head
    const int32_t i3 = tgpig.z; // current seq

    const int32_t nc  = args.d_state;
    const int32_t nr  = args.d_inner;
    const int32_t nh  = args.n_head;
    const int32_t ng  = args.n_group;
    const int32_t n_t = args.n_seq_tokens;
    const int32_t n_t_total = args.n_seq_tokens_total;
    const int32_t g   = ir / (nh / ng);

    device const int32_t * ids = (device const int32_t *) src6;

    device const float * s0_buff = (device const float *) ((device const char *) src0 + ir*args.nb02 + ids[i3]*args.nb03);
    device       float * s_buff  = (device       float *) ((device       char *) dst  + ir*args.nb02 +      i3*args.nb03 + args.s_off);

    device const float * A  = (device const float *) ((device const char *) src3 + ir*args.nb31);
    device const float * x  = (device const float *) ((device const char *) src1 + ir*args.nb11 + i3*args.nb13);
    device const float * dt = (device const float *) ((device const char *) src2 + ir*args.nb20 + i3*args.nb22);
    device const float * B  = (device const float *) ((device const char *) src4 +  g*args.nb41 + i3*args.nb43);
    device const float * C  = (device const float *) ((device const char *) src5 +  g*args.nb51 + i3*args.nb53);

    device float * y = dst + (ir*nr + i3*(n_t_total*nh*nr));

    for (int32_t t0 = 0; t0 < n_t; t0 += CS) {
        for (int32_t idx = tiitg; idx < CS*HD; idx += NSG*N_SIMDWIDTH) {
            const int32_t t = idx / HD;
            const int32_t c = idx % HD;
            const float dt0  = dt[(t0 + t) * (int32_t) args.ns21];
            const float dtsp = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
            shared_dtx[idx] = x[(t0 + t) * (int32_t) args.ns12 + c] * dtsp;
        }
        if (tiitg < CS) {
            const float dt0  = dt[(t0 + tiitg) * (int32_t) args.ns21];
            const float dtsp = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
            shared_acs[tiitg] = dtsp * A[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg == 0) {
            float acc = 0.0f;
            for (short t = 0; t < CS; ++t) {
                acc += shared_acs[t];
                shared_acs[t] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg < CS) {
            shared_exp_acs[tiitg] = exp(shared_acs[tiitg]);
            shared_state_decay[tiitg] = exp(shared_acs[CS - 1] - shared_acs[tiitg]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float * state = t0 == 0 ? s0_buff : s_buff;

        // Build one 8x64 row tile of SAM per simdgroup, then reuse it across every channel tile.
        for (short ib = sgitg; ib < CS/TC; ib += NSG) {
            for (short jb = 0; jb <= ib; ++jb) {
                simdgroup_float8x8 cb = make_filled_simdgroup_matrix<float, 8>(0.0f);

                for (int32_t k0 = 0; k0 < nc; k0 += TC) {
                    simdgroup_float8x8 mc;
                    simdgroup_float8x8 mb;
                    simdgroup_load(mc, C + (t0 + ib*TC)*(int32_t) args.ns52 + k0, args.ns52);
                    simdgroup_load(mb, B + (t0 + jb*TC)*(int32_t) args.ns42 + k0, args.ns42, 0, true);
                    simdgroup_multiply_accumulate(cb, mc, mb, cb);
                }

                threadgroup float * sam = sam_rows + jb*TC;
                simdgroup_store(cb, sam, CS);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (short e = tiisg; e < TC*TC; e += N_SIMDWIDTH) {
                    const short ri = e / TC;
                    const short rj = e % TC;
                    const short i  = ib*TC + ri;
                    const short j  = jb*TC + rj;
                    sam[ri*CS + rj] = j <= i ?
                        sam[ri*CS + rj] * exp(shared_acs[i] - shared_acs[j]) : 0.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (short ch = 0; ch < HD/TC; ++ch) {
                simdgroup_float8x8 y_diag  = make_filled_simdgroup_matrix<float, 8>(0.0f);
                simdgroup_float8x8 y_inter = make_filled_simdgroup_matrix<float, 8>(0.0f);

                for (short jb = 0; jb <= ib; ++jb) {
                    simdgroup_float8x8 sam;
                    simdgroup_float8x8 mdtx;
                    simdgroup_load(sam,  sam_rows + jb*TC,                   CS);
                    simdgroup_load(mdtx, shared_dtx + jb*TC*HD + ch*TC,     HD);
                    simdgroup_multiply_accumulate(y_diag, sam, mdtx, y_diag);
                }

                for (int32_t k0 = 0; k0 < nc; k0 += TC) {
                    simdgroup_float8x8 mc;
                    simdgroup_float8x8 ms;
                    simdgroup_load(mc, C + (t0 + ib*TC)*(int32_t) args.ns52 + k0, args.ns52);
                    simdgroup_load(ms, state + ch*TC*nc + k0, nc, 0, true);
                    simdgroup_multiply_accumulate(y_inter, mc, ms, y_inter);
                }

                simdgroup_store(y_diag,  tile0, TC);
                simdgroup_store(y_inter, tile1, TC);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (short e = tiisg; e < TC*TC; e += N_SIMDWIDTH) {
                    const short ri = e / TC;
                    const short ci = e % TC;
                    const int32_t token = t0 + ib*TC + ri;
                    y[token*nh*nr + ch*TC + ci] =
                        tile0[e] + shared_exp_acs[ib*TC + ri] * tile1[e];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // All simdgroups must finish reading s_buff before any thread overwrites it.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // Keep the carried-state reduction in token order. Reassociating this particular product
        // with MMA compounds rounding differences at every chunk boundary; CB, y_diag, and C*S
        // remain on the matrix unit.
        const float chunk_decay = exp(shared_acs[CS - 1]);
        for (int32_t idx = tiitg; idx < nc*HD; idx += NSG*N_SIMDWIDTH) {
            const int32_t ci = idx / nc;
            const int32_t si = idx % nc;
            float state_c = 0.0f;
            for (short t = 0; t < CS; ++t) {
                state_c += shared_state_decay[t] *
                    B[(t0 + t)*(int32_t) args.ns42 + si] *
                    shared_dtx[t*HD + ci];
            }
            s_buff[idx] = chunk_decay * state[idx] + state_c;
        }

        // All state tiles must be visible before the next chunk consumes s_buff as S_prev.
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// prefill: a threadgroup takes 64 channels x 32 tokens; the input rows go through threadgroup memory so that both
// the reads (along time) and the writes (along the channels) coalesce
kernel void kernel_ssm_conv_f32_f32_tiled(
        constant ggml_metal_kargs_ssm_conv & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        device const  void * bias,
        threadgroup  float * sm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int nc = FC_ssm_conv_nc;
    const int r0 = tgpig.x*64;
    const int t0 = tgpig.y*32;
    const int i3 = tgpig.z;
    const int W  = 32 + nc - 1;

    for (int e = tiitg; e < 64*W; e += 256) {
        const int r  = e / W;
        const int j  = e % W;
        const int ir = r0 + r;
        const int it = t0 + j;
        sm[e] = ir < args.ne01 && it < args.ne00 ?
            ((device const float *) ((device const char *) src0 + ir*args.nb01 + i3*args.nb02))[it] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int r  = tiitg & 63;
    const int ir = r0 + r;
    if (ir >= args.ne01) {
        return;
    }

    float c[8];
    device const float * cw = (device const float *) ((device const char *) src1 + ir*args.nb11);
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        c[i] = i < nc ? cw[i] : 0.0f;
    }
    const float b = FC_ssm_conv_bias ? ((device const float *) bias)[ir] : 0.0f;

    const int jb = (tiitg >> 6)*8;
    FOR_UNROLL (short j = 0; j < 8; ++j) {
        const int t = t0 + jb + j;
        if (t >= args.ne1) {
            break;
        }
        float s = b;
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            s += i < nc ? sm[r*W + jb + j + i]*c[i] : 0.0f;
        }
        *(device float *) ((device char *) dst + ir*args.nb0 + t*args.nb1 + i3*args.nb2) = FC_ssm_conv_silu ? s/(1.0f + exp(-s)) : s;
    }
}

// Wave64 lpr16 Mamba-2 scan for d_state == 128, ne30 == 1, d_inner % 8 == 0:
// 128 threads = 2 wave64s (8 rows x 16 lanes/row, 2x float4 per thread), zero LDS, zero barriers.
// Supports optional dt_b fusion, direct state cache fold (with K >= 1 rollback), and post y + x*D + swiglu(z, y).
kernel void kernel_ssm_scan_w64_f32(
        constant ggml_metal_kargs_ssm_scan_w64 & args,
        device const void * src0,
        device const void * src1,
        device const void * src2,
        device const void * src3,
        device const void * src4,
        device const void * src5,
        device const void * src6,
        device       void * dst_y,
        device       void * dst_s,
        device const void * dt_b,
        device const void * ssm_d,
        device const void * z_raw,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int32_t lane   = (int32_t) (tiitg & 15);
    const int32_t row_tg = (int32_t) (tiitg >> 4);
    const int32_t i1     = (int32_t) tgpig.x * 8 + row_tg;
    const int32_t ir     = (int32_t) tgpig.y;
    const int32_t i3     = (int32_t) tgpig.z;

    const int32_t nr        = (int32_t) args.d_inner;
    const int32_t nh        = (int32_t) args.n_head;
    const int32_t ng        = (int32_t) args.n_group;
    const int32_t n_t       = (int32_t) args.n_seq_tokens;
    const int32_t n_t_total = (int32_t) args.n_seq_tokens_total;
    const int32_t t_off     = (int32_t) args.token_offset;
    const int32_t K         = (int32_t) args.K;
    const int32_t g         = ir / (nh / ng);

    device const int32_t * ids = (device const int32_t *) src6;

    device char * s_dst_base = (device char *) dst_s + (uint64_t) ir * args.nb02 + (uint64_t) i3 * args.sd_nb_seq;
    device const char * s_src_base = (t_off != 0)
        ? s_dst_base
        : ((device const char *) src0 + (uint64_t) ir * args.nb02 + (uint64_t) ids[i3] * args.nb03);

    const uint64_t row_off = (uint64_t) i1 * (128 * sizeof(float));
    device const float * s_in_row  = (device const float *) (s_src_base + row_off);
    device       float * s_out_row = (device       float *) (s_dst_base + row_off);

    float4 s0 = *(device const float4 *) (s_in_row + lane * 4);
    float4 s1 = *(device const float4 *) (s_in_row + 64 + lane * 4);

    const float A0  = *(device const float *) ((device const char *) src3 + (uint64_t) ir * args.nb31);
    const float dtb = args.use_dt_fuse   ? ((device const float *) dt_b)[ir]  : 0.0f;
    const float D0  = args.use_post_fuse ? ((device const float *) ssm_d)[ir] : 0.0f;

    device const char * x_base  = (device const char *) src1 + (uint64_t) i1 * args.nb10 + (uint64_t) ir * args.nb11 + (uint64_t) t_off * args.nb12 + (uint64_t) i3 * args.nb13;
    device const char * dt_base = (device const char *) src2 + (uint64_t) ir * args.nb20 + (uint64_t) t_off * args.nb21 + (uint64_t) i3 * args.nb22;
    device const char * B_base  = (device const char *) src4 + (uint64_t) g  * args.nb41 + (uint64_t) t_off * args.nb42 + (uint64_t) i3 * args.nb43;
    device const char * C_base  = (device const char *) src5 + (uint64_t) g  * args.nb51 + (uint64_t) t_off * args.nb52 + (uint64_t) i3 * args.nb53;
    device const char * z_base  = args.use_post_fuse
        ? ((device const char *) z_raw + (uint64_t) i1 * sizeof(float) + (uint64_t) ir * args.nb_z1 + (uint64_t) t_off * args.nb_z2 + (uint64_t) i3 * args.nb_z3)
        : (device const char *) src1;

    device float * y_base = (device float *) dst_y + (uint64_t) i1 + (uint64_t) ir * nr + (uint64_t) t_off * nh * nr + (uint64_t) i3 * (uint64_t) n_t_total * nh * nr;

    for (int32_t t = 0; t < n_t; ++t) {
        const float x_val = *(device const float *) (x_base  + (uint64_t) t * args.nb12);
        const float dt0   = *(device const float *) (dt_base + (uint64_t) t * args.nb21) + dtb;
        const float dtsp  = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
        const float dA    = exp(dtsp * A0);
        const float x_dt  = x_val * dtsp;

        device const float * Bt = (device const float *) (B_base + (uint64_t) t * args.nb42);
        device const float * Ct = (device const float *) (C_base + (uint64_t) t * args.nb52);

        const float4 b0 = *(device const float4 *) (Bt + lane * 4);
        const float4 b1 = *(device const float4 *) (Bt + 64 + lane * 4);
        const float4 c0 = *(device const float4 *) (Ct + lane * 4);
        const float4 c1 = *(device const float4 *) (Ct + 64 + lane * 4);

        s0 = fma(b0, x_dt, s0 * dA);
        s1 = fma(b1, x_dt, s1 * dA);

        float acc = dot(s0, c0) + dot(s1, c1);
        acc += simd_shuffle_xor(acc, 8);
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);

        if (lane == 0) {
            float y_val = acc;
            if (args.use_post_fuse) {
                y_val = fma(x_val, D0, y_val);
                const float z_val = *(device const float *) (z_base + (uint64_t) t * args.nb_z2);
                y_val = (z_val / (1.0f + exp(-z_val))) * y_val;
            }
            y_base[(uint64_t) t * nh * nr] = y_val;
        }

        const int32_t slot = n_t - 1 - t;
        if (slot > 0 && slot < K) {
            device float * s_snap = (device float *) (s_dst_base + (uint64_t) slot * args.sd_nb_slot + row_off);
            *(device float4 *) (s_snap + lane * 4)      = s0;
            *(device float4 *) (s_snap + 64 + lane * 4) = s1;
        }
    }

    *(device float4 *) (s_out_row + lane * 4)      = s0;
    *(device float4 *) (s_out_row + 64 + lane * 4) = s1;
}

// Wave64 Chunk-64 SSD Stage 1: compute lower-triangular CB[64][64] = C @ B^T per (group, chunk, seq).
// Grid: (NT, n_group, n_seqs), Threads: 256 (4x4 register tile per thread), LDS: 8.5 KiB.
kernel void kernel_ssm_scan_ssd_cb_w64_f32(
        constant ggml_metal_kargs_ssm_scan_ssd_cb & args,
        device const void * src4,
        device const void * src5,
        device       void * dst_cb,
        threadgroup float * sm [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int32_t ic  = (int32_t) tgpig.x;
    const int32_t g   = (int32_t) tgpig.y;
    const int32_t i3  = (int32_t) tgpig.z;
    const int32_t n_t = args.n_seq_tokens;
    const int32_t t0  = ic * 64;
    const int32_t L   = min(64, n_t - t0);

    threadgroup float * sC = sm;
    threadgroup float * sB = sm + 64 * 17;

    device const char * B_base = (device const char *) src4 + (uint64_t) g * args.nb41 + (uint64_t) i3 * args.nb43;
    device const char * C_base = (device const char *) src5 + (uint64_t) g * args.nb51 + (uint64_t) i3 * args.nb53;

    const int32_t ti     = (int32_t) (tiitg >> 4);
    const int32_t tj     = (int32_t) (tiitg & 15);
    const int32_t ld_row = (int32_t) (tiitg >> 2);
    const int32_t ld_k   = (int32_t) (tiitg & 3) * 4;

    float acc[4][4];
    FOR_UNROLL (int r = 0; r < 4; ++r) {
        FOR_UNROLL (int c = 0; c < 4; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    const bool active_tile = (tj <= ti);
    const bool valid_row   = (ld_row < L);

    for (int32_t k0 = 0; k0 < args.d_state; k0 += 16) {
        if (valid_row) {
            const float4 cv = *(device const float4 *) (C_base + (uint64_t) (t0 + ld_row) * args.nb52 + (uint64_t) (k0 + ld_k) * sizeof(float));
            const float4 bv = *(device const float4 *) (B_base + (uint64_t) (t0 + ld_row) * args.nb42 + (uint64_t) (k0 + ld_k) * sizeof(float));
            sC[ld_row * 17 + ld_k + 0] = cv.x;
            sC[ld_row * 17 + ld_k + 1] = cv.y;
            sC[ld_row * 17 + ld_k + 2] = cv.z;
            sC[ld_row * 17 + ld_k + 3] = cv.w;
            sB[ld_row * 17 + ld_k + 0] = bv.x;
            sB[ld_row * 17 + ld_k + 1] = bv.y;
            sB[ld_row * 17 + ld_k + 2] = bv.z;
            sB[ld_row * 17 + ld_k + 3] = bv.w;
        } else {
            sC[ld_row * 17 + ld_k + 0] = 0.0f;
            sC[ld_row * 17 + ld_k + 1] = 0.0f;
            sC[ld_row * 17 + ld_k + 2] = 0.0f;
            sC[ld_row * 17 + ld_k + 3] = 0.0f;
            sB[ld_row * 17 + ld_k + 0] = 0.0f;
            sB[ld_row * 17 + ld_k + 1] = 0.0f;
            sB[ld_row * 17 + ld_k + 2] = 0.0f;
            sB[ld_row * 17 + ld_k + 3] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_tile) {
            FOR_UNROLL (int k = 0; k < 16; ++k) {
                const float c0 = sC[(ti * 4 + 0) * 17 + k];
                const float c1 = sC[(ti * 4 + 1) * 17 + k];
                const float c2 = sC[(ti * 4 + 2) * 17 + k];
                const float c3 = sC[(ti * 4 + 3) * 17 + k];
                const float b0 = sB[(tj * 4 + 0) * 17 + k];
                const float b1 = sB[(tj * 4 + 1) * 17 + k];
                const float b2 = sB[(tj * 4 + 2) * 17 + k];
                const float b3 = sB[(tj * 4 + 3) * 17 + k];

                acc[0][0] = fma(c0, b0, acc[0][0]); acc[0][1] = fma(c0, b1, acc[0][1]); acc[0][2] = fma(c0, b2, acc[0][2]); acc[0][3] = fma(c0, b3, acc[0][3]);
                acc[1][0] = fma(c1, b0, acc[1][0]); acc[1][1] = fma(c1, b1, acc[1][1]); acc[1][2] = fma(c1, b2, acc[1][2]); acc[1][3] = fma(c1, b3, acc[1][3]);
                acc[2][0] = fma(c2, b0, acc[2][0]); acc[2][1] = fma(c2, b1, acc[2][1]); acc[2][2] = fma(c2, b2, acc[2][2]); acc[2][3] = fma(c2, b3, acc[2][3]);
                acc[3][0] = fma(c3, b0, acc[3][0]); acc[3][1] = fma(c3, b1, acc[3][1]); acc[3][2] = fma(c3, b2, acc[3][2]); acc[3][3] = fma(c3, b3, acc[3][3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * cb_out = (device float *) ((device char *) dst_cb + args.cb_offs)
        + ((uint64_t) (i3 * args.n_group + g) * (uint64_t) args.NT + (uint64_t) ic) * 4096;

    FOR_UNROLL (int r = 0; r < 4; ++r) {
        const int32_t i = ti * 4 + r;
        FOR_UNROLL (int c = 0; c < 4; ++c) {
            const int32_t j = tj * 4 + c;
            cb_out[i * 64 + j] = (i < L && j <= i) ? acc[r][c] : 0.0f;
        }
    }
}

// Wave64 Chunk-64 SSD Stage 2: 2 wave64s (128 threads), BV=16, 4x2/4x4 register tiling, 15.0 KiB LDS.
// Persistent S[16][128] in registers (16 floats/thread = 4 channels x float4), low VGPR pressure for high occupancy.
// Grid: (d_inner / 16, n_head, n_seqs), Threads: 128.
kernel void kernel_ssm_scan_ssd_w64_f32(
        constant ggml_metal_kargs_ssm_scan_w64 & args,
        device const void * src0,
        device const void * src1,
        device const void * src2,
        device const void * src3,
        device const void * src4,
        device const void * src5,
        device const void * src6,
        device       void * dst_y,
        device       void * dst_s,
        device const void * dt_b,
        device const void * ssm_d,
        device const void * z_raw,
        device const void * cb_buf,
        threadgroup float * shared [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int32_t c0  = (int32_t) tgpig.x * 16;
    const int32_t ir  = (int32_t) tgpig.y;
    const int32_t i3  = (int32_t) tgpig.z;

    const int32_t nr        = (int32_t) args.d_inner;
    const int32_t nh        = (int32_t) args.n_head;
    const int32_t ng        = (int32_t) args.n_group;
    const int32_t n_t       = (int32_t) args.n_seq_tokens;
    const int32_t n_t_total = (int32_t) args.n_seq_tokens_total;
    const int32_t NT        = (n_t + 63) / 64;
    const int32_t g         = ir / (nh / ng);

    threadgroup float * shared_acs         = shared;
    threadgroup float * shared_exp_acs     = shared + 64;
    threadgroup float * shared_state_decay = shared + 128;
    threadgroup float * shared_dtx         = shared + 192;           // [64][16] = 1024
    threadgroup float * shared_work        = shared + 192 + 64 * 16; // 2624 floats (total 15.0 KiB)

    device const int32_t * ids = (device const int32_t *) src6;

    device const char * s_src_base = (device const char *) src0 + (uint64_t) ir * args.nb02 + (uint64_t) ids[i3] * args.nb03;
    device       char * s_dst_base = (device       char *) dst_s + (uint64_t) ir * args.nb02 + (uint64_t) i3 * args.sd_nb_seq;

    // Persistent S[16][128] in registers: sc = (tiitg >> 5) * 4 (4 channels), sk = tiitg & 31 (1 float4 across 128)
    const int32_t sc = (int32_t) (tiitg >> 5) * 4;
    const int32_t sk = (int32_t) (tiitg & 31);

    float4 st0 = *(device const float4 *) (s_src_base + (uint64_t) (c0 + sc + 0) * (128 * sizeof(float)) + (uint64_t) (sk * 4) * sizeof(float));
    float4 st1 = *(device const float4 *) (s_src_base + (uint64_t) (c0 + sc + 1) * (128 * sizeof(float)) + (uint64_t) (sk * 4) * sizeof(float));
    float4 st2 = *(device const float4 *) (s_src_base + (uint64_t) (c0 + sc + 2) * (128 * sizeof(float)) + (uint64_t) (sk * 4) * sizeof(float));
    float4 st3 = *(device const float4 *) (s_src_base + (uint64_t) (c0 + sc + 3) * (128 * sizeof(float)) + (uint64_t) (sk * 4) * sizeof(float));

    const float A0  = *(device const float *) ((device const char *) src3 + (uint64_t) ir * args.nb31);
    const float dtb = args.use_dt_fuse   ? ((device const float *) dt_b)[ir]  : 0.0f;
    const float D0  = args.use_post_fuse ? ((device const float *) ssm_d)[ir] : 0.0f;

    device const char * x_base  = (device const char *) src1 + (uint64_t) ir * args.nb11 + (uint64_t) i3 * args.nb13;
    device const char * dt_base = (device const char *) src2 + (uint64_t) ir * args.nb20 + (uint64_t) i3 * args.nb22;
    device const char * B_base  = (device const char *) src4 + (uint64_t) g  * args.nb41 + (uint64_t) i3 * args.nb43;
    device const char * C_base  = (device const char *) src5 + (uint64_t) g  * args.nb51 + (uint64_t) i3 * args.nb53;
    device const char * z_base  = args.use_post_fuse
        ? ((device const char *) z_raw + (uint64_t) ir * args.nb_z1 + (uint64_t) i3 * args.nb_z3)
        : (device const char *) src1;
    device const float * cb_seq_g = (device const float *) ((device const char *) cb_buf + args.cb_offs)
        + (uint64_t) (i3 * ng + g) * (uint64_t) NT * 4096;

    device float * y_base = (device float *) dst_y + (uint64_t) ir * nr + (uint64_t) i3 * (uint64_t) n_t_total * nh * nr;

    // Output 4x2 register tile mapping: i_base = (tiitg >> 3) * 4 (16 row blocks x 4), tc = (tiitg & 7) * 2 (8 float2 cols)
    const int32_t i_base = (int32_t) (tiitg >> 3) * 4;
    const int32_t tc     = (int32_t) (tiitg & 7) * 2;

    for (int32_t ic = 0; ic < NT; ++ic) {
        const int32_t t0 = ic * 64;
        const int32_t L  = min(64, n_t - t0);

        // 1. Compute dtsp and A*dtsp (first 64 threads)
        if (tiitg < 64) {
            float dtsp_t = 0.0f;
            float a_dt_t = 0.0f;
            if ((int32_t) tiitg < L) {
                const float dt0 = *(device const float *) (dt_base + (uint64_t) (t0 + tiitg) * args.nb21) + dtb;
                dtsp_t = dt0 <= 20.0f ? log(1.0f + exp(dt0)) : dt0;
                a_dt_t = dtsp_t * A0;
            }
            shared_exp_acs[tiitg] = dtsp_t;
            shared_acs[tiitg]     = a_dt_t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Load shared_dtx[64][16] (2 rows x float4 per thread) + prefix sum of shared_acs
        {
            const int32_t xr0 = (int32_t) (tiitg >> 2);      // 0..31
            const int32_t xc  = (int32_t) (tiitg & 3) * 4;   // 0, 4, 8, 12
            FOR_UNROLL (int h = 0; h < 2; ++h) {
                const int32_t t = h * 32 + xr0;
                if (t < L) {
                    const float ds = shared_exp_acs[t];
                    const float4 xv = *(device const float4 *) (x_base + (uint64_t) (t0 + t) * args.nb12 + (uint64_t) (c0 + xc) * sizeof(float));
                    *(threadgroup float4 *) (shared_dtx + t * 16 + xc) = xv * ds;
                } else {
                    *(threadgroup float4 *) (shared_dtx + t * 16 + xc) = float4(0.0f);
                }
            }
        }
        if (tiitg == 0) {
            float acc = 0.0f;
            for (int32_t t = 0; t < L; ++t) {
                acc += shared_acs[t];
                shared_acs[t] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float acs_last = shared_acs[L - 1];
        if (tiitg < 64) {
            shared_exp_acs[tiitg]     = ((int32_t) tiitg < L) ? exp(shared_acs[tiitg]) : 0.0f;
            shared_state_decay[tiitg] = ((int32_t) tiitg < L) ? exp(acs_last - shared_acs[tiitg]) : 0.0f;
        }

        // 3. Phase B first: y = exp_acs * (C[64][128] @ S[16][128]^T), 4 K-slabs of 32
        threadgroup float * shared_S_T = shared_work;           // [32][16] = 512
        threadgroup float * shared_C   = shared_work + 32 * 16; // [64][33] = 2112

        float2 y0 = float2(0.0f);
        float2 y1 = float2(0.0f);
        float2 y2 = float2(0.0f);
        float2 y3 = float2(0.0f);

        const int32_t cr_id = (int32_t) (tiitg >> 3);     // 0..15
        const int32_t ck    = (int32_t) (tiitg & 7) * 4;  // 0..28

        for (int32_t slab = 0; slab < 4; ++slab) {
            const int32_t ks = slab * 32;

            // Transpose-store 32-col slab of S into shared_S_T[32][16] (threads with sk in [slab*8 .. slab*8+7])
            if (sk >= slab * 8 && sk < (slab + 1) * 8) {
                const int32_t kl = (sk - slab * 8) * 4;
                shared_S_T[(kl + 0) * 16 + sc + 0] = st0.x; shared_S_T[(kl + 0) * 16 + sc + 1] = st1.x;
                shared_S_T[(kl + 0) * 16 + sc + 2] = st2.x; shared_S_T[(kl + 0) * 16 + sc + 3] = st3.x;
                shared_S_T[(kl + 1) * 16 + sc + 0] = st0.y; shared_S_T[(kl + 1) * 16 + sc + 1] = st1.y;
                shared_S_T[(kl + 1) * 16 + sc + 2] = st2.y; shared_S_T[(kl + 1) * 16 + sc + 3] = st3.y;
                shared_S_T[(kl + 2) * 16 + sc + 0] = st0.z; shared_S_T[(kl + 2) * 16 + sc + 1] = st1.z;
                shared_S_T[(kl + 2) * 16 + sc + 2] = st2.z; shared_S_T[(kl + 2) * 16 + sc + 3] = st3.z;
                shared_S_T[(kl + 3) * 16 + sc + 0] = st0.w; shared_S_T[(kl + 3) * 16 + sc + 1] = st1.w;
                shared_S_T[(kl + 3) * 16 + sc + 2] = st2.w; shared_S_T[(kl + 3) * 16 + sc + 3] = st3.w;
            }

            // Coalesced load C[64][32] into shared_C[64][33] (4 rows x float4 per thread)
            FOR_UNROLL (int r = 0; r < 4; ++r) {
                const int32_t t_loc = r * 16 + cr_id;
                if (t_loc < L) {
                    const float4 cv = *(device const float4 *) (C_base + (uint64_t) (t0 + t_loc) * args.nb52 + (uint64_t) (ks + ck) * sizeof(float));
                    shared_C[t_loc * 33 + ck + 0] = cv.x;
                    shared_C[t_loc * 33 + ck + 1] = cv.y;
                    shared_C[t_loc * 33 + ck + 2] = cv.z;
                    shared_C[t_loc * 33 + ck + 3] = cv.w;
                } else {
                    shared_C[t_loc * 33 + ck + 0] = 0.0f;
                    shared_C[t_loc * 33 + ck + 1] = 0.0f;
                    shared_C[t_loc * 33 + ck + 2] = 0.0f;
                    shared_C[t_loc * 33 + ck + 3] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int32_t k = 0; k < 32; ++k) {
                const float2 sv = *(threadgroup const float2 *) (shared_S_T + k * 16 + tc);
                y0 = fma(sv, shared_C[(i_base + 0) * 33 + k], y0);
                y1 = fma(sv, shared_C[(i_base + 1) * 33 + k], y1);
                y2 = fma(sv, shared_C[(i_base + 2) * 33 + k], y2);
                y3 = fma(sv, shared_C[(i_base + 3) * 33 + k], y3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        y0 *= shared_exp_acs[i_base + 0];
        y1 *= shared_exp_acs[i_base + 1];
        y2 *= shared_exp_acs[i_base + 2];
        y3 *= shared_exp_acs[i_base + 3];

        // 4. Phase A: y += SAM[64][64] @ dtx[64][16] in two 32-col slabs using shared_sam[64][33]
        threadgroup float * shared_sam = shared_work;
        device const float * cb_chunk  = cb_seq_g + (uint64_t) ic * 4096;

        FOR_UNROLL (int r = 0; r < 4; ++r) {
            const int32_t i = r * 16 + cr_id;
            const float4 cbv = *(device const float4 *) (cb_chunk + i * 64 + ck);
            const float acs_i = shared_acs[i];
            shared_sam[i * 33 + ck + 0] = (i < L && (ck + 0) <= i) ? (cbv.x * exp(acs_i - shared_acs[ck + 0])) : 0.0f;
            shared_sam[i * 33 + ck + 1] = (i < L && (ck + 1) <= i) ? (cbv.y * exp(acs_i - shared_acs[ck + 1])) : 0.0f;
            shared_sam[i * 33 + ck + 2] = (i < L && (ck + 2) <= i) ? (cbv.z * exp(acs_i - shared_acs[ck + 2])) : 0.0f;
            shared_sam[i * 33 + ck + 3] = (i < L && (ck + 3) <= i) ? (cbv.w * exp(acs_i - shared_acs[ck + 3])) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int32_t j_max0 = min(32, min(i_base + 4, L));
        for (int32_t j = 0; j < j_max0; ++j) {
            const float2 dx = *(threadgroup const float2 *) (shared_dtx + j * 16 + tc);
            y0 = fma(dx, shared_sam[(i_base + 0) * 33 + j], y0);
            y1 = fma(dx, shared_sam[(i_base + 1) * 33 + j], y1);
            y2 = fma(dx, shared_sam[(i_base + 2) * 33 + j], y2);
            y3 = fma(dx, shared_sam[(i_base + 3) * 33 + j], y3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (L > 32) {
            FOR_UNROLL (int r = 0; r < 2; ++r) {
                const int32_t i = 32 + r * 16 + cr_id;
                const float4 cbv = *(device const float4 *) (cb_chunk + i * 64 + 32 + ck);
                const float acs_i = shared_acs[i];
                shared_sam[(i - 32) * 33 + ck + 0] = (i < L && (32 + ck + 0) <= i) ? (cbv.x * exp(acs_i - shared_acs[32 + ck + 0])) : 0.0f;
                shared_sam[(i - 32) * 33 + ck + 1] = (i < L && (32 + ck + 1) <= i) ? (cbv.y * exp(acs_i - shared_acs[32 + ck + 1])) : 0.0f;
                shared_sam[(i - 32) * 33 + ck + 2] = (i < L && (32 + ck + 2) <= i) ? (cbv.z * exp(acs_i - shared_acs[32 + ck + 2])) : 0.0f;
                shared_sam[(i - 32) * 33 + ck + 3] = (i < L && (32 + ck + 3) <= i) ? (cbv.w * exp(acs_i - shared_acs[32 + ck + 3])) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (i_base >= 32) {
                const int32_t j_max1 = min(64, min(i_base + 4, L)) - 32;
                const int32_t ib_loc = i_base - 32;
                for (int32_t j = 0; j < j_max1; ++j) {
                    const float2 dx = *(threadgroup const float2 *) (shared_dtx + (32 + j) * 16 + tc);
                    y0 = fma(dx, shared_sam[(ib_loc + 0) * 33 + j], y0);
                    y1 = fma(dx, shared_sam[(ib_loc + 1) * 33 + j], y1);
                    y2 = fma(dx, shared_sam[(ib_loc + 2) * 33 + j], y2);
                    y3 = fma(dx, shared_sam[(ib_loc + 3) * 33 + j], y3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write 4 rows x float2 output (with optional fused x*D + swiglu(z, y))
        float2 ys[4] = { y0, y1, y2, y3 };
        FOR_UNROLL (int r = 0; r < 4; ++r) {
            const int32_t i = i_base + r;
            if (i < L) {
                float2 yv = ys[r];
                if (args.use_post_fuse) {
                    const float2 xv = *(device const float2 *) (x_base + (uint64_t) (t0 + i) * args.nb12 + (uint64_t) (c0 + tc) * sizeof(float));
                    yv = fma(xv, D0, yv);
                    const float2 zv = *(device const float2 *) (z_base + (uint64_t) (t0 + i) * args.nb_z2 + (uint64_t) (c0 + tc) * sizeof(float));
                    yv = (zv / (1.0f + exp(-zv))) * yv;
                }
                *(device float2 *) (y_base + (uint64_t) (t0 + i) * nh * nr + (uint64_t) (c0 + tc)) = yv;
            }
        }

        // 5. Phase C: update register state S[16][128] in exact token order, 4x4 register tile (16 FMAs / 2 LDS float4 reads)
        const float chunk_decay = exp(acs_last);
        st0 *= chunk_decay;
        st1 *= chunk_decay;
        st2 *= chunk_decay;
        st3 *= chunk_decay;

        threadgroup float * shared_B = shared_work; // [16][132] = 2112 floats
        const int32_t br_id = (int32_t) (tiitg >> 5);    // 0..3
        const int32_t bk    = (int32_t) (tiitg & 31) * 4; // 0..124

        for (int32_t ts = 0; ts < L; ts += 16) {
            FOR_UNROLL (int r = 0; r < 4; ++r) {
                const int32_t r_loc = r * 4 + br_id;
                const int32_t t_loc = ts + r_loc;
                if (t_loc < L) {
                    const float sd  = shared_state_decay[t_loc];
                    const float4 bv = *(device const float4 *) (B_base + (uint64_t) (t0 + t_loc) * args.nb42 + (uint64_t) bk * sizeof(float)) * sd;
                    *(threadgroup float4 *) (shared_B + r_loc * 132 + bk) = bv;
                } else {
                    *(threadgroup float4 *) (shared_B + r_loc * 132 + bk) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int32_t t_lim = min(16, L - ts);
            for (int32_t t = 0; t < t_lim; ++t) {
                const float4 dx = *(threadgroup const float4 *) (shared_dtx + (ts + t) * 16 + sc);
                const float4 bv = *(threadgroup const float4 *) (shared_B + t * 132 + sk * 4);
                st0 = fma(bv, dx.x, st0);
                st1 = fma(bv, dx.y, st1);
                st2 = fma(bv, dx.z, st2);
                st3 = fma(bv, dx.w, st3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    *(device float4 *) (s_dst_base + (uint64_t) (c0 + sc + 0) * (128 * sizeof(float)) + (uint64_t) (sk * 4) * sizeof(float)) = st0;
    *(device float4 *) (s_dst_base + (uint64_t) (c0 + sc + 1) * (128 * sizeof(float)) + (uint64_t) (sk * 4) * sizeof(float)) = st1;
    *(device float4 *) (s_dst_base + (uint64_t) (c0 + sc + 2) * (128 * sizeof(float)) + (uint64_t) (sk * 4) * sizeof(float)) = st2;
    *(device float4 *) (s_dst_base + (uint64_t) (c0 + sc + 3) * (128 * sizeof(float)) + (uint64_t) (sk * 4) * sizeof(float)) = st3;
}
