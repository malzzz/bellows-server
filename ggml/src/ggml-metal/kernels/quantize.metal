#include "common.h"
#include "dequantize.h"
#include "quantize.h"

template<typename T0, typename T1>
kernel void kernel_cpy_t_t(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    int32_t i3 = i03;
    int32_t i2 = i02;
    int32_t i1 = i01;
    int32_t i0 = 0;

    // with the same shape on both sides a row maps to itself, and the 64-bit divisions
    // below cost more than the copy
    if (args.ne00 != args.ne0 || args.ne01 != args.ne1 || args.ne02 != args.ne2) {
        const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

        i3 = n/(args.ne2*args.ne1*args.ne0);
        i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
        i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
        i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);
    }

    device char * dst_data = dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0;

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.ne00;) {
        device const T0 * src = (device T0 *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + i00*args.nb00);
        *(device T1 *)(dst_data + i00*args.nb0) = (T1) src[0];
        break;
    }
}

template<typename T0, typename T1>
kernel void kernel_cpy_contig_t_t(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t i = (int64_t) tgpig[0]*ntg[0] + tpitg.x;

    if (i >= args.nk0) {
        return;
    }

    ((device T1 *) dst)[i] = (T1) ((device const T0 *) src0)[i];
}

typedef decltype(kernel_cpy_t_t<float, float>) kernel_cpy_t;

template [[host_name("kernel_cpy_contig_f32_f32")]]   kernel kernel_cpy_t kernel_cpy_contig_t_t<float,   float>;
template [[host_name("kernel_cpy_contig_f32_f16")]]   kernel kernel_cpy_t kernel_cpy_contig_t_t<float,   half>;
template [[host_name("kernel_cpy_contig_f32_i32")]]   kernel kernel_cpy_t kernel_cpy_contig_t_t<float,   int32_t>;
template [[host_name("kernel_cpy_contig_i32_f32")]]   kernel kernel_cpy_t kernel_cpy_contig_t_t<int32_t, float>;
template [[host_name("kernel_cpy_contig_i32_i32")]]   kernel kernel_cpy_t kernel_cpy_contig_t_t<int32_t, int32_t>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_contig_f16_bf16")]]  kernel kernel_cpy_t kernel_cpy_contig_t_t<half,    bfloat>;
template [[host_name("kernel_cpy_contig_f32_bf16")]]  kernel kernel_cpy_t kernel_cpy_contig_t_t<float,   bfloat>;
#endif
template [[host_name("kernel_cpy_contig_f32_bf16e")]]  kernel kernel_cpy_t kernel_cpy_contig_t_t<float,   bf16e>;
template [[host_name("kernel_cpy_contig_f16_f32")]]   kernel kernel_cpy_t kernel_cpy_contig_t_t<half,    float>;
template [[host_name("kernel_cpy_contig_f16_f16")]]   kernel kernel_cpy_t kernel_cpy_contig_t_t<half,    half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_contig_bf16_f32")]]  kernel kernel_cpy_t kernel_cpy_contig_t_t<bfloat,  float>;
template [[host_name("kernel_cpy_contig_bf16_bf16")]] kernel kernel_cpy_t kernel_cpy_contig_t_t<bfloat,  bfloat>;
template [[host_name("kernel_cpy_contig_bf16_f16")]]  kernel kernel_cpy_t kernel_cpy_contig_t_t<bfloat,  half>;
#endif
template [[host_name("kernel_cpy_contig_bf16e_f32")]]  kernel kernel_cpy_t kernel_cpy_contig_t_t<bf16e,   float>;

template [[host_name("kernel_cpy_f32_f32")]]   kernel kernel_cpy_t kernel_cpy_t_t<float,   float>;
template [[host_name("kernel_cpy_f32_f16")]]   kernel kernel_cpy_t kernel_cpy_t_t<float,   half>;
template [[host_name("kernel_cpy_f32_i32")]]   kernel kernel_cpy_t kernel_cpy_t_t<float,   int32_t>;
template [[host_name("kernel_cpy_i32_f32")]]   kernel kernel_cpy_t kernel_cpy_t_t<int32_t, float>;
template [[host_name("kernel_cpy_i32_i32")]]   kernel kernel_cpy_t kernel_cpy_t_t<int32_t, int32_t>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_f16_bf16")]]  kernel kernel_cpy_t kernel_cpy_t_t<half,    bfloat>;
template [[host_name("kernel_cpy_f32_bf16")]]  kernel kernel_cpy_t kernel_cpy_t_t<float,   bfloat>;
#endif
template [[host_name("kernel_cpy_f32_bf16e")]]  kernel kernel_cpy_t kernel_cpy_t_t<float,   bf16e>;
template [[host_name("kernel_cpy_f16_f32")]]   kernel kernel_cpy_t kernel_cpy_t_t<half,    float>;
template [[host_name("kernel_cpy_f16_f16")]]   kernel kernel_cpy_t kernel_cpy_t_t<half,    half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_bf16_f32")]]  kernel kernel_cpy_t kernel_cpy_t_t<bfloat,  float>;
template [[host_name("kernel_cpy_bf16_bf16")]] kernel kernel_cpy_t kernel_cpy_t_t<bfloat,  bfloat>;
template [[host_name("kernel_cpy_bf16_f16")]]  kernel kernel_cpy_t kernel_cpy_t_t<bfloat,  half>;
#endif
template [[host_name("kernel_cpy_bf16e_f32")]]  kernel kernel_cpy_t kernel_cpy_t_t<bf16e,   float>;

template<typename T0, typename T1>
kernel void kernel_cpy_transpose_t_t(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        threadgroup  float * tile [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i0b = tgpig[0]*32;
    const int32_t i1b = tgpig[1]*32;
    const int32_t i02 = tgpig[2] % args.ne02;
    const int32_t i03 = tgpig[2] / args.ne02;

    device const char * src = src0 + i03*args.nb03 + i02*args.nb02;
    device       char * out = dst  + i03*args.nb3  + i02*args.nb2;

    // read the 32x32 tile along dim 1 and write it along dim 0, so both are coalesced
    // the tile rows have 33 floats to avoid bank conflicts
    for (int32_t j = tpitg.y; j < 32; j += ntg.y) {
        const int32_t i0 = i0b + j;
        const int32_t i1 = i1b + tpitg.x;
        if (i0 < args.ne00 && i1 < args.ne01) {
            tile[j*33 + tpitg.x] = (float) *(device const T0 *)(src + i0*args.nb00 + i1*args.nb01);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int32_t j = tpitg.y; j < 32; j += ntg.y) {
        const int32_t i0 = i0b + tpitg.x;
        const int32_t i1 = i1b + j;
        if (i0 < args.ne00 && i1 < args.ne01) {
            *(device T1 *)(out + i0*args.nb0 + i1*args.nb1) = (T1) tile[tpitg.x*33 + j];
        }
    }
}

typedef decltype(kernel_cpy_transpose_t_t<float, float>) kernel_cpy_transpose_t;

template [[host_name("kernel_cpy_transpose_f32_f32")]] kernel kernel_cpy_transpose_t kernel_cpy_transpose_t_t<float, float>;
template [[host_name("kernel_cpy_transpose_f32_f16")]] kernel kernel_cpy_transpose_t kernel_cpy_transpose_t_t<float, half>;
template [[host_name("kernel_cpy_transpose_f16_f32")]] kernel kernel_cpy_transpose_t kernel_cpy_transpose_t_t<half,  float>;
template [[host_name("kernel_cpy_transpose_f16_f16")]] kernel kernel_cpy_transpose_t kernel_cpy_transpose_t_t<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_transpose_f32_bf16")]] kernel kernel_cpy_transpose_t kernel_cpy_transpose_t_t<float, bfloat>;
template [[host_name("kernel_cpy_transpose_f16_bf16")]] kernel kernel_cpy_transpose_t kernel_cpy_transpose_t_t<half,  bfloat>;
template [[host_name("kernel_cpy_transpose_bf16_f32")]] kernel kernel_cpy_transpose_t kernel_cpy_transpose_t_t<bfloat, float>;
template [[host_name("kernel_cpy_transpose_bf16_f16")]] kernel kernel_cpy_transpose_t kernel_cpy_transpose_t_t<bfloat, half>;
template [[host_name("kernel_cpy_transpose_bf16_bf16")]] kernel kernel_cpy_transpose_t kernel_cpy_transpose_t_t<bfloat, bfloat>;
#endif

// into a contiguous destination of another shape a row lands at its linear index, without the divisions above
template<typename T0, typename T1>
kernel void kernel_cpy_flat_t_t(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;
    const int32_t i00 = iw0*ntg[0] + tpitg.x;

    if (i01 >= args.ne01 || i00 >= args.ne00) {
        return;
    }

    const int64_t n = (((int64_t) i03*args.ne02 + i02)*args.ne01 + i01)*args.ne00 + i00;

    ((device T1 *) dst)[n] = (T1) *(device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + i00*args.nb00);
}

template [[host_name("kernel_cpy_flat_f32_f32")]] kernel kernel_cpy_t kernel_cpy_flat_t_t<float, float>;
template [[host_name("kernel_cpy_flat_f32_f16")]] kernel kernel_cpy_t kernel_cpy_flat_t_t<float, half>;
template [[host_name("kernel_cpy_flat_f16_f32")]] kernel kernel_cpy_t kernel_cpy_flat_t_t<half,  float>;
template [[host_name("kernel_cpy_flat_f16_f16")]] kernel kernel_cpy_t kernel_cpy_flat_t_t<half,  half>;

template<typename T1>
kernel void kernel_cpy_f8_e4m3_t(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int32_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int32_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int32_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int32_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);

    device char * dst_data = dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0;

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.ne00;) {
        device const uint8_t * src = (device const uint8_t *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + i00*args.nb00);
        *(device T1 *)(dst_data + i00*args.nb0) = (T1) f8_e4m3_to_fp32(src[0]);
        break;
    }
}

template<typename T0>
kernel void kernel_cpy_t_f8_e4m3(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int32_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int32_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int32_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int32_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);

    device char * dst_data = dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0;

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.ne00;) {
        device const T0 * src = (device const T0 *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + i00*args.nb00);
        *(device uint8_t *)(dst_data + i00*args.nb0) = fp32_to_f8_e4m3((float) src[0]);
        break;
    }
}

[[host_name("kernel_cpy_f8_e4m3_f8_e4m3")]]
kernel void kernel_cpy_f8_e4m3_f8_e4m3(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int32_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int32_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int32_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int32_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);

    device char * dst_data = dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0;

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.ne00;) {
        device const uint8_t * src = (device const uint8_t *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + i00*args.nb00);
        *(device uint8_t *)(dst_data + i00*args.nb0) = src[0];
        break;
    }
}

typedef decltype(kernel_cpy_f8_e4m3_t<float>) cpy_f8_e4m3_t;
typedef decltype(kernel_cpy_t_f8_e4m3<float>) cpy_t_f8_e4m3_t;

template [[host_name("kernel_cpy_f8_e4m3_f32")]]  kernel cpy_f8_e4m3_t kernel_cpy_f8_e4m3_t<float>;
template [[host_name("kernel_cpy_f8_e4m3_f16")]]  kernel cpy_f8_e4m3_t kernel_cpy_f8_e4m3_t<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_f8_e4m3_bf16")]] kernel cpy_f8_e4m3_t kernel_cpy_f8_e4m3_t<bfloat>;
#endif
template [[host_name("kernel_cpy_f32_f8_e4m3")]]  kernel cpy_t_f8_e4m3_t kernel_cpy_t_f8_e4m3<float>;
template [[host_name("kernel_cpy_f16_f8_e4m3")]]  kernel cpy_t_f8_e4m3_t kernel_cpy_t_f8_e4m3<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_cpy_bf16_f8_e4m3")]] kernel cpy_t_f8_e4m3_t kernel_cpy_t_f8_e4m3<bfloat>;
#endif

template<short QK,
         typename block_q,
         void (*quantize_func)(device const float *, device block_q &)>
kernel void kernel_cpy_f32_q(
        constant ggml_metal_kargs_cpy & args,
        device const char * src0,
        device char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int32_t i3 = n / (args.ne2*args.ne1*args.ne0);
    const int32_t i2 = (n - i3*args.ne2*args.ne1*args.ne0) / (args.ne1*args.ne0);
    const int32_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0) / args.ne0;
    const int32_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0)/QK;

    device block_q * dst_data = (device block_q *)(dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.nk0;) {
        device const float * src = (device const float *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01 + (i00*QK)*args.nb00);

        quantize_func(src, dst_data[i00]);

        break;
    }
}

typedef decltype(kernel_cpy_f32_q<QK8_0,  block_q8_0,  quantize_q8_0>)  cpy_f_q_t;

template [[host_name("kernel_cpy_f32_q8_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK8_0,  block_q8_0,   quantize_q8_0>;
template [[host_name("kernel_cpy_f32_q1_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK1_0,  block_q1_0,   quantize_q1_0>;
template [[host_name("kernel_cpy_f32_q2_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK2_0,  block_q2_0,   quantize_q2_0>;
template [[host_name("kernel_cpy_f32_pq2_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK_PQ2_0, block_pq2_0,   quantize_pq2_0>;
template [[host_name("kernel_cpy_f32_q4_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK4_0,  block_q4_0,   quantize_q4_0>;
template [[host_name("kernel_cpy_f32_q4_1")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK4_1,  block_q4_1,   quantize_q4_1>;
template [[host_name("kernel_cpy_f32_q5_0")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK5_0,  block_q5_0,   quantize_q5_0>;
template [[host_name("kernel_cpy_f32_q5_1")]]   kernel cpy_f_q_t kernel_cpy_f32_q<QK5_1,  block_q5_1,   quantize_q5_1>;
template [[host_name("kernel_cpy_f32_iq4_nl")]] kernel cpy_f_q_t kernel_cpy_f32_q<QK4_NL, block_iq4_nl, quantize_iq4_nl>;
template [[host_name("kernel_cpy_f32_tq2_0")]]  kernel cpy_f_q_t kernel_cpy_f32_q<QK_K,   block_tq2_0,  quantize_tq2_0>;

template<typename T4x4, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread T4x4 &)>
kernel void kernel_cpy_q_f32(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig[2];
    const int32_t i02 = tgpig[1];
    const int32_t i01 = ntg[1] == 1 ? tgpig[0]%args.ne01 : tgpig[0]*ntg[1] + tpitg.y;
    const int32_t iw0 = ntg[1] == 1 ? tgpig[0]/args.ne01 : 0;

    if (i01 >= args.ne01) {
        return;
    }

    const int64_t n = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00;

    const int32_t i3 = n/(args.ne2*args.ne1*args.ne0);
    const int32_t i2 = (n - i3*args.ne2*args.ne1*args.ne0)/(args.ne1*args.ne0);
    const int32_t i1 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0)/args.ne0;
    const int32_t i0 = (n - i3*args.ne2*args.ne1*args.ne0 - i2*args.ne1*args.ne0 - i1*args.ne0);

    device const block_q * src_data = (device const block_q *)(src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       T4x4    * dst_data = (device       T4x4    *)(dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1 + i0*args.nb0);

    for (int32_t i00 = iw0*ntg[0] + tpitg.x; i00 < args.nk0;) {
        T4x4 temp;
        dequantize_func(src_data + i00/nl, i00%nl, temp);
        dst_data[i00] = temp;

        break;
    }
}

typedef decltype(kernel_cpy_q_f32<float4x4, block_q4_0, 2, dequantize_q4_0>) cpy_q_f_t;

template [[host_name("kernel_cpy_q1_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q1_0, 8, dequantize_q1_0>;
template [[host_name("kernel_cpy_q2_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q2_0, 4, dequantize_q2_0>;
template [[host_name("kernel_cpy_pq2_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_pq2_0, 8, dequantize_pq2_0>;
template [[host_name("kernel_cpy_ptq1_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_ptq1_0, 8, dequantize_ptq1_0>;
template [[host_name("kernel_cpy_q4_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_cpy_q4_1_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_cpy_q5_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_cpy_q5_1_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_cpy_q8_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_cpy_nvfp4_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_nvfp4, 4, dequantize_nvfp4>;

template [[host_name("kernel_cpy_tq2_0_f32")]] kernel cpy_q_f_t kernel_cpy_q_f32<float4x4, block_tq2_0, QK_NL, dequantize_tq2_0>;

template [[host_name("kernel_cpy_q1_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q1_0, 8, dequantize_q1_0>;
template [[host_name("kernel_cpy_q2_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q2_0, 4, dequantize_q2_0>;
template [[host_name("kernel_cpy_pq2_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_pq2_0, 8, dequantize_pq2_0>;
template [[host_name("kernel_cpy_ptq1_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_ptq1_0, 8, dequantize_ptq1_0>;
template [[host_name("kernel_cpy_q4_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_cpy_q4_1_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_cpy_q5_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_cpy_q5_1_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_cpy_q8_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_cpy_nvfp4_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_nvfp4, 4, dequantize_nvfp4>;

template [[host_name("kernel_cpy_tq2_0_f16")]] kernel cpy_q_f_t kernel_cpy_q_f32<half4x4, block_tq2_0, QK_NL, dequantize_tq2_0>;

template<typename T>
static void concat_copy(device const char * src, device char * dst, const int n, const int tid, const int nth) {
    if (n <= 0) {
        return;
    }

    constexpr int N = 16/sizeof(T);
    // a bit copy: an 8- or 16-wide vector of a 16- or 8-bit type is not a Metal vector type, and AMD miscompiles it
    typedef uint4 T16;

    device const T * x = (device const T *)src;
    device       T * y = (device       T *)dst;

    const size_t rx = (size_t)x % 16;

    if (rx != (size_t)y % 16 || rx % sizeof(T) != 0) {
        for (int i = tid; i < n; i += nth) {
            y[i] = x[i];
        }

        return;
    }

    const int np  = min((int)(((16 - rx) % 16)/sizeof(T)), n);
    const int n16 = (n - np)/N;

    for (int i = tid; i < np; i += nth) {
        y[i] = x[i];
    }

    device const T16 * x16 = (device const T16 *)(x + np);
    device       T16 * y16 = (device       T16 *)(y + np);

    for (int i = tid; i < n16; i += nth) {
        y16[i] = x16[i];
    }

    for (int i = np + n16*N + tid; i < n; i += nth) {
        y[i] = x[i];
    }
}

template<typename T>
kernel void kernel_concat(
        constant ggml_metal_kargs_concat & args,
        device  const char * src0,
        device  const char * src1,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = ntg.y == 1 ? tgpig.x/args.nc0 : tgpig.x*ntg.y + tpitg.y;
    const int ic = ntg.y == 1 ? tgpig.x%args.nc0 : 0;

    if (i1 >= args.ne1) {
        return;
    }

    const int o0 = args.dim == 0 ? args.ne00 : 0;
    const int o1 = args.dim == 1 ? args.ne01 : 0;
    const int o2 = args.dim == 2 ? args.ne02 : 0;
    const int o3 = args.dim == 3 ? args.ne03 : 0;

    // chunk ic of nc0 along the row
    const int n0  = (args.ne0 + args.nc0 - 1)/args.nc0;
    const int i0b = ntg.y == 1 ? ic*n0 : 0;
    const int i0e = ntg.y == 1 ? min(args.ne0, (ic + 1)*n0) : args.ne0;

    if (args.nb0 == sizeof(T) && args.nb00 == sizeof(T) && args.nb10 == sizeof(T)) {
        const bool in0 = i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03;

        const int na = in0 ? min(i0e - i0b, max(0, args.ne00 - i0b)) : 0;
        const int nb = i0e - i0b - na;

        device const char * r0 = src0 + i3*args.nb03 + i2*args.nb02 + i1*args.nb01;
        device const char * r1 = src1 + (i3 - o3)*args.nb13 + (i2 - o2)*args.nb12 + (i1 - o1)*args.nb11;
        device       char * rd = dst  + i3*args.nb3  + i2*args.nb2  + i1*args.nb1;

        concat_copy<T>(r0 + i0b*sizeof(T), rd + i0b*sizeof(T), na, tpitg.x, ntg.x);
        concat_copy<T>(r1 + (i0b + na - o0)*sizeof(T), rd + (i0b + na)*sizeof(T), nb, tpitg.x, ntg.x);

        return;
    }

    for (int i0 = i0b + tpitg.x; i0 < i0e; i0 += ntg.x) {
        device const T * x;

        if (i0 < args.ne00 && i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
            x = (device const T *)(src0 + (i3       )*args.nb03 + (i2       )*args.nb02 + (i1       )*args.nb01 + (i0       )*args.nb00);
        } else {
            x = (device const T *)(src1 + (i3 - o3)*args.nb13 + (i2 - o2)*args.nb12 + (i1 - o1)*args.nb11 + (i0 - o0)*args.nb10);
        }

        device T * y = (device T *)(dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

        *y = *x;
    }
}

typedef decltype(kernel_concat<float>) kernel_concat_t;

template [[host_name("kernel_concat_f32")]]  kernel kernel_concat_t kernel_concat<float>;
template [[host_name("kernel_concat_f16")]]  kernel kernel_concat_t kernel_concat<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_concat_bf16")]] kernel kernel_concat_t kernel_concat<bfloat>;
#endif
template [[host_name("kernel_concat_i8")]]   kernel kernel_concat_t kernel_concat<char>;
template [[host_name("kernel_concat_i16")]]  kernel kernel_concat_t kernel_concat<short>;
template [[host_name("kernel_concat_i32")]]  kernel kernel_concat_t kernel_concat<int>;
template [[host_name("kernel_concat_i64")]]  kernel kernel_concat_t kernel_concat<long>;

template<typename block_q>
kernel void kernel_concat_q(
        constant ggml_metal_kargs_concat & args,
        device  const char * src0,
        device  const char * src1,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    // note: for quantized types, the args are in units of blocks (nb0 == type_size)
    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = ntg.y == 1 ? tgpig.x/args.nc0 : tgpig.x*ntg.y + tpitg.y;
    const int ic = ntg.y == 1 ? tgpig.x%args.nc0 : 0;

    if (i1 >= args.ne1) {
        return;
    }

    const int o0 = args.dim == 0 ? args.ne00 : 0;
    const int o1 = args.dim == 1 ? args.ne01 : 0;
    const int o2 = args.dim == 2 ? args.ne02 : 0;
    const int o3 = args.dim == 3 ? args.ne03 : 0;

    // chunk ic of nc0 along the row
    const int n0  = (args.ne0 + args.nc0 - 1)/args.nc0;
    const int i0e = min(args.ne0, (ic + 1)*n0);

    for (int i0 = ic*n0 + tpitg.x; i0 < i0e; i0 += ntg.x) {
        device const block_q * x;

        if (i0 < args.ne00 && i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
            x = (device const block_q *)(src0 + (i3       )*args.nb03 + (i2       )*args.nb02 + (i1       )*args.nb01 + (i0       )*args.nb00);
        } else {
            x = (device const block_q *)(src1 + (i3 - o3)*args.nb13 + (i2 - o2)*args.nb12 + (i1 - o1)*args.nb11 + (i0 - o0)*args.nb10);
        }

        device block_q * y = (device block_q *)(dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

        *y = *x;
    }
}

typedef decltype(kernel_concat_q<block_q4_0>) kernel_concat_q_t;

template [[host_name("kernel_concat_q4_0")]] kernel kernel_concat_q_t kernel_concat_q<block_q4_0>;
template [[host_name("kernel_concat_q4_1")]] kernel kernel_concat_q_t kernel_concat_q<block_q4_1>;
template [[host_name("kernel_concat_q5_0")]] kernel kernel_concat_q_t kernel_concat_q<block_q5_0>;
template [[host_name("kernel_concat_q5_1")]] kernel kernel_concat_q_t kernel_concat_q<block_q5_1>;
template [[host_name("kernel_concat_q8_0")]] kernel kernel_concat_q_t kernel_concat_q<block_q8_0>;

// Blocks whose size is not a multiple of four are copied a short at a time: older GCN cards
// read a dword off a word boundary as the aligned one.
template<typename block_q>
kernel void kernel_concat_q_al(
        constant ggml_metal_kargs_concat & args,
        device  const char * src0,
        device  const char * src1,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = ntg.y == 1 ? tgpig.x : tgpig.x*ntg.y + tpitg.y;

    if (i1 >= args.ne1) {
        return;
    }

    int o[4] = {0, 0, 0, 0};
    o[args.dim] = args.dim == 0 ? args.ne00 : (args.dim == 1 ? args.ne01 : (args.dim == 2 ? args.ne02 : args.ne03));

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        device const ushort * x;

        if (i0 < args.ne00 && i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
            x = (device const ushort *)(src0 + (i3       )*args.nb03 + (i2       )*args.nb02 + (i1       )*args.nb01 + (i0       )*args.nb00);
        } else {
            x = (device const ushort *)(src1 + (i3 - o[3])*args.nb13 + (i2 - o[2])*args.nb12 + (i1 - o[1])*args.nb11 + (i0 - o[0])*args.nb10);
        }

        device ushort * y = (device ushort *)(dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1 + i0*args.nb0);

        for (short k = 0; k < (short) (sizeof(block_q)/2); ++k) {
            y[k] = x[k];
        }
    }
}

typedef decltype(kernel_concat_q_al<block_q4_0>) kernel_concat_q_al_t;

template [[host_name("kernel_concat_q4_0_al")]] kernel kernel_concat_q_al_t kernel_concat_q_al<block_q4_0>;
template [[host_name("kernel_concat_q5_0_al")]] kernel kernel_concat_q_al_t kernel_concat_q_al<block_q5_0>;
template [[host_name("kernel_concat_q8_0_al")]] kernel kernel_concat_q_al_t kernel_concat_q_al<block_q8_0>;

template<typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_get_rows_q(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3               tgpig[[threadgroup_position_in_grid]],
        ushort              tiitg[[thread_index_in_threadgroup]],
        ushort3             ntg  [[threads_per_threadgroup]]) {
    const int32_t iw0 = tgpig.x/args.ne10;
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12*args.nb12 + i11*args.nb11 + i10*args.nb10))[0];

    const int32_t i02 = i11;
    const int32_t i03 = i12;

    auto psrc = (device const block_q *) ((const device char *) src0 + i03*args.nb03 + i02*args.nb02 +   r*args.nb01);
    auto pdst = (device      float4x4 *) ((      device char *) dst  + i12*args.nb3  + i11*args.nb2  + i10*args.nb1);

    for (int ind = iw0*ntg.x + tiitg; ind < args.ne00t;) {
        float4x4 temp;
        dequantize_func(psrc + ind/nl, ind%nl, temp);
        pdst[ind] = temp;

        break;
    }
}

template<typename T0, typename T>
kernel void kernel_get_rows_f(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3               tgpig[[threadgroup_position_in_grid]],
        ushort              tiitg[[thread_index_in_threadgroup]],
        ushort3             ntg [[threads_per_threadgroup]]) {
    const int32_t iw0 = tgpig.x/args.ne10;
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12*args.nb12 + i11*args.nb11 + i10*args.nb10))[0];

    const int32_t i02 = i11;
    const int32_t i03 = i12;

    auto psrc = (const device T0 *) ((const device char *) src0 + i03*args.nb03 + i02*args.nb02 +   r*args.nb01);
    auto pdst = (      device T  *) ((      device char *)  dst + i12*args.nb3  + i11*args.nb2  + i10*args.nb1);

    for (int ind = iw0*ntg.x + tiitg; ind < args.ne00t;) {
        pdst[ind] = psrc[ind];

        break;
    }
}

typedef decltype(kernel_get_rows_f<float, float>) get_rows_f_t;

template [[host_name("kernel_get_rows_f32")]]  kernel get_rows_f_t kernel_get_rows_f<float, float>;
template [[host_name("kernel_get_rows_f16")]]  kernel get_rows_f_t kernel_get_rows_f<half,  float>;
template [[host_name("kernel_get_rows_bf16e")]] kernel get_rows_f_t kernel_get_rows_f<bf16e, float>;
template [[host_name("kernel_get_rows_i32")]]  kernel get_rows_f_t kernel_get_rows_f<int32_t, int32_t>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_get_rows_bf16")]] kernel get_rows_f_t kernel_get_rows_f<bfloat, float>;
#endif

[[host_name("kernel_get_rows_f8_e4m3")]]
kernel void kernel_get_rows_f8_e4m3(
        constant ggml_metal_kargs_get_rows & args,
        device const void * src0,
        device const void * src1,
        device       void * dst,
        uint3               tgpig[[threadgroup_position_in_grid]],
        ushort              tiitg[[thread_index_in_threadgroup]],
        ushort3             ntg [[threads_per_threadgroup]]) {
    const int32_t iw0 = tgpig.x/args.ne10;
    const int32_t i10 = tgpig.x%args.ne10;
    const int32_t i11 = tgpig.y;
    const int32_t i12 = tgpig.z;

    const int32_t r = ((const device int32_t *) ((const device char *) src1 + i12*args.nb12 + i11*args.nb11 + i10*args.nb10))[0];

    const int32_t i02 = i11;
    const int32_t i03 = i12;

    auto psrc = (const device uint8_t *) ((const device char *) src0 + i03*args.nb03 + i02*args.nb02 +   r*args.nb01);
    auto pdst = (      device float   *) ((      device char *)  dst + i12*args.nb3  + i11*args.nb2  + i10*args.nb1);

    for (int ind = iw0*ntg.x + tiitg; ind < args.ne00t;) {
        pdst[ind] = f8_e4m3_to_fp32(psrc[ind]);
        break;
    }
}

typedef decltype(kernel_get_rows_q<block_q4_0, 2, dequantize_q4_0>) get_rows_q_t;

template [[host_name("kernel_get_rows_q1_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q1_0,    8, dequantize_q1_0>;
template [[host_name("kernel_get_rows_q2_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q2_0,    4, dequantize_q2_0>;
template [[host_name("kernel_get_rows_pq2_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_pq2_0, 8, dequantize_pq2_0>;
template [[host_name("kernel_get_rows_ptq1_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_ptq1_0, 8, dequantize_ptq1_0>;
template [[host_name("kernel_get_rows_q4_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q4_0,    2, dequantize_q4_0>;
template [[host_name("kernel_get_rows_q4_1")]]    kernel get_rows_q_t kernel_get_rows_q<block_q4_1,    2, dequantize_q4_1>;
template [[host_name("kernel_get_rows_q5_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q5_0,    2, dequantize_q5_0>;
template [[host_name("kernel_get_rows_q5_1")]]    kernel get_rows_q_t kernel_get_rows_q<block_q5_1,    2, dequantize_q5_1>;
template [[host_name("kernel_get_rows_q8_0")]]    kernel get_rows_q_t kernel_get_rows_q<block_q8_0,    2, dequantize_q8_0>;
template [[host_name("kernel_get_rows_mxfp4")]]   kernel get_rows_q_t kernel_get_rows_q<block_mxfp4,   2, dequantize_mxfp4>;
template [[host_name("kernel_get_rows_nvfp4")]]   kernel get_rows_q_t kernel_get_rows_q<block_nvfp4,   4, dequantize_nvfp4>;
template [[host_name("kernel_get_rows_q2_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q2_K,    QK_NL, dequantize_q2_K>;
template [[host_name("kernel_get_rows_q3_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q3_K,    QK_NL, dequantize_q3_K>;
template [[host_name("kernel_get_rows_q4_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q4_K,    QK_NL, dequantize_q4_K>;
template [[host_name("kernel_get_rows_q5_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q5_K,    QK_NL, dequantize_q5_K>;
template [[host_name("kernel_get_rows_q6_K")]]    kernel get_rows_q_t kernel_get_rows_q<block_q6_K,    QK_NL, dequantize_q6_K>;
template [[host_name("kernel_get_rows_iq2_xxs")]] kernel get_rows_q_t kernel_get_rows_q<block_iq2_xxs, QK_NL, dequantize_iq2_xxs>;
template [[host_name("kernel_get_rows_iq2_xs")]]  kernel get_rows_q_t kernel_get_rows_q<block_iq2_xs,  QK_NL, dequantize_iq2_xs>;
template [[host_name("kernel_get_rows_iq3_xxs")]] kernel get_rows_q_t kernel_get_rows_q<block_iq3_xxs, QK_NL, dequantize_iq3_xxs>;
template [[host_name("kernel_get_rows_iq3_s")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq3_s,   QK_NL, dequantize_iq3_s>;
template [[host_name("kernel_get_rows_iq2_s")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq2_s,   QK_NL, dequantize_iq2_s>;
template [[host_name("kernel_get_rows_iq1_s")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq1_s,   QK_NL, dequantize_iq1_s>;
template [[host_name("kernel_get_rows_iq1_m")]]   kernel get_rows_q_t kernel_get_rows_q<block_iq1_m,   QK_NL, dequantize_iq1_m>;
template [[host_name("kernel_get_rows_iq4_nl")]]  kernel get_rows_q_t kernel_get_rows_q<block_iq4_nl,  2,     dequantize_iq4_nl>;
template [[host_name("kernel_get_rows_iq4_xs")]]  kernel get_rows_q_t kernel_get_rows_q<block_iq4_xs,  QK_NL, dequantize_iq4_xs>;
template [[host_name("kernel_get_rows_tq2_0")]]   kernel get_rows_q_t kernel_get_rows_q<block_tq2_0,   QK_NL, dequantize_tq2_0>;

template<typename TS, typename TI, short QK, typename block_q, void (*quantize_func)(device const float *, device block_q &)>
kernel void kernel_set_rows_q(
        constant ggml_metal_kargs_set_rows & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3                tgpig[[threadgroup_position_in_grid]],
        uint                 tiitg[[thread_index_in_threadgroup]],
        uint3                tptg [[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;

    const int32_t i12 = i03%args.ne12;
    const int32_t i11 = i02%args.ne11;

    const int32_t i01 = tgpig.x*tptg.y + tiitg/tptg.x;
    if (i01 >= args.ne01) {
        return;
    }

    const int32_t i10 = i01;
    const TI      i1  = ((const device TI *) ((const device char *) src1 + i10*args.nb10 + i11*args.nb11 + i12*args.nb12))[0];

          device block_q * dst_row = (      device block_q *) ((      device char *) dst  +  i1*args.nb1  + i02*args.nb2  + i03*args.nb3);
    const device TS      * src_row = (const device TS      *) ((const device char *) src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);

    for (int ind = tiitg%tptg.x; ind < args.nk0; ind += tptg.x) {
        quantize_func(src_row + QK*ind, dst_row[ind]);
    }
}

template<typename TS, typename TI, typename block_q, void (*quantize_func)(device const float *, device block_q &)>
kernel void kernel_set_rows_q32(
        constant ggml_metal_kargs_set_rows & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3                tgpig[[threadgroup_position_in_grid]],
        uint                 tiitg[[thread_index_in_threadgroup]],
        uint3                tptg [[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;

    const int32_t i12 = i03%args.ne12;
    const int32_t i11 = i02%args.ne11;

    const int32_t i01 = tgpig.x*tptg.y + tiitg/tptg.x;
    if (i01 >= args.ne01) {
        return;
    }

    const int32_t i10 = i01;
    const TI      i1  = ((const device TI *) ((const device char *) src1 + i10*args.nb10 + i11*args.nb11 + i12*args.nb12))[0];

          device block_q * dst_row = (      device block_q *) ((      device char *) dst  +  i1*args.nb1  + i02*args.nb2  + i03*args.nb3);
    const device TS      * src_row = (const device TS      *) ((const device char *) src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);

    for (int ind = tiitg%tptg.x; ind < args.nk0; ind += tptg.x) {
        quantize_func(src_row + 32*ind, dst_row[ind]);
    }
}

template<typename TS, typename TI>
kernel void kernel_set_rows_f8_e4m3(
        constant ggml_metal_kargs_set_rows & args,
        device const  void * src0,
        device const  void * src1,
        device       void * dst,
        uint3                tgpig[[threadgroup_position_in_grid]],
        uint                 tiitg[[thread_index_in_threadgroup]],
        uint3                tptg [[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;

    const int32_t i12 = i03%args.ne12;
    const int32_t i11 = i02%args.ne11;

    const int32_t i01 = tgpig.x*tptg.y + tiitg/tptg.x;
    if (i01 >= args.ne01) {
        return;
    }

    const int32_t i10 = i01;
    const TI      i1  = ((const device TI *) ((const device char *) src1 + i10*args.nb10 + i11*args.nb11 + i12*args.nb12))[0];

          device uint8_t * dst_row = (      device uint8_t *) ((      device char *) dst  +  i1*args.nb1  + i02*args.nb2  + i03*args.nb3);
    const device TS      * src_row = (const device TS      *) ((const device char *) src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);

    for (int ind = tiitg%tptg.x; ind < args.nk0; ind += tptg.x) {
        dst_row[ind] = fp32_to_f8_e4m3((float) src_row[ind]);
    }
}

template<typename TS, typename TI, typename TD>
kernel void kernel_set_rows_f(
        constant ggml_metal_kargs_set_rows & args,
        device const  void * src0,
        device const  void * src1,
        device       float * dst,
        uint3                tgpig[[threadgroup_position_in_grid]],
        uint                 tiitg[[thread_index_in_threadgroup]],
        uint3                tptg [[threads_per_threadgroup]]) {
    const int32_t i03 = tgpig.z;
    const int32_t i02 = tgpig.y;

    const int32_t i12 = i03%args.ne12;
    const int32_t i11 = i02%args.ne11;

    const int32_t i01 = tgpig.x*tptg.y + tiitg/tptg.x;
    if (i01 >= args.ne01) {
        return;
    }

    const int32_t i10 = i01;
    const TI      i1  = ((const device TI *) ((const device char *) src1 + i10*args.nb10 + i11*args.nb11 + i12*args.nb12))[0];

          device TD * dst_row = (      device TD *) ((      device char *) dst  +  i1*args.nb1  + i02*args.nb2  + i03*args.nb3);
    const device TS * src_row = (const device TS *) ((const device char *) src0 + i01*args.nb01 + i02*args.nb02 + i03*args.nb03);

    for (int ind = tiitg%tptg.x; ind < args.nk0; ind += tptg.x) {
        dst_row[ind] = (TD) src_row[ind];
    }
}

typedef decltype(kernel_set_rows_f<float, int64_t, float>) set_rows_f_t;

template [[host_name("kernel_set_rows_f32_i64_f32")]]   kernel set_rows_f_t kernel_set_rows_f<float, int64_t, float>;
template [[host_name("kernel_set_rows_f32_i32_f32")]]   kernel set_rows_f_t kernel_set_rows_f<float, int32_t, float>;
template [[host_name("kernel_set_rows_f32_i64_f16")]]   kernel set_rows_f_t kernel_set_rows_f<float, int64_t, half>;
template [[host_name("kernel_set_rows_f32_i32_f16")]]   kernel set_rows_f_t kernel_set_rows_f<float, int32_t, half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_set_rows_f32_i64_bf16")]]  kernel set_rows_f_t kernel_set_rows_f<float, int64_t, bfloat>;
template [[host_name("kernel_set_rows_f32_i32_bf16")]]  kernel set_rows_f_t kernel_set_rows_f<float, int32_t, bfloat>;
#endif

template [[host_name("kernel_set_rows_f16_i64_f16")]]   kernel set_rows_f_t kernel_set_rows_f<half, int64_t, half>;
template [[host_name("kernel_set_rows_f16_i32_f16")]]   kernel set_rows_f_t kernel_set_rows_f<half, int32_t, half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_set_rows_bf16_i64_bf16")]] kernel set_rows_f_t kernel_set_rows_f<bfloat, int64_t, bfloat>;
template [[host_name("kernel_set_rows_bf16_i32_bf16")]] kernel set_rows_f_t kernel_set_rows_f<bfloat, int32_t, bfloat>;
#endif

typedef decltype(kernel_set_rows_f8_e4m3<float, int64_t>) set_rows_f8_e4m3_t;

template [[host_name("kernel_set_rows_f32_i64_f8_e4m3")]]   kernel set_rows_f8_e4m3_t kernel_set_rows_f8_e4m3<float,  int64_t>;
template [[host_name("kernel_set_rows_f32_i32_f8_e4m3")]]   kernel set_rows_f8_e4m3_t kernel_set_rows_f8_e4m3<float,  int32_t>;
template [[host_name("kernel_set_rows_f16_i64_f8_e4m3")]]   kernel set_rows_f8_e4m3_t kernel_set_rows_f8_e4m3<half,   int64_t>;
template [[host_name("kernel_set_rows_f16_i32_f8_e4m3")]]   kernel set_rows_f8_e4m3_t kernel_set_rows_f8_e4m3<half,   int32_t>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_set_rows_bf16_i64_f8_e4m3")]] kernel set_rows_f8_e4m3_t kernel_set_rows_f8_e4m3<bfloat, int64_t>;
template [[host_name("kernel_set_rows_bf16_i32_f8_e4m3")]] kernel set_rows_f8_e4m3_t kernel_set_rows_f8_e4m3<bfloat, int32_t>;
#endif

typedef decltype(kernel_set_rows_q32<float, int64_t, block_q8_0, quantize_q8_0>) set_rows_q32_t;

template [[host_name("kernel_set_rows_f32_i64_q8_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_q8_0,   quantize_q8_0>;
template [[host_name("kernel_set_rows_f32_i32_q8_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_q8_0,   quantize_q8_0>;
template [[host_name("kernel_set_rows_f32_i64_q4_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_q4_0,   quantize_q4_0>;
template [[host_name("kernel_set_rows_f32_i32_q4_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_q4_0,   quantize_q4_0>;
template [[host_name("kernel_set_rows_f32_i64_q4_1")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_q4_1,   quantize_q4_1>;
template [[host_name("kernel_set_rows_f32_i32_q4_1")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_q4_1,   quantize_q4_1>;
template [[host_name("kernel_set_rows_f32_i64_q5_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_q5_0,   quantize_q5_0>;
template [[host_name("kernel_set_rows_f32_i32_q5_0")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_q5_0,   quantize_q5_0>;
template [[host_name("kernel_set_rows_f32_i64_q5_1")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_q5_1,   quantize_q5_1>;
template [[host_name("kernel_set_rows_f32_i32_q5_1")]]   kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_q5_1,   quantize_q5_1>;
template [[host_name("kernel_set_rows_f32_i64_iq4_nl")]] kernel set_rows_q32_t kernel_set_rows_q32<float, int64_t, block_iq4_nl, quantize_iq4_nl>;
template [[host_name("kernel_set_rows_f32_i32_iq4_nl")]] kernel set_rows_q32_t kernel_set_rows_q32<float, int32_t, block_iq4_nl, quantize_iq4_nl>;

typedef decltype(kernel_set_rows_q<float, int64_t, QK_K, block_tq2_0, quantize_tq2_0>) set_rows_qK_t;

template [[host_name("kernel_set_rows_f32_i64_tq2_0")]]  kernel set_rows_qK_t kernel_set_rows_q<float, int64_t, QK_K, block_tq2_0, quantize_tq2_0>;
template [[host_name("kernel_set_rows_f32_i32_tq2_0")]]  kernel set_rows_qK_t kernel_set_rows_q<float, int32_t, QK_K, block_tq2_0, quantize_tq2_0>;


// a transposed f32 view into a contiguous tensor, 32x32 tiles through threadgroup memory: the reads run along the
// source rows and the writes along the destination rows, where the element-wise copy strides one of them
kernel void kernel_cpy_transpose_f32(
        constant ggml_metal_kargs_cpy & args,
        device  const char * src0,
        device        char * dst,
        threadgroup  float * tile [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]]) {
    const int b0 = tgpig.x*32;
    const int b1 = tgpig.y*32;
    const int i2 = tgpig.z % args.ne02;
    const int i3 = tgpig.z / args.ne02;
    const int tx = tpitg.x;
    const int ty = tpitg.y;

    // src(i0, i1) with i1 contiguous
    FOR_UNROLL (short k = 0; k < 32; k += 8) {
        const int i0 = b0 + ty + k;
        const int i1 = b1 + tx;
        tile[(ty + k)*33 + tx] = i0 < args.ne00 && i1 < args.ne01 ?
            *(device const float *) (src0 + i3*args.nb03 + i2*args.nb02 + (uint64_t) i1*args.nb01 + (uint64_t) i0*args.nb00) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short k = 0; k < 32; k += 8) {
        const int i0 = b0 + tx;
        const int i1 = b1 + ty + k;
        if (i0 < args.ne00 && i1 < args.ne01) {
            // dst is contiguous but may have another shape, so the element goes to its linear index
            ((device float *) dst)[(((int64_t) i3*args.ne02 + i2)*args.ne01 + i1)*args.ne00 + i0] = tile[tx*33 + ty + k];
        }
    }
}

// concat along dim 0 of a few leading columns and a transposed f32 view: the view goes through the same 32x32 tiles
kernel void kernel_concat_t0_f32(
        constant ggml_metal_kargs_concat & args,
        device  const char * src0,
        device  const char * src1,
        device        char * dst,
        threadgroup  float * tile [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]]) {
    const int b0 = tgpig.x*32;
    const int b1 = tgpig.y*32;
    const int i2 = tgpig.z % args.ne2;
    const int i3 = tgpig.z / args.ne2;
    const int tx = tpitg.x;
    const int ty = tpitg.y;

    device char * drow = dst + i3*args.nb3 + i2*args.nb2;

    if (tgpig.x == 0) {
        for (int e = ty*32 + tx; e < 32*args.ne00; e += 256) {
            const int i1 = b1 + e/args.ne00;
            const int j  = e%args.ne00;
            if (i1 < args.ne1) {
                *(device float *) (drow + (uint64_t) i1*args.nb1 + (uint64_t) j*args.nb0) =
                    *(device const float *) (src0 + i3*args.nb03 + i2*args.nb02 + (uint64_t) i1*args.nb01 + (uint64_t) j*args.nb00);
            }
        }
    }

    FOR_UNROLL (short k = 0; k < 32; k += 8) {
        const int j0 = b0 + ty + k;
        const int i1 = b1 + tx;
        tile[(ty + k)*33 + tx] = j0 < args.ne10 && i1 < args.ne1 ?
            *(device const float *) (src1 + i3*args.nb13 + i2*args.nb12 + (uint64_t) i1*args.nb11 + (uint64_t) j0*args.nb10) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short k = 0; k < 32; k += 8) {
        const int j0 = b0 + tx;
        const int i1 = b1 + ty + k;
        if (j0 < args.ne10 && i1 < args.ne1) {
            *(device float *) (drow + (uint64_t) i1*args.nb1 + (uint64_t) (args.ne00 + j0)*args.nb0) = tile[tx*33 + ty + k];
        }
    }
}

// Fused QSA k-pool update: gather kpool raw keys -> mean -> RMSNorm + weight -> RoPE -> scatter pooled key.
// One 64-thread threadgroup per new pool; avoids wave-width-specific simd_sum so wave32 and wave64 match.
static inline float kpool_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0/2 - low) / max(0.001f, high - low);
    return 1.0f - min(1.0f, max(0.0f, y));
}

static inline float kpool_rope_yarn_corr_factor(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * log(n_ctx_orig / (n_rot * 2.0f * M_PI_F)) / (2.0f * log(base));
}

static inline void kpool_rope_yarn_corr_dims(
        int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, thread float dims[2]) {
    dims[0] = max(0.0f,          floor(kpool_rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_fast, freq_base)));
    dims[1] = min(n_dims - 1.0f, ceil (kpool_rope_yarn_corr_factor(n_dims, n_ctx_orig, beta_slow, freq_base)));
}

static inline void kpool_rope_yarn(
        float theta_extrap, float freq_scale, float corr_dims[2], int i0, float ext_factor, float mscale,
        thread float * cos_theta, thread float * sin_theta) {
    const float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        const float ramp_mix = kpool_rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        mscale *= 1.0f + 0.1f * log(1.0f / freq_scale);
    }
    *cos_theta = cos(theta) * mscale;
    *sin_theta = sin(theta) * mscale;
}

template <typename T>
static inline float kpool_load_elem(device const char * row, int d);

template <>
inline float kpool_load_elem<half>(device const char * row, int d) {
    return (float) ((device const half *) row)[d];
}

template <>
inline float kpool_load_elem<float>(device const char * row, int d) {
    return ((device const float *) row)[d];
}

template <>
inline float kpool_load_elem<bf16e>(device const char * row, int d) {
    return (float) ((device const bf16e *) row)[d];
}

template <>
inline float kpool_load_elem<uint8_t>(device const char * row, int d) {
    return f8_e4m3_to_fp32(((device const uint8_t *) row)[d]);
}

template <>
inline float kpool_load_elem<block_q8_0>(device const char * row, int d) {
    device const block_q8_0 * blk = (device const block_q8_0 *) row + (d >> 5);
    return (float) blk->d * (float) blk->qs[d & 31];
}

template <>
inline float kpool_load_elem<block_q4_0>(device const char * row, int d) {
    device const block_q4_0 * blk = (device const block_q4_0 *) row + (d >> 5);
    const int j = d & 31;
    const uint8_t b = blk->qs[j & 15];
    const int q = (j < 16 ? (int) (b & 0x0F) : (int) (b >> 4)) - 8;
    return (float) blk->d * (float) q;
}

template <typename T>
static inline void kpool_store_row(device char * dst_row, threadgroup const float * s_vec, int idx_dim, int tid);

template <>
inline void kpool_store_row<half>(device char * dst_row, threadgroup const float * s_vec, int idx_dim, int tid) {
    device half * out = (device half *) dst_row;
    for (int d = tid; d < idx_dim; d += 64) {
        out[d] = (half) s_vec[d];
    }
}

template <>
inline void kpool_store_row<float>(device char * dst_row, threadgroup const float * s_vec, int idx_dim, int tid) {
    device float * out = (device float *) dst_row;
    for (int d = tid; d < idx_dim; d += 64) {
        out[d] = s_vec[d];
    }
}

template <>
inline void kpool_store_row<bf16e>(device char * dst_row, threadgroup const float * s_vec, int idx_dim, int tid) {
    device bf16e * out = (device bf16e *) dst_row;
    for (int d = tid; d < idx_dim; d += 64) {
        out[d] = bf16e(s_vec[d]);
    }
}

template <>
inline void kpool_store_row<uint8_t>(device char * dst_row, threadgroup const float * s_vec, int idx_dim, int tid) {
    device uint8_t * out = (device uint8_t *) dst_row;
    for (int d = tid; d < idx_dim; d += 64) {
        out[d] = fp32_to_f8_e4m3(s_vec[d]);
    }
}

template <>
inline void kpool_store_row<block_q8_0>(device char * dst_row, threadgroup const float * s_vec, int idx_dim, int tid) {
#pragma METAL fp math_mode(safe)
    device block_q8_0 * out = (device block_q8_0 *) dst_row;
    for (int ib = tid; ib < idx_dim/32; ib += 64) {
        threadgroup const float * src = s_vec + ib*32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = MAX(amax, fabs(src[j]));
        }
        const float d  = amax / 127.0f;
        const float id = d ? 1.0f/d : 0.0f;
        out[ib].d = d;
        for (int j = 0; j < 32; ++j) {
            out[ib].qs[j] = round(src[j]*id);
        }
    }
}

template <>
inline void kpool_store_row<block_q4_0>(device char * dst_row, threadgroup const float * s_vec, int idx_dim, int tid) {
#pragma METAL fp math_mode(safe)
    device block_q4_0 * out = (device block_q4_0 *) dst_row;
    for (int ib = tid; ib < idx_dim/32; ib += 64) {
        threadgroup const float * src = s_vec + ib*32;
        float amax = 0.0f;
        float vmax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = src[j];
            if (amax < fabs(v)) {
                amax = fabs(v);
                vmax = v;
            }
        }
        const float d  = vmax / -8.0f;
        const float id = d ? 1.0f/d : 0.0f;
        out[ib].d = d;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xi0 = MIN(15, (int8_t)(src[j     ]*id + 8.5f));
            const uint8_t xi1 = MIN(15, (int8_t)(src[j + 16]*id + 8.5f));
            out[ib].qs[j] = xi0 | (xi1 << 4);
        }
    }
}

template <typename T, typename TI>
kernel void kernel_kpool_update(
        constant ggml_metal_kargs_kpool_update & args,
        device const char    * key_gate,
        device const int32_t * new_pool_idxs,
        device const float   * w_norm,
        device const int32_t * new_pool_pos,
        device const float   * freq_factors,
        device const TI      * new_pool_rep,
        device       char    * pooled,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int ip  = (int) tgpig.x;
    const int tid = (int) tiitg;
    if (ip >= args.n_new) {
        return;
    }

    threadgroup float s_vec[256];
    threadgroup float s_red[64];

    int32_t idxs[8];
    bool all_same = true;
    idxs[0] = new_pool_idxs[ip*args.kpool];
    for (int k = 1; k < args.kpool; ++k) {
        idxs[k] = new_pool_idxs[ip*args.kpool + k];
        if (idxs[k] != idxs[0]) {
            all_same = false;
        }
    }

    float ss = 0.0f;
    for (int d = tid; d < args.idx_dim; d += 64) {
        float sum;
        if (all_same) {
            const float v0 = kpool_load_elem<T>(key_gate + (uint64_t) idxs[0]*args.src_nb1, d);
            sum = v0;
            for (int k = 1; k < args.kpool; ++k) {
                sum += v0;
            }
        } else {
            sum = kpool_load_elem<T>(key_gate + (uint64_t) idxs[0]*args.src_nb1, d);
            for (int k = 1; k < args.kpool; ++k) {
                sum += kpool_load_elem<T>(key_gate + (uint64_t) idxs[k]*args.src_nb1, d);
            }
        }
        const float v = sum * args.scale;
        s_vec[d] = v;
        ss += v * v;
    }

    s_red[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int o = 32; o > 0; o >>= 1) {
        if (tid < o) {
            s_red[tid] += s_red[tid + o];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float rms_scale = rsqrt(s_red[0] / (float) args.idx_dim + args.eps);
    for (int d = tid; d < args.idx_dim; d += 64) {
        s_vec[d] = s_vec[d] * rms_scale * w_norm[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float corr_dims[2];
    kpool_rope_yarn_corr_dims(args.n_dims, args.n_ctx_orig, args.freq_base, args.beta_fast, args.beta_slow, corr_dims);
    const float inv_ndims = -1.0f / args.n_dims;

    for (int i0 = 2*tid; i0 < args.idx_dim; i0 += 128) {
        if (i0 >= args.n_offs && i0 < args.n_offs + args.n_dims) {
            const int iw = i0 - args.n_offs;
            const int ic = iw / 2;

            float theta_base;
            if (args.rope_mode <= 1) {
                theta_base = (float) new_pool_pos[ip];
            } else {
                const int sect_dims = args.sect_0 + args.sect_1 + args.sect_2 + args.sect_3;
                const int sec_w01   = args.sect_0 + args.sect_1;
                const int sec_w012  = args.sect_0 + args.sect_1 + args.sect_2;
                const int sector    = ic % sect_dims;
                if (args.rope_mode == 3) {
                    if (sector % 3 == 1 && sector < 3*args.sect_1) {
                        theta_base = (float) new_pool_pos[ip + args.n_new*1];
                    } else if (sector % 3 == 2 && sector < 3*args.sect_2) {
                        theta_base = (float) new_pool_pos[ip + args.n_new*2];
                    } else if (sector % 3 == 0 && sector < 3*args.sect_0) {
                        theta_base = (float) new_pool_pos[ip + args.n_new*0];
                    } else {
                        theta_base = (float) new_pool_pos[ip + args.n_new*3];
                    }
                } else {
                    if (sector < args.sect_0) {
                        theta_base = (float) new_pool_pos[ip];
                    } else if (sector < sec_w01) {
                        theta_base = (float) new_pool_pos[ip + args.n_new*1];
                    } else if (sector < sec_w012) {
                        theta_base = (float) new_pool_pos[ip + args.n_new*2];
                    } else {
                        theta_base = (float) new_pool_pos[ip + args.n_new*3];
                    }
                }
            }

            const float theta = theta_base * pow(args.freq_base, inv_ndims*iw);
            const float ff    = args.has_ff ? freq_factors[ic] : 1.0f;
            float cos_theta;
            float sin_theta;
            kpool_rope_yarn(theta/ff, args.freq_scale, corr_dims, iw, args.ext_factor, args.attn_factor, &cos_theta, &sin_theta);

            if (args.rope_mode == 0) {
                const float x0 = s_vec[i0 + 0];
                const float x1 = s_vec[i0 + 1];
                s_vec[i0 + 0] = x0*cos_theta - x1*sin_theta;
                s_vec[i0 + 1] = x0*sin_theta + x1*cos_theta;
            } else {
                const int p0 = args.n_offs + ic;
                const int p1 = p0 + args.n_dims/2;
                const float x0 = s_vec[p0];
                const float x1 = s_vec[p1];
                s_vec[p0] = x0*cos_theta - x1*sin_theta;
                s_vec[p1] = x0*sin_theta + x1*cos_theta;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const TI rep = new_pool_rep[ip];
    kpool_store_row<T>(pooled + (uint64_t) rep*args.dst_nb1, s_vec, args.idx_dim, tid);
}

typedef decltype(kernel_kpool_update<half, int64_t>) kernel_kpool_update_i64_t;
typedef decltype(kernel_kpool_update<half, int32_t>) kernel_kpool_update_i32_t;

#define KPOOL_UPDATE_INST(nm, T) \
template [[host_name("kernel_kpool_update_" nm "_i64")]] kernel kernel_kpool_update_i64_t kernel_kpool_update<T, int64_t>; \
template [[host_name("kernel_kpool_update_" nm "_i32")]] kernel kernel_kpool_update_i32_t kernel_kpool_update<T, int32_t>;

KPOOL_UPDATE_INST("f16",     half)
KPOOL_UPDATE_INST("f32",     float)
KPOOL_UPDATE_INST("bf16e",   bf16e)
KPOOL_UPDATE_INST("f8_e4m3", uint8_t)
KPOOL_UPDATE_INST("q8_0",    block_q8_0)
KPOOL_UPDATE_INST("q4_0",    block_q4_0)
#undef KPOOL_UPDATE_INST
