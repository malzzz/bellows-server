#include "common.h"

constant bool FC_norm_use_scale [[function_constant(FC_NORM + 0)]];

// F == 1 : norm (no fuse)
// F == 2 : norm + mul
// F == 3 : norm + mul + add
template <typename T, short F>
kernel void kernel_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    T sumft(0.0f);

    float sumf = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumft += x[i00];
    }
    sumf = dot(sumft, T(1.0f));
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean = sumf/args.ne00;

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        y[i00] = x[i00] - mean;
        sumf += dot(y[i00], y[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float variance = sumf/args.ne00;

    const float scale = 1.0f/sqrt(variance + args.eps);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (y[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (y[i00]*scale) * args.scale;
            } else {
                y[i00] = (y[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (y[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_norm_fuse_impl<float4, 1>) kernel_norm_fuse_t;

template [[host_name("kernel_norm_f32")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 1>;
template [[host_name("kernel_norm_mul_f32")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 2>;
template [[host_name("kernel_norm_mul_add_f32")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float, 3>;

template [[host_name("kernel_norm_f32_4")]]         kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_norm_mul_f32_4")]]     kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_norm_mul_add_f32_4")]] kernel kernel_norm_fuse_t kernel_norm_fuse_impl<float4, 3>;

// F == 1 : rms_norm (no fuse)
// F == 2 : rms_norm + mul
// F == 3 : rms_norm + mul + add
template <typename T, short F>
kernel void kernel_rms_norm_fuse_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src0 + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);

    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float mean  = sumf/args.ne00;
    const float scale = 1.0f/sqrt(mean + args.eps);

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    for (int i00 = tpitg.x; i00 < args.ne00_t; i00 += ntg.x) {
        if (F == 1) {
            y[i00] = (x[i00]*scale);
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[i00] = (x[i00]*scale) * args.scale;
            } else {
                y[i00] = (x[i00]*scale)*f0[i00];
            }
        }
        if (F == 3) {
            y[i00] = (x[i00]*scale)*f0[i00] + f1[i00];
        }
    }
}

typedef decltype(kernel_rms_norm_fuse_impl<float4, 1>) kernel_rms_norm_fuse_t;

template [[host_name("kernel_rms_norm_f32")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 1>;
template [[host_name("kernel_rms_norm_mul_f32")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float, 3>;

template [[host_name("kernel_rms_norm_f32_4")]]         kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 1>;
template [[host_name("kernel_rms_norm_mul_f32_4")]]     kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32_4")]] kernel kernel_rms_norm_fuse_t kernel_rms_norm_fuse_impl<float4, 3>;

// Single SIMD-group fast path (ne00_t <= simd_width): zero LDS, zero barriers, single read of x.
template <typename T, short F>
kernel void kernel_rms_norm_fuse_1sg_impl(
        constant ggml_metal_kargs_norm & args,
        device const char * src0,
        device const char * src1_0,
        device const char * src1_1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]]) {
    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x  = (device const T *) (src0   + i03*args.nbf3[0] + i02*args.nbf2[0] + i01*args.nbf1[0]);
    device const T * f0 = (device const T *) (src1_0 + (i03%args.nef3[1])*args.nbf3[1] + (i02%args.nef2[1])*args.nbf2[1] + (i01%args.nef1[1])*args.nbf1[1]);
    device const T * f1 = (device const T *) (src1_1 + (i03%args.nef3[2])*args.nbf3[2] + (i02%args.nef2[2])*args.nbf2[2] + (i01%args.nef1[2])*args.nbf1[2]);

    T xv(0.0f);
    float sumf = 0.0f;
    if ((int) tpitg.x < args.ne00_t) {
        xv = x[tpitg.x];
        sumf = dot(xv, xv);
    }
    sumf = simd_sum(sumf);

    const float mean  = sumf / args.ne00;
    const float scale = 1.0f / sqrt(mean + args.eps);

    device T * y = (device T *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);
    if ((int) tpitg.x < args.ne00_t) {
        if (F == 1) {
            y[tpitg.x] = xv * scale;
        }
        if (F == 2) {
            if (FC_norm_use_scale) {
                y[tpitg.x] = (xv * scale) * args.scale;
            } else {
                y[tpitg.x] = (xv * scale) * f0[tpitg.x];
            }
        }
        if (F == 3) {
            y[tpitg.x] = (xv * scale) * f0[tpitg.x] + f1[tpitg.x];
        }
    }
}

typedef decltype(kernel_rms_norm_fuse_1sg_impl<float4, 1>) kernel_rms_norm_fuse_1sg_t;

template [[host_name("kernel_rms_norm_f32_1sg")]]           kernel kernel_rms_norm_fuse_1sg_t kernel_rms_norm_fuse_1sg_impl<float,  1>;
template [[host_name("kernel_rms_norm_mul_f32_1sg")]]       kernel kernel_rms_norm_fuse_1sg_t kernel_rms_norm_fuse_1sg_impl<float,  2>;
template [[host_name("kernel_rms_norm_mul_add_f32_1sg")]]   kernel kernel_rms_norm_fuse_1sg_t kernel_rms_norm_fuse_1sg_impl<float,  3>;

template [[host_name("kernel_rms_norm_f32_4_1sg")]]         kernel kernel_rms_norm_fuse_1sg_t kernel_rms_norm_fuse_1sg_impl<float4, 1>;
template [[host_name("kernel_rms_norm_mul_f32_4_1sg")]]     kernel kernel_rms_norm_fuse_1sg_t kernel_rms_norm_fuse_1sg_impl<float4, 2>;
template [[host_name("kernel_rms_norm_mul_add_f32_4_1sg")]] kernel kernel_rms_norm_fuse_1sg_t kernel_rms_norm_fuse_1sg_impl<float4, 3>;

template <typename T0, typename T>
kernel void kernel_l2_norm_impl(
        constant ggml_metal_kargs_l2_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    device const T0 * x = (device const T0 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       T  * y = (device       T  *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float sumf = 0.0f;

    // parallel sum
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        sumf += dot(x[i00], x[i00]);
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f/max(sqrt(sumf), args.eps);

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        y[i00] = x[i00] * scale;
    }
}

typedef decltype(kernel_l2_norm_impl<float, float>) kernel_l2_norm_t;

template [[host_name("kernel_l2_norm_f32_f32")]]   kernel kernel_l2_norm_t kernel_l2_norm_impl<float,  float>;
template [[host_name("kernel_l2_norm_f32_f32_4")]] kernel kernel_l2_norm_t kernel_l2_norm_impl<float4, float4>;

template <typename T>
static inline void l2_norm_scale_body(
        constant ggml_metal_kargs_l2_norm_scale & args,
        device const char * src0,
        device const char * src1,
        uint3   tgpig,
        ushort3 tpitg,
        ushort3 ntg,
        thread T & v_reg,
        thread float & sumf) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    device const T * x = (device const T *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device const T * m = (device const T *) (src1 + (i03%args.ne13)*args.nb13 + (i02%args.ne12)*args.nb12 + (i01%args.ne11)*args.nb11);

    sumf = 0.0f;
    v_reg = T(0.0f);

    if (args.ne00 <= (int) ntg.x) {
        const int i00 = tpitg.x;
        if (i00 < args.ne00) {
            v_reg = x[i00];
            if (args.has_mul) {
                v_reg *= m[i00];
            }
            sumf = dot(v_reg, v_reg);
        }
    } else {
        for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
            T v = x[i00];
            if (args.has_mul) {
                v *= m[i00];
            }
            sumf += dot(v, v);
        }
    }

    sumf = simd_sum(sumf);
}

template <typename T>
static inline void l2_norm_scale_store(
        constant ggml_metal_kargs_l2_norm_scale & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        uint3   tgpig,
        ushort3 tpitg,
        ushort3 ntg,
        T       v_reg,
        float   sumf) {
    const int i03 = tgpig.z;
    const int i02 = tgpig.y;
    const int i01 = tgpig.x;

    device const T * x = (device const T *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device const T * m = (device const T *) (src1 + (i03%args.ne13)*args.nb13 + (i02%args.ne12)*args.nb12 + (i01%args.ne11)*args.nb11);
    device       T * y = (device       T *) (dst  + i03*args.nb3  + i02*args.nb2  + i01*args.nb1);

    float scale = args.out_scale / max(sqrt(sumf), args.eps);
    if (args.has_tau) {
        scale *= *(device const float *) (src2 + (uint64_t) (i03 % args.ne23) * args.nb23
                                               + (uint64_t) (i02 % args.ne22) * args.nb22
                                               + (uint64_t) (i01 % args.ne21) * args.nb21);
    }

    if (args.ne00 <= (int) ntg.x) {
        const int i00 = tpitg.x;
        if (i00 < args.ne00) {
            y[i00] = v_reg * scale;
        }
    } else {
        for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
            T v = x[i00];
            if (args.has_mul) {
                v *= m[i00];
            }
            y[i00] = v * scale;
        }
    }
}

template <typename T>
kernel void kernel_l2_norm_scale_1sg_impl(
        constant ggml_metal_kargs_l2_norm_scale & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    T v_reg;
    float sumf;
    l2_norm_scale_body<T>(args, src0, src1, tgpig, tpitg, ntg, v_reg, sumf);
    l2_norm_scale_store<T>(args, src0, src1, src2, dst, tgpig, tpitg, ntg, v_reg, sumf);
}

template <typename T>
kernel void kernel_l2_norm_scale_impl(
        constant ggml_metal_kargs_l2_norm_scale & args,
        device const char * src0,
        device const char * src1,
        device const char * src2,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    T v_reg;
    float sumf;
    l2_norm_scale_body<T>(args, src0, src1, tgpig, tpitg, ntg, v_reg, sumf);

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum(shmem_f32[tiisg]);

    l2_norm_scale_store<T>(args, src0, src1, src2, dst, tgpig, tpitg, ntg, v_reg, sumf);
}

typedef decltype(kernel_l2_norm_scale_1sg_impl<float>) kernel_l2_norm_scale_1sg_t;
typedef decltype(kernel_l2_norm_scale_impl<float>)     kernel_l2_norm_scale_t;

template [[host_name("kernel_l2_norm_scale_f32_1sg")]]   kernel kernel_l2_norm_scale_1sg_t kernel_l2_norm_scale_1sg_impl<float>;
template [[host_name("kernel_l2_norm_scale_f32_4_1sg")]] kernel kernel_l2_norm_scale_1sg_t kernel_l2_norm_scale_1sg_impl<float4>;
template [[host_name("kernel_l2_norm_scale_f32")]]       kernel kernel_l2_norm_scale_t     kernel_l2_norm_scale_impl<float>;
template [[host_name("kernel_l2_norm_scale_f32_4")]]     kernel kernel_l2_norm_scale_t     kernel_l2_norm_scale_impl<float4>;

template <typename T>
kernel void kernel_concat_rms_norm_1sg_impl(
        constant ggml_metal_kargs_concat_rms_norm & args,
        device const char * src_a,
        device const char * src_b,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int i01 = tgpig.x;
    const int i02 = tgpig.y;

    device const T * x = i01 < args.ne01_a
        ? (device const T *) (src_a + (uint64_t) i02 * args.nb_a2 + (uint64_t) i01 * args.nb_a1)
        : (device const T *) (src_b + (uint64_t) i02 * args.nb_b2 + (uint64_t) (i01 - args.ne01_a) * args.nb_b1);
    device       T * y = (device T *) (dst + (uint64_t) i02 * args.nb_d2 + (uint64_t) i01 * args.nb_d1);

    float sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        const T v = x[i00];
        sumf += dot(v, v);
    }

    sumf = simd_sum(sumf);

    const int n_elem = sizeof(T) == sizeof(float4) ? args.ne00 * 4 : args.ne00;
    const float scale = 1.0f / sqrt(sumf / (float) n_elem + args.eps);

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        y[i00] = x[i00] * scale;
    }
}

template <typename T>
kernel void kernel_concat_rms_norm_impl(
        constant ggml_metal_kargs_concat_rms_norm & args,
        device const char * src_a,
        device const char * src_b,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int i01 = tgpig.x;
    const int i02 = tgpig.y;

    device const T * x = i01 < args.ne01_a
        ? (device const T *) (src_a + (uint64_t) i02 * args.nb_a2 + (uint64_t) i01 * args.nb_a1)
        : (device const T *) (src_b + (uint64_t) i02 * args.nb_b2 + (uint64_t) (i01 - args.ne01_a) * args.nb_b1);
    device       T * y = (device T *) (dst + (uint64_t) i02 * args.nb_d2 + (uint64_t) i01 * args.nb_d1);

    float sumf = 0.0f;
    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        const T v = x[i00];
        sumf += dot(v, v);
    }

    sumf = simd_sum(sumf);

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum(shmem_f32[tiisg]);

    const int n_elem = sizeof(T) == sizeof(float4) ? args.ne00 * 4 : args.ne00;
    const float scale = 1.0f / sqrt(sumf / (float) n_elem + args.eps);

    for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
        y[i00] = x[i00] * scale;
    }
}

typedef decltype(kernel_concat_rms_norm_1sg_impl<float>) kernel_concat_rms_norm_1sg_t;
typedef decltype(kernel_concat_rms_norm_impl<float>)     kernel_concat_rms_norm_t;

template [[host_name("kernel_concat_rms_norm_f32_1sg")]]   kernel kernel_concat_rms_norm_1sg_t kernel_concat_rms_norm_1sg_impl<float>;
template [[host_name("kernel_concat_rms_norm_f32_4_1sg")]] kernel kernel_concat_rms_norm_1sg_t kernel_concat_rms_norm_1sg_impl<float4>;
template [[host_name("kernel_concat_rms_norm_f32")]]       kernel kernel_concat_rms_norm_t     kernel_concat_rms_norm_impl<float>;
template [[host_name("kernel_concat_rms_norm_f32_4")]]     kernel kernel_concat_rms_norm_t     kernel_concat_rms_norm_impl<float4>;

inline float4 concat_rms_load4(device const float  * p, int k) { return *(device const float4  *) (p + k); }
inline float4 concat_rms_load4(device const half   * p, int k) { return float4(*(device const half4   *) (p + k)); }
#if defined(GGML_METAL_HAS_BF16)
inline float4 concat_rms_load4(device const bfloat * p, int k) { return float4(*(device const bfloat4 *) (p + k)); }
#endif
inline float4 concat_rms_load4(device const bf16e  * p, int k) { return float4(*(device const bf16e4  *) (p + k)); }

// fused concat(a, b, dim=1) + rms_norm + reshape + mul_mat(w) in one pass (up to 4 simdgroups/row)
template <typename TW>
kernel void kernel_concat_rms_mm_t_f32_impl(
        constant ggml_metal_kargs_concat_rms_mm & args,
        device const char * src_a,
        device const char * src_b,
        device const char * src_w,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgptg[[threads_per_simdgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int r = (int) tgpig.x;
    const int t = (int) tgpig.y;

    device const float * pa = (device const float *) (src_a + (uint64_t) t * args.nb_a2);
    device const float * pb = (device const float *) (src_b + (uint64_t) t * args.nb_b2);
    device const TW    * wa = (device const TW    *) (src_w + (uint64_t) r * args.nb_w1);
    device const TW    * wb = wa + args.d;

    float ss_a  = 0.0f;
    float ss_b  = 0.0f;
    float dot_a = 0.0f;
    float dot_b = 0.0f;

    for (int k = (int) tpitg.x * 4; k < args.d; k += (int) ntg.x * 4) {
        const float4 xa = float4(pa[k], pa[k + 1], pa[k + 2], pa[k + 3]);
        const float4 xb = float4(pb[k], pb[k + 1], pb[k + 2], pb[k + 3]);
        const float4 va = concat_rms_load4(wa, k);
        const float4 vb = concat_rms_load4(wb, k);
        ss_a  += dot(xa, xa);
        ss_b  += dot(xb, xb);
        dot_a += dot(va, xa);
        dot_b += dot(vb, xb);
    }

    ss_a  = simd_sum(ss_a);
    ss_b  = simd_sum(ss_b);
    dot_a = simd_sum(dot_a);
    dot_b = simd_sum(dot_b);

    threadgroup float sm[128];
    if (tiisg == 0) {
        sm[sgitg * 4 + 0] = ss_a;
        sm[sgitg * 4 + 1] = ss_b;
        sm[sgitg * 4 + 2] = dot_a;
        sm[sgitg * 4 + 3] = dot_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg == 0) {
        const ushort nsg = ntg.x / sgptg;
        float ta = 0.0f, tb = 0.0f, da = 0.0f, db = 0.0f;
        for (ushort s = 0; s < nsg; ++s) {
            ta += sm[s * 4 + 0];
            tb += sm[s * 4 + 1];
            da += sm[s * 4 + 2];
            db += sm[s * 4 + 3];
        }
        const float sa = 1.0f / sqrt(ta / (float) args.d + args.eps);
        const float sb = 1.0f / sqrt(tb / (float) args.d + args.eps);
        device float * dst_t = (device float *) (dst + (uint64_t) t * args.nb_d1);
        dst_t[r] = da * sa + db * sb;
    }
}

typedef decltype(kernel_concat_rms_mm_t_f32_impl<float>) kernel_concat_rms_mm_f32_t;
typedef decltype(kernel_concat_rms_mm_t_f32_impl<half>)  kernel_concat_rms_mm_f16_t;
template [[host_name("kernel_concat_rms_mm_f32_f32")]]   kernel kernel_concat_rms_mm_f32_t kernel_concat_rms_mm_t_f32_impl<float>;
template [[host_name("kernel_concat_rms_mm_f16_f32")]]   kernel kernel_concat_rms_mm_f16_t kernel_concat_rms_mm_t_f32_impl<half>;
#if defined(GGML_METAL_HAS_BF16)
typedef decltype(kernel_concat_rms_mm_t_f32_impl<bfloat>) kernel_concat_rms_mm_bf16_t;
template [[host_name("kernel_concat_rms_mm_bf16_f32")]]  kernel kernel_concat_rms_mm_bf16_t kernel_concat_rms_mm_t_f32_impl<bfloat>;
#endif
typedef decltype(kernel_concat_rms_mm_t_f32_impl<bf16e>) kernel_concat_rms_mm_bf16e_t;
template [[host_name("kernel_concat_rms_mm_bf16e_f32")]] kernel kernel_concat_rms_mm_bf16e_t kernel_concat_rms_mm_t_f32_impl<bf16e>;

struct concat_rms_q8_0_blk {
    half   d;
    int8_t qs[32];
};

kernel void kernel_concat_rms_mm_q8_0_f32(
        constant ggml_metal_kargs_concat_rms_mm & args,
        device const char * src_a,
        device const char * src_b,
        device const char * src_w,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgptg[[threads_per_simdgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int r  = (int) tgpig.x;
    const int t  = (int) tgpig.y;
    const int nb = args.d >> 5;

    device const float * pa = (device const float *) (src_a + (uint64_t) t * args.nb_a2);
    device const float * pb = (device const float *) (src_b + (uint64_t) t * args.nb_b2);
    device const concat_rms_q8_0_blk * wa = (device const concat_rms_q8_0_blk *) (src_w + (uint64_t) r * args.nb_w1);
    device const concat_rms_q8_0_blk * wb = wa + nb;

    float ss_a  = 0.0f;
    float ss_b  = 0.0f;
    float dot_a = 0.0f;
    float dot_b = 0.0f;

    for (int k = (int) tpitg.x * 4; k < args.d; k += (int) ntg.x * 4) {
        const int ib = k >> 5;
        const int iq = k & 31;
        const float4 xa = float4(pa[k], pa[k + 1], pa[k + 2], pa[k + 3]);
        const float4 xb = float4(pb[k], pb[k + 1], pb[k + 2], pb[k + 3]);
        ss_a += dot(xa, xa);
        ss_b += dot(xb, xb);
        const float4 qa = float4(wa[ib].qs[iq], wa[ib].qs[iq + 1], wa[ib].qs[iq + 2], wa[ib].qs[iq + 3]);
        const float4 qb = float4(wb[ib].qs[iq], wb[ib].qs[iq + 1], wb[ib].qs[iq + 2], wb[ib].qs[iq + 3]);
        dot_a += float(wa[ib].d) * dot(qa, xa);
        dot_b += float(wb[ib].d) * dot(qb, xb);
    }

    ss_a  = simd_sum(ss_a);
    ss_b  = simd_sum(ss_b);
    dot_a = simd_sum(dot_a);
    dot_b = simd_sum(dot_b);

    threadgroup float sm[128];
    if (tiisg == 0) {
        sm[sgitg * 4 + 0] = ss_a;
        sm[sgitg * 4 + 1] = ss_b;
        sm[sgitg * 4 + 2] = dot_a;
        sm[sgitg * 4 + 3] = dot_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg == 0) {
        const ushort nsg = ntg.x / sgptg;
        float ta = 0.0f, tb = 0.0f, da = 0.0f, db = 0.0f;
        for (ushort s = 0; s < nsg; ++s) {
            ta += sm[s * 4 + 0];
            tb += sm[s * 4 + 1];
            da += sm[s * 4 + 2];
            db += sm[s * 4 + 3];
        }
        const float sa = 1.0f / sqrt(ta / (float) args.d + args.eps);
        const float sb = 1.0f / sqrt(tb / (float) args.d + args.eps);
        device float * dst_t = (device float *) (dst + (uint64_t) t * args.nb_d1);
        dst_t[r] = da * sa + db * sb;
    }
}

// fused block attention-residual mix: [rms_norm(cur)] + concat(prev, cur) + dot(q) + softmax + weighted sum
template <typename T>
kernel void kernel_attn_res_mix_impl(
        constant ggml_metal_kargs_attn_res_mix & args,
        device const char * prev,
        device const char * cur,
        device const char * qry,
        device       char * dst,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgptg[[threads_per_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it     = (int) tgpig.x;
    const int M      = args.n_prev;
    const int N      = M + 1;
    const int Q      = args.n_qry;
    const int ne00   = args.ne00;
    const int nsg    = (int) (ntg.x / sgptg);
    const int stride = 1 + Q * N;

    device const T * cur_row = (device const T *) (cur + (uint64_t) it * args.cur_nb2);
    device const char * prev_base = prev + (uint64_t) it * args.prev_nb2;
    device const char * qry_base  = qry  + (uint64_t) it * args.q_nb2;
    device       char * dst_base  = dst  + (uint64_t) it * args.dst_nb2;

    device const T * qry_ptr[4];
    for (int q = 0; q < Q; ++q) {
        qry_ptr[q] = (device const T *) (qry_base + (uint64_t) q * args.q_nb1);
    }

    for (int m = 0; m < M; ++m) {
        device const T * pm = (device const T *) (prev_base + (uint64_t) m * args.prev_nb1);
        float dq[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int d = tpitg.x; d < ne00; d += ntg.x) {
            const T pv = pm[d];
            for (int q = 0; q < Q; ++q) {
                dq[q] += dot(pv, qry_ptr[q][d]);
            }
        }
        for (int q = 0; q < Q; ++q) {
            const float s = simd_sum(dq[q]);
            if (tiisg == 0) {
                shmem[sgitg * stride + 1 + q * N + m] = s;
            }
        }
    }

    {
        float sum_sq = 0.0f;
        float dq[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int d = tpitg.x; d < ne00; d += ntg.x) {
            const T cv = cur_row[d];
            if (args.do_rms) {
                sum_sq += dot(cv, cv);
            }
            for (int q = 0; q < Q; ++q) {
                dq[q] += dot(cv, qry_ptr[q][d]);
            }
        }
        if (args.do_rms) {
            const float s = simd_sum(sum_sq);
            if (tiisg == 0) {
                shmem[sgitg * stride + 0] = s;
            }
        }
        for (int q = 0; q < Q; ++q) {
            const float s = simd_sum(dq[q]);
            if (tiisg == 0) {
                shmem[sgitg * stride + 1 + q * N + M] = s;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float * weights = shmem + nsg * stride;
    const int total_scores = Q * N;

    if (tpitg.x == 0) {
        float inv_rms = 1.0f;
        if (args.do_rms) {
            float ss = 0.0f;
            for (int g = 0; g < nsg; ++g) {
                ss += shmem[g * stride + 0];
            }
            inv_rms = 1.0f / sqrt(ss / (float) args.d_orig + args.eps);
        }
        weights[0] = inv_rms;
    }

    for (int idx = tpitg.x; idx < total_scores; idx += ntg.x) {
        float s = 0.0f;
        for (int g = 0; g < nsg; ++g) {
            s += shmem[g * stride + 1 + idx];
        }
        weights[1 + idx] = s;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((int) tpitg.x < Q) {
        const int   q       = (int) tpitg.x;
        const float inv_rms = weights[0];
        threadgroup float * wq = weights + 1 + q * N;
        wq[M] *= inv_rms;

        float max_s = -INFINITY;
        for (int m = 0; m < N; ++m) {
            const float sc = wq[m] * args.scale;
            wq[m] = sc;
            max_s = max(max_s, sc);
        }
        float sum_e = 0.0f;
        for (int m = 0; m < N; ++m) {
            const float e = exp(wq[m] - max_s);
            wq[m] = e;
            sum_e += e;
        }
        const float inv_e = 1.0f / sum_e;
        for (int m = 0; m < M; ++m) {
            wq[m] *= inv_e;
        }
        wq[M] *= inv_e * inv_rms;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int d = tpitg.x; d < ne00; d += ntg.x) {
        T out[4];
        const T cv = cur_row[d];
        for (int q = 0; q < Q; ++q) {
            out[q] = cv * weights[1 + q * N + M];
        }
        for (int m = 0; m < M; ++m) {
            const T pv = ((device const T *) (prev_base + (uint64_t) m * args.prev_nb1))[d];
            for (int q = 0; q < Q; ++q) {
                out[q] += pv * weights[1 + q * N + m];
            }
        }
        for (int q = 0; q < Q; ++q) {
            ((device T *) (dst_base + (uint64_t) q * args.dst_nb1))[d] = out[q];
        }
    }
}

typedef decltype(kernel_attn_res_mix_impl<float>) kernel_attn_res_mix_t;

template [[host_name("kernel_attn_res_mix_f32")]]   kernel kernel_attn_res_mix_t kernel_attn_res_mix_impl<float>;
template [[host_name("kernel_attn_res_mix_f32_4")]] kernel kernel_attn_res_mix_t kernel_attn_res_mix_impl<float4>;

// Fused ATTN_RES_MIX + trailing per-query RMS_NORM + MUL(w_q) (1Q or 3Q).
template <typename T>
kernel void kernel_attn_res_mix_norm_impl(
        constant ggml_metal_kargs_attn_res_mix_norm & args,
        device const char * prev,
        device const char * cur,
        device const char * qry,
        device const char * w0,
        device const char * w1,
        device const char * w2,
        device       char * dst0,
        device       char * dst1,
        device       char * dst2,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgptg[[threads_per_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it     = (int) tgpig.x;
    const int M      = args.n_prev;
    const int N      = M + 1;
    const int Q      = args.n_qry;
    const int ne00   = args.ne00;
    const int nsg    = (int) (ntg.x / sgptg);
    const int stride = 1 + Q * N;

    device const T * cur_row = (device const T *) (cur + (uint64_t) it * args.cur_nb2);
    device const char * prev_base = prev + (uint64_t) it * args.prev_nb2;
    device const char * qry_base  = qry  + (uint64_t) it * args.q_nb2;

    device const T * qry_ptr[3];
    for (int q = 0; q < Q; ++q) {
        qry_ptr[q] = (device const T *) (qry_base + (uint64_t) q * args.q_nb1);
    }

    for (int m = 0; m < M; ++m) {
        device const T * pm = (device const T *) (prev_base + (uint64_t) m * args.prev_nb1);
        float dq[3] = { 0.0f, 0.0f, 0.0f };
        for (int d = tpitg.x; d < ne00; d += ntg.x) {
            const T pv = pm[d];
            for (int q = 0; q < Q; ++q) {
                dq[q] += dot(pv, qry_ptr[q][d]);
            }
        }
        for (int q = 0; q < Q; ++q) {
            const float s = simd_sum(dq[q]);
            if (tiisg == 0) {
                shmem[sgitg * stride + 1 + q * N + m] = s;
            }
        }
    }

    {
        float sum_sq = 0.0f;
        float dq[3] = { 0.0f, 0.0f, 0.0f };
        for (int d = tpitg.x; d < ne00; d += ntg.x) {
            const T cv = cur_row[d];
            if (args.do_rms) {
                sum_sq += dot(cv, cv);
            }
            for (int q = 0; q < Q; ++q) {
                dq[q] += dot(cv, qry_ptr[q][d]);
            }
        }
        if (args.do_rms) {
            const float s = simd_sum(sum_sq);
            if (tiisg == 0) {
                shmem[sgitg * stride + 0] = s;
            }
        }
        for (int q = 0; q < Q; ++q) {
            const float s = simd_sum(dq[q]);
            if (tiisg == 0) {
                shmem[sgitg * stride + 1 + q * N + M] = s;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float * weights = shmem + nsg * stride;
    const int total_scores = Q * N;

    if (tpitg.x == 0) {
        float inv_rms = 1.0f;
        if (args.do_rms) {
            float ss = 0.0f;
            for (int g = 0; g < nsg; ++g) {
                ss += shmem[g * stride + 0];
            }
            inv_rms = 1.0f / sqrt(ss / (float) args.d_orig + args.eps);
        }
        weights[0] = inv_rms;
    }

    for (int idx = tpitg.x; idx < total_scores; idx += ntg.x) {
        float s = 0.0f;
        for (int g = 0; g < nsg; ++g) {
            s += shmem[g * stride + 1 + idx];
        }
        weights[1 + idx] = s;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((int) tpitg.x < Q) {
        const int   q       = (int) tpitg.x;
        const float inv_rms = weights[0];
        threadgroup float * wq = weights + 1 + q * N;
        wq[M] *= inv_rms;

        float max_s = -INFINITY;
        for (int m = 0; m < N; ++m) {
            const float sc = wq[m] * args.scale;
            wq[m] = sc;
            max_s = max(max_s, sc);
        }
        float sum_e = 0.0f;
        for (int m = 0; m < N; ++m) {
            const float e = exp(wq[m] - max_s);
            wq[m] = e;
            sum_e += e;
        }
        const float inv_e = 1.0f / sum_e;
        for (int m = 0; m < M; ++m) {
            wq[m] *= inv_e;
        }
        wq[M] *= inv_e * inv_rms;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device T * dp[3];
    dp[0] = (device T *) (dst0 + (uint64_t) it * args.dst0_nb1);
    dp[1] = (device T *) (dst1 + (uint64_t) it * args.dst1_nb1);
    dp[2] = (device T *) (dst2 + (uint64_t) it * args.dst2_nb1);

    device const T * wp[3];
    wp[0] = (device const T *) w0;
    wp[1] = (device const T *) w1;
    wp[2] = (device const T *) w2;

    float out_ss[3] = { 0.0f, 0.0f, 0.0f };
    for (int d = tpitg.x; d < ne00; d += ntg.x) {
        T out[3];
        const T cv = cur_row[d];
        for (int q = 0; q < Q; ++q) {
            out[q] = cv * weights[1 + q * N + M];
        }
        for (int m = 0; m < M; ++m) {
            const T pv = ((device const T *) (prev_base + (uint64_t) m * args.prev_nb1))[d];
            for (int q = 0; q < Q; ++q) {
                out[q] += pv * weights[1 + q * N + m];
            }
        }
        for (int q = 0; q < Q; ++q) {
            dp[q][d] = out[q];
            out_ss[q] += dot(out[q], out[q]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int q = 0; q < Q; ++q) {
        const float s = simd_sum(out_ss[q]);
        if (tiisg == 0) {
            shmem[sgitg * 4 + q] = s;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((int) tpitg.x < Q) {
        const int q = (int) tpitg.x;
        float ss = 0.0f;
        for (int g = 0; g < nsg; ++g) {
            ss += shmem[g * 4 + q];
        }
        shmem[nsg * 4 + q] = 1.0f / sqrt(ss / (float) args.d_orig + args.out_eps);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int d = tpitg.x; d < ne00; d += ntg.x) {
        for (int q = 0; q < Q; ++q) {
            dp[q][d] = (dp[q][d] * shmem[nsg * 4 + q]) * wp[q][d];
        }
    }
}

typedef decltype(kernel_attn_res_mix_norm_impl<float>) kernel_attn_res_mix_norm_t;

template [[host_name("kernel_attn_res_mix_norm_f32")]]   kernel kernel_attn_res_mix_norm_t kernel_attn_res_mix_norm_impl<float>;
template [[host_name("kernel_attn_res_mix_norm_f32_4")]] kernel kernel_attn_res_mix_norm_t kernel_attn_res_mix_norm_impl<float4>;

// Fused KV clip (L2_NORM + SCALE) or RMS_NORM directly into SET_ROWS KV cache (F16 / F32 / Q8_0).
// Single SIMD-group per (head, token): zero LDS, zero barriers, ne00 = d_orig/4 <= simd_width.
template <int DST_KIND>
kernel void kernel_kv_norm_store_f32(
        constant ggml_metal_kargs_kv_norm_store & args,
        device const char * src_x,
        device const char * src_idxs,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    const int ih = (int) tgpig.x;
    const int it = (int) tgpig.y;

    device const float4 * xp = (device const float4 *) (src_x + (uint64_t) it * args.nb_x2 + (uint64_t) ih * args.nb_x1);

    float4 v(0.0f);
    float sumf = 0.0f;
    if ((int) tiitg < args.ne00) {
        v = xp[tiitg];
        sumf = dot(v, v);
    }
    sumf = simd_sum(sumf);

    const float scale = args.is_l2
        ? (args.out_scale / max(sqrt(sumf), args.eps))
        : (1.0f / sqrt(sumf / (float) args.d_orig + args.eps));
    const float4 y = v * scale;

    const int64_t dst_row = args.is_i32
        ? (int64_t) (*(device const int32_t *) (src_idxs + (uint64_t) it * args.nb_i0))
        :           (*(device const int64_t *) (src_idxs + (uint64_t) it * args.nb_i0));
    device char * dst_head = dst + (uint64_t) dst_row * args.nb_d1 + (uint64_t) ih * args.head_bytes;

    if (DST_KIND == 0) {
        if ((int) tiitg < args.ne00) {
            ((device half4 *) dst_head)[tiitg] = (half4) y;
        }
    } else if (DST_KIND == 1) {
        if ((int) tiitg < args.ne00) {
            ((device float4 *) dst_head)[tiitg] = y;
        }
    } else {
        // Q8_0: 32 floats = 8 float4 lanes per block_q8_0
        float amax = max(max(fabs(y.x), fabs(y.y)), max(fabs(y.z), fabs(y.w)));
        amax = max(amax, simd_shuffle_xor(amax, 4));
        amax = max(amax, simd_shuffle_xor(amax, 2));
        amax = max(amax, simd_shuffle_xor(amax, 1));
        if ((int) tiitg < args.ne00) {
            const float d  = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const int bi   = (int) (tiitg >> 3);
            const int bl   = (int) (tiitg & 7);
            device char * blk = dst_head + (uint64_t) bi * 34;
            if (bl == 0) {
                *(device half *) blk = (half) d;
            }
            device int8_t * qs = (device int8_t *) (blk + 2);
            qs[4 * bl + 0] = (int8_t) round(y.x * id);
            qs[4 * bl + 1] = (int8_t) round(y.y * id);
            qs[4 * bl + 2] = (int8_t) round(y.z * id);
            qs[4 * bl + 3] = (int8_t) round(y.w * id);
        }
    }
}

typedef decltype(kernel_kv_norm_store_f32<0>) kernel_kv_norm_store_t;
template [[host_name("kernel_kv_norm_store_f16_f32")]]  kernel kernel_kv_norm_store_t kernel_kv_norm_store_f32<0>;
template [[host_name("kernel_kv_norm_store_f32_f32")]]  kernel kernel_kv_norm_store_t kernel_kv_norm_store_f32<1>;
template [[host_name("kernel_kv_norm_store_q8_0_f32")]] kernel kernel_kv_norm_store_t kernel_kv_norm_store_f32<2>;

// fused rms_norm(x) * w * act(z) where act is sigmoid or silu and z may be strided
template <typename T>
static inline void rms_norm_mul_gated_store(
        constant ggml_metal_kargs_norm_mul_gated & args,
        device const char * src_x,
        device const char * src_w,
        device const char * src_z,
        device       char * dst,
        uint3   tgpig,
        ushort3 tpitg,
        ushort3 ntg,
        T       x_reg,
        float   sumf) {
    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const T * x = (device const T *) (src_x + (uint64_t) i03 * args.nb_x3 + (uint64_t) i02 * args.nb_x2 + (uint64_t) i01 * args.nb_x1);
    device const T * w = (device const T *) (src_w + (uint64_t) (i03 % args.w_ne3) * args.nb_w3 + (uint64_t) (i02 % args.w_ne2) * args.nb_w2 + (uint64_t) (i01 % args.w_ne1) * args.nb_w1);
    device const T * z = (device const T *) (src_z + (uint64_t) i03 * args.nb_z3 + (uint64_t) i02 * args.nb_z2 + (uint64_t) i01 * args.nb_z1);
    device       T * y = (device       T *) (dst   + (uint64_t) i03 * args.nb_d3 + (uint64_t) i02 * args.nb_d2 + (uint64_t) i01 * args.nb_d1);

    const float scale = 1.0f / sqrt(sumf / (float) args.d_orig + args.eps);

    if (args.ne00 <= (int) ntg.x) {
        const int i00 = tpitg.x;
        if (i00 < args.ne00) {
            const T zv = z[i00];
            const T sg = T(1.0f) / (T(1.0f) + exp(-zv));
            const T g  = args.is_silu ? (zv * sg) : sg;
            y[i00] = (x_reg * scale) * w[i00] * g;
        }
    } else {
        for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
            const T zv = z[i00];
            const T sg = T(1.0f) / (T(1.0f) + exp(-zv));
            const T g  = args.is_silu ? (zv * sg) : sg;
            y[i00] = (x[i00] * scale) * w[i00] * g;
        }
    }
}

template <typename T>
kernel void kernel_rms_norm_mul_gated_1sg_impl(
        constant ggml_metal_kargs_norm_mul_gated & args,
        device const char * src_x,
        device const char * src_w,
        device const char * src_z,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;
    device const T * x = (device const T *) (src_x + (uint64_t) i03 * args.nb_x3 + (uint64_t) i02 * args.nb_x2 + (uint64_t) i01 * args.nb_x1);

    T x_reg = T(0.0f);
    float sumf = 0.0f;
    if (args.ne00 <= (int) ntg.x) {
        if ((int) tpitg.x < args.ne00) {
            x_reg = x[tpitg.x];
            sumf  = dot(x_reg, x_reg);
        }
    } else {
        for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
            const T xv = x[i00];
            sumf += dot(xv, xv);
        }
    }
    sumf = simd_sum(sumf);
    rms_norm_mul_gated_store<T>(args, src_x, src_w, src_z, dst, tgpig, tpitg, ntg, x_reg, sumf);
}

template <typename T>
kernel void kernel_rms_norm_mul_gated_impl(
        constant ggml_metal_kargs_norm_mul_gated & args,
        device const char * src_x,
        device const char * src_w,
        device const char * src_z,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg  [[threads_per_threadgroup]]) {
    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;
    device const T * x = (device const T *) (src_x + (uint64_t) i03 * args.nb_x3 + (uint64_t) i02 * args.nb_x2 + (uint64_t) i01 * args.nb_x1);

    T x_reg = T(0.0f);
    float sumf = 0.0f;
    if (args.ne00 <= (int) ntg.x) {
        if ((int) tpitg.x < args.ne00) {
            x_reg = x[tpitg.x];
            sumf  = dot(x_reg, x_reg);
        }
    } else {
        for (int i00 = tpitg.x; i00 < args.ne00; i00 += ntg.x) {
            const T xv = x[i00];
            sumf += dot(xv, xv);
        }
    }
    sumf = simd_sum(sumf);

    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf = simd_sum(shmem_f32[tiisg]);

    rms_norm_mul_gated_store<T>(args, src_x, src_w, src_z, dst, tgpig, tpitg, ntg, x_reg, sumf);
}

typedef decltype(kernel_rms_norm_mul_gated_1sg_impl<float>) kernel_rms_norm_mul_gated_1sg_t;
typedef decltype(kernel_rms_norm_mul_gated_impl<float>)     kernel_rms_norm_mul_gated_t;

template [[host_name("kernel_rms_norm_mul_gated_f32_1sg")]]   kernel kernel_rms_norm_mul_gated_1sg_t kernel_rms_norm_mul_gated_1sg_impl<float>;
template [[host_name("kernel_rms_norm_mul_gated_f32_4_1sg")]] kernel kernel_rms_norm_mul_gated_1sg_t kernel_rms_norm_mul_gated_1sg_impl<float4>;
template [[host_name("kernel_rms_norm_mul_gated_f32")]]       kernel kernel_rms_norm_mul_gated_t     kernel_rms_norm_mul_gated_impl<float>;
template [[host_name("kernel_rms_norm_mul_gated_f32_4")]]     kernel kernel_rms_norm_mul_gated_t     kernel_rms_norm_mul_gated_impl<float4>;

constant bool FC_group_norm_flat [[function_constant(FC_GROUP_NORM + 0)]];

kernel void kernel_group_norm_f32(
        constant ggml_metal_kargs_group_norm & args,
        device const char * src0,
        device       char * dst,
        threadgroup float  * buf [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t ne00 = args.ne00;
    const int64_t ne01 = args.ne01;
    const int64_t ne02 = args.ne02;

    const int64_t ngrp = args.ngrp;

    const int64_t i03 = tgpig.z; // batch index
    const int64_t ig  = tgpig.x; // group index

    const int64_t cpg = (ne02 + ngrp - 1)/ngrp;

    const int64_t c0 =  ig*cpg;
    const int64_t c1 = (c0 + cpg < ne02) ? c0 + cpg : ne02;

    const int64_t npf  = ne00*ne01;      // elements per channel
    const int64_t gs   = npf*(c1 - c0);  // elements in this group

    device const char * x03 = src0 + i03*args.nb03 + c0*args.nb02;
    device       char * y03 = dst  + i03*args.nb3  + c0*args.nb2;

    float tmp = 0.0f; // partial sum for thread in warp

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            tmp += x[e];
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            tmp += *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float));
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float mean = tmp / gs;
    tmp = 0.0f;

    if (FC_group_norm_flat) {
        device const float * x = (device const float *) x03;
        device       float * y = (device       float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const float xi = x[e] - mean;
            y[e] = xi;
            tmp += xi*xi;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            const float xi = *(device const float *)(x03 + (i02 - c0)*args.nb02 + i01*args.nb01 + i00*sizeof(float)) - mean;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) = xi;

            tmp += xi*xi;
        }
    }

    tmp = simd_sum(tmp);
    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            buf[tiisg] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            buf[sgitg] = tmp;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        tmp = buf[tiisg];
        tmp = simd_sum(tmp);
    }

    const float variance = tmp / gs;
    const float scale = 1.0f/sqrt(variance + args.eps);

    if (FC_group_norm_flat) {
        device float * y = (device float *) y03;
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            y[e] *= scale;
        }
    } else {
        for (int64_t e = tpitg.x; e < gs; e += ntg.x) {
            const int64_t i02 = c0 + e/npf;
            const int64_t ir  = e - (i02 - c0)*npf;
            const int64_t i01 = ir/ne00;
            const int64_t i00 = ir - i01*ne00;

            *(device float *)(y03 + (i02 - c0)*args.nb2 + i01*args.nb1 + i00*sizeof(float)) *= scale;
        }
    }
}

kernel void kernel_rms_norm_back(
        constant ggml_metal_kargs_rms_norm_back & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    threadgroup float * shmem_xx  = shmem_f32;
    threadgroup float * shmem_xdz = shmem_f32 + 32;

    if (sgitg == 0) {
        shmem_xx[tiisg]  = 0.0f;
        shmem_xdz[tiisg] = 0.0f;
    }

    const int i01 = tgpig.x;
    const int i02 = tgpig.y;
    const int i03 = tgpig.z;

    device const float4 * dz = (device const float4 *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device const float4 * x  = (device const float4 *) (src1 + i03*args.nb13 + i02*args.nb12 + i01*args.nb11);

    float sum_xx  = 0.0f;
    float sum_xdz = 0.0f;

    for (int i00 = tpitg.x; i00 < args.ne00_4; i00 += ntg.x) {
        const float4 x4  = x[i00];
        const float4 dz4 = dz[i00];
        sum_xx  += dot(x4, x4);
        sum_xdz += dot(x4, dz4);
    }

    sum_xx  = simd_sum(sum_xx);
    sum_xdz = simd_sum(sum_xdz);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tiisg == 0) {
        shmem_xx[sgitg]  = sum_xx;
        shmem_xdz[sgitg] = sum_xdz;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    sum_xx  = shmem_xx[tiisg];
    sum_xdz = shmem_xdz[tiisg];

    sum_xx  = simd_sum(sum_xx);
    sum_xdz = simd_sum(sum_xdz);

    const float mean_eps = sum_xx/args.ne00 + args.eps;
    const float rrms     = rsqrt(mean_eps);
    const float sum_eps  = sum_xx + args.eps*args.ne00;
    const float scale    = -sum_xdz/sum_eps;

    device float4 * y = (device float4 *) (dst + i03*args.nb3 + i02*args.nb2 + i01*args.nb1);

    for (int i00 = tpitg.x; i00 < args.ne00_4; i00 += ntg.x) {
        float4 dx = dz[i00] + x[i00]*scale;
        y[i00] = dx*rrms;
    }
}

// fused HC=3 stream read + RMS norm + weight multiply: y[t, i] = rms_norm(sum_k w[k]*streams[k, t*ne0+i]) * norm[i]
kernel void kernel_hc3_read_rms_norm_mul_f32(
        constant ggml_metal_kargs_hc3_read_norm & args,
        device const float * weights,
        device const float * streams,
        device const char  * norm,
        device       float * dst,
        threadgroup  float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort  sgitg [[simdgroup_index_in_threadgroup]],
        ushort  tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg   [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = (int) tgpig.x;
    const float w0 = weights[0], w1 = weights[1], w2 = weights[2];
    device const float * s_row = streams + (size_t) i01 * 3 * (size_t) args.ne0;
    device const float * f0    = (device const float *) (norm + (size_t) (i01 % args.norm_ne1) * args.norm_nb1);
    device       float * y     = dst + (size_t) i01 * (size_t) args.ne0;

    float sumf = 0.0f;
    for (int i00 = (int) tpitg.x; i00 < args.ne0; i00 += (int) ntg.x) {
        const size_t idx = (size_t) i00 * 3;
        const float xv = w0 * s_row[idx + 0] + w1 * s_row[idx + 1] + w2 * s_row[idx + 2];
        sumf += xv * xv;
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f / sqrt(sumf / (float) args.ne0 + args.eps);

    for (int i00 = (int) tpitg.x; i00 < args.ne0; i00 += (int) ntg.x) {
        const size_t idx = (size_t) i00 * 3;
        const float xv = w0 * s_row[idx + 0] + w1 * s_row[idx + 1] + w2 * s_row[idx + 2];
        y[i00] = (xv * scale) * f0[i00];
    }
}

kernel void kernel_hc3_read_rms_norm_mul_f32_4(
        constant ggml_metal_kargs_hc3_read_norm & args,
        device const float  * weights,
        device const float4 * streams,
        device const char   * norm,
        device       float4 * dst,
        threadgroup  float  * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig [[threadgroup_position_in_grid]],
        ushort3 tpitg [[thread_position_in_threadgroup]],
        ushort  sgitg [[simdgroup_index_in_threadgroup]],
        ushort  tiisg [[thread_index_in_simdgroup]],
        ushort3 ntg   [[threads_per_threadgroup]]) {
    if (sgitg == 0) {
        shmem_f32[tiisg] = 0.0f;
    }

    const int i01 = (int) tgpig.x;
    const float w0 = weights[0], w1 = weights[1], w2 = weights[2];
    device const float4 * s_row = streams + (size_t) i01 * 3 * (size_t) args.ne0_t;
    device const float4 * f0    = (device const float4 *) (norm + (size_t) (i01 % args.norm_ne1) * args.norm_nb1);
    device       float4 * y     = dst + (size_t) i01 * (size_t) args.ne0_t;

    const bool use_cache = args.ne0_t <= 4 * (int) ntg.x;
    float4 cache[4];
    float sumf = 0.0f;

    if (use_cache) {
        int k = 0;
        for (int i00 = (int) tpitg.x; i00 < args.ne0_t; i00 += (int) ntg.x, ++k) {
            const size_t idx = (size_t) i00 * 3;
            const float4 a = s_row[idx + 0];
            const float4 b = s_row[idx + 1];
            const float4 c = s_row[idx + 2];
            const float4 xv = w0 * float4(a.x, a.w, b.z, c.y)
                            + w1 * float4(a.y, b.x, b.w, c.z)
                            + w2 * float4(a.z, b.y, c.x, c.w);
            cache[k] = xv;
            sumf += dot(xv, xv);
        }
    } else {
        for (int i00 = (int) tpitg.x; i00 < args.ne0_t; i00 += (int) ntg.x) {
            const size_t idx = (size_t) i00 * 3;
            const float4 a = s_row[idx + 0];
            const float4 b = s_row[idx + 1];
            const float4 c = s_row[idx + 2];
            const float4 xv = w0 * float4(a.x, a.w, b.z, c.y)
                            + w1 * float4(a.y, b.x, b.w, c.z)
                            + w2 * float4(a.z, b.y, c.x, c.w);
            sumf += dot(xv, xv);
        }
    }
    sumf = simd_sum(sumf);

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) {
        shmem_f32[sgitg] = sumf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sumf = shmem_f32[tiisg];
    sumf = simd_sum(sumf);

    const float scale = 1.0f / sqrt(sumf / (float) args.ne0 + args.eps);

    if (use_cache) {
        int k = 0;
        for (int i00 = (int) tpitg.x; i00 < args.ne0_t; i00 += (int) ntg.x, ++k) {
            y[i00] = (cache[k] * scale) * f0[i00];
        }
    } else {
        for (int i00 = (int) tpitg.x; i00 < args.ne0_t; i00 += (int) ntg.x) {
            const size_t idx = (size_t) i00 * 3;
            const float4 a = s_row[idx + 0];
            const float4 b = s_row[idx + 1];
            const float4 c = s_row[idx + 2];
            const float4 xv = w0 * float4(a.x, a.w, b.z, c.y)
                            + w1 * float4(a.y, b.x, b.w, c.z)
                            + w2 * float4(a.z, b.y, c.x, c.w);
            y[i00] = (xv * scale) * f0[i00];
        }
    }
}
