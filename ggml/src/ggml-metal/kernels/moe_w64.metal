// Wave64 run-aligned MoE scatter, compact blockmap, and Tier 1 FM=4 streaming kernels.

#include "common.h"
#include "dequantize.h"

constant bool FC_moe_w64_align [[function_constant(FC_MOE_W64 + 0)]];

constexpr constant uint32_t MOE_MAP_TAIL_BIT = 0x80000000u;
constexpr constant int      MOE_SCATTER_TILE = 2048;

static inline uint moe_ld_u32(device const void * p) {
    if (FC_moe_w64_align) {
        device const ushort * s = (device const ushort *) p;
        return (uint) s[0] | ((uint) s[1] << 16);
    }
    return *(device const uint *) p;
}

static inline uint moe_ld_u32_b1(device const void * p) {
    if (FC_moe_w64_align) {
        device const uint8_t * b = (device const uint8_t *) p;
        return (uint) b[0] | ((uint) b[1] << 8) | ((uint) b[2] << 16) | ((uint) b[3] << 24);
    }
    return *(device const uint *) p;
}

static inline int32_t moe_read_id(
        device const char * src2,
        int f,
        int ne20,
        uint64_t nb21,
        bool contig) {
    if (contig) {
        return ((device const int32_t *) src2)[f];
    }
    const int i21 = f / ne20;
    const int i20 = f % ne20;
    return ((device const int32_t *) (src2 + (uint64_t) i21 * nb21))[i20];
}

// 256-thread exclusive scan over one chunk of 256 values, wave-width independent
static inline uint32_t moe_wg256_excl_scan(
        uint32_t val,
        uint32_t running,
        threadgroup uint32_t * wg_scan,
        ushort tiisg,
        ushort sgitg,
        ushort sgptg,
        thread uint32_t & chunk_total) {
    const uint32_t p_inc = simd_prefix_inclusive_sum(val);
    const uint32_t p_exc = p_inc - val;
    if (tiisg == sgptg - 1) {
        wg_scan[sgitg] = p_inc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ushort n_sg = 256 / sgptg;
    if (sgitg == 0) {
        const uint32_t sv     = tiisg < n_sg ? wg_scan[tiisg] : 0u;
        const uint32_t sv_inc = simd_prefix_inclusive_sum(sv);
        if (tiisg < n_sg) {
            wg_scan[tiisg] = sv_inc - sv;
        }
        if (tiisg == n_sg - 1) {
            wg_scan[n_sg] = sv_inc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    chunk_total = wg_scan[n_sg];
    const uint32_t my_off = running + wg_scan[sgitg] + p_exc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return my_off;
}

static inline void moe_emit_blockmap(
        constant ggml_metal_kargs_moe_scatter & args,
        threadgroup const uint32_t * off_s,
        threadgroup       uint32_t * wg_scan,
        device            uint32_t * map_out,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg,
        ushort sgptg) {
    const int n_emit = args.emit_tail ? (args.ne + 1) : args.ne;
    const uint32_t tm0  = (uint32_t) args.tile_m;
    const uint32_t tm1  = (uint32_t) args.tile_m1;
    const uint32_t tm2  = (uint32_t) args.tile_m2;
    const uint32_t cut0 = (uint32_t) args.cut0;
    const uint32_t cut1 = (uint32_t) args.cut1;

    uint32_t run0 = 0u;
    uint32_t run1 = 0u;
    uint32_t run2 = 0u;

    device uint32_t * map1 = map_out + args.map1_u32_off;
    device uint32_t * map2 = map_out + args.map2_u32_off;

    for (int base = 0; base < n_emit; base += 256) {
        const int b = base + (int) tiitg;
        const uint32_t cnt_b = (b < n_emit) ? (off_s[b + 1] - off_s[b]) : 0u;
        const bool is_tail   = (b == args.ne);

        uint32_t nb0 = 0u;
        uint32_t nb1 = 0u;
        uint32_t nb2 = 0u;
        if (b < n_emit && cnt_b > 0u) {
            if (is_tail || tm1 == 0u || cnt_b <= cut0) {
                nb0 = (cnt_b + tm0 - 1u) / tm0;
            } else if (tm2 == 0u || cnt_b <= cut1) {
                nb1 = (cnt_b + tm1 - 1u) / tm1;
            } else {
                nb2 = (cnt_b + tm2 - 1u) / tm2;
            }
        }

        uint32_t tot0 = 0u;
        const uint32_t off0 = moe_wg256_excl_scan(nb0, run0, wg_scan, tiisg, sgitg, sgptg, tot0);
        run0 += tot0;

        uint32_t off1 = 0u;
        if (tm1 > 0u) {
            uint32_t tot1 = 0u;
            off1 = moe_wg256_excl_scan(nb1, run1, wg_scan, tiisg, sgitg, sgptg, tot1);
            run1 += tot1;
        }

        uint32_t off2 = 0u;
        if (tm2 > 0u) {
            uint32_t tot2 = 0u;
            off2 = moe_wg256_excl_scan(nb2, run2, wg_scan, tiisg, sgitg, sgptg, tot2);
            run2 += tot2;
        }

        if (b < n_emit && cnt_b > 0u) {
            const uint32_t start = off_s[b];
            const uint32_t end   = off_s[b + 1];
            if (nb0 > 0u) {
                for (uint32_t k = 0u; k < nb0; ++k) {
                    const uint32_t r0  = start + k * tm0;
                    const uint32_t nr  = min(tm0, end - r0);
                    const uint32_t tag = is_tail ? (MOE_MAP_TAIL_BIT | (nr << 16)) : ((uint32_t) b | (nr << 16));
                    const uint32_t bi  = off0 + k;
                    map_out[4 + 2 * bi + 0] = tag;
                    map_out[4 + 2 * bi + 1] = r0;
                }
            } else if (nb1 > 0u) {
                for (uint32_t k = 0u; k < nb1; ++k) {
                    const uint32_t r0  = start + k * tm1;
                    const uint32_t nr  = min(tm1, end - r0);
                    const uint32_t tag = (uint32_t) b | (nr << 16);
                    const uint32_t bi  = off1 + k;
                    map1[4 + 2 * bi + 0] = tag;
                    map1[4 + 2 * bi + 1] = r0;
                }
            } else if (nb2 > 0u) {
                for (uint32_t k = 0u; k < nb2; ++k) {
                    const uint32_t r0  = start + k * tm2;
                    const uint32_t nr  = min(tm2, end - r0);
                    const uint32_t tag = (uint32_t) b | (nr << 16);
                    const uint32_t bi  = off2 + k;
                    map2[4 + 2 * bi + 0] = tag;
                    map2[4 + 2 * bi + 1] = r0;
                }
            }
        }
    }

    if (tiitg == 0) {
        map_out[0] = run0;
        if (tm1 > 0u) {
            map1[0] = run1;
        }
        if (tm2 > 0u) {
            map2[0] = run2;
        }

        device uint32_t * ind = map_out + args.ind_u32_off;
        const uint32_t runs[3] = { run0, run1, run2 };
        for (int t = 0; t < 3; ++t) {
            const uint32_t r = runs[t];
            for (int s = 0; s < 4; ++s) {
                const uint32_t gx = args.grid_x[4 * t + s];
                ind[4 * (4 * t + s) + 0] = r > 0u ? gx : 0u;
                ind[4 * (4 * t + s) + 1] = r;
                ind[4 * (4 * t + s) + 2] = r > 0u ? 1u : 0u;
                ind[4 * (4 * t + s) + 3] = 0u;
            }
        }
    }
}

static inline void moe_scatter_place_chunk(
        constant ggml_metal_kargs_moe_scatter & args,
        device const char     * src2,
        device       int32_t  * sorted,
        threadgroup  uint32_t * cur,
        threadgroup  uint16_t * b_buf,
        int  base,
        int  f_hi,
        bool contig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg,
        ushort sgptg) {
    const int f = base + (int) tiitg;
    uint16_t my_b = 0xFFFFu;
    if (f < f_hi) {
        const int32_t e = moe_read_id(src2, f, args.ne20, args.nb21, contig);
        my_b = (uint16_t) ((e >= 0 && e < args.ne) ? (int) e : args.ne);
    }
    b_buf[tiitg] = my_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // deterministic intra-wave rank keeps sorted[] strictly ordered by ascending slot index
    const ushort sg_base = sgitg * sgptg;
    ushort rank_before = 0;
    ushort group_cnt   = 0;
    ushort first_lane  = tiisg;
    if (my_b != 0xFFFFu) {
        for (ushort k = 0; k < sgptg; ++k) {
            if (b_buf[sg_base + k] == my_b) {
                if (group_cnt == 0) {
                    first_lane = k;
                }
                if (k < tiisg) {
                    ++rank_before;
                }
                ++group_cnt;
            }
        }
    }

    uint32_t base_pos = 0u;
    const ushort n_sg = 256 / sgptg;
    for (ushort g = 0; g < n_sg; ++g) {
        if (sgitg == g && my_b != 0xFFFFu && rank_before == 0) {
            base_pos  = cur[my_b];
            cur[my_b] = base_pos + (uint32_t) group_cnt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t sg_base_pos = simd_shuffle(base_pos, first_lane);
    if (my_b != 0xFFFFu) {
        sorted[sg_base_pos + (uint32_t) rank_before] = f;
    }
}

// Single-WG fused O(T) counting-sort scatter + blockmap for T <= 4096, ne <= 1024
[[host_name("kernel_moe_scatter_blockmap_1wg")]]
kernel void kernel_moe_scatter_blockmap_1wg(
        constant ggml_metal_kargs_moe_scatter & args,
        device const char     * src2,
        device       int32_t  * sorted,
        device       uint32_t * off_out,
        device       uint32_t * map_out,
        threadgroup  char     * shmem [[threadgroup(0)]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort sgptg [[threads_per_simdgroup]]) {
    threadgroup atomic_uint * cnt_at  = (threadgroup atomic_uint *) shmem;
    threadgroup uint32_t    * cur     = (threadgroup uint32_t    *) shmem;
    threadgroup uint32_t    * off_s   = (threadgroup uint32_t    *) (shmem + 4112);
    threadgroup uint32_t    * wg_scan = (threadgroup uint32_t    *) (shmem + 8224);
    threadgroup uint16_t    * b_buf   = (threadgroup uint16_t    *) (shmem + 8224);

    const int n_buckets = args.ne + 1;
    const int T         = args.ne20 * args.ne21;
    const bool contig   = (args.nb21 == (uint64_t) args.ne20 * sizeof(int32_t));

    for (int b = tiitg; b < n_buckets; b += 256) {
        atomic_store_explicit(&cnt_at[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int f = tiitg; f < T; f += 256) {
        const int32_t e = moe_read_id(src2, f, args.ne20, args.nb21, contig);
        const int b = (e >= 0 && e < args.ne) ? (int) e : args.ne;
        atomic_fetch_add_explicit(&cnt_at[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t running = 0u;
    for (int base = 0; base < n_buckets; base += 256) {
        const int b = base + (int) tiitg;
        const uint32_t c = (b < n_buckets) ? atomic_load_explicit(&cnt_at[b], memory_order_relaxed) : 0u;
        uint32_t chunk_tot = 0u;
        const uint32_t my_off = moe_wg256_excl_scan(c, running, wg_scan, tiisg, sgitg, sgptg, chunk_tot);
        running += chunk_tot;

        if (b < n_buckets) {
            off_s[b]   = my_off;
            off_out[b] = my_off;
            cur[b]     = my_off;
        }
    }
    if (tiitg == 0) {
        off_s[n_buckets]   = running;
        off_out[n_buckets] = running;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = 0; base < T; base += 256) {
        moe_scatter_place_chunk(args, src2, sorted, cur, b_buf, base, T, contig, tiitg, tiisg, sgitg, sgptg);
    }

    moe_emit_blockmap(args, off_s, wg_scan, map_out, tiitg, tiisg, sgitg, sgptg);
}

// Multi-WG Pass 1: per-WG histogram over MOE_SCATTER_TILE elements
[[host_name("kernel_moe_scatter_hist")]]
kernel void kernel_moe_scatter_hist(
        constant ggml_metal_kargs_moe_scatter & args,
        device const char     * src2,
        device       uint32_t * bcnt,
        threadgroup  char     * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint * cnt_at = (threadgroup atomic_uint *) shmem;

    const int n_buckets = args.ne + 1;
    const int T         = args.ne20 * args.ne21;
    const bool contig   = (args.nb21 == (uint64_t) args.ne20 * sizeof(int32_t));
    const int w         = (int) tgpig.x;
    const int f_lo      = w * MOE_SCATTER_TILE;
    const int f_hi      = min(f_lo + MOE_SCATTER_TILE, T);

    for (int b = tiitg; b < n_buckets; b += 256) {
        atomic_store_explicit(&cnt_at[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int f = f_lo + (int) tiitg; f < f_hi; f += 256) {
        const int32_t e = moe_read_id(src2, f, args.ne20, args.nb21, contig);
        const int b = (e >= 0 && e < args.ne) ? (int) e : args.ne;
        atomic_fetch_add_explicit(&cnt_at[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint32_t * dst_row = bcnt + (uint64_t) w * n_buckets;
    for (int b = tiitg; b < n_buckets; b += 256) {
        dst_row[b] = atomic_load_explicit(&cnt_at[b], memory_order_relaxed);
    }
}

// Multi-WG Pass 2: vertical + horizontal exclusive scan of per-WG histograms
[[host_name("kernel_moe_scatter_scan")]]
kernel void kernel_moe_scatter_scan(
        constant ggml_metal_kargs_moe_scatter & args,
        device       uint32_t * bcnt,
        device       uint32_t * off_out,
        threadgroup  char     * shmem [[threadgroup(0)]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort sgptg [[threads_per_simdgroup]]) {
    threadgroup uint32_t * tot     = (threadgroup uint32_t *) shmem;
    threadgroup uint32_t * wg_scan = (threadgroup uint32_t *) (shmem + 4112);

    const int n_buckets = args.ne + 1;
    const int n_wg      = args.n_wg;

    for (int b = tiitg; b < n_buckets; b += 256) {
        uint32_t acc = 0u;
        for (int w = 0; w < n_wg; ++w) {
            const uint32_t c = bcnt[(uint64_t) w * n_buckets + b];
            bcnt[(uint64_t) w * n_buckets + b] = acc;
            acc += c;
        }
        tot[b] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t running = 0u;
    for (int base = 0; base < n_buckets; base += 256) {
        const int b = base + (int) tiitg;
        const uint32_t c = (b < n_buckets) ? tot[b] : 0u;
        uint32_t chunk_tot = 0u;
        const uint32_t my_off = moe_wg256_excl_scan(c, running, wg_scan, tiisg, sgitg, sgptg, chunk_tot);
        running += chunk_tot;

        if (b < n_buckets) {
            off_out[b] = my_off;
            tot[b]     = my_off;
        }
    }
    if (tiitg == 0) {
        off_out[n_buckets] = running;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int b = tiitg; b < n_buckets; b += 256) {
        const uint32_t base_off = tot[b];
        for (int w = 0; w < n_wg; ++w) {
            bcnt[(uint64_t) w * n_buckets + b] += base_off;
        }
    }
}

// Multi-WG Pass 3: place flat slot indices into sorted[0..T)
[[host_name("kernel_moe_scatter_place")]]
kernel void kernel_moe_scatter_place(
        constant ggml_metal_kargs_moe_scatter & args,
        device const char     * src2,
        device const uint32_t * bcnt,
        device       int32_t  * sorted,
        threadgroup  char     * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort sgptg [[threads_per_simdgroup]]) {
    threadgroup uint32_t * cur   = (threadgroup uint32_t *) shmem;
    threadgroup uint16_t * b_buf = (threadgroup uint16_t *) (shmem + 4112);

    const int n_buckets = args.ne + 1;
    const int T         = args.ne20 * args.ne21;
    const bool contig   = (args.nb21 == (uint64_t) args.ne20 * sizeof(int32_t));
    const int w         = (int) tgpig.x;
    const int f_lo      = w * MOE_SCATTER_TILE;
    const int f_hi      = min(f_lo + MOE_SCATTER_TILE, T);

    device const uint32_t * src_row = bcnt + (uint64_t) w * n_buckets;
    for (int b = tiitg; b < n_buckets; b += 256) {
        cur[b] = src_row[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int base = f_lo; base < f_hi; base += 256) {
        moe_scatter_place_chunk(args, src2, sorted, cur, b_buf, base, f_hi, contig, tiitg, tiisg, sgitg, sgptg);
    }
}

// Standalone single-WG blockmap (multi-WG Pass 4, or cross-op reuse with different tile_m)
[[host_name("kernel_moe_blockmap")]]
kernel void kernel_moe_blockmap(
        constant ggml_metal_kargs_moe_scatter & args,
        device const uint32_t * off_in,
        device       uint32_t * map_out,
        threadgroup  char     * shmem [[threadgroup(0)]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort sgptg [[threads_per_simdgroup]]) {
    threadgroup uint32_t * off_s   = (threadgroup uint32_t *) shmem;
    threadgroup uint32_t * wg_scan = (threadgroup uint32_t *) (shmem + 4112);

    const int n_buckets = args.ne + 1;
    for (int b = tiitg; b <= n_buckets; b += 256) {
        off_s[b] = off_in[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    moe_emit_blockmap(args, off_s, wg_scan, map_out, tiitg, tiisg, sgitg, sgptg);
}

// ============================================================================
// Tier 1 FM=4 zero-LDS wave64 sub-wave run-aligned streaming kernels
// ============================================================================

template<short ROWS_PER_TG>
static inline bool moe_t1_prologue(
        constant ggml_metal_kargs_moe_t1 & args,
        device const uint32_t * map,
        device const int32_t  * sorted,
        device       char     * dst,
        uint3  tgpig,
        ushort tiisg,
        thread int   & im,
        thread short & nr,
        thread uint32_t & r_start,
        thread int   & first_row) {
    const uint32_t n_blks = map[0];
    if (tgpig.y >= n_blks) {
        return false;
    }
    const uint32_t tag = map[4 + 2 * tgpig.y + 0];
    r_start   = map[4 + 2 * tgpig.y + 1];
    nr        = (short) ((tag >> 16) & 0x7FFFu);
    first_row = (int) tgpig.x * ROWS_PER_TG;

    if ((tag & MOE_MAP_TAIL_BIT) != 0u) {
        for (short c = 0; c < nr; ++c) {
            const int f   = sorted[r_start + c];
            const int ide = f % args.ne20;
            const int idt = f / args.ne20;
            device float * dst_row = (device float *) dst + (int64_t) ide * args.ne0 + (int64_t) idt * args.ne1 * args.ne0;
            if ((int) tiisg < ROWS_PER_TG && first_row + (int) tiisg < args.ne0) {
                dst_row[first_row + (int) tiisg] = 0.0f;
            }
        }
        return false;
    }

    if (first_row >= args.ne01) {
        return false;
    }
    im = (int) (tag & 0xFFFFu);
    return true;
}

template<short ROWS_PER_TG>
static inline bool moe_t1_prologue_nsg4(
        constant ggml_metal_kargs_moe_t1 & args,
        device const uint32_t * map,
        device const int32_t  * sorted,
        device       char     * dst,
        uint3  tgpig,
        ushort tiitg,
        thread int   & im,
        thread short & nr,
        thread uint32_t & r_start,
        thread int   & tg_first_row) {
    const uint32_t n_blks = map[0];
    if (tgpig.y >= n_blks) {
        return false;
    }
    const uint32_t tag = map[4 + 2 * tgpig.y + 0];
    r_start      = map[4 + 2 * tgpig.y + 1];
    nr           = (short) ((tag >> 16) & 0x7FFFu);
    tg_first_row = (int) tgpig.x * ROWS_PER_TG;

    if ((tag & MOE_MAP_TAIL_BIT) != 0u) {
        for (short c = 0; c < nr; ++c) {
            const int f   = sorted[r_start + c];
            const int ide = f % args.ne20;
            const int idt = f / args.ne20;
            device float * dst_row = (device float *) dst + (int64_t) ide * args.ne0 + (int64_t) idt * args.ne1 * args.ne0;
            if ((int) tiitg < ROWS_PER_TG && tg_first_row + (int) tiitg < args.ne0) {
                dst_row[tg_first_row + (int) tiitg] = 0.0f;
            }
        }
        return false;
    }

    if (tg_first_row >= args.ne01) {
        return false;
    }
    im = (int) (tag & 0xFFFFu);
    return true;
}

template<short LANES, short NC>
static inline void moe_t1_store_sw(
        constant ggml_metal_kargs_moe_t1 & args,
        device char * dst,
        thread const int (&f_slot)[4],
        thread const float (&sumf)[NC],
        int row,
        short lane) {
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        float s = sumf[c];
        if (LANES >= 32) { s += simd_shuffle_xor(s, 16); }
        if (LANES >= 16) { s += simd_shuffle_xor(s, 8); }
        if (LANES >=  8) { s += simd_shuffle_xor(s, 4); }
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 1);

        if (lane == 0 && row < args.ne01) {
            const int ide = f_slot[c] % args.ne20;
            const int idt = f_slot[c] / args.ne20;
            device float * dst_row = (device float *) dst + (int64_t) ide * args.ne0 + (int64_t) idt * args.ne1 * args.ne0;
            dst_row[row] = s;
        }
    }
}

static inline void moe_t1_load_slots(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char    * src1,
        device const int32_t * sorted,
        uint32_t r_start,
        short nr,
        thread int (&f_slot)[4],
        thread device const char * (&y_base)[4]) {
    FOR_UNROLL (short c = 0; c < 4; ++c) {
        const int f = sorted[r_start + (c < nr ? c : nr - 1)];
        f_slot[c] = f;
        const int i11 = (f % args.ne20) % args.ne11;
        const int i12 = f / args.ne20;
        y_base[c] = src1 + (uint64_t) i11 * args.nb11 + (uint64_t) i12 * args.nb12;
    }
}

// --- Q8_0 Tier 1 FM=4 (16 lanes/row, 2 row-passes = 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_q8_0_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ix   = lane / 4;
    const short il   = lane % 4;
    const int   nb   = args.ne00 / QK8_0;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const block_q8_0 * ax = (device const block_q8_0 *) (src0_im + (uint64_t) rr * args.nb01);

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y_off = ix * QK8_0 + il * 8;
        for (int ib = ix; ib < nb; ib += 4) {
            device const int8_t * qs = ax[ib].qs + il * 8;
            const char4  q0 = as_type<char4>(moe_ld_u32(qs + 0));
            const char4  q1 = as_type<char4>(moe_ld_u32(qs + 4));
            const float  d  = (float) ax[ib].d;
            const float4 w0 = float4(q0.x, q0.y, q0.z, q0.w) * d;
            const float4 w1 = float4(q1.x, q1.y, q1.z, q1.w) * d;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float4 * y4 = (device const float4 *) ((device const float *) y_base[c] + y_off);
                sumf[c] += dot(w0, y4[0]) + dot(w1, y4[1]);
            }
            y_off += 4 * QK8_0;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_q8_0_f32_w64")]]
kernel void kernel_moe_t1_q8_0_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<8>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_q8_0_core<1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_q8_0_core<2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_q8_0_core<3>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else {
        moe_t1_q8_0_core<4>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    }
}

// --- Q4_K Tier 1 FM=4 (16 lanes/row = 1 super-block, 2 row-passes = 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_q4_K_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        int first_row,
        ushort tiisg) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short iq   = lane / 8;
    const short ir   = lane % 8;
    const ushort shs = 16 * iq;
    const int   nb   = args.ne00 / QK_K;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const block_q4_K * ax = (device const block_q4_K *) (src0_im + (uint64_t) rr * args.nb01);

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y_off = 64 * iq + 4 * ir;
        for (int ib = 0; ib < nb; ++ib) {
            device const block_q4_K * xb = &ax[ib];
            const uint4 hdr = *(device const uint4 *) xb;
            const half2 dm  = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            uint16_t sc[4];
            sc[0] = s0 & kmask1;
            sc[1] = s2 & kmask1;
            sc[2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc[3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);
            thread const uint8_t * sc8 = (thread const uint8_t *) sc;

            const float dm0 = (float) dm[0];
            const float dm1 = (float) dm[1];

            device const uint8_t * q1 = xb->qs + (32 * (int) iq + 4 * (int) ir);
            {
                const uint4  u1 = uint4(as_type<uchar4>(*(device const uint *) (q1)));
                const float4 wa = float4(u1 & 0x0Fu) * (dm0 * (float) sc8[0]) - (dm1 * (float) sc8[2]);
                const float4 wb = float4(u1 >>   4u) * (dm0 * (float) sc8[1]) - (dm1 * (float) sc8[3]);
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    device const float * y4 = (device const float *) y_base[c] + y_off;
                    sumf[c] += dot(wa, *(device const float4 *) (y4 +  0))
                             + dot(wb, *(device const float4 *) (y4 + 32));
                }
            }
            {
                const uint4  u2 = uint4(as_type<uchar4>(*(device const uint *) (q1 + 64)));
                const float4 wc = float4(u2 & 0x0Fu) * (dm0 * (float) sc8[4]) - (dm1 * (float) sc8[6]);
                const float4 wd = float4(u2 >>   4u) * (dm0 * (float) sc8[5]) - (dm1 * (float) sc8[7]);
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    device const float * y4 = (device const float *) y_base[c] + y_off;
                    sumf[c] += dot(wc, *(device const float4 *) (y4 + 128))
                             + dot(wd, *(device const float4 *) (y4 + 160));
                }
            }
            y_off += QK_K;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_q4_K_f32_w64")]]
kernel void kernel_moe_t1_q4_K_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<8>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_q4_K_core<1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_q4_K_core<2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_q4_K_core<3>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else {
        moe_t1_q4_K_core<4>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    }
}

// --- Q5_K Tier 1 FM=4 (16 lanes/row = 1 super-block, 2 row-passes = 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_q5_K_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        int first_row,
        ushort tiisg) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short iq   = lane / 8;
    const short ir   = lane % 8;
    const short l0   = 4 * ir;
    const short q_offset = 32 * iq + l0;
    const ushort hsh = 2 * iq;
    const ushort shs = 16 * iq;
    const int   nb   = args.ne00 / QK_K;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const block_q5_K * ax = (device const block_q5_K *) (src0_im + (uint64_t) rr * args.nb01);

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y_off = 64 * iq + l0;
        for (int ib = 0; ib < nb; ++ib) {
            device const block_q5_K * xb = &ax[ib];
            const uint4 hdr = *(device const uint4 *) xb;
            const half2 dm  = as_type<half2>(hdr.x);

            const uint16_t s0 = (uint16_t) (hdr.y >> shs);
            const uint16_t s2 = (uint16_t) (hdr.z >> shs);
            const uint16_t s4 = (uint16_t) (hdr.w >> shs);

            uint16_t sc[4];
            sc[0] = s0 & kmask1;
            sc[1] = s2 & kmask1;
            sc[2] = ((s4 >> 0) & kmask2) | ((s0 & kmask3) >> 2);
            sc[3] = ((s4 >> 4) & kmask2) | ((s2 & kmask3) >> 2);
            thread const uint8_t * sc8 = (thread const uint8_t *) sc;

            const float dm0 = (float) dm[0];
            const float dm1 = (float) dm[1];
            const uint  qh_bits = (*(device const uint *) (xb->qh + l0) >> hsh) & 0x33333333u;

            {
                const uint4  u1 = uint4(as_type<uchar4>(*(device const uint *) (xb->qs + q_offset)));
                const uint4  uh = uint4(as_type<uchar4>(qh_bits));
                const float4 wa = float4((u1 & 0x0Fu) | ((uh &  1u) << 4)) * (dm0 * (float) sc8[0]) - (dm1 * (float) sc8[2]);
                const float4 wb = float4((u1 >>   4u) | ((uh &  2u) << 3)) * (dm0 * (float) sc8[1]) - (dm1 * (float) sc8[3]);
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    device const float * y4 = (device const float *) y_base[c] + y_off;
                    sumf[c] += dot(wa, *(device const float4 *) (y4 +  0))
                             + dot(wb, *(device const float4 *) (y4 + 32));
                }
            }
            {
                const uint4  u2 = uint4(as_type<uchar4>(*(device const uint *) (xb->qs + q_offset + 64)));
                const uint4  uh = uint4(as_type<uchar4>(qh_bits));
                const float4 wc = float4((u2 & 0x0Fu) |  (uh & 16u))       * (dm0 * (float) sc8[4]) - (dm1 * (float) sc8[6]);
                const float4 wd = float4((u2 >>   4u) | ((uh & 32u) >> 1)) * (dm0 * (float) sc8[5]) - (dm1 * (float) sc8[7]);
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    device const float * y4 = (device const float *) y_base[c] + y_off;
                    sumf[c] += dot(wc, *(device const float4 *) (y4 + 128))
                             + dot(wd, *(device const float4 *) (y4 + 160));
                }
            }
            y_off += QK_K;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_q5_K_f32_w64")]]
kernel void kernel_moe_t1_q5_K_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<8>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_q5_K_core<1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_q5_K_core<2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_q5_K_core<3>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else {
        moe_t1_q5_K_core<4>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    }
}

// --- Q6_K Tier 1 FM=4 (16 lanes/row = 1 super-block, 2 row-passes = 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_q6_K_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ip   = lane / 8;
    const short il   = lane % 8;
    const short l0   = 4 * il;
    const short is   = 8 * ip + l0 / 16;
    const short q_offset_l = 64 * ip + l0;
    const short q_offset_h = 32 * ip + l0;
    const int   nb   = args.ne00 / QK_K;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const block_q6_K * ax = (device const block_q6_K *) (src0_im + (uint64_t) rr * args.nb01);

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y_off = 128 * ip + l0;
        for (int ib = 0; ib < nb; ++ib) {
            device const block_q6_K * xb = &ax[ib];
            const uint wh_u32 = moe_ld_u32(xb->qh + q_offset_h);
            device const int8_t * s = xb->scales + is;
            const float dh = (float) xb->d;

            {
                const int4   u1 = int4(as_type<uchar4>(moe_ld_u32(xb->ql + q_offset_l)));
                const int4   uh = int4(as_type<uchar4>(wh_u32));
                const float4 wa = float4(((u1 & 0x0F) | ((uh & 0x03) << 4)) - 32) * (dh * (float) s[0]);
                const float4 wc = float4(((u1 >>   4) | ((uh & 0x30) << 0)) - 32) * (dh * (float) s[4]);
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    device const float * y4 = (device const float *) y_base[c] + y_off;
                    sumf[c] += dot(wa, *(device const float4 *) (y4 +  0))
                             + dot(wc, *(device const float4 *) (y4 + 64));
                }
            }
            {
                const int4   u2 = int4(as_type<uchar4>(moe_ld_u32(xb->ql + q_offset_l + 32)));
                const int4   uh = int4(as_type<uchar4>(wh_u32));
                const float4 wb = float4(((u2 & 0x0F) | ((uh & 0x0C) << 2)) - 32) * (dh * (float) s[2]);
                const float4 wd = float4(((u2 >>   4) | ((uh & 0xC0) >> 2)) - 32) * (dh * (float) s[6]);
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    device const float * y4 = (device const float *) y_base[c] + y_off;
                    sumf[c] += dot(wb, *(device const float4 *) (y4 + 32))
                             + dot(wd, *(device const float4 *) (y4 + 96));
                }
            }
            y_off += QK_K;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_q6_K_f32_w64")]]
kernel void kernel_moe_t1_q6_K_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<8>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_q6_K_core<1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_q6_K_core<2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_q6_K_core<3>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else {
        moe_t1_q6_K_core<4>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    }
}

// --- IQ4_NL Tier 1 FM=4 (16 lanes/row, 2 row-passes = 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_iq4_nl_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        threadgroup const float * lut,
        device char * dst,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ix   = lane / 4;
    const short hl   = lane % 4;
    const int   nb   = args.ne00 / QK4_NL;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const block_iq4_nl * ax = (device const block_iq4_nl *) (src0_im + (uint64_t) rr * args.nb01);

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y_off = ix * QK4_NL + hl * 4;
        for (int ib = ix; ib < nb; ib += 4) {
            device const block_iq4_nl & xb = ax[ib];
            const uint32_t w  = moe_ld_u32(xb.qs + 4 * (int) hl);
            const uchar4   lo = as_type<uchar4>( w       & 0x0f0f0f0fu);
            const uchar4   hi = as_type<uchar4>((w >> 4) & 0x0f0f0f0fu);
            const float    d  = (float) xb.d;
            const float4   wa = float4(lut[lo.x], lut[lo.y], lut[lo.z], lut[lo.w]) * d;
            const float4   wb = float4(lut[hi.x], lut[hi.y], lut[hi.z], lut[hi.w]) * d;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float * y4 = (device const float *) y_base[c] + y_off;
                sumf[c] += dot(wa, *(device const float4 *) (y4 +  0))
                         + dot(wb, *(device const float4 *) (y4 + 16));
            }
            y_off += 4 * QK4_NL;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_iq4_nl_f32_w64")]]
kernel void kernel_moe_t1_iq4_nl_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<8>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    threadgroup float lut[16];
    if (tiisg < 16) {
        lut[tiisg] = kvalues_iq4nl_f[tiisg];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_iq4_nl_core<1>(args, src0_im, y_base, f_slot, lut, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_iq4_nl_core<2>(args, src0_im, y_base, f_slot, lut, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_iq4_nl_core<3>(args, src0_im, y_base, f_slot, lut, dst, first_row, tiisg);
    } else {
        moe_t1_iq4_nl_core<4>(args, src0_im, y_base, f_slot, lut, dst, first_row, tiisg);
    }
}

// --- IQ4_XS Tier 1 FM=4 (32 lanes/row = 1 super-block, 2 row-passes = 4 rows/wave64) ---

template<short NC>
static inline void moe_t1_iq4_xs_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        threadgroup const float * lut,
        device char * dst,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 32;
    const short lane = tiisg % 32;
    const short ib   = lane / 4;
    const short hl   = lane % 4;
    const int   nb   = args.ne00 / QK_K;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 2 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const block_iq4_xs * ax = (device const block_iq4_xs *) (src0_im + (uint64_t) rr * args.nb01);

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y_off = ib * 32 + hl * 4;
        for (int ibl = 0; ibl < nb; ++ibl) {
            device const block_iq4_xs & xb = ax[ibl];
            const uint32_t w  = *(device const uint32_t *) (xb.qs + 16 * (int) ib + 4 * (int) hl);
            const uchar4   lo = as_type<uchar4>( w       & 0x0f0f0f0fu);
            const uchar4   hi = as_type<uchar4>((w >> 4) & 0x0f0f0f0fu);
            const int      ls = (((xb.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((xb.scales_h >> (2 * ib)) & 3) << 4)) - 32;
            const float    dl = (float) xb.d * ls;
            const float4   wa = float4(lut[lo.x], lut[lo.y], lut[lo.z], lut[lo.w]) * dl;
            const float4   wb = float4(lut[hi.x], lut[hi.y], lut[hi.z], lut[hi.w]) * dl;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float * y4 = (device const float *) y_base[c] + y_off;
                sumf[c] += dot(wa, *(device const float4 *) (y4 +  0))
                         + dot(wb, *(device const float4 *) (y4 + 16));
            }
            y_off += QK_K;
        }

        moe_t1_store_sw<32, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_iq4_xs_f32_w64")]]
kernel void kernel_moe_t1_iq4_xs_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<4>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    threadgroup float lut[16];
    if (tiisg < 16) {
        lut[tiisg] = kvalues_iq4nl_f[tiisg];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_iq4_xs_core<1>(args, src0_im, y_base, f_slot, lut, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_iq4_xs_core<2>(args, src0_im, y_base, f_slot, lut, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_iq4_xs_core<3>(args, src0_im, y_base, f_slot, lut, dst, first_row, tiisg);
    } else {
        moe_t1_iq4_xs_core<4>(args, src0_im, y_base, f_slot, lut, dst, first_row, tiisg);
    }
}

// --- NVFP4 Tier 1 FM=4 (16 lanes/row, 2 row-passes = 8 rows/wave64) ---
// nr <= 2: 8 lanes/block (2 blocks/iter, zero duplicate qs loads); nr >= 3: 16 lanes/block (coalesced float4 y loads)

template<short NC>
static inline void moe_t1_nvfp4_core_w2(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ix   = lane / 8;
    const short hl   = lane % 8;
    const short sb   = hl / 2;
    const short hs   = hl % 2;
    const int   nb   = args.ne00 / QK_NVFP4;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const block_nvfp4 * ax = (device const block_nvfp4 *) (src0_im + (uint64_t) rr * args.nb01);

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y_off = ix * QK_NVFP4 + sb * 16 + hs * 4;
        #pragma clang loop unroll(disable)
        for (int ib = ix; ib < nb; ib += 2) {
            device const block_nvfp4 & xb = ax[ib];
            const uint32_t w  = *(device const uint32_t *) (xb.qs + 4 * (int) hl);
            const float2   a0 = e2m1_pk2(w      );
            const float2   b0 = e2m1_pk2(w >>  8);
            const float2   a1 = e2m1_pk2(w >>  4);
            const float2   b1 = e2m1_pk2(w >> 12);
            const float    d  = ue4m3_to_fp32_s14(xb.d[(int) sb]);
            const float4   wa = float4(a0.x, b0.x, a0.y, b0.y) * d;
            const float4   wb = float4(a1.x, b1.x, a1.y, b1.y) * d;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float * y4 = (device const float *) y_base[c] + y_off;
                sumf[c] += dot(wa, *(device const float4 *) (y4 + 0))
                         + dot(wb, *(device const float4 *) (y4 + 8));
            }
            y_off += 2 * QK_NVFP4;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

template<short NC>
static inline void moe_t1_nvfp4_core_w1(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        int first_row,
        ushort tiisg) {
    const short grp    = tiisg / 16;
    const short lane   = tiisg % 16;
    const short sb     = lane / 4;
    const short lh     = (lane / 2) & 1;
    const short hs     = lane & 1;
    const int   qs_off = 8 * (int) sb + 4 * (int) hs;
    const uint  shr    = 4u * (uint) lh;
    const int   nb     = args.ne00 / QK_NVFP4;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const block_nvfp4 * ax = (device const block_nvfp4 *) (src0_im + (uint64_t) rr * args.nb01);

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y4_off = (int) lane;
        #pragma clang loop unroll(disable)
        for (int ib = 0; ib < nb; ++ib) {
            device const block_nvfp4 & xb = ax[ib];
            const uint32_t w  = *(device const uint32_t *) (xb.qs + qs_off);
            const float2   a  = e2m1_pk2(w >> shr);
            const float2   b  = e2m1_pk2(w >> (shr + 8u));
            const float    d  = ue4m3_to_fp32_s14(xb.d[(int) sb]);
            const float4   wv = float4(a.x, b.x, a.y, b.y) * d;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                sumf[c] += dot(wv, ((device const float4 *) y_base[c])[y4_off]);
            }
            y4_off += 16;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_nvfp4_f32_w64")]]
kernel void kernel_moe_t1_nvfp4_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<8>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_nvfp4_core_w2<1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_nvfp4_core_w2<2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_nvfp4_core_w1<3>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else {
        moe_t1_nvfp4_core_w1<4>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    }
}

// --- BF16e / F16 / F32 Tier 1 FM=4 sub-wave streaming (LANES in {8, 16, 32}) ---

template<typename T0, short LANES, short NC>
static inline void moe_t1_t_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        int first_row,
        ushort tiisg) {
    using T04 = typename value_type_4<T0>::type;

    const int grp  = (int) (tiisg / LANES);
    const int lane = (int) (tiisg % LANES);
    const int row  = first_row + grp;
    const int rr   = min(row, args.ne01 - 1);
    const int n4   = args.ne00 / 4;

    device const T04 * x4 = (device const T04 *) (src0_im + (uint64_t) rr * args.nb01);

    float sumf[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        sumf[c] = 0.0f;
    }

    int i = lane;
    for (; i + LANES < n4; i += 2 * LANES) {
        const float4 xv0 = float4(x4[i]);
        const float4 xv1 = float4(x4[i + LANES]);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            device const float4 * y4 = (device const float4 *) y_base[c];
            sumf[c] += dot(xv0, y4[i]) + dot(xv1, y4[i + LANES]);
        }
    }
    for (; i < n4; i += LANES) {
        const float4 xv = float4(x4[i]);
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] += dot(xv, ((device const float4 *) y_base[c])[i]);
        }
    }

    moe_t1_store_sw<LANES, NC>(args, dst, f_slot, sumf, row, (short) lane);
}

template<typename T0, short LANES>
static inline void kernel_moe_t1_t_impl(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char     * src0,
        device const char     * src1,
        device const uint32_t * map,
        device const int32_t  * sorted,
        device       char     * dst,
        uint3  tgpig,
        ushort tiisg) {
    constexpr short ROWS_PER_TG = 64 / LANES;
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<ROWS_PER_TG>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_t_core<T0, LANES, 1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_t_core<T0, LANES, 2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_t_core<T0, LANES, 3>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else {
        moe_t1_t_core<T0, LANES, 4>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    }
}

#define DECL_MOE_T1_T_W64(TNAME, T0) \
[[host_name("kernel_moe_t1_" #TNAME "_f32_sw8_w64")]] \
kernel void kernel_moe_t1_##TNAME##_f32_sw8_w64( \
        constant ggml_metal_kargs_moe_t1 & args, \
        device const char * src0, device const char * src1, \
        device const uint32_t * map, device const int32_t * sorted, device char * dst, \
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) { \
    kernel_moe_t1_t_impl<T0, 8>(args, src0, src1, map, sorted, dst, tgpig, tiisg); \
} \
[[host_name("kernel_moe_t1_" #TNAME "_f32_sw16_w64")]] \
kernel void kernel_moe_t1_##TNAME##_f32_sw16_w64( \
        constant ggml_metal_kargs_moe_t1 & args, \
        device const char * src0, device const char * src1, \
        device const uint32_t * map, device const int32_t * sorted, device char * dst, \
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) { \
    kernel_moe_t1_t_impl<T0, 16>(args, src0, src1, map, sorted, dst, tgpig, tiisg); \
} \
[[host_name("kernel_moe_t1_" #TNAME "_f32_sw32_w64")]] \
kernel void kernel_moe_t1_##TNAME##_f32_sw32_w64( \
        constant ggml_metal_kargs_moe_t1 & args, \
        device const char * src0, device const char * src1, \
        device const uint32_t * map, device const int32_t * sorted, device char * dst, \
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) { \
    kernel_moe_t1_t_impl<T0, 32>(args, src0, src1, map, sorted, dst, tgpig, tiisg); \
}

DECL_MOE_T1_T_W64(f32,   float)
DECL_MOE_T1_T_W64(f16,   half)
DECL_MOE_T1_T_W64(bf16e, bf16e)

static inline float4 moe_sign4_w64(float4 v, uint s) {
    const uint4 m = uint4(s << 31, s << 30, s << 29, s << 28) & 0x80000000u;
    return as_type<float4>(as_type<uint4>(v) | m);
}

// --- Q5_0 Tier 1 FM=4 (16 lanes/row, 4 lanes/block, 2 row-passes = 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_q5_0_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ix   = lane / 4;
    const short hl   = lane % 4;
    const int   nb   = args.ne00 / QK5_0;
    const int   qs_off = 6 + 4 * (int) hl;
    const ushort qh_lo_sh = 4 * hl;
    const ushort qh_hi_sh = 16 + 4 * hl;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const char * ax = src0_im + (uint64_t) rr * args.nb01;

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y4_off = (int) ix * 8 + (int) hl;
        for (int ib = ix; ib < nb; ib += 4) {
            device const char * xb = ax + (uint64_t) ib * sizeof(block_q5_0);
            const float d  = (float) (*(device const half *) xb);
            const uint qh  = moe_ld_u32(xb + 2);
            const uint qs4 = moe_ld_u32(xb + qs_off);
            const uint qh_lo = (qh >> qh_lo_sh) & 0xFu;
            const uint qh_hi = (qh >> qh_hi_sh) & 0xFu;

            const float4 w0 = (float4(as_type<uchar4>( qs4       & 0x0F0F0F0Fu)) +
                select(float4(-16.0f), float4(0.0f), bool4(qh_lo & 1u, qh_lo & 2u, qh_lo & 4u, qh_lo & 8u))) * d;
            const float4 w1 = (float4(as_type<uchar4>((qs4 >> 4) & 0x0F0F0F0Fu)) +
                select(float4(-16.0f), float4(0.0f), bool4(qh_hi & 1u, qh_hi & 2u, qh_hi & 4u, qh_hi & 8u))) * d;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                sumf[c] += dot(w0, y4[0]) + dot(w1, y4[4]);
            }
            y4_off += 4 * 8;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_q5_0_f32_w64")]]
kernel void kernel_moe_t1_q5_0_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<8>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_q5_0_core<1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_q5_0_core<2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_q5_0_core<3>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else {
        moe_t1_q5_0_core<4>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    }
}

// --- IQ3_S Tier 1 FM=4 (16 lanes/row = 1 super-block, 2 KiB LDS iq3s_grid, 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_iq3_s_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        threadgroup const uint32_t * sgrid,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ib   = lane / 2;
    const short hf   = lane % 2;
    const int   nb   = args.ne00 / QK_K;
    const int   qs_off = 2  + 8 * (int) ib + 4 * (int) hf;
    const int   qh_off = 66 + (int) ib;
    const int   sg_off = 74 + 4 * (int) ib + 2 * (int) hf;
    const int   sc_off = 106 + (int) (ib >> 1);
    const ushort qh_sh = 4 * hf;
    const ushort sc_sh = 4 * (ib & 1);

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const char * ax = src0_im + (uint64_t) rr * args.nb01;

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y4_off = 4 * (int) lane;
        for (int ibl = 0; ibl < nb; ++ibl) {
            device const char * xb = ax + (uint64_t) ibl * sizeof(block_iq3_s);
            const uint qs4  = moe_ld_u32(xb + qs_off);
            const uint qh_h = ((uint) (*(device const uint8_t *) (xb + qh_off)) >> qh_sh) & 0xFu;
            const uint sc_n = ((uint) (*(device const uint8_t *) (xb + sc_off)) >> sc_sh) & 0xFu;
            const uint sg2  = (uint) (*(device const ushort *) (xb + sg_off));
            const uint s0   = sg2 & 0xFFu;
            const uint s1   = sg2 >> 8;
            const float dl  = (float) (*(device const half *) xb) * (float) (1u + 2u * sc_n);

            const uint g0 = sgrid[( qs4        & 0xFFu) | ((qh_h & 1u) << 8)];
            const uint g1 = sgrid[((qs4 >>  8) & 0xFFu) | ((qh_h & 2u) << 7)];
            const uint g2 = sgrid[((qs4 >> 16) & 0xFFu) | ((qh_h & 4u) << 6)];
            const uint g3 = sgrid[( qs4 >> 24         ) | ((qh_h & 8u) << 5)];

            const float4 w0 = moe_sign4_w64(float4(as_type<uchar4>(g0)), s0     ) * dl;
            const float4 w1 = moe_sign4_w64(float4(as_type<uchar4>(g1)), s0 >> 4) * dl;
            const float4 w2 = moe_sign4_w64(float4(as_type<uchar4>(g2)), s1     ) * dl;
            const float4 w3 = moe_sign4_w64(float4(as_type<uchar4>(g3)), s1 >> 4) * dl;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                sumf[c] += dot(w0, y4[0]) + dot(w1, y4[1]) + dot(w2, y4[2]) + dot(w3, y4[3]);
            }
            y4_off += QK_K / 4;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_iq3_s_f32_w64")]]
kernel void kernel_moe_t1_iq3_s_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, tg_first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue_nsg4<32>(args, map, sorted, dst, tgpig, tiitg, im, nr, r_start, tg_first_row)) {
        return;
    }

    threadgroup uint32_t * sgrid = (threadgroup uint32_t *) shmem;
    for (int i = (int) tiitg; i < 512; i += 256) {
        sgrid[i] = iq3s_grid[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_row = tg_first_row + (int) sgitg * 8;
    if (first_row >= args.ne01) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_iq3_s_core<1>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_iq3_s_core<2>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_iq3_s_core<3>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else {
        moe_t1_iq3_s_core<4>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    }
}

// --- IQ2_S Tier 1 FM=4 (16 lanes/row = 1 super-block, 8 KiB LDS iq2s_grid, 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_iq2_s_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        threadgroup const uint2 * sgrid,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ib   = lane / 2;
    const short hf   = lane % 2;
    const int   nb   = args.ne00 / QK_K;
    const int   qs_off = 2  + 4 * (int) ib + 2 * (int) hf;
    const int   sg_off = 34 + 4 * (int) ib + 2 * (int) hf;
    const int   qh_off = 66 + (int) ib;
    const int   sc_off = 74 + (int) ib;
    const ushort hf_sh = 4 * hf;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const char * ax = src0_im + (uint64_t) rr * args.nb01;

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y4_off = 4 * (int) lane;
        for (int ibl = 0; ibl < nb; ++ibl) {
            device const char * xb = ax + (uint64_t) ibl * sizeof(block_iq2_s);
            const uint qs2  = (uint) (*(device const ushort  *) (xb + qs_off));
            const uint sg2  = (uint) (*(device const ushort  *) (xb + sg_off));
            const uint qh_h = ((uint) (*(device const uint8_t *) (xb + qh_off)) >> hf_sh) & 0xFu;
            const uint sc_n = ((uint) (*(device const uint8_t *) (xb + sc_off)) >> hf_sh) & 0xFu;
            const uint s0   = sg2 & 0xFFu;
            const uint s1   = sg2 >> 8;
            const float dl  = (float) (*(device const half *) xb) * (0.5f + (float) sc_n) * 0.25f;

            const uint2 g0 = sgrid[(qs2 & 0xFFu) | (( qh_h       & 3u) << 8)];
            const uint2 g1 = sgrid[(qs2 >> 8)    | (((qh_h >> 2) & 3u) << 8)];

            const float4 w0 = moe_sign4_w64(float4(as_type<uchar4>(g0.x)), s0     ) * dl;
            const float4 w1 = moe_sign4_w64(float4(as_type<uchar4>(g0.y)), s0 >> 4) * dl;
            const float4 w2 = moe_sign4_w64(float4(as_type<uchar4>(g1.x)), s1     ) * dl;
            const float4 w3 = moe_sign4_w64(float4(as_type<uchar4>(g1.y)), s1 >> 4) * dl;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                sumf[c] += dot(w0, y4[0]) + dot(w1, y4[1]) + dot(w2, y4[2]) + dot(w3, y4[3]);
            }
            y4_off += QK_K / 4;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_iq2_s_f32_w64")]]
kernel void kernel_moe_t1_iq2_s_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, tg_first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue_nsg4<32>(args, map, sorted, dst, tgpig, tiitg, im, nr, r_start, tg_first_row)) {
        return;
    }

    threadgroup uint2 * sgrid = (threadgroup uint2 *) shmem;
    for (int i = (int) tiitg; i < 1024; i += 256) {
        sgrid[i] = as_type<uint2>(iq2s_grid[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_row = tg_first_row + (int) sgitg * 8;
    if (first_row >= args.ne01) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_iq2_s_core<1>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_iq2_s_core<2>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_iq2_s_core<3>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else {
        moe_t1_iq2_s_core<4>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    }
}

// --- IQ3_XXS Tier 1 FM=4 (16 lanes/row = 1 super-block, 1 KiB LDS iq3xxs_grid, 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_iq3_xxs_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        threadgroup const uint32_t * sgrid,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ib   = lane / 2;
    const short hf   = lane % 2;
    const int   nb   = args.ne00 / QK_K;
    const int   qs_off  = 2  + 8 * (int) ib + 4 * (int) hf;
    const int   gas_off = 66 + 4 * (int) ib;
    const ushort s_sh   = 14 * hf;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const char * ax = src0_im + (uint64_t) rr * args.nb01;

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y4_off = 4 * (int) lane;
        for (int ibl = 0; ibl < nb; ++ibl) {
            device const char * xb = ax + (uint64_t) ibl * sizeof(block_iq3_xxs);
            const uint qs4   = moe_ld_u32(xb + qs_off);
            const uint aux32 = moe_ld_u32(xb + gas_off);
            const uint s7_0  = (aux32 >> (s_sh + 0)) & 127u;
            const uint s7_1  = (aux32 >> (s_sh + 7)) & 127u;
            const uint s0    = s7_0 | ((popcount(s7_0) & 1u) << 7);
            const uint s1    = s7_1 | ((popcount(s7_1) & 1u) << 7);
            const float dl   = (float) (*(device const half *) xb) * (0.5f + (float) (aux32 >> 28)) * 0.5f;

            const uint g0 = sgrid[ qs4        & 0xFFu];
            const uint g1 = sgrid[(qs4 >>  8) & 0xFFu];
            const uint g2 = sgrid[(qs4 >> 16) & 0xFFu];
            const uint g3 = sgrid[ qs4 >> 24         ];

            const float4 w0 = moe_sign4_w64(float4(as_type<uchar4>(g0)), s0     ) * dl;
            const float4 w1 = moe_sign4_w64(float4(as_type<uchar4>(g1)), s0 >> 4) * dl;
            const float4 w2 = moe_sign4_w64(float4(as_type<uchar4>(g2)), s1     ) * dl;
            const float4 w3 = moe_sign4_w64(float4(as_type<uchar4>(g3)), s1 >> 4) * dl;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                sumf[c] += dot(w0, y4[0]) + dot(w1, y4[1]) + dot(w2, y4[2]) + dot(w3, y4[3]);
            }
            y4_off += QK_K / 4;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_iq3_xxs_f32_w64")]]
kernel void kernel_moe_t1_iq3_xxs_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, tg_first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue_nsg4<32>(args, map, sorted, dst, tgpig, tiitg, im, nr, r_start, tg_first_row)) {
        return;
    }

    threadgroup uint32_t * sgrid = (threadgroup uint32_t *) shmem;
    sgrid[tiitg] = iq3xxs_grid[tiitg];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_row = tg_first_row + (int) sgitg * 8;
    if (first_row >= args.ne01) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_iq3_xxs_core<1>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_iq3_xxs_core<2>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_iq3_xxs_core<3>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else {
        moe_t1_iq3_xxs_core<4>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    }
}

// --- IQ1_M Tier 1 FM=4 (16 lanes/row = 1 super-block, 8 KiB LDS iq1s_grid_gpu, 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_iq1_m_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        threadgroup const uint32_t * sgrid,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ib   = lane / 2;
    const short hf   = lane % 2;
    const int   nb   = args.ne00 / QK_K;
    const int   qs_off = 4 * (int) ib + 2 * (int) hf;
    const int   qh_off = 32 + 2 * (int) ib + (int) hf;
    const int   sc_idx = (int) (ib >> 1);
    const ushort sc_sh = 6 * (ib & 1) + 3 * hf;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const char * ax = src0_im + (uint64_t) rr * args.nb01;

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y4_off = 4 * (int) lane;
        for (int ibl = 0; ibl < nb; ++ibl) {
            device const char * xb = ax + (uint64_t) ibl * sizeof(block_iq1_m);
            const uint qs2 = (uint) (*(device const ushort  *) (xb + qs_off));
            const uint qh  = (uint) (*(device const uint8_t *) (xb + qh_off));
            device const ushort * sc = (device const ushort *) (xb + 48);
            const ushort sc0 = sc[0], sc1 = sc[1], sc2 = sc[2], sc3 = sc[3];
            const ushort d_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
            const ushort sc_ib = sc_idx == 0 ? sc0 : (sc_idx == 1 ? sc1 : (sc_idx == 2 ? sc2 : sc3));
            const float dl     = (float) as_type<half>(d_u16) * (float) (2u * ((sc_ib >> sc_sh) & 7u) + 1u);
            const float delta0 = (qh & 0x08u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);
            const float delta1 = (qh & 0x80u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA);

            const uint g0 = sgrid[(qs2 & 0xFFu) | (( qh       & 7u) << 8)];
            const uint g1 = sgrid[(qs2 >> 8)    | (((qh >> 4) & 7u) << 8)];

            const float4 w0 = (float4(as_type<uchar4>( g0       & 0x0F0F0F0Fu)) + delta0) * dl;
            const float4 w1 = (float4(as_type<uchar4>((g0 >> 4) & 0x0F0F0F0Fu)) + delta0) * dl;
            const float4 w2 = (float4(as_type<uchar4>( g1       & 0x0F0F0F0Fu)) + delta1) * dl;
            const float4 w3 = (float4(as_type<uchar4>((g1 >> 4) & 0x0F0F0F0Fu)) + delta1) * dl;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                sumf[c] += dot(w0, y4[0]) + dot(w1, y4[1]) + dot(w2, y4[2]) + dot(w3, y4[3]);
            }
            y4_off += QK_K / 4;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_iq1_m_f32_w64")]]
kernel void kernel_moe_t1_iq1_m_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, tg_first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue_nsg4<32>(args, map, sorted, dst, tgpig, tiitg, im, nr, r_start, tg_first_row)) {
        return;
    }

    threadgroup uint32_t * sgrid = (threadgroup uint32_t *) shmem;
    for (int i = (int) tiitg; i < NGRID_IQ1S; i += 256) {
        sgrid[i] = iq1s_grid_gpu[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_row = tg_first_row + (int) sgitg * 8;
    if (first_row >= args.ne01) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_iq1_m_core<1>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_iq1_m_core<2>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_iq1_m_core<3>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else {
        moe_t1_iq1_m_core<4>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    }
}

// --- IQ1_S Tier 1 FM=4 (16 lanes/row = 1 super-block, 8 KiB LDS iq1s_grid_gpu, 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_iq1_s_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        threadgroup const uint32_t * sgrid,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ib   = lane / 2;
    const short hf   = lane % 2;
    const int   nb   = args.ne00 / QK_K;
    const int   qs_off = 2  + 4 * (int) ib + 2 * (int) hf;
    const int   qh_off = 34 + 2 * (int) ib;
    const ushort qh_sh = 6 * hf;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const char * ax = src0_im + (uint64_t) rr * args.nb01;

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y4_off = 4 * (int) lane;
        for (int ibl = 0; ibl < nb; ++ibl) {
            device const char * xb = ax + (uint64_t) ibl * sizeof(block_iq1_s);
            const uint qs2  = (uint) (*(device const ushort *) (xb + qs_off));
            const uint qh   = (uint) (*(device const ushort *) (xb + qh_off));
            const uint qhs  = qh >> qh_sh;
            const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
            const float dl    = (float) (*(device const half *) xb) * (float) (2u * ((qh >> 12) & 7u) + 1u);

            const uint g0 = sgrid[(qs2 & 0xFFu) | (( qhs       & 7u) << 8)];
            const uint g1 = sgrid[(qs2 >> 8)    | (((qhs >> 3) & 7u) << 8)];

            const float4 w0 = (float4(as_type<uchar4>( g0       & 0x0F0F0F0Fu)) + delta) * dl;
            const float4 w1 = (float4(as_type<uchar4>((g0 >> 4) & 0x0F0F0F0Fu)) + delta) * dl;
            const float4 w2 = (float4(as_type<uchar4>( g1       & 0x0F0F0F0Fu)) + delta) * dl;
            const float4 w3 = (float4(as_type<uchar4>((g1 >> 4) & 0x0F0F0F0Fu)) + delta) * dl;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                sumf[c] += dot(w0, y4[0]) + dot(w1, y4[1]) + dot(w2, y4[2]) + dot(w3, y4[3]);
            }
            y4_off += QK_K / 4;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_iq1_s_f32_w64")]]
kernel void kernel_moe_t1_iq1_s_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, tg_first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue_nsg4<32>(args, map, sorted, dst, tgpig, tiitg, im, nr, r_start, tg_first_row)) {
        return;
    }

    threadgroup uint32_t * sgrid = (threadgroup uint32_t *) shmem;
    for (int i = (int) tiitg; i < NGRID_IQ1S; i += 256) {
        sgrid[i] = iq1s_grid_gpu[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_row = tg_first_row + (int) sgitg * 8;
    if (first_row >= args.ne01) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_iq1_s_core<1>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_iq1_s_core<2>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_iq1_s_core<3>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else {
        moe_t1_iq1_s_core<4>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    }
}

// --- IQ2_XXS Tier 1 FM=4 (16 lanes/row = 1 super-block, 2 KiB LDS iq2xxs_grid, 8 rows/wave64) ---

template<short NC>
static inline void moe_t1_iq2_xxs_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        threadgroup const uint2 * sgrid,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ib   = lane / 2;
    const short hf   = lane % 2;
    const int   nb   = args.ne00 / QK_K;
    const int   qs_off  = 2 + 8 * (int) ib + 2 * (int) hf;
    const int   aux_off = 6 + 8 * (int) ib;
    const ushort s_sh   = 14 * hf;

    for (int rp = 0; rp < 2; ++rp) {
        const int row_base = first_row + 4 * rp;
        if (row_base >= args.ne01) {
            break;
        }
        const int row = row_base + (int) grp;
        const int rr  = min(row, args.ne01 - 1);
        device const char * ax = src0_im + (uint64_t) rr * args.nb01;

        float sumf[NC];
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            sumf[c] = 0.0f;
        }

        int y4_off = 4 * (int) lane;
        for (int ibl = 0; ibl < nb; ++ibl) {
            device const char * xb = ax + (uint64_t) ibl * sizeof(block_iq2_xxs);
            const uint qs2   = (uint) (*(device const ushort *) (xb + qs_off));
            const uint aux32 = moe_ld_u32(xb + aux_off);
            const uint s7_0  = (aux32 >> (s_sh + 0)) & 127u;
            const uint s7_1  = (aux32 >> (s_sh + 7)) & 127u;
            const uint s0    = s7_0 | ((popcount(s7_0) & 1u) << 7);
            const uint s1    = s7_1 | ((popcount(s7_1) & 1u) << 7);
            const float dl   = (float) (*(device const half *) xb) * (0.5f + (float) (aux32 >> 28)) * 0.25f;

            const uint2 g0 = sgrid[qs2 & 0xFFu];
            const uint2 g1 = sgrid[qs2 >> 8];

            const float4 w0 = moe_sign4_w64(float4(as_type<uchar4>(g0.x)), s0     ) * dl;
            const float4 w1 = moe_sign4_w64(float4(as_type<uchar4>(g0.y)), s0 >> 4) * dl;
            const float4 w2 = moe_sign4_w64(float4(as_type<uchar4>(g1.x)), s1     ) * dl;
            const float4 w3 = moe_sign4_w64(float4(as_type<uchar4>(g1.y)), s1 >> 4) * dl;

            FOR_UNROLL (short c = 0; c < NC; ++c) {
                device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                sumf[c] += dot(w0, y4[0]) + dot(w1, y4[1]) + dot(w2, y4[2]) + dot(w3, y4[3]);
            }
            y4_off += QK_K / 4;
        }

        moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf, row, lane);
    }
}

[[host_name("kernel_moe_t1_iq2_xxs_f32_w64")]]
kernel void kernel_moe_t1_iq2_xxs_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        threadgroup char * shmem [[threadgroup(0)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, tg_first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue_nsg4<32>(args, map, sorted, dst, tgpig, tiitg, im, nr, r_start, tg_first_row)) {
        return;
    }

    threadgroup uint2 * sgrid = (threadgroup uint2 *) shmem;
    sgrid[tiitg] = as_type<uint2>(iq2xxs_grid[tiitg]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int first_row = tg_first_row + (int) sgitg * 8;
    if (first_row >= args.ne01) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_iq2_xxs_core<1>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_iq2_xxs_core<2>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_iq2_xxs_core<3>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    } else {
        moe_t1_iq2_xxs_core<4>(args, src0_im, y_base, f_slot, dst, sgrid, first_row, tiisg);
    }
}

// --- Q2_K Tier 1 FM=4 (16 lanes/row = 1 super-block, 8 rows/wave64, zero LDS) ---

template<short NC, short RPS, short NPASS>
static inline void moe_t1_q2_K_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        int first_row,
        ushort tiisg) {
    const short  grp    = tiisg / 16;
    const short  lane   = tiisg % 16;
    const short  iq     = lane / 8;
    const short  ir     = lane % 8;
    const short  is     = ir / 4;
    const int    qs_off = 16 + 32 * (int) iq + 4 * (int) ir;
    const int    sc_off = 8 * (int) iq;
    const ushort sh_is  = 8 * is;
    const int    nb     = args.ne00 / QK_K;
    const uint64_t row_step = (uint64_t) 4 * args.nb01;

    for (int pass = 0; pass < NPASS; ++pass) {
        const int p_first_row = first_row + pass * (4 * RPS);
        if (p_first_row >= args.ne01) {
            break;
        }
        const int row0   = p_first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / 4 : 0;

        device const char * x_base = src0_im + (uint64_t) rr0 * args.nb01;

        float sumf[RPS][NC];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                sumf[rp][c] = 0.0f;
            }
        }

        int y4_off = 32 * (int) iq + (int) ir;
        #pragma clang loop unroll(disable)
        for (int ib = 0; ib < nb; ++ib) {
            device const char * xr = x_base + (uint64_t) ib * sizeof(block_q2_K);
            uint q4_b[RPS], scl_b[RPS], sch_b[RPS], dm_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                q4_b[rp]  = moe_ld_u32(xr + qs_off);
                scl_b[rp] = moe_ld_u32(xr + sc_off);
                sch_b[rp] = moe_ld_u32(xr + sc_off + 4);
                dm_b[rp]  = moe_ld_u32(xr + 80);
                xr += (rp < max_rp) ? row_step : 0;
            }

            if (NC == 1) {
                device const float4 * y4 = (device const float4 *) y_base[0] + y4_off;
                const float4 y0 = y4[ 0];
                const float4 y1 = y4[ 8];
                const float4 y2 = y4[16];
                const float4 y3 = y4[24];
                const float sy0 = (y0.x + y0.y) + (y0.z + y0.w);
                const float sy1 = (y1.x + y1.y) + (y1.z + y1.w);
                const float sy2 = (y2.x + y2.y) + (y2.z + y2.w);
                const float sy3 = (y3.x + y3.y) + (y3.z + y3.w);

                FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                    const uint32_t q4    = q4_b[rp];
                    const uint32_t sc_lo = scl_b[rp];
                    const uint32_t sc_hi = sch_b[rp];
                    const half2    dm    = as_type<half2>(dm_b[rp]);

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
                    sumf[rp][0] = fma((float) dm.x, p, fma(-(float) dm.y, m, sumf[rp][0]));
                }
            } else {
                FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                    const uint32_t q4    = q4_b[rp];
                    const uint32_t sc_lo = scl_b[rp];
                    const uint32_t sc_hi = sch_b[rp];
                    const half2    dm    = as_type<half2>(dm_b[rp]);
                    const float    d     = (float) dm.x;
                    const float    dmin  = (float) dm.y;

                    const uint b0 = (sc_lo >> (sh_is +  0)) & 0xFFu;
                    const uint b2 = (sc_lo >> (sh_is + 16)) & 0xFFu;
                    const uint b4 = (sc_hi >> (sh_is +  0)) & 0xFFu;
                    const uint b6 = (sc_hi >> (sh_is + 16)) & 0xFFu;

                    {
                        const float4 wa = float4(as_type<uchar4>( q4       & 0x03030303u)) * (d * (float) (b0 & 0xFu)) - (dmin * (float) (b0 >> 4));
                        const float4 wb = float4(as_type<uchar4>((q4 >> 2) & 0x03030303u)) * (d * (float) (b2 & 0xFu)) - (dmin * (float) (b2 >> 4));
                        FOR_UNROLL (short c = 0; c < NC; ++c) {
                            device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                            sumf[rp][c] += dot(wa, y4[0]) + dot(wb, y4[8]);
                        }
                    }
                    {
                        const float4 wc = float4(as_type<uchar4>((q4 >> 4) & 0x03030303u)) * (d * (float) (b4 & 0xFu)) - (dmin * (float) (b4 >> 4));
                        const float4 wd = float4(as_type<uchar4>((q4 >> 6) & 0x03030303u)) * (d * (float) (b6 & 0xFu)) - (dmin * (float) (b6 >> 4));
                        FOR_UNROLL (short c = 0; c < NC; ++c) {
                            device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                            sumf[rp][c] += dot(wc, y4[16]) + dot(wd, y4[24]);
                        }
                    }
                }
            }
            y4_off += QK_K / 4;
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const int row = p_first_row + 4 * (int) rp + (int) grp;
            moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf[rp], row, lane);
        }
    }
}

[[host_name("kernel_moe_t1_q2_K_f32_w64")]]
kernel void kernel_moe_t1_q2_K_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<8>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_q2_K_core<1, 2, 1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_q2_K_core<2, 2, 1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_q2_K_core<3, 1, 2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else {
        moe_t1_q2_K_core<4, 1, 2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    }
}

// --- MXFP4 Tier 1 FM=4 (16 lanes/row, 4 lanes/block, burst prefetch, 16 rows/wave64, zero LDS) ---

template<short NC, short RPS, short NPASS>
static inline void moe_t1_mxfp4_core(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0_im,
        thread device const char * const (&y_base)[4],
        thread const int (&f_slot)[4],
        device char * dst,
        int first_row,
        ushort tiisg) {
    const short grp  = tiisg / 16;
    const short lane = tiisg % 16;
    const short ix   = lane / 4;
    const short hl   = lane % 4;
    const int   nb   = args.ne00 / QK_MXFP4;
    const int qs_off = 1 + 4 * (int) hl;
    const uint64_t row_step = (uint64_t) 4 * args.nb01;

    for (int pass = 0; pass < NPASS; ++pass) {
        const int p_first_row = first_row + pass * (4 * RPS);
        if (p_first_row >= args.ne01) {
            break;
        }
        const int row0   = p_first_row + (int) grp;
        const int rr0    = min(row0, args.ne01 - 1);
        const int rem    = args.ne01 - 1 - row0;
        const int max_rp = rem > 0 ? rem / 4 : 0;

        device const char * x_base = src0_im + (uint64_t) rr0 * args.nb01;

        float sumf[RPS][NC];
        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                sumf[rp][c] = 0.0f;
            }
        }

        int y4_off = (int) ix * 8 + (int) hl;
        #pragma clang loop unroll(disable)
        for (int ib = ix; ib < nb; ib += 4) {
            device const char * xr = x_base + (uint64_t) ib * sizeof(block_mxfp4);
            uint    qs4_b[RPS];
            uint8_t exp_b[RPS];
            FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                qs4_b[rp] = moe_ld_u32_b1(xr + qs_off);
                exp_b[rp] = *(device const uint8_t *) xr;
                xr += (rp < max_rp) ? row_step : 0;
            }

            if (NC <= 2) {
                float2 y0e[NC], y0o[NC], y1e[NC], y1o[NC];
                FOR_UNROLL (short c = 0; c < NC; ++c) {
                    device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                    const float4 yl = y4[0];
                    const float4 yh = y4[4];
                    y0e[c] = float2(yl.x, yl.z);
                    y0o[c] = float2(yl.y, yl.w);
                    y1e[c] = float2(yh.x, yh.z);
                    y1o[c] = float2(yh.y, yh.w);
                }

                FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                    const uint    w  = qs4_b[rp];
                    const uint8_t e  = exp_b[rp];
                    const float2  a0 = e2m1_pk2(w      );
                    const float2  b0 = e2m1_pk2(w >>  8);
                    const float2  a1 = e2m1_pk2(w >>  4);
                    const float2  b1 = e2m1_pk2(w >> 12);
                    const float   d  = e <= 240u ? e8m0_to_fp32_s14(e) : e8m0_to_fp32(e);

                    FOR_UNROLL (short c = 0; c < NC; ++c) {
                        const float2 acc2 = y0e[c] * a0 + y0o[c] * b0 + y1e[c] * a1 + y1o[c] * b1;
                        const float  s    = acc2.x + acc2.y;
                        sumf[rp][c] = fma(d, e <= 240u ? s : s * 16384.0f, sumf[rp][c]);
                    }
                }
            } else {
                FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
                    const uint    w  = qs4_b[rp];
                    const uint8_t e  = exp_b[rp];
                    const float2  a0 = e2m1_pk2(w      );
                    const float2  b0 = e2m1_pk2(w >>  8);
                    const float2  a1 = e2m1_pk2(w >>  4);
                    const float2  b1 = e2m1_pk2(w >> 12);
                    const float4  wa = float4(a0.x, b0.x, a0.y, b0.y);
                    const float4  wb = float4(a1.x, b1.x, a1.y, b1.y);
                    const float   d  = e <= 240u ? e8m0_to_fp32_s14(e) : e8m0_to_fp32(e);

                    FOR_UNROLL (short c = 0; c < NC; ++c) {
                        device const float4 * y4 = (device const float4 *) y_base[c] + y4_off;
                        const float s = dot(wa, y4[0]) + dot(wb, y4[4]);
                        sumf[rp][c] = fma(d, e <= 240u ? s : s * 16384.0f, sumf[rp][c]);
                    }
                }
            }
            y4_off += 4 * 8;
        }

        FOR_UNROLL (short rp = 0; rp < RPS; ++rp) {
            const int row = p_first_row + 4 * (int) rp + (int) grp;
            moe_t1_store_sw<16, NC>(args, dst, f_slot, sumf[rp], row, lane);
        }
    }
}

[[host_name("kernel_moe_t1_mxfp4_f32_w64")]]
kernel void kernel_moe_t1_mxfp4_f32_w64(
        constant ggml_metal_kargs_moe_t1 & args,
        device const char * src0, device const char * src1,
        device const uint32_t * map, device const int32_t * sorted, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]]) {
    int im, first_row;
    short nr;
    uint32_t r_start;
    if (!moe_t1_prologue<16>(args, map, sorted, dst, tgpig, tiisg, im, nr, r_start, first_row)) {
        return;
    }

    int f_slot[4];
    device const char * y_base[4];
    moe_t1_load_slots(args, src1, sorted, r_start, nr, f_slot, y_base);
    device const char * src0_im = src0 + (uint64_t) im * args.nb02;

    if (nr == 1) {
        moe_t1_mxfp4_core<1, 4, 1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 2) {
        moe_t1_mxfp4_core<2, 4, 1>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else if (nr == 3) {
        moe_t1_mxfp4_core<3, 2, 2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    } else {
        moe_t1_mxfp4_core<4, 2, 2>(args, src0_im, y_base, f_slot, dst, first_row, tiisg);
    }
}
