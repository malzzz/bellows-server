// C12 routing-aware MoE test, per-occupancy microkernel cost profiler, and real trace replay harness.
// Usage:
//   test-moe-routing                        (default: deterministic correctness test suite)
//   test-moe-routing --mode test            (deterministic correctness test suite)
//   test-moe-routing --mode sweep           (per-occupancy cost curve sweep across target model shapes)
//   test-moe-routing --mode replay --trace <path> [--type <t>] [--ne00 K] [--ne01 N] [--ne02 E]
//                                  [--slices 16,24,32,...] [--iters N] [--layers L] [--verify] [--ffn]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

struct moe_trace_hdr {
    char     magic[8];
    int32_t  layer_idx;
    int32_t  proj_kind;
    int32_t  src0_type;
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne20;
    int32_t  ne21;
    uint64_t eval_seq;
};

struct moe_trace_record {
    moe_trace_hdr        hdr;
    std::vector<int32_t> ids;
};

static std::vector<moe_trace_record> load_trace(const char * path) {
    std::vector<moe_trace_record> out;
    FILE * fp = fopen(path, "rb");
    if (!fp) {
        std::fprintf(stderr, "ERROR: cannot open trace file: %s\n", path);
        return out;
    }
    while (true) {
        moe_trace_record rec;
        if (fread(&rec.hdr, sizeof(rec.hdr), 1, fp) != 1) {
            break;
        }
        if (memcmp(rec.hdr.magic, "MOETRC01", 8) != 0) {
            std::fprintf(stderr, "ERROR: bad trace magic\n");
            break;
        }
        const size_t n = (size_t) rec.hdr.ne20 * (size_t) rec.hdr.ne21;
        rec.ids.resize(n);
        if (fread(rec.ids.data(), sizeof(int32_t), n, fp) != n) {
            break;
        }
        out.push_back(std::move(rec));
    }
    fclose(fp);
    return out;
}

static ggml_type parse_ggml_type(const std::string & s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * name = ggml_type_name((ggml_type) t);
        if (name && s == name) {
            return (ggml_type) t;
        }
    }
    return GGML_TYPE_COUNT;
}

static ggml_context * make_ctx(int n_tensors) {
    struct ggml_init_params p = {
        /*.mem_size   =*/ (size_t) n_tensors * ggml_tensor_overhead() + ggml_graph_overhead_custom(1024, false) + 65536,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    return ggml_init(p);
}

// deterministic fast fill that quantizes properly via ggml_quantize_chunk for any type
static void fill_tensor_det(ggml_tensor * t, uint32_t seed) {
    const int64_t ne0 = t->ne[0];
    const int64_t nrows = ggml_nrows(t);
    const int64_t n = ne0 * nrows;
    if (t->type == GGML_TYPE_F32) {
        std::vector<float> buf((size_t) n);
        uint32_t x = seed ^ 0x9E3779B9u;
        for (int64_t i = 0; i < n; ++i) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            buf[(size_t) i] = ((float) (int32_t) (x & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
        return;
    }

    const int64_t blck = ggml_blck_size(t->type);
    if (ne0 % blck != 0) {
        std::fprintf(stderr, "ERROR: ne0=%lld not divisible by blck_size=%lld for %s\n",
                     (long long) ne0, (long long) blck, ggml_type_name(t->type));
        std::exit(1);
    }

    // For large expert banks, generate a quantized tile pattern and repeat with per-expert variation
    // so initialization takes milliseconds rather than seconds while exercising diverse quantized weights.
    const size_t row_bytes = ggml_row_size(t->type, ne0);
    const bool slow_quant = (t->type == GGML_TYPE_IQ1_S || t->type == GGML_TYPE_IQ1_M ||
                             t->type == GGML_TYPE_IQ2_XXS || t->type == GGML_TYPE_IQ2_XS || t->type == GGML_TYPE_IQ2_S);
    const int64_t pattern_rows = std::min<int64_t>(nrows, slow_quant ? 4 : 64);
    std::vector<float> f32_pat((size_t) (ne0 * pattern_rows));
    uint32_t x = seed ^ 0xA5A5A5A5u;
    for (int64_t i = 0; i < ne0 * pattern_rows; ++i) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        f32_pat[(size_t) i] = ((float) (int32_t) (x & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    }
    std::vector<uint8_t> q_pat((size_t) pattern_rows * row_bytes);
    std::vector<float> imat((size_t) ne0, 1.0f);
    ggml_quantize_init(t->type);
    ggml_quantize_chunk(t->type, f32_pat.data(), q_pat.data(), 0, pattern_rows, ne0, imat.data());

    std::vector<uint8_t> full(ggml_nbytes(t));
    for (int64_t r = 0; r < nrows; ++r) {
        const int64_t pr = (r + (r / 64) * 7) % pattern_rows;
        memcpy(full.data() + (size_t) r * row_bytes, q_pat.data() + (size_t) pr * row_bytes, row_bytes);
    }
    ggml_backend_tensor_set(t, full.data(), 0, full.size());
}

static ggml_backend_t init_gpu_backend() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        std::fprintf(stderr, "ERROR: no GPU backend found\n");
        return nullptr;
    }
    ggml_backend_t b = ggml_backend_dev_init(dev, nullptr);
    return b;
}

static double compute_nmse(const float * ref, const float * got, size_t n, double & max_abs, bool & finite) {
    double sse = 0.0, ssq = 0.0;
    max_abs = 0.0;
    finite = true;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            finite = false;
            return 1.0;
        }
        const double d = (double) got[i] - (double) ref[i];
        sse += d * d;
        ssq += (double) ref[i] * (double) ref[i];
        max_abs = std::max(max_abs, std::abs(d));
    }
    return ssq > 0.0 ? sse / ssq : sse;
}

static bool verify_mmid_case(
        ggml_backend_t gpu,
        ggml_backend_t cpu,
        const char * label,
        ggml_type wtype,
        int64_t K,
        int64_t N,
        int64_t n_exp,
        int64_t top_k,
        int64_t n_tok,
        const std::vector<int32_t> & ids_vec,
        double tol = 5e-3) {
    auto eval_on = [&](ggml_backend_t b) {
        ggml_context * ctx_in = make_ctx(12);
        ggml_tensor * w   = ggml_new_tensor_3d(ctx_in, wtype, K, N, n_exp);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, K, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, top_k, n_tok);
        ggml_tensor * sc  = wtype == GGML_TYPE_NVFP4 ? ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, n_exp) : nullptr;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_in, b);
        fill_tensor_det(w, 13);
        fill_tensor_det(x, 29);
        ggml_backend_tensor_set(ids, ids_vec.data(), 0, ggml_nbytes(ids));
        if (sc) {
            std::vector<float> sv((size_t) n_exp, 0.75f);
            ggml_backend_tensor_set(sc, sv.data(), 0, ggml_nbytes(sc));
        }

        ggml_context * ctx = make_ctx(24);
        ggml_tensor * out = sc ? ggml_mul_mat_id_ext(ctx, w, x, ids, sc, nullptr)
                               : ggml_mul_mat_id(ctx, w, x, ids);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));
        ggml_gallocr_alloc_graph(alloc, gf);
        if (b == gpu) {
            std::vector<float> nan_init((size_t) ggml_nelements(out), std::numeric_limits<float>::quiet_NaN());
            ggml_backend_tensor_set(out, nan_init.data(), 0, ggml_nbytes(out));
        }
        ggml_backend_graph_compute(b, gf);

        std::vector<float> res((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx_in);
        return res;
    };

    const auto got = eval_on(gpu);
    const auto ref = eval_on(cpu);
    double sse = 0.0, ssq = 0.0;
    double max_abs = 0.0;
    bool finite = true;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            finite = false;
            break;
        }
        const double d = (double) got[i] - (double) ref[i];
        sse += d * d;
        ssq += (double) ref[i] * (double) ref[i];
        max_abs = std::max(max_abs, std::abs(d));
    }
    const double nmse = ssq > 0.0 ? sse / ssq : sse;
    const bool ok = finite && nmse <= tol;
    std::printf("  %-46s: finite=%d nmse=%.3e max_abs=%.3e : %s\n",
                label, (int) finite, nmse, max_abs, ok ? "OK" : "FAIL");
    return ok;
}

static bool verify_ffn_case(
        ggml_backend_t gpu,
        ggml_backend_t cpu,
        const char * label,
        ggml_type w_gu_type,
        ggml_type w_dn_type,
        int64_t D,
        int64_t H,
        int64_t n_exp,
        int64_t top_k,
        int64_t n_tok,
        const std::vector<int32_t> & ids_vec,
        double tol = 5e-3) {
    auto eval_on = [&](ggml_backend_t b) {
        ggml_context * ctx_in = make_ctx(16);
        ggml_tensor * wg  = ggml_new_tensor_3d(ctx_in, w_gu_type, D, H, n_exp);
        ggml_tensor * wu  = ggml_new_tensor_3d(ctx_in, w_gu_type, D, H, n_exp);
        ggml_tensor * wd  = ggml_new_tensor_3d(ctx_in, w_dn_type, H, D, n_exp);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, top_k, n_tok);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_in, b);
        fill_tensor_det(wg, 11);
        fill_tensor_det(wu, 19);
        fill_tensor_det(wd, 23);
        fill_tensor_det(x,  31);
        ggml_backend_tensor_set(ids, ids_vec.data(), 0, ggml_nbytes(ids));

        ggml_context * ctx = make_ctx(32);
        ggml_tensor * g   = ggml_mul_mat_id(ctx, wg, x, ids);
        ggml_tensor * u   = ggml_mul_mat_id(ctx, wu, x, ids);
        ggml_tensor * act = ggml_swiglu_split(ctx, g, u);
        ggml_tensor * out = ggml_mul_mat_id(ctx, wd, act, ids);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));
        ggml_gallocr_alloc_graph(alloc, gf);
        if (b == gpu) {
            std::vector<float> nan_init((size_t) ggml_nelements(out), std::numeric_limits<float>::quiet_NaN());
            ggml_backend_tensor_set(out, nan_init.data(), 0, ggml_nbytes(out));
        }
        ggml_backend_graph_compute(b, gf);

        std::vector<float> res((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx_in);
        return res;
    };

    const auto got = eval_on(gpu);
    const auto ref = eval_on(cpu);
    double sse = 0.0, ssq = 0.0;
    bool finite = true;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            finite = false;
            break;
        }
        const double d = (double) got[i] - (double) ref[i];
        sse += d * d;
        ssq += (double) ref[i] * (double) ref[i];
    }
    const double nmse = ssq > 0.0 ? sse / ssq : sse;
    const bool ok = finite && nmse <= tol;
    std::printf("  %-46s: finite=%d nmse=%.3e : %s\n",
                label, (int) finite, nmse, ok ? "OK" : "FAIL");
    return ok;
}

static std::vector<int32_t> make_skewed_ids(int64_t n_exp, int64_t top_k, int64_t n_tok, bool with_neg1) {
    const int64_t T = top_k * n_tok;
    std::vector<int32_t> ids((size_t) T);
    uint32_t rng = 0x12345678u;
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t k = 0; k < top_k; ++k) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            if (with_neg1 && (rng % 29 == 0)) {
                ids[(size_t) (t * top_k + k)] = -1;
            } else if ((rng % 100) < 45) {
                // hot head: 10% of experts get 45% of assignments
                const int64_t hot = std::max<int64_t>(1, n_exp / 10);
                ids[(size_t) (t * top_k + k)] = (int32_t) (rng % hot);
            } else {
                // sparse tail
                ids[(size_t) (t * top_k + k)] = (int32_t) (rng % n_exp);
            }
        }
    }
    return ids;
}

static int run_tests(ggml_backend_t gpu, ggml_backend_t cpu) {
    int fail = 0;
    std::printf("=== C12 MoE Routing Correctness Suite ===\n");

    // 1. All-cold (every active expert has 1..4 rows -> Tier B has 0 blocks!)
    {
        const int64_t n_exp = 256, top_k = 8, n_tok = 32;
        std::vector<int32_t> ids((size_t) (top_k * n_tok));
        for (int64_t i = 0; i < top_k * n_tok; ++i) {
            ids[(size_t) i] = (int32_t) (i % n_exp); // every expert has exactly 1 row
        }
        fail += !verify_mmid_case(gpu, cpu, "all-singleton MXFP4 256E/8A T=256", GGML_TYPE_MXFP4, 768, 256, n_exp, top_k, n_tok, ids);
        fail += !verify_mmid_case(gpu, cpu, "all-singleton Q2_K  256E/8A T=256", GGML_TYPE_Q2_K,  512, 256, n_exp, top_k, n_tok, ids);
        fail += !verify_mmid_case(gpu, cpu, "all-singleton Q4_K  256E/8A T=256", GGML_TYPE_Q4_K,  512, 256, n_exp, top_k, n_tok, ids);
    }

    // 2. All-hot (every active expert has 32 rows -> Tier A has 0 blocks!)
    {
        const int64_t n_exp = 256, top_k = 8, n_tok = 64;
        std::vector<int32_t> ids((size_t) (top_k * n_tok));
        for (int64_t i = 0; i < top_k * n_tok; ++i) {
            ids[(size_t) i] = (int32_t) (i % 16); // 16 experts x 32 rows each
        }
        fail += !verify_mmid_case(gpu, cpu, "all-hot(32) MXFP4 256E/8A T=512", GGML_TYPE_MXFP4, 768, 256, n_exp, top_k, n_tok, ids);
        fail += !verify_mmid_case(gpu, cpu, "all-hot(32) Q2_K  256E/8A T=512", GGML_TYPE_Q2_K,  512, 256, n_exp, top_k, n_tok, ids);
        fail += !verify_mmid_case(gpu, cpu, "all-hot(32) Q4_K  256E/8A T=512", GGML_TYPE_Q4_K,  512, 256, n_exp, top_k, n_tok, ids);
    }

    // 3. All -1 tail (0 valid expert blocks, all tail blocks)
    {
        const int64_t n_exp = 128, top_k = 8, n_tok = 32;
        std::vector<int32_t> ids((size_t) (top_k * n_tok), -1);
        fail += !verify_mmid_case(gpu, cpu, "all-neg1 MXFP4 128E/8A T=256", GGML_TYPE_MXFP4, 256, 128, n_exp, top_k, n_tok, ids, 1e-6);
        fail += !verify_mmid_case(gpu, cpu, "all-neg1 Q4_K  128E/8A T=256", GGML_TYPE_Q4_K,  256, 128, n_exp, top_k, n_tok, ids, 1e-6);
    }

    // 4. Exact boundary occupancies: 1..49 rows (hits cut0, cut1, TM16 nr1<=8/>8, TM32 nr1<=16/>16) + -1 tail
    {
        const int64_t n_exp = 256, top_k = 8;
        const int counts[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 39, 40, 48, 49 };
        std::vector<int32_t> raw;
        for (size_t e = 0; e < sizeof(counts) / sizeof(counts[0]); ++e) {
            for (int c = 0; c < counts[e]; ++c) {
                raw.push_back((int32_t) (e * 7 + 1));
            }
        }
        for (int c = 0; c < 13; ++c) {
            raw.push_back(-1);
        }
        while (raw.size() % (size_t) top_k != 0) {
            raw.push_back(200);
        }
        const int64_t n_tok = (int64_t) (raw.size() / (size_t) top_k);
        fail += !verify_mmid_case(gpu, cpu, "boundary-occ MXFP4",  GGML_TYPE_MXFP4,  768, 256, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "boundary-occ Q2_K",   GGML_TYPE_Q2_K,   512, 256, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "boundary-occ Q4_K",   GGML_TYPE_Q4_K,   512, 256, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "boundary-occ Q6_K",   GGML_TYPE_Q6_K,   512, 256, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "boundary-occ IQ4_NL", GGML_TYPE_IQ4_NL, 512, 256, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "boundary-occ IQ4_XS", GGML_TYPE_IQ4_XS, 512, 256, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "boundary-occ IQ1_S",  GGML_TYPE_IQ1_S,  512, 256, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "boundary-occ IQ2_XXS",GGML_TYPE_IQ2_XXS,512, 256, n_exp, top_k, n_tok, raw);

        // Non-multiple-of-64 ne01 tail rows (197) across T0_bmap, FM4, TM16, and TM32
        fail += !verify_mmid_case(gpu, cpu, "tail-ne01=197 MXFP4",  GGML_TYPE_MXFP4,  768, 197, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "tail-ne01=197 Q2_K",   GGML_TYPE_Q2_K,   512, 197, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "tail-ne01=197 Q4_K",   GGML_TYPE_Q4_K,   512, 197, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "tail-ne01=197 IQ4_NL", GGML_TYPE_IQ4_NL, 512, 197, n_exp, top_k, n_tok, raw);
        fail += !verify_mmid_case(gpu, cpu, "tail-ne01=197 IQ1_S",  GGML_TYPE_IQ1_S,  512, 197, n_exp, top_k, n_tok, raw);
    }

    // 4b. Sparse small-batch (pp16, pp24, avg < 1) on K-quants / IQ4_XS
    {
        auto ids16 = make_skewed_ids(256, 8, 16, true);
        auto ids24 = make_skewed_ids(256, 8, 24, true);
        fail += !verify_mmid_case(gpu, cpu, "sparse-pp16 IQ4_XS 256E/8A", GGML_TYPE_IQ4_XS, 512, 256, 256, 8, 16, ids16);
        fail += !verify_mmid_case(gpu, cpu, "sparse-pp24 Q6_K   256E/8A", GGML_TYPE_Q6_K,   512, 256, 256, 8, 24, ids24);
    }

    // 4c. Unaligned src1 view (4-byte offset) under hybrid dispatch
    {
        auto verify_unaligned_src1 = [&](const char * label, ggml_type t) -> bool {
            const int64_t K = 512, N = 256, ne02 = 256, top_k = 8, n_tok = 64;
            auto ids_vec = make_skewed_ids(ne02, top_k, n_tok, true);

            ggml_context * ctx_g = make_ctx(32);
            ggml_tensor * w_g    = ggml_new_tensor_3d(ctx_g, t, K, N, ne02);
            ggml_tensor * xraw_g = ggml_new_tensor_1d(ctx_g, GGML_TYPE_F32, (K + 1) * n_tok + 1);
            ggml_tensor * x_g    = ggml_view_3d(ctx_g, xraw_g, K, 1, n_tok, (size_t) (K + 1) * sizeof(float), (size_t) (K + 1) * sizeof(float), sizeof(float));
            ggml_tensor * ids_g  = ggml_new_tensor_2d(ctx_g, GGML_TYPE_I32, top_k, n_tok);
            ggml_tensor * out_g  = ggml_mul_mat_id(ctx_g, w_g, x_g, ids_g);
            ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors(ctx_g, gpu);
            fill_tensor_det(w_g, 51);
            fill_tensor_det(xraw_g, 52);
            ggml_backend_tensor_set(ids_g, ids_vec.data(), 0, ggml_nbytes(ids_g));

            ggml_cgraph * gf_g = ggml_new_graph(ctx_g);
            ggml_build_forward_expand(gf_g, out_g);
            ggml_backend_graph_compute(gpu, gf_g);
            ggml_backend_synchronize(gpu);
            std::vector<float> got((size_t) ggml_nelements(out_g));
            ggml_backend_tensor_get(out_g, got.data(), 0, ggml_nbytes(out_g));

            ggml_context * ctx_c = make_ctx(32);
            ggml_tensor * w_c    = ggml_new_tensor_3d(ctx_c, t, K, N, ne02);
            ggml_tensor * xraw_c = ggml_new_tensor_1d(ctx_c, GGML_TYPE_F32, (K + 1) * n_tok + 1);
            ggml_tensor * x_c    = ggml_view_3d(ctx_c, xraw_c, K, 1, n_tok, (size_t) (K + 1) * sizeof(float), (size_t) (K + 1) * sizeof(float), sizeof(float));
            ggml_tensor * ids_c  = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, top_k, n_tok);
            ggml_tensor * out_c  = ggml_mul_mat_id(ctx_c, w_c, x_c, ids_c);
            ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, cpu);
            std::vector<uint8_t> tmp(ggml_nbytes(w_g));
            ggml_backend_tensor_get(w_g, tmp.data(), 0, tmp.size());
            ggml_backend_tensor_set(w_c, tmp.data(), 0, tmp.size());
            tmp.resize(ggml_nbytes(xraw_g));
            ggml_backend_tensor_get(xraw_g, tmp.data(), 0, tmp.size());
            ggml_backend_tensor_set(xraw_c, tmp.data(), 0, tmp.size());
            ggml_backend_tensor_set(ids_c, ids_vec.data(), 0, ggml_nbytes(ids_c));

            ggml_cgraph * gf_c = ggml_new_graph(ctx_c);
            ggml_build_forward_expand(gf_c, out_c);
            ggml_backend_graph_compute(cpu, gf_c);
            std::vector<float> ref((size_t) ggml_nelements(out_c));
            ggml_backend_tensor_get(out_c, ref.data(), 0, ggml_nbytes(out_c));

            double max_abs = 0.0;
            bool finite = true;
            const double nmse = compute_nmse(ref.data(), got.data(), ref.size(), max_abs, finite);
            const bool ok = finite && nmse <= 5e-4;
            std::printf("  %-45s : finite=%d nmse=%.3e max_abs=%.3e : %s\n",
                        label, (int) finite, nmse, max_abs, ok ? "OK" : "FAIL");
            ggml_backend_buffer_free(buf_c);
            ggml_free(ctx_c);
            ggml_backend_buffer_free(buf_g);
            ggml_free(ctx_g);
            return ok;
        };
        fail += !verify_unaligned_src1("unaligned-src1 hybrid MXFP4 pp64", GGML_TYPE_MXFP4);
        fail += !verify_unaligned_src1("unaligned-src1 hybrid Q2_K  pp64", GGML_TYPE_Q2_K);
        fail += !verify_unaligned_src1("unaligned-src1 hybrid Q4_K  pp64", GGML_TYPE_Q4_K);
    }

    // 4d. In-place ids mutation invalidates moe_cache between two MUL_MAT_ID ops
    {
        const int64_t K = 512, N = 256, ne02 = 256, top_k = 8, n_tok = 64;
        auto ids_a = make_skewed_ids(ne02, top_k, n_tok, true);
        auto ids_b = make_skewed_ids(ne02, top_k, n_tok, false);
        for (auto & v : ids_b) {
            if (v >= 0) v = (v + 37) % (int32_t) ne02;
        }

        ggml_context * ctx_g = make_ctx(32);
        ggml_tensor * w_g    = ggml_new_tensor_3d(ctx_g, GGML_TYPE_Q2_K, K, N, ne02);
        ggml_tensor * x_g    = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, K, 1, n_tok);
        ggml_tensor * ids_g  = ggml_new_tensor_2d(ctx_g, GGML_TYPE_I32, top_k, n_tok);
        ggml_tensor * ids2_g = ggml_new_tensor_2d(ctx_g, GGML_TYPE_I32, top_k, n_tok);
        ggml_tensor * out1_g = ggml_mul_mat_id(ctx_g, w_g, x_g, ids_g);
        ggml_tensor * mut_g  = ggml_cpy(ctx_g, ids2_g, ids_g);
        ggml_tensor * out2_g = ggml_mul_mat_id(ctx_g, w_g, x_g, mut_g);
        ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors(ctx_g, gpu);
        fill_tensor_det(w_g, 61);
        fill_tensor_det(x_g, 62);
        ggml_backend_tensor_set(ids_g,  ids_a.data(), 0, ggml_nbytes(ids_g));
        ggml_backend_tensor_set(ids2_g, ids_b.data(), 0, ggml_nbytes(ids2_g));

        ggml_cgraph * gf_g = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf_g, out1_g);
        ggml_build_forward_expand(gf_g, out2_g);
        ggml_backend_graph_compute(gpu, gf_g);
        ggml_backend_synchronize(gpu);

        std::vector<float> got1((size_t) ggml_nelements(out1_g));
        std::vector<float> got2((size_t) ggml_nelements(out2_g));
        ggml_backend_tensor_get(out1_g, got1.data(), 0, ggml_nbytes(out1_g));
        ggml_backend_tensor_get(out2_g, got2.data(), 0, ggml_nbytes(out2_g));

        ggml_context * ctx_c = make_ctx(32);
        ggml_tensor * w_c    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_Q2_K, K, N, ne02);
        ggml_tensor * x_c    = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, K, 1, n_tok);
        ggml_tensor * ids1_c = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, top_k, n_tok);
        ggml_tensor * ids2_c = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, top_k, n_tok);
        ggml_tensor * out1_c = ggml_mul_mat_id(ctx_c, w_c, x_c, ids1_c);
        ggml_tensor * out2_c = ggml_mul_mat_id(ctx_c, w_c, x_c, ids2_c);
        ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, cpu);
        std::vector<uint8_t> tmp(ggml_nbytes(w_g));
        ggml_backend_tensor_get(w_g, tmp.data(), 0, tmp.size());
        ggml_backend_tensor_set(w_c, tmp.data(), 0, tmp.size());
        tmp.resize(ggml_nbytes(x_g));
        ggml_backend_tensor_get(x_g, tmp.data(), 0, tmp.size());
        ggml_backend_tensor_set(x_c, tmp.data(), 0, tmp.size());
        ggml_backend_tensor_set(ids1_c, ids_a.data(), 0, ggml_nbytes(ids1_c));
        ggml_backend_tensor_set(ids2_c, ids_b.data(), 0, ggml_nbytes(ids2_c));

        ggml_cgraph * gf_c = ggml_new_graph(ctx_c);
        ggml_build_forward_expand(gf_c, out1_c);
        ggml_build_forward_expand(gf_c, out2_c);
        ggml_backend_graph_compute(cpu, gf_c);

        std::vector<float> ref1((size_t) ggml_nelements(out1_c));
        std::vector<float> ref2((size_t) ggml_nelements(out2_c));
        ggml_backend_tensor_get(out1_c, ref1.data(), 0, ggml_nbytes(out1_c));
        ggml_backend_tensor_get(out2_c, ref2.data(), 0, ggml_nbytes(out2_c));

        double m1 = 0.0, m2 = 0.0;
        bool f1 = true, f2 = true;
        const double e1 = compute_nmse(ref1.data(), got1.data(), ref1.size(), m1, f1);
        const double e2 = compute_nmse(ref2.data(), got2.data(), ref2.size(), m2, f2);
        const bool ok = f1 && f2 && e1 <= 5e-4 && e2 <= 5e-4;
        std::printf("  %-45s : nmse1=%.3e nmse2=%.3e : %s\n",
                    "moe_cache ids-mutation invalidation Q2_K", e1, e2, ok ? "OK" : "FAIL");
        fail += !ok;

        ggml_backend_buffer_free(buf_c);
        ggml_free(ctx_c);
        ggml_backend_buffer_free(buf_g);
        ggml_free(ctx_g);
    }

    // 5. Skewed Zipfian multi-projection FFN (tests cross-op moe_cache reuse with different grid_x on gate/up vs down!)
    {
        auto ids64  = make_skewed_ids(256, 8,  64, true);
        auto ids128 = make_skewed_ids(256, 8, 128, false);
        auto ids512 = make_skewed_ids(512, 10, 64, true);
        fail += !verify_ffn_case(gpu, cpu, "FFN skewed MiMo Q2_K+MXFP4 pp64",   GGML_TYPE_Q2_K,  GGML_TYPE_MXFP4, 512, 256, 256, 8,  64, ids64);
        fail += !verify_ffn_case(gpu, cpu, "FFN skewed MiMo Q2_K+MXFP4 pp128",  GGML_TYPE_Q2_K,  GGML_TYPE_MXFP4, 512, 256, 256, 8, 128, ids128);
        fail += !verify_ffn_case(gpu, cpu, "FFN skewed Nemo MXFP4+MXFP4 pp64",  GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, 768, 256, 512, 10, 64, ids512);
        fail += !verify_ffn_case(gpu, cpu, "FFN skewed Qwen4 Q4_K+Q6_K pp64",   GGML_TYPE_Q4_K,  GGML_TYPE_Q6_K,  512, 256, 256, 8,  64, ids64);
    }

    // 6. Multi-WG scatter path (T > 4096, e.g. NemoChonk pp512 -> T = 5120)
    {
        auto ids_mwg = make_skewed_ids(512, 10, 512, true);
        fail += !verify_mmid_case(gpu, cpu, "MultiWG T=5120 skewed MXFP4", GGML_TYPE_MXFP4, 256, 128, 512, 10, 512, ids_mwg);
        fail += !verify_ffn_case (gpu, cpu, "MultiWG T=5120 skewed FFN MXFP4", GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, 256, 128, 512, 10, 512, ids_mwg);
    }

    std::printf("=== Summary: %d failures ===\n", fail);
    return fail;
}

static bool verify_dmoe_publish_case(
        ggml_backend_t gpu,
        ggml_backend_t cpu,
        const char * label,
        ggml_type wtype,
        int64_t K,
        int64_t N,
        int64_t n_exp,
        int64_t top_k,
        int64_t n_tok,
        const std::vector<int32_t> & ids_vec,
        bool wide_publish,
        double tol = 5e-3) {
    const float sentinel = 42.25f;
    ggml_context * ctx_g = make_ctx(24);
    ggml_tensor * w_g   = ggml_new_tensor_3d(ctx_g, wtype, K, N, n_exp);
    ggml_tensor * x_g   = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * ids_g = ggml_new_tensor_2d(ctx_g, GGML_TYPE_I32, top_k, n_tok);
    ggml_tensor * sc_g  = wtype == GGML_TYPE_NVFP4 ? ggml_new_tensor_1d(ctx_g, GGML_TYPE_F32, n_exp) : nullptr;
    ggml_tensor * out_g = sc_g ? ggml_mul_mat_id_ext(ctx_g, w_g, x_g, ids_g, sc_g, nullptr)
                               : ggml_mul_mat_id(ctx_g, w_g, x_g, ids_g);
    ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors(ctx_g, gpu);

    fill_tensor_det(w_g, 71);
    fill_tensor_det(x_g, 73);
    ggml_backend_tensor_set(ids_g, ids_vec.data(), 0, ggml_nbytes(ids_g));
    if (sc_g) {
        std::vector<float> sv((size_t) n_exp, 0.75f);
        ggml_backend_tensor_set(sc_g, sv.data(), 0, ggml_nbytes(sc_g));
    }
    std::vector<float> init_dst((size_t) ggml_nelements(out_g), sentinel);
    ggml_backend_tensor_set(out_g, init_dst.data(), 0, ggml_nbytes(out_g));

    ggml_cgraph * gf_g = ggml_new_graph(ctx_g);
    ggml_build_forward_expand(gf_g, out_g);
    ids_g->op = GGML_OP_TOSH_DMOE_PUBLISH;
    std::memset(ids_g->op_params, 0, sizeof(ids_g->op_params));
    ids_g->op_params[1] = wide_publish ? 1 : 0;
    ggml_backend_graph_compute(gpu, gf_g);
    ggml_backend_synchronize(gpu);

    std::vector<float> got((size_t) ggml_nelements(out_g));
    ggml_backend_tensor_get(out_g, got.data(), 0, ggml_nbytes(out_g));

    // CPU reference for valid slots
    ggml_context * ctx_c = make_ctx(24);
    ggml_tensor * w_c   = ggml_new_tensor_3d(ctx_c, wtype, K, N, n_exp);
    ggml_tensor * x_c   = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, K, 1, n_tok);
    ggml_tensor * ids_c = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, top_k, n_tok);
    ggml_tensor * sc_c  = wtype == GGML_TYPE_NVFP4 ? ggml_new_tensor_1d(ctx_c, GGML_TYPE_F32, n_exp) : nullptr;
    ggml_tensor * out_c = sc_c ? ggml_mul_mat_id_ext(ctx_c, w_c, x_c, ids_c, sc_c, nullptr)
                               : ggml_mul_mat_id(ctx_c, w_c, x_c, ids_c);
    ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, cpu);

    std::vector<uint8_t> tmp(ggml_nbytes(w_g));
    ggml_backend_tensor_get(w_g, tmp.data(), 0, tmp.size());
    ggml_backend_tensor_set(w_c, tmp.data(), 0, tmp.size());
    tmp.resize(ggml_nbytes(x_g));
    ggml_backend_tensor_get(x_g, tmp.data(), 0, tmp.size());
    ggml_backend_tensor_set(x_c, tmp.data(), 0, tmp.size());
    ggml_backend_tensor_set(ids_c, ids_vec.data(), 0, ggml_nbytes(ids_c));
    if (sc_c) {
        std::vector<float> sv((size_t) n_exp, 0.75f);
        ggml_backend_tensor_set(sc_c, sv.data(), 0, ggml_nbytes(sc_c));
    }

    ggml_cgraph * gf_c = ggml_new_graph(ctx_c);
    ggml_build_forward_expand(gf_c, out_c);
    ggml_backend_graph_compute(cpu, gf_c);

    std::vector<float> ref((size_t) ggml_nelements(out_c));
    ggml_backend_tensor_get(out_c, ref.data(), 0, ggml_nbytes(out_c));

    double sse = 0.0, ssq = 0.0;
    int bad_skip = 0;
    bool finite = true;
    for (int64_t tok = 0; tok < n_tok; ++tok) {
        for (int64_t u = 0; u < top_k; ++u) {
            const int32_t eid = ids_vec[(size_t) (tok * top_k + u)];
            const size_t base = (size_t) ((tok * top_k + u) * N);
            for (int64_t i = 0; i < N; ++i) {
                const float g = got[base + (size_t) i];
                if (!std::isfinite(g)) {
                    finite = false;
                }
                if (eid < 0) {
                    if (g != sentinel) {
                        bad_skip++;
                    }
                } else {
                    const double d = (double) g - (double) ref[base + (size_t) i];
                    sse += d * d;
                    ssq += (double) ref[base + (size_t) i] * (double) ref[base + (size_t) i];
                }
            }
        }
    }
    const double nmse = ssq > 0.0 ? sse / ssq : sse;
    const bool ok = finite && bad_skip == 0 && nmse <= tol;
    std::printf("  %-46s: finite=%d bad_skip=%d nmse=%.3e : %s\n",
                label, (int) finite, bad_skip, nmse, ok ? "OK" : "FAIL");

    ggml_backend_buffer_free(buf_c);
    ggml_free(ctx_c);
    ggml_backend_buffer_free(buf_g);
    ggml_free(ctx_g);
    return ok;
}

static bool verify_scaled_nvfp4_case(
        ggml_backend_t gpu,
        ggml_backend_t cpu,
        const char * label,
        int scale_gran, // 0=per-tensor, 1=per-expert, 2=per-channel-expert
        int64_t K,
        int64_t N,
        int64_t n_exp,
        int64_t top_k,
        int64_t n_tok,
        const std::vector<int32_t> & ids_vec,
        double tol = 5e-3) {
    auto eval_on = [&](ggml_backend_t b) {
        ggml_context * ctx = make_ctx(24);
        ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, N, n_exp);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
        ggml_tensor * sc  = scale_gran == 0 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1)
                          : scale_gran == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_exp)
                                            : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, n_exp);
        ggml_tensor * out = ggml_mul_mat_id_ext(ctx, w, x, ids, sc, nullptr);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b);

        fill_tensor_det(w, 81);
        fill_tensor_det(x, 83);
        ggml_backend_tensor_set(ids, ids_vec.data(), 0, ggml_nbytes(ids));
        std::vector<float> sv((size_t) ggml_nelements(sc));
        for (size_t i = 0; i < sv.size(); ++i) {
            sv[i] = 0.25f + 0.05f * (float) (i % 19);
        }
        ggml_backend_tensor_set(sc, sv.data(), 0, ggml_nbytes(sc));
        if (b == gpu) {
            std::vector<float> nan_init((size_t) ggml_nelements(out), std::numeric_limits<float>::quiet_NaN());
            ggml_backend_tensor_set(out, nan_init.data(), 0, ggml_nbytes(out));
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_graph_compute(b, gf);
        ggml_backend_synchronize(b);

        std::vector<float> res((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    };

    const auto got = eval_on(gpu);
    const auto ref = eval_on(cpu);
    double max_abs = 0.0;
    bool finite = true;
    const double nmse = compute_nmse(ref.data(), got.data(), ref.size(), max_abs, finite);
    const bool ok = finite && nmse <= tol;
    std::printf("  %-46s: finite=%d nmse=%.3e max_abs=%.3e : %s\n",
                label, (int) finite, nmse, max_abs, ok ? "OK" : "FAIL");
    return ok;
}

static bool verify_src1_type_case(
        ggml_backend_t gpu,
        ggml_backend_t cpu,
        const char * label,
        ggml_type wtype,
        ggml_type xtype,
        int64_t K,
        int64_t N,
        int64_t n_exp,
        int64_t top_k,
        int64_t n_tok,
        const std::vector<int32_t> & ids_vec,
        double tol = 1e-2) {
    // GPU runs xtype (e.g. F16), CPU reference uses F32 rounded through xtype
    std::vector<uint8_t> w_bytes;
    std::vector<float>   x_f32((size_t) (K * n_tok));
    std::vector<float>   got;
    {
        ggml_context * ctx = make_ctx(24);
        ggml_tensor * w   = ggml_new_tensor_3d(ctx, wtype, K, N, n_exp);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, xtype, K, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
        ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        fill_tensor_det(w, 91);
        fill_tensor_det(x, 97);
        ggml_backend_tensor_set(ids, ids_vec.data(), 0, ggml_nbytes(ids));
        std::vector<float> nan_init((size_t) ggml_nelements(out), std::numeric_limits<float>::quiet_NaN());
        ggml_backend_tensor_set(out, nan_init.data(), 0, ggml_nbytes(out));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_graph_compute(gpu, gf);
        ggml_backend_synchronize(gpu);

        w_bytes.resize(ggml_nbytes(w));
        ggml_backend_tensor_get(w, w_bytes.data(), 0, w_bytes.size());
        std::vector<ggml_fp16_t> x_f16((size_t) (K * n_tok));
        ggml_backend_tensor_get(x, x_f16.data(), 0, ggml_nbytes(x));
        for (size_t i = 0; i < x_f32.size(); ++i) {
            x_f32[i] = ggml_fp16_to_fp32(x_f16[i]);
        }

        got.resize((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    std::vector<float> ref;
    {
        ggml_context * ctx = make_ctx(24);
        ggml_tensor * w   = ggml_new_tensor_3d(ctx, wtype, K, N, n_exp);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
        ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
        ggml_backend_tensor_set(x, x_f32.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(ids, ids_vec.data(), 0, ggml_nbytes(ids));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_graph_compute(cpu, gf);

        ref.resize((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, ref.data(), 0, ggml_nbytes(out));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    double max_abs = 0.0;
    bool finite = true;
    const double nmse = compute_nmse(ref.data(), got.data(), ref.size(), max_abs, finite);
    const bool ok = finite && nmse <= tol;
    std::printf("  %-46s: finite=%d nmse=%.3e max_abs=%.3e : %s\n",
                label, (int) finite, nmse, max_abs, ok ? "OK" : "FAIL");
    return ok;
}

static int run_stress_tests(ggml_backend_t gpu, ggml_backend_t cpu) {
    int fail = 0;
    std::printf("=== C12 Adversarial Stress Suite ===\n");

    // A. All 28 wave64 src0 types under 3-tier hybrid (ne02=64, top_k=8, n_tok=96, T=768, avg=12) + -1 tail
    {
        const ggml_type types[] = {
            GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
            GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1,
            GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
            GGML_TYPE_MXFP4, GGML_TYPE_NVFP4,
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
            GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
            GGML_TYPE_Q1_0, GGML_TYPE_Q2_0, GGML_TYPE_PQ2_0, GGML_TYPE_PTQ1_0,
        };
        // Mix exact occupancies 1,2,3,4,5,6,7,8,9,15,16,17,32,33,48 + -1 tail in 64 experts
        std::vector<int32_t> raw;
        const int counts[] = { 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 32, 33, 40, 48, 52, 64, 1, 3, 19, 35, 11, 2, 5, 17 };
        for (size_t e = 0; e < sizeof(counts) / sizeof(counts[0]); ++e) {
            for (int c = 0; c < counts[e]; ++c) {
                raw.push_back((int32_t) (e * 2));
            }
        }
        for (int c = 0; c < 19; ++c) raw.push_back(-1);
        while (raw.size() % 8 != 0 || raw.size() < 8 * 96) {
            raw.push_back((int32_t) ((raw.size() % 5) * 11 + 1));
        }
        const int64_t n_tok = (int64_t) (raw.size() / 8);
        for (ggml_type t : types) {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "all-28-types 3-tier %s (N=197)", ggml_type_name(t));
            fail += !verify_mmid_case(gpu, cpu, lbl, t, 512, 197, 64, 8, n_tok, raw, 1e-2);
        }
    }

    // B. GGML_OP_TOSH_DMOE_PUBLISH wide (emit_tail=0) & narrow under 2-tier, 3-tier, MultiWG, and all-neg1
    {
        auto ids64  = make_skewed_ids(256, 8,  64, true);
        auto ids256 = make_skewed_ids(64,  8, 128, true); // avg=16 -> 3-tier!
        auto ids512 = make_skewed_ids(512, 10, 512, true); // MultiWG T=5120!
        std::vector<int32_t> all_neg(8 * 64, -1);

        fail += !verify_dmoe_publish_case(gpu, cpu, "DMOE wide 2-tier Q2_K   pp64",  GGML_TYPE_Q2_K,   512, 197, 256, 8,  64, ids64,  true);
        fail += !verify_dmoe_publish_case(gpu, cpu, "DMOE wide 2-tier MXFP4  pp64",  GGML_TYPE_MXFP4,  768, 197, 256, 8,  64, ids64,  true);
        fail += !verify_dmoe_publish_case(gpu, cpu, "DMOE wide 2-tier IQ1_S  pp64",  GGML_TYPE_IQ1_S,  512, 197, 256, 8,  64, ids64,  true);
        fail += !verify_dmoe_publish_case(gpu, cpu, "DMOE wide 2-tier IQ4_NL pp64",  GGML_TYPE_IQ4_NL, 512, 197, 256, 8,  64, ids64,  true);
        fail += !verify_dmoe_publish_case(gpu, cpu, "DMOE wide 3-tier Q4_K   pp128", GGML_TYPE_Q4_K,   512, 197,  64, 8, 128, ids256, true);
        fail += !verify_dmoe_publish_case(gpu, cpu, "DMOE wide 3-tier MXFP4  pp128", GGML_TYPE_MXFP4,  768, 197,  64, 8, 128, ids256, true);
        fail += !verify_dmoe_publish_case(gpu, cpu, "DMOE wide 3-tier NVFP4  pp128", GGML_TYPE_NVFP4,  512, 197,  64, 8, 128, ids256, true);
        fail += !verify_dmoe_publish_case(gpu, cpu, "DMOE wide MultiWG T=5120 MXFP4",GGML_TYPE_MXFP4,  256, 128, 512, 10, 512, ids512, true);
        fail += !verify_dmoe_publish_case(gpu, cpu, "DMOE wide all-neg1 Q2_K pp64",  GGML_TYPE_Q2_K,   512, 197, 256, 8,  64, all_neg, true, 1e-6);
        fail += !verify_dmoe_publish_case(gpu, cpu, "DMOE narrow Q2_K pp64",         GGML_TYPE_Q2_K,   512, 197, 256, 8,  64, ids64,  false);
    }

    // C. Scaled NVFP4 (per-tensor, per-expert, per-channel-expert) across 1, 16, 64, 128 tokens
    {
        auto ids1   = make_skewed_ids(64, 8,   1, true);
        auto ids16  = make_skewed_ids(64, 8,  16, true);
        auto ids64  = make_skewed_ids(64, 8,  64, true);
        auto ids128 = make_skewed_ids(64, 8, 128, true);
        fail += !verify_scaled_nvfp4_case(gpu, cpu, "scaled NVFP4 per-tensor pp1",    0, 512, 197, 64, 8,   1, ids1);
        fail += !verify_scaled_nvfp4_case(gpu, cpu, "scaled NVFP4 per-expert pp16",   1, 512, 197, 64, 8,  16, ids16);
        fail += !verify_scaled_nvfp4_case(gpu, cpu, "scaled NVFP4 per-tensor pp64",   0, 512, 197, 64, 8,  64, ids64);
        fail += !verify_scaled_nvfp4_case(gpu, cpu, "scaled NVFP4 per-expert pp64",   1, 512, 197, 64, 8,  64, ids64);
        fail += !verify_scaled_nvfp4_case(gpu, cpu, "scaled NVFP4 per-ch-exp pp64",   2, 512, 197, 64, 8,  64, ids64);
        fail += !verify_scaled_nvfp4_case(gpu, cpu, "scaled NVFP4 per-expert pp128",  1, 512, 197, 64, 8, 128, ids128);
        fail += !verify_scaled_nvfp4_case(gpu, cpu, "scaled NVFP4 per-ch-exp pp128",  2, 512, 197, 64, 8, 128, ids128);
    }

    // D. F16 src1 under compact indirect dispatch + FC_mul_mm_adaptive
    {
        auto ids64  = make_skewed_ids(64, 8,  64, true);
        auto ids128 = make_skewed_ids(64, 8, 128, true);
        fail += !verify_src1_type_case(gpu, cpu, "F16 src1 F16   pp64",  GGML_TYPE_F16,    GGML_TYPE_F16, 512, 197, 64, 8,  64, ids64);
        fail += !verify_src1_type_case(gpu, cpu, "F16 src1 Q2_K  pp64",  GGML_TYPE_Q2_K,   GGML_TYPE_F16, 512, 197, 64, 8,  64, ids64);
        fail += !verify_src1_type_case(gpu, cpu, "F16 src1 Q4_K  pp128", GGML_TYPE_Q4_K,   GGML_TYPE_F16, 512, 197, 64, 8, 128, ids128);
        fail += !verify_src1_type_case(gpu, cpu, "F16 src1 MXFP4 pp128", GGML_TYPE_MXFP4,  GGML_TYPE_F16, 512, 197, 64, 8, 128, ids128);
        fail += !verify_src1_type_case(gpu, cpu, "F16 src1 Q8_0  pp64",  GGML_TYPE_Q8_0,   GGML_TYPE_F16, 512, 197, 64, 8,  64, ids64);
        fail += !verify_src1_type_case(gpu, cpu, "F16 src1 IQ4_NL pp64", GGML_TYPE_IQ4_NL, GGML_TYPE_F16, 512, 197, 64, 8,  64, ids64);
    }

    // E. ne01 >= 32768 (out_ppl.ntg = 640 persistent loop) under T0_bmap + indirect dispatch
    {
        auto ids64 = make_skewed_ids(32, 4, 64, true);
        fail += !verify_mmid_case(gpu, cpu, "ntg=640 ne01=32768 IQ1_S   pp64", GGML_TYPE_IQ1_S,   256, 32768, 32, 4, 64, ids64, 1e-2);
        fail += !verify_mmid_case(gpu, cpu, "ntg=640 ne01=32800 IQ2_XXS pp64", GGML_TYPE_IQ2_XXS, 256, 32800, 32, 4, 64, ids64, 1e-2);
    }

    // F. bc_inp=true (ne00 % 32 != 0): F16, F32, BF16 with ne00 = 68, 70
    {
        auto ids64 = make_skewed_ids(64, 8, 64, true);
        fail += !verify_mmid_case(gpu, cpu, "bc_inp F16  K=68 pp64", GGML_TYPE_F16,  68, 197, 64, 8, 64, ids64);
        fail += !verify_mmid_case(gpu, cpu, "bc_inp F16  K=70 pp64", GGML_TYPE_F16,  70, 197, 64, 8, 64, ids64);
        fail += !verify_mmid_case(gpu, cpu, "bc_inp F32  K=68 pp64", GGML_TYPE_F32,  68, 197, 64, 8, 64, ids64);
        fail += !verify_mmid_case(gpu, cpu, "bc_inp F32  K=70 pp64", GGML_TYPE_F32,  70, 197, 64, 8, 64, ids64);
        fail += !verify_mmid_case(gpu, cpu, "bc_inp BF16 K=68 pp64", GGML_TYPE_BF16, 68, 197, 64, 8, 64, ids64, 1e-2);
        fail += !verify_mmid_case(gpu, cpu, "bc_inp BF16 K=70 pp64", GGML_TYPE_BF16, 70, 197, 64, 8, 64, ids64, 1e-2);
    }

    // G. Non-contiguous src0 (padded row stride -> acc_f32=1) under Hybrid + Indirect
    {
        const int64_t K = 256, N = 128, ne02 = 64, top_k = 8, n_tok = 64;
        auto ids_vec = make_skewed_ids(ne02, top_k, n_tok, true);
        auto eval_nc = [&](ggml_backend_t b) {
            ggml_context * ctx = make_ctx(24);
            ggml_tensor * wraw = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, K + 16, N, ne02);
            ggml_tensor * w    = ggml_view_3d(ctx, wraw, K, N, ne02, wraw->nb[1], wraw->nb[2], 0);
            ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
            ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
            ggml_tensor * out  = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b);
            fill_tensor_det(wraw, 101);
            fill_tensor_det(x, 103);
            ggml_backend_tensor_set(ids, ids_vec.data(), 0, ggml_nbytes(ids));
            if (b == gpu) {
                std::vector<float> nan_init((size_t) ggml_nelements(out), std::numeric_limits<float>::quiet_NaN());
                ggml_backend_tensor_set(out, nan_init.data(), 0, ggml_nbytes(out));
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(b, gf);
            ggml_backend_synchronize(b);
            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };
        const auto got = eval_nc(gpu);
        const auto ref = eval_nc(cpu);
        double max_abs = 0.0; bool finite = true;
        const double nmse = compute_nmse(ref.data(), got.data(), ref.size(), max_abs, finite);
        const bool ok = finite && nmse <= 5e-3;
        std::printf("  %-46s: finite=%d nmse=%.3e max_abs=%.3e : %s\n",
                    "non-contig src0 F16 (acc_f32=1) pp64", (int) finite, nmse, max_abs, ok ? "OK" : "FAIL");
        fail += !ok;
    }

    // H. moe_cache torture:
    // H1: 6 distinct grid_x values sharing one ids (forces ind_slot == -1 fallback on ops 4 & 5)
    {
        const int64_t K = 256, ne02 = 64, top_k = 8, n_tok = 64;
        const int64_t Ns[6] = { 64, 128, 192, 256, 320, 384 };
        auto ids_vec = make_skewed_ids(ne02, top_k, n_tok, true);
        auto eval_6gx = [&](ggml_backend_t b) {
            ggml_context * ctx = make_ctx(48);
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
            ggml_tensor * ws[6], * outs[6];
            for (int i = 0; i < 6; ++i) {
                ws[i]   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, K, Ns[i], ne02);
                outs[i] = ggml_mul_mat_id(ctx, ws[i], x, ids);
            }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b);
            fill_tensor_det(x, 111);
            ggml_backend_tensor_set(ids, ids_vec.data(), 0, ggml_nbytes(ids));
            for (int i = 0; i < 6; ++i) {
                fill_tensor_det(ws[i], 120 + (uint32_t) i);
                if (b == gpu) {
                    std::vector<float> nan_init((size_t) ggml_nelements(outs[i]), std::numeric_limits<float>::quiet_NaN());
                    ggml_backend_tensor_set(outs[i], nan_init.data(), 0, ggml_nbytes(outs[i]));
                }
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            for (int i = 0; i < 6; ++i) ggml_build_forward_expand(gf, outs[i]);
            ggml_backend_graph_compute(b, gf);
            ggml_backend_synchronize(b);
            std::vector<std::vector<float>> res(6);
            for (int i = 0; i < 6; ++i) {
                res[i].resize((size_t) ggml_nelements(outs[i]));
                ggml_backend_tensor_get(outs[i], res[i].data(), 0, ggml_nbytes(outs[i]));
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };
        const auto got = eval_6gx(gpu);
        const auto ref = eval_6gx(cpu);
        bool all_ok = true;
        double worst_nmse = 0.0;
        for (int i = 0; i < 6; ++i) {
            double ma = 0.0; bool fin = true;
            double nm = compute_nmse(ref[i].data(), got[i].data(), ref[i].size(), ma, fin);
            worst_nmse = std::max(worst_nmse, nm);
            if (!fin || nm > 5e-3) all_ok = false;
        }
        std::printf("  %-46s: worst_nmse=%.3e : %s\n",
                    "moe_cache 6x distinct grid_x overflow", worst_nmse, all_ok ? "OK" : "FAIL");
        fail += !all_ok;
    }

    // H2: Alternating policies P1 -> P2 -> P1 -> P2 (miss -> partial -> full -> partial) + separate ids view
    {
        const int64_t ne02 = 64, top_k = 8, n_tok = 64;
        auto ids_vec = make_skewed_ids(ne02, top_k, n_tok, true);
        auto eval_alt = [&](ggml_backend_t b) {
            ggml_context * ctx = make_ctx(48);
            ggml_tensor * x1   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 768, 1, n_tok);
            ggml_tensor * x2   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 1, n_tok);
            ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
            ggml_tensor * idsv = ggml_view_2d(ctx, ids, top_k, n_tok, ids->nb[1], 0);
            ggml_tensor * w0 = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 768, 197, ne02); // P1: FM4+TM16
            ggml_tensor * w1 = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 256, 197, ne02); // P2: T0+TM16
            ggml_tensor * w2 = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 768, 131, ne02); // P1 via idsv (ind_slot=-1!)
            ggml_tensor * w3 = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, 256, 131, ne02); // P2 again
            ggml_tensor * o0 = ggml_mul_mat_id(ctx, w0, x1, ids);
            ggml_tensor * o1 = ggml_mul_mat_id(ctx, w1, x2, ids);
            ggml_tensor * o2 = ggml_mul_mat_id(ctx, w2, x1, idsv);
            ggml_tensor * o3 = ggml_mul_mat_id(ctx, w3, x2, ids);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b);
            fill_tensor_det(x1, 131); fill_tensor_det(x2, 137);
            fill_tensor_det(w0, 139); fill_tensor_det(w1, 149);
            fill_tensor_det(w2, 151); fill_tensor_det(w3, 157);
            ggml_backend_tensor_set(ids, ids_vec.data(), 0, ggml_nbytes(ids));
            ggml_tensor * outs[4] = { o0, o1, o2, o3 };
            if (b == gpu) {
                for (int i = 0; i < 4; ++i) {
                    std::vector<float> nan_init((size_t) ggml_nelements(outs[i]), std::numeric_limits<float>::quiet_NaN());
                    ggml_backend_tensor_set(outs[i], nan_init.data(), 0, ggml_nbytes(outs[i]));
                }
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            for (int i = 0; i < 4; ++i) ggml_build_forward_expand(gf, outs[i]);
            ggml_backend_graph_compute(b, gf);
            ggml_backend_synchronize(b);
            std::vector<std::vector<float>> res(4);
            for (int i = 0; i < 4; ++i) {
                res[i].resize((size_t) ggml_nelements(outs[i]));
                ggml_backend_tensor_get(outs[i], res[i].data(), 0, ggml_nbytes(outs[i]));
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };
        const auto got = eval_alt(gpu);
        const auto ref = eval_alt(cpu);
        bool all_ok = true;
        double worst_nmse = 0.0;
        for (int i = 0; i < 4; ++i) {
            double ma = 0.0; bool fin = true;
            double nm = compute_nmse(ref[i].data(), got[i].data(), ref[i].size(), ma, fin);
            worst_nmse = std::max(worst_nmse, nm);
            if (!fin || nm > 5e-3) all_ok = false;
        }
        std::printf("  %-46s: worst_nmse=%.3e : %s\n",
                    "moe_cache P1->P2->P1(view)->P2", worst_nmse, all_ok ? "OK" : "FAIL");
        fail += !all_ok;
    }

    // H3: Non-contiguous ids view (nb21 > ne20 * 4), non-standard top_k (3, 7, 12), ne02=1024, ne02=16, ne02=1
    {
        auto ids_k3  = make_skewed_ids(64,  3, 64, true);
        auto ids_k7  = make_skewed_ids(64,  7, 64, true);
        auto ids_k12 = make_skewed_ids(64, 12, 64, true);
        auto ids_e1k = make_skewed_ids(1024, 8, 64, true);
        auto ids_e16 = make_skewed_ids(16, 4, 64, true);
        auto ids_e1  = make_skewed_ids(1,  1, 64, true);
        fail += !verify_mmid_case(gpu, cpu, "top_k=3  Q2_K  pp64",  GGML_TYPE_Q2_K,  512, 197,   64,  3, 64, ids_k3);
        fail += !verify_mmid_case(gpu, cpu, "top_k=7  MXFP4 pp64",  GGML_TYPE_MXFP4, 768, 197,   64,  7, 64, ids_k7);
        fail += !verify_mmid_case(gpu, cpu, "top_k=12 Q4_K  pp64",  GGML_TYPE_Q4_K,  512, 197,   64, 12, 64, ids_k12);
        fail += !verify_mmid_case(gpu, cpu, "ne02=1024 MXFP4 pp64", GGML_TYPE_MXFP4, 256, 128, 1024,  8, 64, ids_e1k);
        fail += !verify_mmid_case(gpu, cpu, "ne02=16   Q2_K  pp64", GGML_TYPE_Q2_K,  512, 197,   16,  4, 64, ids_e16);
        fail += !verify_mmid_case(gpu, cpu, "ne02=1    MXFP4 pp64", GGML_TYPE_MXFP4, 256, 128,    1,  1, 64, ids_e1);
    }

    // H4: Non-contiguous ids view (nb21 = (top_k + 3) * 4)
    {
        const int64_t K = 512, N = 197, ne02 = 64, top_k = 8, n_tok = 64;
        auto ids_vec = make_skewed_ids(ne02, top_k, n_tok, true);
        auto eval_nc_ids = [&](ggml_backend_t b) {
            ggml_context * ctx = make_ctx(24);
            ggml_tensor * w     = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, K, N, ne02);
            ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
            ggml_tensor * idraw = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k + 3, n_tok);
            ggml_tensor * ids   = ggml_view_2d(ctx, idraw, top_k, n_tok, idraw->nb[1], 0);
            ggml_tensor * out   = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, b);
            fill_tensor_det(w, 163);
            fill_tensor_det(x, 167);
            std::vector<int32_t> padded((size_t) ((top_k + 3) * n_tok), -99);
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t k = 0; k < top_k; ++k) {
                    padded[(size_t) (t * (top_k + 3) + k)] = ids_vec[(size_t) (t * top_k + k)];
                }
            }
            ggml_backend_tensor_set(idraw, padded.data(), 0, ggml_nbytes(idraw));
            if (b == gpu) {
                std::vector<float> nan_init((size_t) ggml_nelements(out), std::numeric_limits<float>::quiet_NaN());
                ggml_backend_tensor_set(out, nan_init.data(), 0, ggml_nbytes(out));
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(b, gf);
            ggml_backend_synchronize(b);
            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };
        const auto got = eval_nc_ids(gpu);
        const auto ref = eval_nc_ids(cpu);
        double ma = 0.0; bool fin = true;
        const double nm = compute_nmse(ref.data(), got.data(), ref.size(), ma, fin);
        const bool ok = fin && nm <= 5e-3;
        std::printf("  %-46s: finite=%d nmse=%.3e max_abs=%.3e : %s\n",
                    "non-contig ids view (nb21 padded)", (int) fin, nm, ma, ok ? "OK" : "FAIL");
        fail += !ok;
    }

    // H5: Empty-slice TP4 lookahead torture (normal MUL_MAT_ID followed by empty-weight MUL_MAT_ID sharing ids)
    {
        const int64_t K = 512, N = 128, ne02 = 64, top_k = 8, n_tok = 64;
        auto ids_vec = make_skewed_ids(ne02, top_k, n_tok, true);
        ggml_context * ctx = make_ctx(32);
        ggml_tensor * w0  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, K, N, ne02);
        ggml_tensor * w1  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, K, 0, ne02); // empty TP slice!
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_tok);
        ggml_tensor * o0  = ggml_mul_mat_id(ctx, w0, x, ids);
        ggml_tensor * o1  = ggml_mul_mat_id(ctx, w1, x, ids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        fill_tensor_det(w0, 173);
        fill_tensor_det(x, 179);
        ggml_backend_tensor_set(ids, ids_vec.data(), 0, ggml_nbytes(ids));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, o0);
        ggml_build_forward_expand(gf, o1);
        ggml_backend_graph_compute(gpu, gf);
        ggml_backend_synchronize(gpu);
        std::vector<float> got((size_t) ggml_nelements(o0));
        ggml_backend_tensor_get(o0, got.data(), 0, ggml_nbytes(o0));
        bool ok = true;
        for (float v : got) if (!std::isfinite(v)) ok = false;
        std::printf("  %-46s: finite=%d : %s\n",
                    "empty-slice lookahead (ne01=0)", (int) ok, ok ? "OK" : "FAIL");
        fail += !ok;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    std::printf("=== Stress Summary: %d failures ===\n", fail);
    return fail;
}

static double bench_graph_us(
        ggml_backend_t gpu,
        ggml_cgraph * gf,
        int warmup,
        int iters) {
    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute(gpu, gf);
    }
    ggml_backend_synchronize(gpu);

    std::vector<double> samples;
    samples.reserve((size_t) iters);
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(gpu, gf);
        ggml_backend_synchronize(gpu);
        const auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static int run_sweep(ggml_backend_t gpu, int iters, const std::string & shape_filter) {
    struct sweep_shape {
        const char * name;
        ggml_type    type;
        int64_t      K;
        int64_t      N;
        int64_t      ne02;
        int64_t      e_act;
    };
    const sweep_shape shapes[] = {
        { "mimo_gu_q2k",       GGML_TYPE_Q2_K,    4096,  512, 256,  64 },
        { "mimo_dn_mxfp4",     GGML_TYPE_MXFP4,    512, 4096, 256,  64 },
        { "nemo_up_mxfp4",     GGML_TYPE_MXFP4,    768, 1024, 512,  64 },
        { "nemo_dn_mxfp4",     GGML_TYPE_MXFP4,   1024,  768, 512,  64 },
        { "qwen4_gu_q4k",      GGML_TYPE_Q4_K,    2048,  128, 256,  64 },
        { "qwen4_gu_iq4xs",    GGML_TYPE_IQ4_XS,  2048,  128, 256,  64 },
        { "qwen4_dn_q6k",      GGML_TYPE_Q6_K,     256, 2048, 256,  64 },
        { "ink2m_gu_iq4nl",    GGML_TYPE_IQ4_NL,  2304, 2304, 128,  64 },
        { "ink2m_dn_iq4nl",    GGML_TYPE_IQ4_NL,  1152, 2304, 128,  64 },
        { "ink2s_gu_iq1s",     GGML_TYPE_IQ1_S,   4608, 1152, 384,  64 },
        { "ink2s_dn_iq2xxs",   GGML_TYPE_IQ2_XXS,  512, 4608, 384,  64 },
    };
    const int occs[] = { 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64 };

    for (const auto & sh : shapes) {
        if (!shape_filter.empty() && shape_filter != sh.name) {
            continue;
        }
        std::printf("\n=== SWEEP %s (%s [%lld,%lld,%lld], E_act=%lld) ===\n",
                    sh.name, ggml_type_name(sh.type),
                    (long long) sh.K, (long long) sh.N, (long long) sh.ne02, (long long) sh.e_act);
        std::printf("  %4s %6s | %9s %9s %9s\n", "occ", "T", "us_total", "us/exp", "us/row");

        ggml_context * ctx_w = make_ctx(4);
        ggml_tensor * w = ggml_new_tensor_3d(ctx_w, sh.type, sh.K, sh.N, sh.ne02);
        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, gpu);
        fill_tensor_det(w, 7);

        for (int m : occs) {
            // Use top_k = 1 so n_tok = e_act * m >= 64 (> 32), preventing T0 fallback when forcing TM16/TM32.
            const int64_t top_k = 1;
            const int64_t T = sh.e_act * m;
            const int64_t n_tok = T;
            if (n_tok < 2) {
                continue;
            }
            std::vector<int32_t> idv((size_t) T);
            // Spread across stride so experts are not trivially adjacent in memory
            const int64_t step = std::max<int64_t>(1, sh.ne02 / sh.e_act);
            for (int64_t e = 0; e < sh.e_act; ++e) {
                const int32_t eid = (int32_t) ((e * step) % sh.ne02);
                for (int c = 0; c < m; ++c) {
                    const int64_t idx = (int64_t) c * sh.e_act + e;
                    idv[(size_t) idx] = eid;
                }
            }

            ggml_context * ctx_in = make_ctx(8);
            ggml_tensor * x   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, sh.K, 1, n_tok);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, top_k, n_tok);
            ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, gpu);
            fill_tensor_det(x, 17);
            ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

            ggml_context * ctx = make_ctx(16);
            ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
            ggml_gallocr_alloc_graph(alloc, gf);

            const double us = bench_graph_us(gpu, gf, 3, iters);
            std::printf("  %4d %6lld | %9.1f %9.2f %9.3f\n",
                        m, (long long) T, us, us / (double) sh.e_act, us / (double) T);
            std::fflush(stdout);

            ggml_gallocr_free(alloc);
            ggml_free(ctx);
            ggml_backend_buffer_free(buf_in);
            ggml_free(ctx_in);
        }

        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
    }
    return 0;
}

static int run_replay(
        ggml_backend_t gpu,
        ggml_backend_t cpu,
        const std::string & trace_path,
        ggml_type type_ov,
        int64_t ne00_ov,
        int64_t ne01_ov,
        int64_t ne02_ov,
        const std::vector<int> & slices,
        int iters,
        int max_layers,
        bool do_verify,
        bool do_ffn,
        ggml_type dn_type_ov,
        int64_t dn_ne00_ov,
        int64_t dn_ne01_ov) {
    auto recs = load_trace(trace_path.c_str());
    if (recs.empty()) {
        return 1;
    }

    // Group by eval_seq and pick first eval_seq with maximum ne21
    uint64_t best_seq = 0;
    int32_t  best_ntok = 0;
    for (const auto & r : recs) {
        if (r.hdr.ne21 > best_ntok) {
            best_ntok = r.hdr.ne21;
            best_seq  = r.hdr.eval_seq;
        }
    }
    std::vector<const moe_trace_record *> layers;
    for (const auto & r : recs) {
        if (r.hdr.eval_seq == best_seq && r.hdr.ne21 == best_ntok) {
            layers.push_back(&r);
            if (max_layers > 0 && (int) layers.size() >= max_layers) {
                break;
            }
        }
    }
    if (layers.empty()) {
        std::fprintf(stderr, "ERROR: no matching layer records\n");
        return 1;
    }

    const ggml_type wtype = type_ov != GGML_TYPE_COUNT ? type_ov : (ggml_type) layers[0]->hdr.src0_type;
    const int64_t K    = ne00_ov > 0 ? ne00_ov : layers[0]->hdr.ne00;
    const int64_t N    = ne01_ov > 0 ? ne01_ov : layers[0]->hdr.ne01;
    const int64_t ne02 = ne02_ov > 0 ? ne02_ov : layers[0]->hdr.ne02;
    const int64_t top_k = layers[0]->hdr.ne20;

    std::printf("=== REPLAY %s: %zu layers, %s [%lld,%lld,%lld], top_k=%lld, max_tok=%d%s ===\n",
                trace_path.c_str(), layers.size(), ggml_type_name(wtype),
                (long long) K, (long long) N, (long long) ne02, (long long) top_k, best_ntok,
                do_ffn ? " (FFN)" : "");

    ggml_context * ctx_w = make_ctx(8);
    ggml_tensor * w0 = ggml_new_tensor_3d(ctx_w, wtype, K, N, ne02);
    ggml_tensor * w1 = do_ffn ? ggml_new_tensor_3d(ctx_w, wtype, K, N, ne02) : nullptr;
    ggml_tensor * wd = nullptr;
    if (do_ffn) {
        const ggml_type dt = dn_type_ov != GGML_TYPE_COUNT ? dn_type_ov : wtype;
        const int64_t dk   = dn_ne00_ov > 0 ? dn_ne00_ov : N;
        const int64_t dn   = dn_ne01_ov > 0 ? dn_ne01_ov : K;
        wd = ggml_new_tensor_3d(ctx_w, dt, dk, dn, ne02);
    }
    ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, gpu);
    fill_tensor_det(w0, 7);
    if (w1) fill_tensor_det(w1, 13);
    if (wd) fill_tensor_det(wd, 23);

    int fail = 0;
    bool verified = false;
    std::printf("  %4s %6s | %9s %9s %9s\n", "pp", "avg", "ms_all", "us/layer", "tok/s_moe");
    for (int pp : slices) {
        if (pp > best_ntok) {
            continue;
        }
        const int64_t T = (int64_t) pp * top_k;
        const int nL = (int) layers.size();

        ggml_context * ctx_in = make_ctx(nL + 8);
        ggml_tensor * x = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, K, 1, pp);
        std::vector<ggml_tensor *> id_ts((size_t) nL);
        for (int l = 0; l < nL; ++l) {
            id_ts[(size_t) l] = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, top_k, pp);
        }
        ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, gpu);
        fill_tensor_det(x, 37);
        for (int l = 0; l < nL; ++l) {
            ggml_backend_tensor_set(id_ts[(size_t) l], layers[(size_t) l]->ids.data(), 0, (size_t) T * sizeof(int32_t));
        }

        ggml_context * ctx = make_ctx(nL * 8 + 32);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, (size_t) nL * 8 + 32, false);
        for (int l = 0; l < nL; ++l) {
            if (do_ffn) {
                ggml_tensor * g   = ggml_mul_mat_id(ctx, w0, x, id_ts[(size_t) l]);
                ggml_tensor * u   = ggml_mul_mat_id(ctx, w1, x, id_ts[(size_t) l]);
                ggml_tensor * act = ggml_swiglu_split(ctx, g, u);
                ggml_tensor * dn  = ggml_mul_mat_id(ctx, wd, act, id_ts[(size_t) l]);
                ggml_build_forward_expand(gf, dn);
            } else {
                ggml_tensor * out = ggml_mul_mat_id(ctx, w0, x, id_ts[(size_t) l]);
                ggml_build_forward_expand(gf, out);
            }
        }
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        ggml_gallocr_alloc_graph(alloc, gf);

        const double us = bench_graph_us(gpu, gf, 2, iters);
        const double ms = us / 1000.0;
        std::printf("  %4d %6.2f | %9.3f %9.1f %9.1f\n",
                    pp, (double) T / (double) ne02, ms, us / (double) nL, (double) pp / (ms / 1000.0));
        std::fflush(stdout);

        if (do_verify && !verified) {
            verified = true;
            std::vector<int32_t> id0(layers[0]->ids.begin(), layers[0]->ids.begin() + T);
            fail += !verify_mmid_case(gpu, cpu, "replay layer0 verify", wtype, K, N, ne02, top_k, pp, id0);
        }

        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        ggml_backend_buffer_free(buf_in);
        ggml_free(ctx_in);
    }

    ggml_backend_buffer_free(buf_w);
    ggml_free(ctx_w);
    return fail;
}

int main(int argc, char ** argv) {
    std::string mode = "test";
    std::string trace_path;
    std::string shape_filter;
    ggml_type type_ov    = GGML_TYPE_COUNT;
    ggml_type dn_type_ov = GGML_TYPE_COUNT;
    int64_t ne00_ov = 0, ne01_ov = 0, ne02_ov = 0;
    int64_t dn_ne00_ov = 0, dn_ne01_ov = 0;
    int iters = 7;
    int max_layers = 0;
    bool do_verify = false;
    bool do_ffn = false;
    std::vector<int> slices = { 16, 24, 32, 36, 40, 48, 64, 96, 128, 192, 256, 512 };

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (a == "--trace" && i + 1 < argc) {
            trace_path = argv[++i];
        } else if (a == "--shape" && i + 1 < argc) {
            shape_filter = argv[++i];
        } else if (a == "--type" && i + 1 < argc) {
            type_ov = parse_ggml_type(argv[++i]);
        } else if (a == "--dn-type" && i + 1 < argc) {
            dn_type_ov = parse_ggml_type(argv[++i]);
        } else if (a == "--ne00" && i + 1 < argc) {
            ne00_ov = atoll(argv[++i]);
        } else if (a == "--ne01" && i + 1 < argc) {
            ne01_ov = atoll(argv[++i]);
        } else if (a == "--ne02" && i + 1 < argc) {
            ne02_ov = atoll(argv[++i]);
        } else if (a == "--dn-ne00" && i + 1 < argc) {
            dn_ne00_ov = atoll(argv[++i]);
        } else if (a == "--dn-ne01" && i + 1 < argc) {
            dn_ne01_ov = atoll(argv[++i]);
        } else if (a == "--iters" && i + 1 < argc) {
            iters = atoi(argv[++i]);
        } else if (a == "--layers" && i + 1 < argc) {
            max_layers = atoi(argv[++i]);
        } else if (a == "--verify") {
            do_verify = true;
        } else if (a == "--ffn") {
            do_ffn = true;
        } else if (a == "--slices" && i + 1 < argc) {
            slices.clear();
            std::string s = argv[++i];
            size_t pos = 0;
            while (pos < s.size()) {
                size_t comma = s.find(',', pos);
                if (comma == std::string::npos) comma = s.size();
                slices.push_back(std::stoi(s.substr(pos, comma - pos)));
                pos = comma + 1;
            }
        }
    }

    ggml_backend_t gpu = init_gpu_backend();
    if (!gpu) {
        return 1;
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 8);

    int rc = 0;
    if (mode == "test") {
        rc = run_tests(gpu, cpu);
    } else if (mode == "stress") {
        rc = run_stress_tests(gpu, cpu);
    } else if (mode == "sweep") {
        rc = run_sweep(gpu, iters, shape_filter);
    } else if (mode == "replay") {
        rc = run_replay(gpu, cpu, trace_path, type_ov, ne00_ov, ne01_ov, ne02_ov,
                        slices, iters, max_layers, do_verify, do_ffn, dn_type_ov, dn_ne00_ov, dn_ne01_ov);
    } else {
        std::fprintf(stderr, "ERROR: unknown mode '%s'\n", mode.c_str());
        rc = 1;
    }

    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return rc;
}
