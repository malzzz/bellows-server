// checks the MUL_MAT+ADD packs of the Metal graph reorder (devices, pack readers, src1 rows), and that the encoder fuses
// no MUL_MAT+ADD the reorder leaves unpacked
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-fusion.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

static constexpr int     n_tensors = 64;
static constexpr float   scale     = 2.0f;
static constexpr float   norm_eps  = 1e-6f;
// a mat-mul the few-row MMA kernels take: K a multiple of their 64-weight step, 2..16 src1 rows
static constexpr int64_t n_k       = 64;
static constexpr int64_t n_m       = 16;
static constexpr int64_t n_rows    = 8;
// src1 row counts below, inside and above the 2..16 rows of the few-row MMA kernels
static const std::vector<int64_t> batch_rows = { 1, 4, 9, 64, 512 };

struct device_case {
    const char * name;

    bool has_native_simdgroup_mm;
    bool packed;
};

// a device with probed simdgroup matrices that are native (MTLGPUFamilyApple7+) only if has_native_simdgroup_mm
static ggml_metal_device_props device_props(bool has_native_simdgroup_mm) {
    ggml_metal_device_props props = {};
    props.has_simdgroup_mm = has_native_simdgroup_mm;
    return props;
}

// the index of t in the nodes of graph, -1 if absent
static int node_index(ggml_cgraph * graph, const ggml_tensor * t) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (ggml_graph_node(graph, i) == t) {
            return i;
        }
    }
    return -1;
}

// the reordered positions of the tracked nodes
static std::vector<int> node_positions(ggml_cgraph * graph, const std::vector<ggml_tensor *> & tracked) {
    std::vector<int> res;
    for (const ggml_tensor * t : tracked) {
        res.push_back(node_index(graph, t));
    }
    return res;
}

// allocates the tensors of ctx in a CPU buffer marked as weights, as the model loader does
static ggml_backend_buffer_t alloc_weights(ggml_context * ctx) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buffer;
}

// what the add sums with the mat-mul
enum add_operand_kind {
    ADD_RESIDUAL,  // a same-shape activation
    ADD_BIAS,      // a one-row bias weight
    ADD_BIAS_VIEW, // a view of a bias weight
};

static const char * add_operand_name(add_operand_kind kind) {
    switch (kind) {
        case ADD_RESIDUAL:  return "residual";
        case ADD_BIAS:      return "bias";
        case ADD_BIAS_VIEW: return "bias view";
    }
    return "?";
}

static ggml_tensor * new_add_operand(ggml_context * ctx, ggml_context * ctx_w, add_operand_kind kind, int64_t rows) {
    switch (kind) {
        case ADD_RESIDUAL:  return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_m, rows);
        case ADD_BIAS:      return ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_m, 1);
        case ADD_BIAS_VIEW: return ggml_reshape_2d(ctx, ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, n_m), n_m, 1);
    }
    return nullptr;
}

// the reordered positions of a mat-mul with rows src1 rows, the add of an operand of kind to it and an independent
// mat-mul, which the reorder runs between the first mat-mul and the add unless the pair is packed
static std::vector<int> reorder_mul_mat_add(int64_t rows, add_operand_kind kind) {
    ggml_init_params params = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(params);
    ggml_context * ctx_w = ggml_init(params);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, rows);
    ggml_tensor * mm    = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * add   = ggml_add(ctx, mm, new_add_operand(ctx, ctx_w, kind, rows));
    ggml_tensor * other = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_backend_buffer_t weights = alloc_weights(ctx_w);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, add);
    ggml_build_forward_expand(graph, other);
    ggml_graph_optimize(graph);
    const std::vector<int> res = node_positions(graph, { mm, add, other });

    ggml_backend_buffer_free(weights);
    ggml_free(ctx_w);
    ggml_free(ctx);
    return res;
}

// true if the independent mat-mul of reorder_mul_mat_add does not run between the mat-mul and the add
static bool add_packed(const std::vector<int> & pos) {
    return !(pos[0] < pos[2] && pos[2] < pos[1]);
}

static bool check_pack(const device_case & c) {
    const std::vector<int> pos = reorder_mul_mat_add(n_rows, ADD_RESIDUAL);
    const bool packed = add_packed(pos);

    const bool ok = packed == c.packed;
    std::printf("%s: mat-mul and add packed %d (expected %d): %s\n", c.name, packed, c.packed, ok ? "OK" : "FAIL");
    return ok;
}

static int run_pack_cases(const std::vector<device_case> & cases) {
    int failures = 0;
    for (const device_case & c : cases) {
        failures += check_pack(c) ? 0 : 1;
    }
    return failures;
}

// true if every row count in rows gives the reorder of the first one, on a device that fuses MUL_MAT+ADD
static bool same_reorder_for_rows(const std::vector<int64_t> & rows, add_operand_kind kind) {
    const std::vector<int> first = reorder_mul_mat_add(rows.front(), kind);
    for (auto r = rows.begin() + 1; r != rows.end(); ++r) {
        if (reorder_mul_mat_add(*r, kind) != first) {
            return false;
        }
    }
    return true;
}

// the pack must not depend on the batch size, or graphs with the same nodes get another allocation per ubatch size,
// and a bias add, which the encoder never fuses, must stay free to run next to independent nodes
static bool check_row_independent_pack(add_operand_kind kind) {
    const bool same = same_reorder_for_rows(batch_rows, kind);
    const bool packed = add_packed(reorder_mul_mat_add(batch_rows.front(), kind));
    const bool expected = kind == ADD_RESIDUAL;
    const bool ok = same && packed == expected;
    std::printf("MUL_MAT+ADD of a %s, reorder independent of src1 rows %d, packed %d (expected %d): %s\n",
        add_operand_name(kind), same, packed, expected, ok ? "OK" : "FAIL");
    return ok;
}

static int run_row_independent_pack_cases() {
    int failures = 0;
    for (add_operand_kind kind : { ADD_RESIDUAL, ADD_BIAS, ADD_BIAS_VIEW }) {
        failures += check_row_independent_pack(kind) ? 0 : 1;
    }
    return failures;
}

// true if the encoder's check fuses a few-row MUL_MAT with a same-shape residual, which is a weight if weight_res;
// the check compares Metal buffer ranges, so the tensors live in Metal buffers
static bool encoder_fuses_mul_mat_add(bool weight_res) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU));
    ggml_init_params params = { n_tensors*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(params);
    ggml_context * ctx_w = ggml_init(params);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_rows);
    ggml_tensor * mm  = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * add = ggml_add(ctx, mm, ggml_new_tensor_2d(weight_res ? ctx_w : ctx, GGML_TYPE_F32, n_m, n_rows));
    ggml_backend_buffer_t buffer  = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_t weights = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_init_params params_gf = { ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_gf = ggml_init(params_gf);
    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
    ggml_build_forward_expand(gf, add);

    const int idxs[] = { 0, 1 };
    int n_fused = 1;
    const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, 2, 0, GGML_METAL_FUSION_FULL, &n_fused);
    const bool fused = fusion != nullptr && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MUL_MAT_ADD;
    ggml_free(ctx_gf);

    ggml_backend_buffer_free(weights);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx_w);
    ggml_free(ctx);
    return fused;
}

// the encoder may fuse only what the reorder packs, so it must leave a same-shape residual alone when it is a weight
static bool check_encoder_skips_weight_residual() {
    const bool fuses_residual = encoder_fuses_mul_mat_add(false);
    const bool fuses_weight   = encoder_fuses_mul_mat_add(true);
    const bool ok = fuses_residual && !fuses_weight;
    std::printf("encoder fuses MUL_MAT+ADD of a residual %d (expected 1), of a weight %d (expected 0): %s\n",
        fuses_residual, fuses_weight, ok ? "OK" : "FAIL");
    return ok;
}

static ggml_context * graph_ctx(int max_tensors = n_tensors) {
    ggml_init_params params = { (size_t) max_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    return ggml_init(params);
}

static void expand_all(ggml_cgraph * graph, const std::vector<ggml_tensor *> & outputs) {
    for (ggml_tensor * t : outputs) {
        ggml_build_forward_expand(graph, t);
    }
}

// the graph of outputs in build order, reordered for a device that fuses MUL_MAT+ADD
static ggml_cgraph * optimized_graph(ggml_context * ctx, const std::vector<ggml_tensor *> & outputs) {
    ggml_cgraph * graph = ggml_new_graph(ctx);
    expand_all(graph, outputs);
    ggml_graph_optimize(graph);
    return graph;
}

// the position of t among the nodes the encoder runs (views are skipped), -1 if absent
static int encoded_index(ggml_cgraph * graph, const ggml_tensor * t) {
    int res = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == t) {
            return res;
        }
        res += ggml_op_is_empty(node->op) ? 0 : 1;
    }
    return -1;
}

// true if the encoder runs the nodes back to back in this order, so they fuse
static bool encoded_in_a_row(ggml_cgraph * graph, const std::vector<ggml_tensor *> & nodes) {
    const int first = encoded_index(graph, nodes[0]);
    for (size_t j = 1; j < nodes.size(); ++j) {
        if (encoded_index(graph, nodes[j]) != first + (int) j) {
            return false;
        }
    }
    return true;
}

static bool report_reader(const char * name, bool packed, bool reader_after) {
    const bool ok = packed && reader_after;
    std::printf("%s: packed %d, reader after the write %d (expected 1, 1): %s\n", name, packed, reader_after, ok ? "OK" : "FAIL");
    return ok;
}

// x feeds a MUL_MAT+ADD pack chained with RMS_NORM+MUL, and c reads the residual sum h, an output inside the pack
static bool check_chained_pack_reader() {
    ggml_context * ctx = graph_ctx();
    ggml_tensor * x  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_rows), scale);
    ggml_tensor * mm = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * h  = ggml_add(ctx, mm, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_m, n_rows));
    ggml_tensor * n  = ggml_rms_norm(ctx, h, norm_eps);
    ggml_tensor * m  = ggml_mul(ctx, n, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_m));
    ggml_tensor * c  = ggml_scale(ctx, h, scale);

    ggml_cgraph * graph = optimized_graph(ctx, { m, c });
    const bool packed = encoded_in_a_row(graph, { mm, h, n, m });
    const bool after  = encoded_index(graph, c) > encoded_index(graph, h);
    ggml_free(ctx);

    return report_reader("reader of a chained MUL_MAT+ADD sum", packed, after);
}

// find the fusion starting at target among non-empty nodes in structural mode
static const ggml_metal_fusion * structural_fusion_at(ggml_cgraph * gf, const ggml_tensor * target, int * n_out = nullptr) {
    std::vector<int> idxs;
    int start = -1;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (!ggml_op_is_empty(node->op)) {
            if (node == target) {
                start = (int) idxs.size();
            }
            idxs.push_back(i);
        }
    }
    if (start < 0) {
        return nullptr;
    }
    int len = 1;
    const ggml_metal_fusion * res = ggml_metal_fusion_next(gf, idxs.data(), (int) idxs.size(), start, GGML_METAL_FUSION_STRUCTURAL, &len);
    if (n_out) {
        *n_out = len;
    }
    return res;
}

static int count_alloc_deps(ggml_cgraph * gf, const ggml_tensor * until) {
    struct dep_counter {
        const ggml_tensor * target;
        int count;
    } st = { until, 0 };
    ggml_metal_fusion_add_alloc_deps(&st, [](void * ud, ggml_tensor *, ggml_tensor * u) {
        auto * s = (dep_counter *) ud;
        if (u == s->target) {
            s->count++;
        }
    }, gf);
    return st.count;
}

static bool check_ssm_conv_res_broadcast_guard() {
    auto run = [](bool broadcast_r2) {
        ggml_context * ctx = graph_ctx();
        ggml_tensor * sx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 16, 1);
        ggml_tensor * c    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 16);
        ggml_tensor * r1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 1);
        ggml_tensor * r2   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, broadcast_r2 ? 4 : 1);
        ggml_tensor * conv = ggml_ssm_conv(ctx, sx, c);
        ggml_tensor * rv   = ggml_reshape_2d(ctx, conv, 16, 1);
        ggml_tensor * add1 = ggml_add(ctx, rv, r1);
        ggml_tensor * sc   = ggml_scale(ctx, add1, 0.5f);
        ggml_tensor * add2 = ggml_add(ctx, r2, sc);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, add2);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, conv, &len);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_SSM_CONV_RES;
        const int  deps    = count_alloc_deps(gf, broadcast_r2 ? sc : add2);
        ggml_free(ctx);
        return std::pair<int, int>{ matched ? len : 0, deps };
    };
    const auto same  = run(false);
    const auto bcast = run(true);
    const bool ok = same.first == 4 && same.second > 0 && bcast.first == 3 && bcast.second > 0;
    std::printf("SSM_CONV_RES same-shape len=%d (deps=%d), broadcast r2 len=%d (deps=%d) (expected 4, >0, 3, >0): %s\n",
        same.first, same.second, bcast.first, bcast.second, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_convolve_dec_guards() {
    auto run = [](bool broadcast_r2) {
        ggml_context * ctx = graph_ctx();
        ggml_tensor * past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 16, 1);
        ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 16, 1);
        ggml_tensor * cell = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 48, 1);
        ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 16);
        ggml_tensor * r1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 1);
        ggml_tensor * r2   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, broadcast_r2 ? 4 : 1);
        ggml_tensor * cat  = ggml_concat(ctx, past, cur, 0);
        ggml_tensor * last = ggml_view_3d(ctx, cat, 3, 16, 1, cat->nb[1], cat->nb[2], sizeof(float));
        ggml_tensor * cpy  = ggml_cpy(ctx, last, cell);
        ggml_tensor * conv = ggml_ssm_conv(ctx, cat, w);
        ggml_tensor * rv   = ggml_reshape_2d(ctx, conv, 16, 1);
        ggml_tensor * add1 = ggml_add(ctx, rv, r1);
        ggml_tensor * sc   = ggml_scale(ctx, add1, 0.5f);
        ggml_tensor * add2 = ggml_add(ctx, r2, sc);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, add2);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, cat, &len);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_CONVOLVE_DEC;
        const int  deps    = count_alloc_deps(gf, broadcast_r2 ? sc : add2);
        ggml_free(ctx);
        return std::pair<int, int>{ matched ? len : 0, deps };
    };
    const auto same  = run(false);
    const auto bcast = run(true);
    const bool ok = same.first == 6 && same.second > 0 && bcast.first == 5 && bcast.second > 0;
    std::printf("CONVOLVE_DEC same-shape len=%d (deps=%d), broadcast r2 len=%d (deps=%d) (expected 6, >0, 5, >0): %s\n",
        same.first, same.second, bcast.first, bcast.second, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_pad_mm_sub_guards() {
    auto run = [](bool circular) {
        ggml_context * ctx = graph_ctx();
        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 16);
        ggml_tensor * y     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 2);
        ggml_tensor * sinks = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
        ggml_tensor * pad   = circular ? ggml_pad_ext_circular(ctx, w, 0, 0, 0, 1, 0, 0, 0, 0)
                                       : ggml_pad_ext(ctx, w, 0, 0, 0, 1, 0, 0, 0, 0);
        ggml_tensor * mm    = ggml_mul_mat(ctx, pad, y);
        ggml_tensor * sr    = ggml_reshape_3d(ctx, sinks, 1, 4, 2);
        ggml_tensor * sub   = ggml_sub(ctx, mm, sr);
        ggml_cgraph * gf    = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, sub);
        const ggml_metal_fusion * f = structural_fusion_at(gf, pad);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_PAD_MM_SUB;
        const int  deps    = count_alloc_deps(gf, sub);
        ggml_free(ctx);
        return std::pair<bool, int>{ matched, deps };
    };
    const auto plain = run(false);
    const auto circ  = run(true);
    const bool ok = plain.first && plain.second > 0 && !circ.first;
    std::printf("PAD_MM_SUB plain %d (deps=%d), circular %d (expected 1, >0, 0): %s\n",
        plain.first, plain.second, circ.first, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_cont_mm_short_guards() {
    auto run = [](bool self_mm) {
        ggml_context * ctx = graph_ctx();
        ggml_tensor * s  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 8, 1);
        ggml_tensor * y  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 4, 1);
        ggml_tensor * c  = ggml_cont(ctx, ggml_transpose(ctx, s));
        ggml_tensor * mm = ggml_mul_mat(ctx, c, self_mm ? c : y);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        const ggml_metal_fusion * f = structural_fusion_at(gf, c);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_CONT_MM_SHORT;
        ggml_free(ctx);
        return matched;
    };
    const bool ok_normal = run(false);
    const bool ok_self   = run(true);
    const bool ok = ok_normal && !ok_self;
    std::printf("CONT_MM_SHORT normal %d, self-mm %d (expected 1, 0): %s\n",
        ok_normal, ok_self, ok ? "OK" : "FAIL");
    return ok;
}

static const ggml_metal_fusion * fusion_at_mode(
        ggml_cgraph * gf, const ggml_tensor * target, ggml_metal_fusion_mode mode, int * n_out = nullptr) {
    std::vector<int> idxs;
    int start = -1;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (!ggml_op_is_empty(node->op)) {
            if (node == target) {
                start = (int) idxs.size();
            }
            idxs.push_back(i);
        }
    }
    if (start < 0) {
        return nullptr;
    }
    int len = 1;
    const ggml_metal_fusion * res = ggml_metal_fusion_next(gf, idxs.data(), (int) idxs.size(), start, mode, &len);
    if (n_out) {
        *n_out = len;
    }
    return res;
}

static bool check_mul_mat_multi_guards() {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU));

    auto run_full = [&](int n_projs, int64_t ne11, ggml_type wt, bool followed_by_swiglu, bool dep_second) {
        ggml_context * ctx = graph_ctx(128);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, ne11);
        std::vector<ggml_tensor *> mms;
        for (int j = 0; j < n_projs; ++j) {
            const int64_t ne01 = followed_by_swiglu ? 256 : (j == 0 ? 256 : 64 + 16 * j);
            ggml_tensor * w = (dep_second && j == 1)
                ? ggml_reshape_2d(ctx, mms[0], 256, 1)
                : ggml_new_tensor_2d(ctx, wt, 256, ne01);
            mms.push_back(ggml_mul_mat(ctx, w, x));
        }
        ggml_tensor * glu = nullptr;
        if (followed_by_swiglu && n_projs == 2) {
            glu = ggml_swiglu_split(ctx, mms[0], mms[1]);
        }

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        for (ggml_tensor * mm : mms) {
            ggml_build_forward_expand(gf, mm);
        }
        if (glu) {
            ggml_build_forward_expand(gf, glu);
        }

        int len = 1;
        const ggml_metal_fusion * f = fusion_at_mode(gf, mms[0], GGML_METAL_FUSION_FULL, &len);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_MUL_MAT_MULTI;
        const int  deps    = count_alloc_deps(gf, mms.back());

        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return std::pair<int, int>{ matched ? len : 0, deps };
    };

    const auto q8_4  = run_full(4, 1, GGML_TYPE_Q8_0, false, false);
    const auto f16_2 = run_full(2, 1, GGML_TYPE_F16,  false, false);
    const auto batch = run_full(2, 4, GGML_TYPE_Q8_0, false, false);
    const auto glu   = run_full(2, 1, GGML_TYPE_Q8_0, true,  false);
    const auto dep   = run_full(2, 1, GGML_TYPE_F32,  false, true);

    const bool ok = q8_4.first == 4 && q8_4.second > 0 &&
                    f16_2.first == 2 && f16_2.second > 0 &&
                    batch.first == 0 && glu.first == 0 && dep.first == 0;
    std::printf("MUL_MAT_MULTI q8x4=%d f16x2=%d batch4=%d swiglu=%d dep=%d (expected 4,2,0,0,0): %s\n",
        q8_4.first, f16_2.first, batch.first, glu.first, dep.first, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_convolve_silu_dec_guards() {
    auto run = [](int64_t n_seq_tokens, int64_t n_seqs, bool use_silu, bool with_reshape) {
        ggml_context * ctx = graph_ctx(128);
        const int64_t C = 32;
        const int64_t nc = 4;
        ggml_tensor * past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nc - 1, C, n_seqs);
        ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_seq_tokens, C, n_seqs);
        ggml_tensor * cell = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (nc - 1) * C, n_seqs);
        ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
        ggml_tensor * cat  = ggml_concat(ctx, past, cur, 0);
        ggml_tensor * last = ggml_view_3d(ctx, cat, nc - 1, C, n_seqs, cat->nb[1], cat->nb[2], n_seq_tokens * sizeof(float));
        ggml_tensor * cpy  = ggml_cpy(ctx, last, cell);
        ggml_tensor * conv = ggml_ssm_conv(ctx, cat, w);
        ggml_tensor * cv   = with_reshape ? ggml_reshape_2d(ctx, conv, C, n_seq_tokens * n_seqs) : conv;
        ggml_tensor * act  = use_silu ? ggml_silu(ctx, cv) : ggml_sigmoid(ctx, cv);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, act);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, cat, &len);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_CONVOLVE_SILU_DEC;
        const int  deps    = count_alloc_deps(gf, act);
        ggml_free(ctx);
        return std::pair<int, int>{ matched ? len : 0, deps };
    };
    const auto ok1 = run(1, 1, true,  true);
    const auto ok4 = run(1, 4, true,  false);
    const auto bad_u = run(1, 1, false, true);
    const auto bad_t = run(2, 1, true,  true);
    const bool ok = ok1.first == 4 && ok1.second > 0 &&
                    ok4.first == 4 && ok4.second > 0 &&
                    bad_u.first == 0 && bad_t.first == 0;
    std::printf("CONVOLVE_SILU_DEC s1=%d s4=%d sigmoid=%d ntok2=%d (expected 4,4,0,0): %s\n",
        ok1.first, ok4.first, bad_u.first, bad_t.first, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_convolve_dyn_dec_guards() {
    auto run = [](int64_t n_seq_tokens, int64_t n_seqs, bool bad_lag) {
        ggml_context * ctx = graph_ctx(256);
        const int64_t nc = 4;
        const int64_t n_heads = 4;
        const int64_t C = 32;
        const int64_t n_tok = n_seq_tokens * n_seqs;
        ggml_tensor * past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nc - 1, C, n_seqs);
        ggml_tensor * cur  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, n_tok);
        ggml_tensor * cell = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (nc - 1) * C, n_seqs);
        ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
        ggml_tensor * dyn  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc * n_heads, n_tok);
        ggml_tensor * x    = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, n_seq_tokens, n_seqs));
        ggml_tensor * cat  = ggml_concat(ctx, past, x, 0);
        ggml_tensor * last = ggml_view_3d(ctx, cat, nc - 1, C, n_seqs, cat->nb[1], cat->nb[2], n_seq_tokens * sizeof(float));
        ggml_tensor * cpy  = ggml_cpy(ctx, last, cell);
        ggml_tensor * out  = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cat, w), C, n_tok);
        ggml_tensor * d3   = ggml_reshape_3d(ctx, dyn, nc, n_heads, n_tok);
        for (int64_t lag = 0; lag < nc; ++lag) {
            const int64_t tap_lag = (bad_lag && lag == 1) ? 2 : lag;
            ggml_tensor * tap = ggml_view_3d(ctx, d3, 1, n_heads, n_tok, d3->nb[1], d3->nb[2], tap_lag * d3->nb[0]);
            ggml_tensor * win = ggml_view_3d(ctx, cat, n_seq_tokens, C, n_seqs, cat->nb[1], cat->nb[2], (nc - 1 - lag) * cat->nb[0]);
            win = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, win)), C / n_heads, n_heads, n_tok);
            ggml_tensor * term = ggml_reshape_2d(ctx, ggml_mul(ctx, win, tap), C, n_tok);
            out = ggml_add(ctx, out, term);
        }
        ggml_tensor * sc = ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f / 3.0f);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, sc);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, cat, &len);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_CONVOLVE_DYN_DEC;
        const int  deps    = count_alloc_deps(gf, sc);
        ggml_free(ctx);
        return std::pair<int, int>{ matched ? len : 0, deps };
    };
    const auto ok1 = run(1, 1, false);
    const auto ok4 = run(1, 4, false);
    const auto bad_t = run(2, 1, false);
    const auto bad_l = run(1, 1, true);
    const bool ok = ok1.first == 17 && ok1.second > 0 &&
                    ok4.first == 17 && ok4.second > 0 &&
                    bad_t.first == 0 && bad_l.first == 0;
    std::printf("CONVOLVE_DYN_DEC s1=%d s4=%d ntok2=%d badlag=%d (expected 17,17,0,0): %s\n",
        ok1.first, ok4.first, bad_t.first, bad_l.first, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_attn_res_mix_guards() {
    auto run = [](bool has_rms, bool has_rep, int64_t M, int64_t Q, int64_t T) {
        ggml_context * ctx = graph_ctx(128);
        const int64_t D = 64;
        ggml_tensor * prev = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, M, T);
        ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
        ggml_tensor * qry  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, Q);
        ggml_tensor * cn   = has_rms ? ggml_rms_norm(ctx, cur, norm_eps) : cur;
        ggml_tensor * cat  = ggml_concat(ctx, prev, cn, 1);
        ggml_tensor * q_in = has_rep ? ggml_repeat(ctx, qry, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Q, T)) : qry;
        ggml_tensor * mm1  = ggml_mul_mat(ctx, cat, q_in);
        ggml_tensor * sm   = ggml_soft_max_ext(ctx, mm1, nullptr, 0.125f, 0.0f);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, sm);
        ggml_tensor * mm2  = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, cat)), sm);
        ggml_build_forward_expand(gf, mm2);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, has_rms ? cn : cat, &len);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_ATTN_RES_MIX;
        const int  deps    = count_alloc_deps(gf, mm2);
        ggml_free(ctx);
        return std::pair<int, int>{ matched ? len : 0, deps };
    };

    const auto v5  = run(false, false, 5,  4, 1);
    const auto v6a = run(true,  false, 5,  3, 1);
    const auto v6b = run(false, true,  11, 4, 4);
    const auto v7  = run(true,  true,  8,  1, 4);
    const auto bad_q = run(true, false, 5,  5, 1);
    const auto bad_m = run(true, false, 32, 1, 1);

    // FULL mode overlap rejection when mm2 aliases prev
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU));
    ggml_context * ctx = graph_ctx(128);
    ggml_tensor * prev = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 1);
    ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 1, 1);
    ggml_tensor * qry  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
    ggml_tensor * cn   = ggml_rms_norm(ctx, cur, norm_eps);
    ggml_tensor * cat  = ggml_concat(ctx, prev, cn, 1);
    ggml_tensor * mm1  = ggml_mul_mat(ctx, cat, qry);
    ggml_tensor * sm   = ggml_soft_max_ext(ctx, mm1, nullptr, 0.125f, 0.0f);
    ggml_tensor * mm2  = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, cat)), sm);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
    ggml_build_forward_expand(gf, sm);
    ggml_build_forward_expand(gf, mm2);
    const bool ok_disjoint = fusion_at_mode(gf, cn, GGML_METAL_FUSION_FULL) != nullptr;
    void * saved_data = mm2->data;
    mm2->data = prev->data;
    const bool ok_overlap = fusion_at_mode(gf, cn, GGML_METAL_FUSION_FULL) == nullptr;
    mm2->data = saved_data;
    ggml_free(ctx_gf);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    const bool ok = v5.first == 5 && v5.second > 0 &&
                    v6a.first == 6 && v6a.second > 0 &&
                    v6b.first == 6 && v6b.second > 0 &&
                    v7.first == 7 && v7.second > 0 &&
                    bad_q.first == 0 && bad_m.first == 0 &&
                    ok_disjoint && ok_overlap;
    std::printf("ATTN_RES_MIX v5=%d v6a=%d v6b=%d v7=%d q5=%d m32=%d disj=%d ovlp_rej=%d: %s\n",
        v5.first, v6a.first, v6b.first, v7.first, bad_q.first, bad_m.first, ok_disjoint, ok_overlap, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_situ_guards() {
    auto run = [](bool has_lb, bool with_bias) {
        ggml_context * ctx = graph_ctx(128);
        ggml_tensor * merged = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 2);
        ggml_tensor * gate = ggml_view_3d(ctx, merged, 32, 4, 2, merged->nb[1], merged->nb[2], 0);
        ggml_tensor * up   = ggml_view_3d(ctx, merged, 32, 4, 2, merged->nb[1], merged->nb[2], 32 * sizeof(float));
        ggml_tensor * s1 = with_bias ? ggml_scale_bias(ctx, gate, 0.25f, 0.5f) : ggml_scale(ctx, gate, 0.25f);
        ggml_tensor * t1 = ggml_tanh(ctx, s1);
        ggml_tensor * s2 = ggml_scale(ctx, t1, 4.0f);
        ggml_tensor * sg = ggml_sigmoid(ctx, gate);
        ggml_tensor * m1 = ggml_mul(ctx, s2, sg);
        ggml_tensor * out = nullptr;
        if (has_lb) {
            ggml_tensor * s3 = ggml_scale(ctx, up, 0.1f);
            ggml_tensor * t2 = ggml_tanh(ctx, s3);
            ggml_tensor * s4 = ggml_scale(ctx, t2, 10.0f);
            out = ggml_mul(ctx, m1, s4);
        } else {
            out = ggml_mul(ctx, m1, up);
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, s1, &len);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_SITU;
        const int  deps    = count_alloc_deps(gf, out);
        ggml_free(ctx);
        return std::pair<int, int>{ matched ? len : 0, deps };
    };
    const auto lb = run(true,  false);
    const auto nl = run(false, false);
    const auto bs = run(true,  true);
    const bool ok = lb.first == 9 && lb.second > 0 && nl.first == 6 && nl.second > 0 && bs.first == 0;
    std::printf("SITU lb=%d nolb=%d bias=%d (expected 9,6,0): %s\n", lb.first, nl.first, bs.first, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_unary_mul_guards() {
    auto run = [](bool with_cont, int kind, bool bcast_mismatch) {
        ggml_context * ctx = graph_ctx(128);
        ggml_tensor * raw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, bcast_mismatch ? 1 : 4, 2);
        ggml_tensor * g   = ggml_view_3d(ctx, raw, 32, bcast_mismatch ? 1 : 4, 2, raw->nb[1], raw->nb[2], 32 * sizeof(float));
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 4, 2);
        ggml_tensor * g_in = with_cont ? ggml_cont(ctx, g) : g;
        ggml_tensor * u   = kind == 0 ? ggml_sigmoid(ctx, g_in) : (kind == 1 ? ggml_silu(ctx, g_in) : ggml_tanh(ctx, g_in));
        ggml_tensor * m   = ggml_mul(ctx, x, u);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, m);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, with_cont ? g_in : u, &len);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_UNARY_MUL;
        const int  deps    = count_alloc_deps(gf, m);
        ggml_free(ctx);
        return std::pair<int, int>{ matched ? len : 0, deps };
    };
    const auto sig  = run(false, 0, false);
    const auto csil = run(true,  1, false);
    const auto tnh  = run(false, 2, false);
    const auto bcm  = run(false, 0, true);
    const bool ok = sig.first == 2 && sig.second > 0 &&
                    csil.first == 3 && csil.second > 0 &&
                    tnh.first == 0 && bcm.first == 0;
    std::printf("UNARY_MUL sig=%d cont_silu=%d tanh=%d bcast=%d (expected 2,3,0,0): %s\n",
        sig.first, csil.first, tnh.first, bcm.first, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_sig_scale_hc_post_guards() {
    auto run = [](bool with_comb, bool with_bias) {
        ggml_context * ctx = graph_ctx(128);
        ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 2);
        ggml_tensor * res  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 2);
        ggml_tensor * raw  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 2);
        ggml_tensor * comb = with_comb ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 4, 4, 2) : nullptr;
        ggml_tensor * sig  = ggml_sigmoid(ctx, raw);
        ggml_tensor * sc   = with_bias ? ggml_scale_bias(ctx, sig, 2.0f, 0.1f) : ggml_scale(ctx, sig, 2.0f);
        ggml_tensor * hc   = ggml_dsv4_hc_post(ctx, x, res, sc, comb);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, hc);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, sig, &len);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_SIG_SCALE_HC_POST;
        const int  deps    = count_alloc_deps(gf, hc);
        ggml_free(ctx);
        return std::pair<int, int>{ matched ? len : 0, deps };
    };
    const auto good = run(false, false);
    const auto comb = run(true,  false);
    const auto bias = run(false, true);
    const bool ok = good.first == 3 && good.second > 0 && comb.first == 0 && bias.first == 0;
    std::printf("SIG_SCALE_HC_POST good=%d comb=%d bias=%d (expected 3,0,0): %s\n",
        good.first, comb.first, bias.first, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_norm_mul_gated_guards() {
    auto run = [](int kind, bool bcast_z) {
        ggml_context * ctx = graph_ctx(128);
        ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 4, 2, 1);
        ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_tensor * z0  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, bcast_z ? 1 : 4, 2, 1);
        ggml_tensor * z   = ggml_view_4d(ctx, z0, 64, bcast_z ? 1 : 4, 2, 1, z0->nb[1], z0->nb[2], z0->nb[3], 64 * sizeof(float));
        ggml_tensor * rn  = ggml_rms_norm(ctx, x, norm_eps);
        ggml_tensor * mw  = ggml_mul(ctx, rn, w);
        ggml_tensor * ug  = kind == 0 ? ggml_silu(ctx, z) : (kind == 1 ? ggml_sigmoid(ctx, z) : ggml_tanh(ctx, z));
        ggml_tensor * mg  = ggml_mul(ctx, mw, ug);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mg);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, rn, &len);
        const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_NORM_MUL_GATED;
        const int  deps    = count_alloc_deps(gf, mg);
        ggml_free(ctx);
        return std::pair<int, int>{ matched ? len : 0, deps };
    };
    const auto sil = run(0, false);
    const auto sig = run(1, false);
    const auto tnh = run(2, false);
    const auto bcz = run(0, true);
    const bool ok = sil.first == 4 && sil.second > 0 &&
                    sig.first == 4 && sig.second > 0 &&
                    tnh.first == 0 && bcz.first == 0;
    std::printf("NORM_MUL_GATED silu=%d sig=%d tanh=%d bcast_z=%d (expected 4,4,0,0): %s\n",
        sil.first, sig.first, tnh.first, bcz.first, ok ? "OK" : "FAIL");
    return ok;
}

static void fill_tensor_det(ggml_tensor * t, int seed) {
    const int64_t ne = ggml_nelements(t);
    std::vector<float> f32((size_t) ne);
    for (int64_t i = 0; i < ne; ++i) {
        f32[(size_t) i] = 0.37f * std::sin(0.13f * (float) (i + 1) + 1.7f * (float) seed) +
                          0.11f * std::cos(0.29f * (float) (i + 3) + 0.7f * (float) seed);
    }
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, f32.data(), 0, ggml_nbytes(t));
    } else {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        const int64_t nrows = ggml_nrows(t);
        ggml_quantize_chunk(t->type, f32.data(), raw.data(), 0, nrows, t->ne[0], nullptr);
        ggml_backend_tensor_set(t, raw.data(), 0, raw.size());
    }
}

using phase2_graph_builder = std::function<void(
    ggml_context * ctx,
    std::vector<ggml_tensor *> & inputs,
    std::vector<ggml_tensor *> & pre_expand,
    std::vector<ggml_tensor *> & outputs,
    ggml_tensor * & fusion_start)>;

static bool run_metal_vs_cpu(
        const char * name,
        ggml_backend_t gpu,
        ggml_backend_t cpu,
        ggml_metal_fusion_id expected_fusion,
        float tol,
        const phase2_graph_builder & build) {
    auto eval = [&](ggml_backend_t backend, bool check_fusion, bool & fused_ok) {
        ggml_context * ctx = graph_ctx(256);
        std::vector<ggml_tensor *> inputs, pre_expand, outputs;
        ggml_tensor * fusion_start = nullptr;
        build(ctx, inputs, pre_expand, outputs, fusion_start);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        for (size_t i = 0; i < inputs.size(); ++i) {
            fill_tensor_det(inputs[i], (int) i + 1);
        }

        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        expand_all(gf, pre_expand);
        expand_all(gf, outputs);

        if (check_fusion) {
            const ggml_metal_fusion * f = fusion_at_mode(gf, fusion_start, GGML_METAL_FUSION_FULL);
            fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == expected_fusion;
        }

        ggml_backend_graph_compute(backend, gf);

        std::vector<std::vector<float>> res(outputs.size());
        for (size_t i = 0; i < outputs.size(); ++i) {
            res[i].resize((size_t) ggml_nelements(outputs[i]));
            ggml_backend_tensor_get(outputs[i], res[i].data(), 0, ggml_nbytes(outputs[i]));
        }

        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    };

    bool fused_ok = false;
    bool dummy    = false;
    const auto out_gpu = eval(gpu, true,  fused_ok);
    const auto out_cpu = eval(cpu, false, dummy);

    float max_diff = 0.0f;
    for (size_t k = 0; k < out_gpu.size(); ++k) {
        for (size_t i = 0; i < out_gpu[k].size(); ++i) {
            const float d = std::fabs(out_gpu[k][i] - out_cpu[k][i]);
            if (std::isnan(d) || d > max_diff) {
                max_diff = d;
            }
        }
    }

    const bool ok = fused_ok && !std::isnan(max_diff) && max_diff <= tol;
    std::printf("Metal vs CPU %-28s: fused=%d max_diff=%.6g (tol=%.4g): %s\n",
        name, fused_ok, max_diff, tol, ok ? "OK" : "FAIL");
    return ok;
}

static int run_phase2_numerical_cases() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev_gpu || !dev_cpu) {
        std::printf("skipping Metal vs CPU numerical cases (missing backend)\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(dev_cpu, nullptr);

    int failures = 0;

    // CONVOLVE_SILU_DEC (S=4)
    failures += run_metal_vs_cpu("CONVOLVE_SILU_DEC S=4", gpu, cpu, GGML_METAL_FUSION_CONVOLVE_SILU_DEC, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            const int64_t nc = 4, C = 64, S = 4;
            ggml_tensor * past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nc - 1, C, S);
            ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, C, S);
            ggml_tensor * cell = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (nc - 1) * C, S);
            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
            inputs = { past, cur, w };
            ggml_tensor * cat  = ggml_concat(ctx, past, cur, 0);
            ggml_tensor * last = ggml_view_3d(ctx, cat, nc - 1, C, S, cat->nb[1], cat->nb[2], sizeof(float));
            ggml_tensor * cpy  = ggml_cpy(ctx, last, cell);
            ggml_tensor * conv = ggml_ssm_conv(ctx, cat, w);
            ggml_tensor * silu = ggml_silu(ctx, ggml_reshape_2d(ctx, conv, C, S));
            outputs = { cpy, silu };
            fstart = cat;
        }) ? 0 : 1;

    // CONVOLVE_DYN_DEC (S=4, n_heads=4, C=64)
    failures += run_metal_vs_cpu("CONVOLVE_DYN_DEC S=4", gpu, cpu, GGML_METAL_FUSION_CONVOLVE_DYN_DEC, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            const int64_t nc = 4, n_heads = 4, C = 64, S = 4;
            ggml_tensor * past = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nc - 1, C, S);
            ggml_tensor * cur  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, S);
            ggml_tensor * cell = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (nc - 1) * C, S);
            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
            ggml_tensor * dyn  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc * n_heads, S);
            inputs = { past, cur, w, dyn };
            ggml_tensor * x    = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, 1, S));
            ggml_tensor * cat  = ggml_concat(ctx, past, x, 0);
            ggml_tensor * last = ggml_view_3d(ctx, cat, nc - 1, C, S, cat->nb[1], cat->nb[2], sizeof(float));
            ggml_tensor * cpy  = ggml_cpy(ctx, last, cell);
            ggml_tensor * out  = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cat, w), C, S);
            ggml_tensor * d3   = ggml_reshape_3d(ctx, dyn, nc, n_heads, S);
            for (int64_t lag = 0; lag < nc; ++lag) {
                ggml_tensor * tap = ggml_view_3d(ctx, d3, 1, n_heads, S, d3->nb[1], d3->nb[2], lag * d3->nb[0]);
                ggml_tensor * win = ggml_view_3d(ctx, cat, 1, C, S, cat->nb[1], cat->nb[2], (nc - 1 - lag) * cat->nb[0]);
                win = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, win)), C / n_heads, n_heads, S);
                ggml_tensor * term = ggml_reshape_2d(ctx, ggml_mul(ctx, win, tap), C, S);
                out = ggml_add(ctx, out, term);
            }
            ggml_tensor * sc = ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f / 3.0f);
            outputs = { cpy, sc };
            fstart = cat;
        }) ? 0 : 1;

    // ATTN_RES_MIX (with RMS, T=1, Q=3, M=5)
    failures += run_metal_vs_cpu("ATTN_RES_MIX rms T=1 Q=3", gpu, cpu, GGML_METAL_FUSION_ATTN_RES_MIX, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            const int64_t D = 256, M = 5, Q = 3, T = 1;
            ggml_tensor * prev = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, M, T);
            ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
            ggml_tensor * qry  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, Q);
            inputs = { prev, cur, qry };
            ggml_tensor * cn   = ggml_rms_norm(ctx, cur, norm_eps);
            ggml_tensor * cat  = ggml_concat(ctx, prev, cn, 1);
            ggml_tensor * mm1  = ggml_mul_mat(ctx, cat, qry);
            ggml_tensor * sm   = ggml_soft_max_ext(ctx, mm1, nullptr, 0.0625f, 0.0f);
            ggml_tensor * mm2  = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, cat)), sm);
            pre = { sm };
            outputs = { mm2 };
            fstart = cn;
        }) ? 0 : 1;

    // ATTN_RES_MIX (no RMS, with REPEAT, T=4, Q=4, M=11)
    failures += run_metal_vs_cpu("ATTN_RES_MIX rep T=4 Q=4", gpu, cpu, GGML_METAL_FUSION_ATTN_RES_MIX, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            const int64_t D = 256, M = 11, Q = 4, T = 4;
            ggml_tensor * prev = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, M, T);
            ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
            ggml_tensor * qry  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, Q);
            inputs = { prev, cur, qry };
            ggml_tensor * cat  = ggml_concat(ctx, prev, cur, 1);
            ggml_tensor * rep  = ggml_repeat(ctx, qry, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Q, T));
            ggml_tensor * mm1  = ggml_mul_mat(ctx, cat, rep);
            ggml_tensor * sm   = ggml_soft_max_ext(ctx, mm1, nullptr, 0.0625f, 0.0f);
            ggml_tensor * mm2  = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, cat)), sm);
            pre = { sm };
            outputs = { mm2 };
            fstart = cat;
        }) ? 0 : 1;

    // SITU (9-op with strided views of merged gate_up)
    failures += run_metal_vs_cpu("SITU strided 9-op", gpu, cpu, GGML_METAL_FUSION_SITU, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            ggml_tensor * merged = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 6, 2);
            inputs = { merged };
            ggml_tensor * gate = ggml_view_3d(ctx, merged, 64, 6, 2, merged->nb[1], merged->nb[2], 0);
            ggml_tensor * up   = ggml_view_3d(ctx, merged, 64, 6, 2, merged->nb[1], merged->nb[2], 64 * sizeof(float));
            ggml_tensor * s1   = ggml_scale(ctx, gate, 0.25f);
            ggml_tensor * t1   = ggml_tanh(ctx, s1);
            ggml_tensor * s2   = ggml_scale(ctx, t1, 4.0f);
            ggml_tensor * sg   = ggml_sigmoid(ctx, gate);
            ggml_tensor * m1   = ggml_mul(ctx, s2, sg);
            ggml_tensor * s3   = ggml_scale(ctx, up, 0.125f);
            ggml_tensor * t2   = ggml_tanh(ctx, s3);
            ggml_tensor * s4   = ggml_scale(ctx, t2, 8.0f);
            ggml_tensor * m2   = ggml_mul(ctx, m1, s4);
            outputs = { m2 };
            fstart = s1;
        }) ? 0 : 1;

    // UNARY_MUL (CONT + SILU + MUL with strided view)
    failures += run_metal_vs_cpu("UNARY_MUL cont+silu", gpu, cpu, GGML_METAL_FUSION_UNARY_MUL, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            ggml_tensor * raw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, 2);
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 2);
            inputs = { raw, x };
            ggml_tensor * gv  = ggml_view_3d(ctx, raw, 64, 4, 2, raw->nb[1], raw->nb[2], 64 * sizeof(float));
            ggml_tensor * gc  = ggml_cont(ctx, gv);
            ggml_tensor * u   = ggml_silu(ctx, gc);
            ggml_tensor * m   = ggml_mul(ctx, x, u);
            outputs = { m };
            fstart = gc;
        }) ? 0 : 1;

    // SIG_SCALE_HC_POST
    failures += run_metal_vs_cpu("SIG_SCALE_HC_POST", gpu, cpu, GGML_METAL_FUSION_SIG_SCALE_HC_POST, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 3);
            ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, 3);
            ggml_tensor * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 3);
            inputs = { x, res, raw };
            ggml_tensor * sig = ggml_sigmoid(ctx, raw);
            ggml_tensor * sc  = ggml_scale(ctx, sig, 2.0f);
            ggml_tensor * hc  = ggml_dsv4_hc_post(ctx, x, res, sc, nullptr);
            outputs = { hc };
            fstart = sig;
        }) ? 0 : 1;

    // NORM_MUL_GATED (1-sg path: head_dim=128, strided 4D z)
    failures += run_metal_vs_cpu("NORM_MUL_GATED 1sg d=128", gpu, cpu, GGML_METAL_FUSION_NORM_MUL_GATED, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            ggml_tensor * x  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 4, 2, 1);
            ggml_tensor * w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
            ggml_tensor * z0 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 256, 4, 2, 1);
            inputs = { x, w, z0 };
            ggml_tensor * z  = ggml_view_4d(ctx, z0, 128, 4, 2, 1, z0->nb[1], z0->nb[2], z0->nb[3], 128 * sizeof(float));
            ggml_tensor * rn = ggml_rms_norm(ctx, x, norm_eps);
            ggml_tensor * mw = ggml_mul(ctx, rn, w);
            ggml_tensor * ug = ggml_silu(ctx, z);
            ggml_tensor * mg = ggml_mul(ctx, mw, ug);
            outputs = { mg };
            fstart = rn;
        }) ? 0 : 1;

    // NORM_MUL_GATED (multi-sg path: head_dim=512, sigmoid)
    failures += run_metal_vs_cpu("NORM_MUL_GATED multi d=512", gpu, cpu, GGML_METAL_FUSION_NORM_MUL_GATED, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            ggml_tensor * x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 2, 2);
            ggml_tensor * w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 512);
            ggml_tensor * z  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 512, 2, 2);
            inputs = { x, w, z };
            ggml_tensor * rn = ggml_rms_norm(ctx, x, norm_eps);
            ggml_tensor * mw = ggml_mul(ctx, rn, w);
            ggml_tensor * ug = ggml_sigmoid(ctx, z);
            ggml_tensor * mg = ggml_mul(ctx, mw, ug);
            outputs = { mg };
            fstart = rn;
        }) ? 0 : 1;

    // MUL_MAT_MULTI (4-way Q8_0 vs exact dequantized f32, 4-way F16, and 2-way BF16)
    {
        ggml_context * ctx = graph_ctx(256);
        ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
        ggml_tensor * w0 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 64);
        ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 33);
        ggml_tensor * w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 16);
        ggml_tensor * w3 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, 7);
        ggml_tensor * m0 = ggml_mul_mat(ctx, w0, x);
        ggml_tensor * m1 = ggml_mul_mat(ctx, w1, x);
        ggml_tensor * m2 = ggml_mul_mat(ctx, w2, x);
        ggml_tensor * m3 = ggml_mul_mat(ctx, w3, x);
        std::vector<ggml_tensor *> ws  = { w0, w1, w2, w3 };
        std::vector<ggml_tensor *> mms = { m0, m1, m2, m3 };

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        fill_tensor_det(x, 1);
        for (size_t j = 0; j < ws.size(); ++j) {
            fill_tensor_det(ws[j], (int) j + 2);
        }
        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        expand_all(gf, mms);
        const ggml_metal_fusion * f = fusion_at_mode(gf, m0, GGML_METAL_FUSION_FULL);
        const bool fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_MUL_MAT_MULTI;
        ggml_backend_graph_compute(gpu, gf);

        std::vector<float> xv(256);
        ggml_backend_tensor_get(x, xv.data(), 0, ggml_nbytes(x));
        const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        float max_diff = 0.0f;
        for (size_t j = 0; j < ws.size(); ++j) {
            std::vector<uint8_t> raw(ggml_nbytes(ws[j]));
            std::vector<float> wf((size_t) ggml_nelements(ws[j]));
            std::vector<float> got((size_t) ws[j]->ne[1]);
            ggml_backend_tensor_get(ws[j], raw.data(), 0, raw.size());
            ggml_backend_tensor_get(mms[j], got.data(), 0, ggml_nbytes(mms[j]));
            traits->to_float(raw.data(), wf.data(), ggml_nelements(ws[j]));
            for (int64_t r = 0; r < ws[j]->ne[1]; ++r) {
                float ref = 0.0f;
                for (int64_t k = 0; k < 256; ++k) {
                    ref += wf[(size_t) (r * 256 + k)] * xv[(size_t) k];
                }
                const float d = std::fabs(got[(size_t) r] - ref);
                if (std::isnan(d) || d > max_diff) {
                    max_diff = d;
                }
            }
        }
        const bool ok = fused_ok && !std::isnan(max_diff) && max_diff <= 1e-4f;
        std::printf("Metal vs ref %-28s: fused=%d max_diff=%.6g (tol=0.0001): %s\n",
            "MUL_MAT_MULTI 4-way Q8_0", fused_ok, max_diff, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;

        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    failures += run_metal_vs_cpu("MUL_MAT_MULTI 4-way F16", gpu, cpu, GGML_METAL_FUSION_MUL_MAT_MULTI, 2e-3f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
            ggml_tensor * w0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 64);
            ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 33);
            ggml_tensor * w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 16);
            ggml_tensor * w3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 7);
            inputs = { x, w0, w1, w2, w3 };
            ggml_tensor * m0 = ggml_mul_mat(ctx, w0, x);
            ggml_tensor * m1 = ggml_mul_mat(ctx, w1, x);
            ggml_tensor * m2 = ggml_mul_mat(ctx, w2, x);
            ggml_tensor * m3 = ggml_mul_mat(ctx, w3, x);
            outputs = { m0, m1, m2, m3 };
            fstart = m0;
        }) ? 0 : 1;

    failures += run_metal_vs_cpu("MUL_MAT_MULTI 2-way BF16", gpu, cpu, GGML_METAL_FUSION_MUL_MAT_MULTI, 5e-3f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            ggml_tensor * x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
            ggml_tensor * w0 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 256, 48);
            ggml_tensor * w1 = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 256, 19);
            inputs = { x, w0, w1 };
            ggml_tensor * m0 = ggml_mul_mat(ctx, w0, x);
            ggml_tensor * m1 = ggml_mul_mat(ctx, w1, x);
            outputs = { m0, m1 };
            fstart = m0;
        }) ? 0 : 1;

    // NVFP4 high-magnitude mul_mat_id (N=1 fused-scale decode + N=48 mul_mm_id prefill)
    // prefill must accumulate in f32 so unscaled UE4M3 weights do not overflow half
    for (int64_t N : { (int64_t) 1, (int64_t) 48 }) {
        auto eval_nvfp4 = [&](ggml_backend_t backend) {
            ggml_context * ctx = graph_ctx(128);
            const int64_t K = 256, M = 64, E = 2;
            ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, M, E);
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, N);
            ggml_tensor * sc  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
            ggml_tensor * out = ggml_mul_mat_id_ext(ctx, w, x, ids, sc, nullptr);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

            // fill weights with large magnitude (~1200) matching pre-scale NVFP4 expert blocks
            std::vector<float> wf((size_t) (K * M * E));
            for (size_t i = 0; i < wf.size(); ++i) {
                wf[i] = 1200.0f * (0.6f + 0.4f * std::sin(0.17f * (float) (i + 1)));
            }
            std::vector<uint8_t> wraw(ggml_nbytes(w));
            ggml_quantize_chunk(GGML_TYPE_NVFP4, wf.data(), wraw.data(), 0, M * E, K, nullptr);
            ggml_backend_tensor_set(w, wraw.data(), 0, wraw.size());

            std::vector<float> xf((size_t) (K * N));
            for (size_t i = 0; i < xf.size(); ++i) {
                xf[i] = 2.0f + std::cos(0.11f * (float) (i + 1));
            }
            ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));

            std::vector<int32_t> idv((size_t) N);
            for (int64_t i = 0; i < N; ++i) {
                idv[(size_t) i] = (int32_t) (i % E);
            }
            ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

            const float scv[2] = { 1.0e-3f, 2.0e-3f };
            ggml_backend_tensor_set(sc, scv, 0, sizeof(scv));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(backend, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        const auto g = eval_nvfp4(gpu);
        const auto c = eval_nvfp4(cpu);
        float max_rel = 0.0f;
        bool has_nonfinite = false;
        for (size_t i = 0; i < g.size(); ++i) {
            if (!std::isfinite(g[i])) {
                has_nonfinite = true;
            }
            const float denom = std::max(1.0f, std::fabs(c[i]));
            const float rel = std::fabs(g[i] - c[i]) / denom;
            if (rel > max_rel) {
                max_rel = rel;
            }
        }
        const bool ok = !has_nonfinite && max_rel <= 1e-2f;
        char label[64];
        std::snprintf(label, sizeof(label), "NVFP4 mul_mat_id n=%lld", (long long) N);
        std::printf("Metal vs CPU %-28s: finite=%d max_rel=%.6g (tol=0.01): %s\n",
            label, !has_nonfinite, max_rel, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // FA-AMD wg32 split-KV with attention sinks (dk=128, n_head=16, n_head_kv=2, n_kv=4096)
    {
        auto eval_fa_sinks = [](ggml_backend_t backend) {
            const int64_t dk = 128, n_head = 16, n_head_kv = 2, n_kv = 4096;
            ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dk, 1, n_head, 1);
            ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dk, n_kv, n_head_kv, 1);
            ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dk, n_kv, n_head_kv, 1);
            ggml_tensor * mask  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, 1, 1, 1);
            ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
            ggml_tensor * out   = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt((float) dk), 0.0f, 0.0f);
            ggml_flash_attn_ext_set_sinks(out, sinks);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

            std::vector<float> qv((size_t) ggml_nelements(q));
            for (size_t i = 0; i < qv.size(); ++i) {
                qv[i] = 0.2f * std::sin((float) (i * 17 + 3) * 0.13f);
            }
            ggml_backend_tensor_set(q, qv.data(), 0, ggml_nbytes(q));

            std::vector<ggml_fp16_t> kv((size_t) ggml_nelements(k));
            std::vector<ggml_fp16_t> vv((size_t) ggml_nelements(v));
            for (size_t i = 0; i < kv.size(); ++i) {
                kv[i] = ggml_fp32_to_fp16(0.25f * std::cos((float) (i * 7 + 1) * 0.011f));
                vv[i] = ggml_fp32_to_fp16(0.5f * std::sin((float) (i * 11 + 5) * 0.017f));
            }
            ggml_backend_tensor_set(k, kv.data(), 0, ggml_nbytes(k));
            ggml_backend_tensor_set(v, vv.data(), 0, ggml_nbytes(v));

            // mask off the last 100 positions to exercise mixed finite and -inf mask rows
            std::vector<ggml_fp16_t> mv((size_t) n_kv);
            for (int64_t i = 0; i < n_kv; ++i) {
                mv[(size_t) i] = ggml_fp32_to_fp16(i < n_kv - 100 ? 0.0f : -INFINITY);
            }
            ggml_backend_tensor_set(mask, mv.data(), 0, ggml_nbytes(mask));

            // cover negative, zero, and dominant positive sink logits across heads
            std::vector<float> sv((size_t) n_head);
            for (int64_t h = 0; h < n_head; ++h) {
                sv[(size_t) h] = (float) (h - 6) * 0.75f;
            }
            ggml_backend_tensor_set(sinks, sv.data(), 0, ggml_nbytes(sinks));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(backend, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        const auto g = eval_fa_sinks(gpu);
        const auto c = eval_fa_sinks(cpu);
        float max_diff = 0.0f;
        bool has_nonfinite = false;
        for (size_t i = 0; i < g.size(); ++i) {
            if (!std::isfinite(g[i])) {
                has_nonfinite = true;
            }
            const float diff = std::fabs(g[i] - c[i]);
            if (diff > max_diff) {
                max_diff = diff;
            }
        }
        const bool ok = !has_nonfinite && max_diff <= 1e-3f;
        std::printf("Metal vs CPU %-28s: finite=%d max_diff=%.6g (tol=0.001): %s\n",
            "FA_AMD wg32 has_sinks", !has_nonfinite, max_diff, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // strided GATED_DELTA_NET matching ssm_beta_alpha_cat interleaved [beta, alpha] layout (n_seqs = 4)
    for (int mode = 0; mode < 2; ++mode) {
        const bool    raw = mode == 0;
        const int64_t T   = raw ? 1 : 3;
        const int64_t B   = 4;
        const int64_t Hk  = 2;
        const int64_t Hv  = 4;
        const int64_t S   = 128;

        auto eval_gdn = [&](ggml_backend_t backend) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
            ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
            ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hv, T, B);
            ggml_tensor * ba = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Hv * 2, T * B);
            ggml_tensor * s  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, Hv, B);
            ggml_tensor * b_v = ggml_view_4d(ctx, ba, 1, Hv, T, B,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * T, 0);
            ggml_tensor * g_v = ggml_view_4d(ctx, ba, 1, Hv, T, B,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * T, ggml_row_size(ba->type, Hv));
            ggml_tensor * out = ggml_gated_delta_net_ext(ctx, q, k, v, g_v, b_v, s, nullptr, nullptr, nullptr, nullptr, false);
            ggml_tensor * dt = nullptr;
            ggml_tensor * a  = nullptr;
            if (raw) {
                dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Hv);
                a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Hv);
                ggml_gated_delta_net_set_raw_gates(out, dt, a);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

            auto fill = [](ggml_tensor * t, float scale_v, float bias_v, float freq) {
                std::vector<float> vals((size_t) ggml_nelements(t));
                for (size_t i = 0; i < vals.size(); ++i) {
                    vals[i] = bias_v + scale_v * std::sin(freq * (float) (i + 1));
                }
                ggml_backend_tensor_set(t, vals.data(), 0, ggml_nbytes(t));
            };
            fill(q, 0.12f, 0.0f, 0.17f);
            fill(k, 0.12f, 0.0f, 0.23f);
            fill(v, 0.25f, 0.0f, 0.13f);
            fill(s, 0.05f, 0.0f, 0.07f);
            std::vector<float> bav((size_t) ggml_nelements(ba));
            for (int64_t row = 0; row < T * B; ++row) {
                for (int64_t h = 0; h < Hv; ++h) {
                    // distinct beta and alpha/gate values per (seq, token, head) to catch stride errors
                    const float p = (float) (row * Hv + h + 1);
                    bav[(size_t) (row * Hv * 2 + h)]      = raw ? (0.4f * std::sin(0.37f * p)) : (0.1f + 0.8f * std::fabs(std::sin(0.37f * p)));
                    bav[(size_t) (row * Hv * 2 + Hv + h)] = raw ? (0.5f * std::cos(0.29f * p)) : (-0.05f - 0.8f * std::fabs(std::cos(0.29f * p)));
                }
            }
            ggml_backend_tensor_set(ba, bav.data(), 0, ggml_nbytes(ba));
            if (raw) {
                fill(dt, 0.3f,  0.1f, 0.51f);
                fill(a,  0.4f, -0.7f, 0.43f);
            }

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(backend, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        const auto g = eval_gdn(gpu);
        const auto c = eval_gdn(cpu);
        float max_diff = 0.0f;
        bool has_nonfinite = false;
        for (size_t i = 0; i < g.size(); ++i) {
            if (!std::isfinite(g[i])) {
                has_nonfinite = true;
            }
            max_diff = std::max(max_diff, std::fabs(g[i] - c[i]));
        }
        const bool ok = !has_nonfinite && max_diff <= 1e-4f;
        std::printf("Metal vs CPU %-28s: finite=%d max_diff=%.6g (tol=0.0001): %s\n",
            raw ? "GDN strided raw B=4 T=1" : "GDN strided B=4 T=3", !has_nonfinite, max_diff, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // op_bin large row-broadcast (nelements >= 65536, non-4-aligned and multi-row)
    for (int mode = 0; mode < 3; ++mode) {
        const int64_t ne0 = mode == 2 ? 4096 : 200058;
        const int64_t nr  = mode == 2 ? 32   : 1;
        const bool    mul = mode == 1;
        auto eval_bin = [&](ggml_backend_t backend) {
            ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nr);
            ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, 1);
            ggml_tensor * out = mul ? ggml_mul(ctx, a, b) : ggml_add(ctx, a, b);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

            std::vector<float> av((size_t) (ne0 * nr));
            std::vector<float> bv((size_t) ne0);
            for (size_t i = 0; i < av.size(); ++i) {
                av[i] = std::sin(0.013f * (float) (i + 1));
            }
            for (size_t i = 0; i < bv.size(); ++i) {
                bv[i] = std::cos(0.019f * (float) (i + 1));
            }
            ggml_backend_tensor_set(a, av.data(), 0, ggml_nbytes(a));
            ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(backend, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        const auto g = eval_bin(gpu);
        const auto c = eval_bin(cpu);
        float max_diff = 0.0f;
        for (size_t i = 0; i < g.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(g[i] - c[i]));
        }
        const char * label = mode == 0 ? "ADD(200058,1) is_rb" : (mode == 1 ? "MUL(200058,1) is_rb" : "ADD(4096,32) rb bcast");
        const bool ok = max_diff <= 1e-6f;
        std::printf("Metal vs CPU %-28s: max_diff=%.6g (tol=1e-06): %s\n", label, max_diff, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // Q8_0 L8/L16 mul_mv and mul_mv_id vs exact dequantized f32 (CPU quantizes src1 to Q8_0)
    {
        const auto * q8_traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        struct q8_shape { int64_t k; int64_t m; };
        const q8_shape shapes[] = { { 64, 256 }, { 128, 1024 }, { 192, 4096 }, { 256, 256 }, { 256, 1024 }, { 256, 4096 } };
        for (const auto & sh : shapes) {
            ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, sh.k, sh.m);
            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sh.k, 1);
            ggml_tensor * out = ggml_mul_mat(ctx, w, x);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);

            std::vector<float> wf((size_t) (sh.k * sh.m));
            for (size_t i = 0; i < wf.size(); ++i) {
                wf[i] = 0.5f * std::sin(0.07f * (float) (i + 1));
            }
            std::vector<uint8_t> wraw(ggml_nbytes(w));
            ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wraw.data(), 0, sh.m, sh.k, nullptr);
            ggml_backend_tensor_set(w, wraw.data(), 0, wraw.size());

            std::vector<float> xf((size_t) sh.k);
            for (size_t i = 0; i < xf.size(); ++i) {
                xf[i] = std::cos(0.11f * (float) (i + 1));
            }
            ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(gpu, gf);

            std::vector<float> got((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);

            std::vector<float> wdq((size_t) (sh.k * sh.m));
            q8_traits->to_float(wraw.data(), wdq.data(), sh.k * sh.m);
            float max_diff = 0.0f;
            for (int64_t r = 0; r < sh.m; ++r) {
                float ref = 0.0f;
                for (int64_t k = 0; k < sh.k; ++k) {
                    ref += wdq[(size_t) (r * sh.k + k)] * xf[(size_t) k];
                }
                const float d = std::fabs(got[(size_t) r] - ref);
                if (std::isnan(d) || d > max_diff) {
                    max_diff = d;
                }
            }
            const bool ok = !std::isnan(max_diff) && max_diff <= 1e-4f;
            char label[64];
            std::snprintf(label, sizeof(label), "Q8_0 mv K=%lld M=%lld", (long long) sh.k, (long long) sh.m);
            std::printf("Metal vs ref %-28s: max_diff=%.6g (tol=0.0001): %s\n", label, max_diff, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        const int64_t q8_id_ks[] = { 64, 128, 256 };
        for (int64_t k : q8_id_ks) {
            const int64_t m = 128, e = 4, u = 2, n = 1;
            ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, k, m, e);
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, n);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, u, n);
            ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);

            std::vector<float> wf((size_t) (k * m * e));
            for (size_t i = 0; i < wf.size(); ++i) {
                wf[i] = 0.25f * std::sin(0.031f * (float) (i + 1));
            }
            std::vector<uint8_t> wraw(ggml_nbytes(w));
            ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wraw.data(), 0, m * e, k, nullptr);
            ggml_backend_tensor_set(w, wraw.data(), 0, wraw.size());

            std::vector<float> xf((size_t) k);
            for (size_t i = 0; i < xf.size(); ++i) {
                xf[i] = 0.5f * std::cos(0.053f * (float) (i + 1));
            }
            ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));

            const int32_t idv[2] = { 1, 3 };
            ggml_backend_tensor_set(ids, idv, 0, sizeof(idv));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(gpu, gf);

            std::vector<float> got((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);

            std::vector<float> wdq((size_t) (k * m * e));
            q8_traits->to_float(wraw.data(), wdq.data(), k * m * e);
            float max_diff = 0.0f;
            for (int64_t j = 0; j < u; ++j) {
                const int64_t ex = idv[j];
                for (int64_t r = 0; r < m; ++r) {
                    float ref = 0.0f;
                    for (int64_t kk = 0; kk < k; ++kk) {
                        ref += wdq[(size_t) ((ex * m + r) * k + kk)] * xf[(size_t) kk];
                    }
                    const float d = std::fabs(got[(size_t) (j * m + r)] - ref);
                    if (std::isnan(d) || d > max_diff) {
                        max_diff = d;
                    }
                }
            }
            const bool ok = !std::isnan(max_diff) && max_diff <= 1e-4f;
            char label[64];
            std::snprintf(label, sizeof(label), "Q8_0 mvid %s K=%lld", k <= 128 ? "L16" : "L8", (long long) k);
            std::printf("Metal vs ref %-28s: max_diff=%.6g (tol=0.0001): %s\n", label, max_diff, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // BF16 mul_mm_id n=8 af=0, Q6_K mul_mm_id wide tpe=32, F32 skinny/lowk
        struct mmid_case { ggml_type t; int64_t k; int64_t m; int64_t e; int64_t u; int64_t n; float tol; const char * label; };
        const mmid_case id_cases[] = {
            { GGML_TYPE_BF16, 256,  256, 8, 2,  8, 5e-2f, "BF16 mmid n=8 af=0"      },
            { GGML_TYPE_Q6_K, 256,  256, 8, 4, 64, 5e-2f, "Q6_K mmid wide tpe=32"   },
        };
        for (const auto & ic : id_cases) {
            auto eval_id = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * w   = ggml_new_tensor_3d(ctx, ic.t, ic.k, ic.m, ic.e);
                ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ic.k, 1, ic.n);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ic.u, ic.n);
                ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

                std::vector<float> wf((size_t) (ic.k * ic.m * ic.e));
                for (size_t i = 0; i < wf.size(); ++i) {
                    wf[i] = 0.25f * std::sin(0.031f * (float) (i + 1));
                }
                std::vector<uint8_t> wraw(ggml_nbytes(w));
                if (ic.t == GGML_TYPE_BF16) {
                    ggml_fp32_to_bf16_row(wf.data(), (ggml_bf16_t *) wraw.data(), (int64_t) wf.size());
                } else {
                    ggml_quantize_chunk(ic.t, wf.data(), wraw.data(), 0, ic.m * ic.e, ic.k, nullptr);
                }
                ggml_backend_tensor_set(w, wraw.data(), 0, wraw.size());

                std::vector<float> xf((size_t) (ic.k * ic.n));
                for (size_t i = 0; i < xf.size(); ++i) {
                    xf[i] = 0.5f * std::cos(0.053f * (float) (i + 1));
                }
                ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));

                std::vector<int32_t> idv((size_t) (ic.u * ic.n));
                for (int64_t t = 0; t < ic.n; ++t) {
                    for (int64_t j = 0; j < ic.u; ++j) {
                        idv[(size_t) (t * ic.u + j)] = (int32_t) ((t + j) % ic.e);
                    }
                }
                ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            const auto g = eval_id(gpu);
            const auto c = eval_id(cpu);
            float max_diff = 0.0f;
            for (size_t i = 0; i < g.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(g[i] - c[i]));
            }
            const bool ok = max_diff <= ic.tol;
            std::printf("Metal vs CPU %-28s: max_diff=%.6g (tol=%.4g): %s\n", ic.label, max_diff, ic.tol, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // wave64 unlocked F32 TOSH_MM_SKINNY (ne11 > 8) and TOSH_MM_LOWK
        struct f32_case { int64_t k; int64_t m; int64_t n; const char * label; };
        const f32_case fcases[] = {
            { 512,   8, 16, "F32 MM_SKINNY K=512 M=8 N=16"  },
            {  16, 128, 16, "F32 MM_LOWK K=16 M=128 N=16"   },
        };
        for (const auto & fc : fcases) {
            auto eval_f32 = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fc.k, fc.m);
                ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, fc.k, fc.n);
                ggml_tensor * out = ggml_mul_mat(ctx, w, x);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

                std::vector<float> wf((size_t) (fc.k * fc.m));
                for (size_t i = 0; i < wf.size(); ++i) {
                    wf[i] = 0.3f * std::sin(0.09f * (float) (i + 1));
                }
                ggml_backend_tensor_set(w, wf.data(), 0, ggml_nbytes(w));

                std::vector<float> xf((size_t) (fc.k * fc.n));
                for (size_t i = 0; i < xf.size(); ++i) {
                    xf[i] = 0.4f * std::cos(0.07f * (float) (i + 1));
                }
                ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            const auto g = eval_f32(gpu);
            const auto c = eval_f32(cpu);
            float max_diff = 0.0f;
            for (size_t i = 0; i < g.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(g[i] - c[i]));
            }
            const bool ok = max_diff <= 1e-4f;
            std::printf("Metal vs CPU %-28s: max_diff=%.6g (tol=0.0001): %s\n", fc.label, max_diff, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failures;
}

static int run_tier2a_numerical_cases() {
    ggml_backend_dev_t metal_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!metal_dev) {
        std::printf("Tier 2A numerical cases: no GPU device, skipping\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(metal_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    if (!gpu || !cpu) {
        if (gpu) { ggml_backend_free(gpu); }
        if (cpu) { ggml_backend_free(cpu); }
        return 1;
    }

    int failures = 0;

    // 1. Wave64 TOP_K radix: large vocab (200058, k=64), QSA (8192, k=512), ties, NaNs, negatives, -0/+0, all-NaN
    {
        auto verify_top_k = [&](const char * label, int64_t ncols, int64_t nrows, int32_t k,
                                const std::vector<float> & input) {
            auto run_backend = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
                ggml_tensor * out = ggml_top_k(ctx, src, k);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(src, input.data(), 0, ggml_nbytes(src));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                ggml_backend_graph_compute(backend, gf);

                std::vector<int32_t> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };

            const auto g = run_backend(gpu);
            const auto c = run_backend(cpu);

            bool ok = true;
            for (int64_t r = 0; r < nrows && ok; ++r) {
                const float * row = input.data() + (size_t) (r * ncols);
                std::vector<int32_t> g_idx(g.begin() + (size_t) (r * k), g.begin() + (size_t) ((r + 1) * k));
                std::vector<int32_t> sorted_g_idx = g_idx;
                std::sort(sorted_g_idx.begin(), sorted_g_idx.end());
                for (int32_t j = 0; j < k; ++j) {
                    if (sorted_g_idx[(size_t) j] < 0 || sorted_g_idx[(size_t) j] >= ncols) {
                        ok = false;
                        break;
                    }
                    if (j > 0 && sorted_g_idx[(size_t) j] == sorted_g_idx[(size_t) (j - 1)]) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    break;
                }

                // compare sorted multiset of gathered values against exact descending sort (NaNs sort lowest)
                auto cmp_desc = [](float a, float b) {
                    const bool na = std::isnan(a);
                    const bool nb = std::isnan(b);
                    if (na != nb) { return !na; }
                    if (na && nb) { return false; }
                    return a > b;
                };
                std::vector<float> g_vals((size_t) k);
                std::vector<float> c_vals((size_t) k);
                for (int32_t j = 0; j < k; ++j) {
                    g_vals[(size_t) j] = row[g[(size_t) (r * k + j)]];
                    c_vals[(size_t) j] = row[c[(size_t) (r * k + j)]];
                }
                std::sort(g_vals.begin(), g_vals.end(), cmp_desc);
                std::sort(c_vals.begin(), c_vals.end(), cmp_desc);

                // compute reference top-k values directly so NaN ordering is checked unambiguously
                std::vector<float> ref(row, row + (size_t) ncols);
                std::nth_element(ref.begin(), ref.begin() + k, ref.end(), cmp_desc);
                std::sort(ref.begin(), ref.begin() + k, cmp_desc);

                for (int32_t j = 0; j < k; ++j) {
                    const bool gn = std::isnan(g_vals[(size_t) j]);
                    const bool rn = std::isnan(ref[(size_t) j]);
                    if (gn != rn || (!gn && g_vals[(size_t) j] != ref[(size_t) j])) {
                        std::printf("  [TOP_K diag] %s row=%lld j=%d got=%g ref=%g\n",
                                    label, (long long) r, j, g_vals[(size_t) j], ref[(size_t) j]);
                        ok = false;
                        break;
                    }
                    // when the input row has no NaNs, Metal must also match CPU top-k value multiset
                    bool row_has_nan = false;
                    for (int64_t ii = 0; ii < ncols; ++ii) {
                        if (std::isnan(row[ii])) { row_has_nan = true; break; }
                    }
                    if (!row_has_nan && g_vals[(size_t) j] != c_vals[(size_t) j]) {
                        std::printf("  [TOP_K diag] %s row=%lld j=%d got=%g cpu=%g\n",
                                    label, (long long) r, j, g_vals[(size_t) j], c_vals[(size_t) j]);
                        ok = false;
                        break;
                    }
                }
            }
            std::printf("Metal vs CPU %-34s: %s\n", label, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        };

        // DSpark vocab batched (nrows=4 -> wave64 radix)
        {
            const int64_t ncols = 200058, nrows = 4;
            std::vector<float> inp((size_t) (ncols * nrows));
            for (int64_t r = 0; r < nrows; ++r) {
                for (int64_t j = 0; j < ncols; ++j) {
                    const uint32_t h = (uint32_t) ((j * 2654435761u) ^ (r * 2246822519u));
                    inp[(size_t) (r * ncols + j)] = (float) ((int32_t) (h >> 8) - 8388608) * 1e-4f;
                }
            }
            verify_top_k("TOP_K w64 radix 200058x4 k=64", ncols, nrows, 64, inp);
        }

        // Qwen4 QSA shape (8192x2, k=512 -> wave64 radix)
        {
            const int64_t ncols = 8192, nrows = 2;
            std::vector<float> inp((size_t) (ncols * nrows));
            for (size_t i = 0; i < inp.size(); ++i) {
                inp[i] = 10.0f * std::sin(0.0137f * (float) (i + 1)) - 3.0f * std::cos(0.071f * (float) i);
            }
            verify_top_k("TOP_K w64 radix 8192x2 k=512", ncols, nrows, 512, inp);
        }

        // Edge cases: ties at cutoff, negatives + inf, +NaN/-NaN/-0/+0, all-tied
        {
            const int64_t ncols = 4096, nrows = 4;
            std::vector<float> inp((size_t) (ncols * nrows), 0.0f);
            // row 0: ties at top and at cutoff
            for (int64_t j = 0; j < ncols; ++j) {
                if (j % 500 == 0)      { inp[(size_t) j] = 99.5f; }
                else if (j < 250)      { inp[(size_t) j] = 5.0f; }
                else                   { inp[(size_t) j] = -1.0f - 1e-3f * (float) j; }
            }
            // row 1: negative values only + -inf + +inf
            for (int64_t j = 0; j < ncols; ++j) {
                inp[(size_t) (ncols + j)] = -1000.0f + 0.125f * (float) ((j * 97) % ncols);
            }
            inp[(size_t) (ncols + 17)]   = -std::numeric_limits<float>::infinity();
            inp[(size_t) (ncols + 1023)] =  std::numeric_limits<float>::infinity();
            // row 2: +NaN, -NaN, -0.0f, +0.0f, negatives, positives
            uint32_t neg_nan_bits = 0xFFFFFFFFu;
            float neg_nan = 0.0f;
            std::memcpy(&neg_nan, &neg_nan_bits, sizeof(float));
            for (int64_t j = 0; j < ncols; ++j) {
                const int64_t idx = 2 * ncols + j;
                if (j % 16 == 0)      { inp[(size_t) idx] = std::numeric_limits<float>::quiet_NaN(); }
                else if (j % 16 == 1) { inp[(size_t) idx] = neg_nan; }
                else if (j % 16 == 2) { inp[(size_t) idx] = -0.0f; }
                else if (j % 16 == 3) { inp[(size_t) idx] = +0.0f; }
                else                  { inp[(size_t) idx] = -5.0f + 0.002f * (float) ((j * 131) % ncols); }
            }
            // row 3: all identical
            for (int64_t j = 0; j < ncols; ++j) {
                inp[(size_t) (3 * ncols + j)] = -42.25f;
            }
            verify_top_k("TOP_K w64 radix edges/ties/NaNs", ncols, nrows, 64, inp);
        }

        // All-NaN row: must return k unique valid indices without hang or OOB
        {
            const int64_t ncols = 512, nrows = 1;
            std::vector<float> inp((size_t) ncols, std::numeric_limits<float>::quiet_NaN());
            verify_top_k("TOP_K w64 radix all-NaN 512 k=16", ncols, nrows, 16, inp);
        }
    }

    // 2. Wave64-native kernel_topk_moe_f32: Qwen4 SOFTMAX, Inkling2 SIGMOID+bias+scale, and top_k > 64
    {
        struct moe_case {
            int64_t n_expert;
            int64_t n_tokens;
            int32_t k;
            bool    use_sigmoid;
            bool    use_bias;
            float   scale_w;
            const char * label;
        };
        const moe_case mcases[] = {
            { 256, 1,  8, false, false, 0.0f, "TOPK_MOE w64 Qwen4 256E/8A n=1" },
            { 256, 4,  8, false, false, 0.0f, "TOPK_MOE w64 Qwen4 256E/8A n=4" },
            { 128, 1,  8, true,  true,  2.5f, "TOPK_MOE w64 Inkling2 128E/8A n=1" },
            { 128, 4,  8, true,  true,  2.5f, "TOPK_MOE w64 Inkling2 128E/8A n=4" },
            { 128, 2, 80, false, false, 0.0f, "TOPK_MOE w64 multi-pass k=80>64" },
            {  40, 2,  6, true,  true,  1.5f, "TOPK_MOE w64 non-pow2 40E/6A" },
            {  16, 1,  8, false, false, 0.0f, "TOPK_MOE w64 small 16E/8A" },
        };
        for (const auto & mc : mcases) {
            std::vector<float> logits_data((size_t) (mc.n_expert * mc.n_tokens));
            for (int64_t t = 0; t < mc.n_tokens; ++t) {
                for (int64_t e = 0; e < mc.n_expert; ++e) {
                    const int64_t perm = (e * 37 + t * 53 + 11) % mc.n_expert;
                    logits_data[(size_t) (t * mc.n_expert + e)] = -4.0f + 8.0f * (float) perm / (float) mc.n_expert;
                }
            }
            std::vector<float> bias_data((size_t) mc.n_expert, 0.0f);
            for (int64_t e = 0; e < mc.n_expert; ++e) {
                bias_data[(size_t) e] = 0.05f * std::sin(0.17f * (float) (e + 1));
            }

            auto eval_moe = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mc.n_expert, mc.n_tokens);
                ggml_tensor * probs  = mc.use_sigmoid ? ggml_sigmoid(ctx, logits) : ggml_soft_max(ctx, logits);
                ggml_tensor * sel    = probs;
                ggml_tensor * pbias  = nullptr;
                if (mc.use_bias) {
                    pbias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, mc.n_expert);
                    sel   = ggml_add(ctx, probs, pbias);
                }
                ggml_tensor * ids = ggml_argsort_top_k(ctx, sel, mc.k);
                ggml_tensor * w   = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, mc.n_expert, mc.n_tokens), ids);
                w = ggml_reshape_2d(ctx, w, mc.k, mc.n_tokens);
                ggml_tensor * ws = ggml_clamp(ctx, ggml_sum_rows(ctx, w), 6.103515625e-5f, INFINITY);
                w = ggml_div(ctx, w, ws);
                w = ggml_reshape_3d(ctx, w, 1, mc.k, mc.n_tokens);
                if (mc.scale_w != 0.0f) {
                    w = ggml_scale(ctx, w, mc.scale_w);
                }

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(logits, logits_data.data(), 0, ggml_nbytes(logits));
                if (pbias) {
                    ggml_backend_tensor_set(pbias, bias_data.data(), 0, ggml_nbytes(pbias));
                }

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, w);
                ggml_build_forward_expand(gf, ids);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float>   out_w((size_t) ggml_nelements(w));
                std::vector<int32_t> out_i((size_t) (mc.k * mc.n_tokens));
                ggml_backend_tensor_get(w, out_w.data(), 0, ggml_nbytes(w));
                // ids is a non-contiguous view of argsort(sel) when n_tokens > 1
                std::vector<uint8_t> raw_i(ggml_nbytes(ids));
                ggml_backend_tensor_get(ids, raw_i.data(), 0, raw_i.size());
                for (int64_t t = 0; t < mc.n_tokens; ++t) {
                    std::memcpy(out_i.data() + (size_t) (t * mc.k),
                                raw_i.data() + (size_t) (t * ids->nb[1]),
                                (size_t) mc.k * sizeof(int32_t));
                }
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return std::make_pair(out_w, out_i);
            };

            const auto g = eval_moe(gpu);
            const auto c = eval_moe(cpu);
            float max_w_diff = 0.0f;
            bool idx_ok = true;
            for (size_t i = 0; i < g.first.size(); ++i) {
                const float d = std::fabs(g.first[i] - c.first[i]);
                if (std::isnan(d) || d > max_w_diff) { max_w_diff = d; }
                if (g.second[i] != c.second[i]) { idx_ok = false; }
            }
            const bool ok = idx_ok && !std::isnan(max_w_diff) && max_w_diff <= 1e-4f;
            std::printf("Metal vs CPU %-34s: max_diff=%.6g idx=%s: %s\n",
                        mc.label, max_w_diff, idx_ok ? "exact" : "MISMATCH", ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // Edge case: -INFINITY selection bias on > (n_expert - top_k) experts must still pick valid indices [0, n_expert), never -1
        {
            const int64_t n_expert = 16, n_tokens = 2;
            const int32_t k = 8;
            std::vector<float> logits_data((size_t) (n_expert * n_tokens), 0.25f);
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int64_t e = 0; e < n_expert; ++e) {
                    logits_data[(size_t) (t * n_expert + e)] = -1.0f + 0.1f * (float) e + 0.05f * (float) t;
                }
            }
            std::vector<float> bias_data((size_t) n_expert, -std::numeric_limits<float>::infinity());
            // only 4 experts have finite selection bias, remaining 4 picks must select valid experts (never -1)
            for (int64_t e = 0; e < 4; ++e) {
                bias_data[(size_t) e] = 0.1f * (float) (e + 1);
            }

            auto eval_inf_bias = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_tokens);
                ggml_tensor * probs  = ggml_sigmoid(ctx, logits);
                ggml_tensor * pbias  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_expert);
                ggml_tensor * sel    = ggml_add(ctx, probs, pbias);
                ggml_tensor * ids    = ggml_argsort_top_k(ctx, sel, k);
                ggml_tensor * w      = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_tokens), ids);
                w = ggml_reshape_2d(ctx, w, k, n_tokens);
                ggml_tensor * ws = ggml_clamp(ctx, ggml_sum_rows(ctx, w), 6.103515625e-5f, INFINITY);
                w = ggml_div(ctx, w, ws);
                w = ggml_reshape_3d(ctx, w, 1, k, n_tokens);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(logits, logits_data.data(), 0, ggml_nbytes(logits));
                ggml_backend_tensor_set(pbias,  bias_data.data(),   0, ggml_nbytes(pbias));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, w);
                ggml_build_forward_expand(gf, ids);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float>   out_w((size_t) ggml_nelements(w));
                std::vector<int32_t> out_i((size_t) (k * n_tokens));
                ggml_backend_tensor_get(w, out_w.data(), 0, ggml_nbytes(w));
                std::vector<uint8_t> raw_i(ggml_nbytes(ids));
                ggml_backend_tensor_get(ids, raw_i.data(), 0, raw_i.size());
                for (int64_t t = 0; t < n_tokens; ++t) {
                    std::memcpy(out_i.data() + (size_t) (t * k),
                                raw_i.data() + (size_t) (t * ids->nb[1]),
                                (size_t) k * sizeof(int32_t));
                }
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return std::make_pair(out_w, out_i);
            };
            const auto g = eval_inf_bias(gpu);
            const auto c = eval_inf_bias(cpu);
            bool valid_ids = true;
            bool exact_ids = true;
            float max_w_diff = 0.0f;
            for (size_t i = 0; i < g.second.size(); ++i) {
                if (g.second[i] < 0 || g.second[i] >= n_expert) { valid_ids = false; }
                if (g.second[i] != c.second[i]) { exact_ids = false; }
                const float d = std::fabs(g.first[i] - c.first[i]);
                if (std::isnan(d) || d > max_w_diff) { max_w_diff = d; }
            }
            const bool ok = valid_ids && exact_ids && !std::isnan(max_w_diff) && max_w_diff <= 1e-4f;
            std::printf("Metal vs CPU %-34s: valid=%d exact=%d max_diff=%.6g (got[4]=%d cpu[4]=%d): %s\n",
                        "TOPK_MOE w64 -inf bias 16E/8A", valid_ids ? 1 : 0, exact_ids ? 1 : 0,
                        max_w_diff, g.second[4], c.second[4], ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;

            // NaN selection bias must also produce valid unique expert IDs [0, n_expert)
            std::fill(bias_data.begin(), bias_data.end(), std::numeric_limits<float>::quiet_NaN());
            bias_data[0] = 0.5f;
            bias_data[3] = 0.25f;
            const auto gn = eval_inf_bias(gpu);
            bool nan_ok = true;
            for (int64_t t = 0; t < n_tokens && nan_ok; ++t) {
                std::vector<int32_t> row_ids(gn.second.begin() + (size_t) (t * k), gn.second.begin() + (size_t) ((t + 1) * k));
                if (row_ids[0] != 0 || row_ids[1] != 3) { nan_ok = false; break; }
                std::sort(row_ids.begin(), row_ids.end());
                for (int32_t j = 0; j < k; ++j) {
                    if (row_ids[(size_t) j] < 0 || row_ids[(size_t) j] >= n_expert) { nan_ok = false; break; }
                    if (j > 0 && row_ids[(size_t) j] == row_ids[(size_t) (j - 1)]) { nan_ok = false; break; }
                }
            }
            std::printf("Metal        %-34s: %s\n", "TOPK_MOE w64 NaN bias 16E/8A", nan_ok ? "OK" : "FAIL");
            failures += nan_ok ? 0 : 1;
        }
    }

    // 3. DSpark draw-path argmax derivation (top_k(64) -> argsort(DESC) -> ids_f[0]) vs ggml_argmax
    {
        for (int64_t n_blocks : { int64_t(1), int64_t(4) }) {
            const int64_t n_vocab = 200058;
            const int64_t n_cand  = 64;
            std::vector<float> col_data((size_t) (n_vocab * n_blocks));
            for (int64_t b = 0; b < n_blocks; ++b) {
                for (int64_t j = 0; j < n_vocab; ++j) {
                    const uint32_t h = (uint32_t) ((j * 2654435761u) ^ (b * 1597334677u));
                    col_data[(size_t) (b * n_vocab + j)] = (float) ((int32_t) (h >> 10) - 2097152) * 1e-5f;
                }
                if (b == n_blocks - 1 && n_blocks > 1) {
                    // tied maximum on last block
                    col_data[(size_t) (b * n_vocab + 12345)]  = 77.75f;
                    col_data[(size_t) (b * n_vocab + 199000)] = 77.75f;
                } else {
                    col_data[(size_t) (b * n_vocab + 54321 + b * 777)] = 88.5f + (float) b;
                }
            }

            auto eval_draw = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * col   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, n_blocks);
                ggml_tensor * ids   = ggml_top_k(ctx, col, n_cand);
                ggml_tensor * vals  = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, col, 1, n_vocab, n_blocks), ids), n_cand, n_blocks);
                ggml_tensor * order = ggml_argsort(ctx, vals, GGML_SORT_ORDER_DESC);
                ids = ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, ids, 1, n_cand, n_blocks), order), n_cand, n_blocks);
                ggml_tensor * ids_f  = ggml_cast(ctx, ids, GGML_TYPE_F32);
                ggml_tensor * argmax = ggml_view_2d(ctx, ids_f, 1, n_blocks, ids_f->nb[1], 0);
                if (!ggml_is_contiguous(argmax)) {
                    argmax = ggml_cont(ctx, argmax);
                }
                ggml_tensor * ref_am = ggml_argmax(ctx, col);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(col, col_data.data(), 0, ggml_nbytes(col));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, argmax);
                ggml_build_forward_expand(gf, ref_am);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float>   out_am((size_t) n_blocks);
                std::vector<int32_t> out_ref((size_t) n_blocks);
                ggml_backend_tensor_get(argmax, out_am.data(),  0, ggml_nbytes(argmax));
                ggml_backend_tensor_get(ref_am, out_ref.data(), 0, ggml_nbytes(ref_am));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return std::make_pair(out_am, out_ref);
            };

            const auto g = eval_draw(gpu);
            const auto c = eval_draw(cpu);
            bool ok = true;
            for (int64_t b = 0; b < n_blocks; ++b) {
                const int32_t got_idx = (int32_t) g.first[(size_t) b];
                const int32_t ref_idx = c.second[(size_t) b];
                if (got_idx < 0 || got_idx >= n_vocab) { ok = false; break; }
                const float got_val = col_data[(size_t) (b * n_vocab + got_idx)];
                const float ref_val = col_data[(size_t) (b * n_vocab + ref_idx)];
                if (got_val != ref_val) { ok = false; break; }
                if (!(b == n_blocks - 1 && n_blocks > 1) && got_idx != ref_idx) { ok = false; break; }
            }
            char label[64];
            std::snprintf(label, sizeof(label), "DSpark draw argmax n_blocks=%lld", (long long) n_blocks);
            std::printf("Metal vs CPU %-34s: %s\n", label, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }

    // 4. Workstream 4: mul_mv_id_bf16e_f32_w64 (aligned + unaligned fallback), CONTROL_GATED bf16e,
    //    MUL_MAT_MULTI bf16e, NVFP4 2^-6 prefill + max UE4M3 stress test, NVFP4 VALU decode (dense, id, id_s)
    {
        // 4A. mul_mv_id BF16 (Inkling2 blk.20-23 shapes + unaligned K=34 fallback)
        struct bf16_id_case { int64_t k; int64_t m; int64_t e; int64_t u; const char * label; };
        const bf16_id_case bcases[] = {
            { 2304, 2304, 8, 4, "BF16 mvid w64 K=2304 M=2304" },
            { 1152, 2304, 8, 4, "BF16 mvid w64 K=1152 M=2304" },
            {   34,   64, 4, 2, "BF16 mvid unaligned K=34"    },
        };
        for (const auto & bc : bcases) {
            std::vector<float> wf((size_t) (bc.k * bc.m * bc.e));
            for (size_t i = 0; i < wf.size(); ++i) {
                wf[i] = 0.25f * std::sin(0.017f * (float) (i + 1));
            }
            std::vector<ggml_bf16_t> wb(wf.size());
            ggml_fp32_to_bf16_row(wf.data(), wb.data(), (int64_t) wf.size());
            std::vector<float> xf((size_t) bc.k);
            for (size_t i = 0; i < xf.size(); ++i) {
                xf[i] = 0.5f * std::cos(0.031f * (float) (i + 1));
            }
            std::vector<int32_t> idv((size_t) bc.u);
            for (int64_t j = 0; j < bc.u; ++j) {
                idv[(size_t) j] = (int32_t) ((j * 2 + 1) % bc.e);
            }

            auto eval_bf16_id = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, bc.k, bc.m, bc.e);
                ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bc.k, 1, 1);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, bc.u, 1);
                ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(w,   wb.data(),  0, ggml_nbytes(w));
                ggml_backend_tensor_set(x,   xf.data(),  0, ggml_nbytes(x));
                ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            const auto g = eval_bf16_id(gpu);
            const auto c = eval_bf16_id(cpu);
            float max_cpu = 0.0f;
            float max_ref = 0.0f;
            for (int64_t j = 0; j < bc.u; ++j) {
                const int64_t ex = idv[(size_t) j];
                for (int64_t r = 0; r < bc.m; ++r) {
                    float ref = 0.0f;
                    const ggml_bf16_t * wrow = wb.data() + (size_t) ((ex * bc.m + r) * bc.k);
                    for (int64_t kk = 0; kk < bc.k; ++kk) {
                        ref += ggml_bf16_to_fp32(wrow[(size_t) kk]) * xf[(size_t) kk];
                    }
                    const size_t idx = (size_t) (j * bc.m + r);
                    const float dr = std::fabs(g[idx] - ref);
                    const float dc = std::fabs(g[idx] - c[idx]);
                    if (std::isnan(dr) || dr > max_ref) { max_ref = dr; }
                    if (std::isnan(dc) || dc > max_cpu) { max_cpu = dc; }
                }
            }
            const bool ok = !std::isnan(max_ref) && max_ref <= 1e-4f && !std::isnan(max_cpu) && max_cpu <= 5e-3f;
            std::printf("Metal vs ref/CPU %-30s: ref=%.6g cpu=%.6g: %s\n", bc.label, max_ref, max_cpu, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // 4B. CONTROL_GATED with BF16 weights (exercises kernel_control_gated_bf16e)
        {
            const int64_t k = 64, m = 256, n = 4;
            std::vector<float> wff((size_t) (k * m)), wgf((size_t) (k * m));
            for (size_t i = 0; i < wff.size(); ++i) {
                wff[i] = 0.2f * std::sin(0.037f * (float) (i + 1));
                wgf[i] = 0.2f * std::cos(0.051f * (float) (i + 1));
            }
            std::vector<ggml_bf16_t> wfb(wff.size()), wgb(wgf.size());
            ggml_fp32_to_bf16_row(wff.data(), wfb.data(), (int64_t) wff.size());
            ggml_fp32_to_bf16_row(wgf.data(), wgb.data(), (int64_t) wgf.size());

            std::vector<float> gate_d((size_t) (k * n)), cur_d((size_t) (m * n)), msg_d((size_t) (m * n));
            for (size_t i = 0; i < gate_d.size(); ++i) { gate_d[i] = 0.4f * std::sin(0.11f * (float) (i + 1)); }
            for (size_t i = 0; i < cur_d.size();  ++i) { cur_d[i]  = 0.7f * std::cos(0.07f * (float) (i + 1)); }
            for (size_t i = 0; i < msg_d.size();  ++i) { msg_d[i]  = 0.6f * std::sin(0.13f * (float) (i + 1)); }

            auto eval_ctrl = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * wf   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, m);
                ggml_tensor * wg   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, m);
                ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  k, n);
                ggml_tensor * cur  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  m, n);
                ggml_tensor * msg  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  m, n);

                ggml_tensor * mf  = ggml_mul_mat(ctx, wf, gate);
                ggml_tensor * tf  = ggml_tanh(ctx, mf);
                ggml_tensor * pf  = ggml_mul(ctx, cur, tf);
                ggml_tensor * sub = ggml_sub(ctx, cur, pf);
                ggml_tensor * mg  = ggml_mul_mat(ctx, wg, gate);
                ggml_tensor * tg  = ggml_tanh(ctx, mg);
                ggml_tensor * pg  = ggml_mul(ctx, msg, tg);
                ggml_tensor * out = ggml_add(ctx, sub, pg);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(wf,   wfb.data(),    0, ggml_nbytes(wf));
                ggml_backend_tensor_set(wg,   wgb.data(),    0, ggml_nbytes(wg));
                ggml_backend_tensor_set(gate, gate_d.data(), 0, ggml_nbytes(gate));
                ggml_backend_tensor_set(cur,  cur_d.data(),  0, ggml_nbytes(cur));
                ggml_backend_tensor_set(msg,  msg_d.data(),  0, ggml_nbytes(msg));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            const auto g = eval_ctrl(gpu);
            const auto c = eval_ctrl(cpu);
            float max_cpu = 0.0f;
            float max_ref = 0.0f;
            for (int64_t col = 0; col < n; ++col) {
                for (int64_t row = 0; row < m; ++row) {
                    float df = 0.0f, dg = 0.0f;
                    for (int64_t kk = 0; kk < k; ++kk) {
                        const float gv = gate_d[(size_t) (col * k + kk)];
                        df += ggml_bf16_to_fp32(wfb[(size_t) (row * k + kk)]) * gv;
                        dg += ggml_bf16_to_fp32(wgb[(size_t) (row * k + kk)]) * gv;
                    }
                    const size_t idx = (size_t) (col * m + row);
                    const float ref = (cur_d[idx] - std::tanh(df) * cur_d[idx]) + std::tanh(dg) * msg_d[idx];
                    const float dr = std::fabs(g[idx] - ref);
                    const float dc = std::fabs(g[idx] - c[idx]);
                    if (std::isnan(dr) || dr > max_ref) { max_ref = dr; }
                    if (std::isnan(dc) || dc > max_cpu) { max_cpu = dc; }
                }
            }
            const bool ok = !std::isnan(max_ref) && max_ref <= 1e-5f && !std::isnan(max_cpu) && max_cpu <= 5e-3f;
            std::printf("Metal vs ref/CPU %-30s: ref=%.6g cpu=%.6g: %s\n", "CONTROL_GATED bf16e", max_ref, max_cpu, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // 4B2. MUL_MAT_MULTI with BF16 weights (exercises kernel_mul_mv_multi_bf16e_f32_w64)
        {
            const int64_t k = 512;
            const int64_t ms[4] = { 256, 128, 64, 32 };
            std::vector<std::vector<ggml_bf16_t>> wb(4);
            for (int j = 0; j < 4; ++j) {
                std::vector<float> wf((size_t) (k * ms[j]));
                for (size_t i = 0; i < wf.size(); ++i) {
                    wf[i] = 0.25f * std::sin(0.023f * (float) (i + 1 + j * 997));
                }
                wb[j].resize(wf.size());
                ggml_fp32_to_bf16_row(wf.data(), wb[j].data(), (int64_t) wf.size());
            }
            std::vector<float> xf((size_t) k);
            for (size_t i = 0; i < xf.size(); ++i) {
                xf[i] = 0.5f * std::cos(0.041f * (float) (i + 1));
            }

            auto eval_multi = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
                ggml_tensor * ws[4];
                ggml_tensor * ys[4];
                for (int j = 0; j < 4; ++j) {
                    ws[j] = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, ms[j]);
                    ys[j] = ggml_mul_mat(ctx, ws[j], x);
                }
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));
                for (int j = 0; j < 4; ++j) {
                    ggml_backend_tensor_set(ws[j], wb[j].data(), 0, ggml_nbytes(ws[j]));
                }

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                for (int j = 0; j < 4; ++j) {
                    ggml_build_forward_expand(gf, ys[j]);
                }
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> all;
                for (int j = 0; j < 4; ++j) {
                    std::vector<float> tmp((size_t) ms[j]);
                    ggml_backend_tensor_get(ys[j], tmp.data(), 0, ggml_nbytes(ys[j]));
                    all.insert(all.end(), tmp.begin(), tmp.end());
                }
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return all;
            };
            const auto g = eval_multi(gpu);
            const auto c = eval_multi(cpu);
            float max_cpu = 0.0f;
            float max_ref = 0.0f;
            size_t off = 0;
            for (int j = 0; j < 4; ++j) {
                for (int64_t r = 0; r < ms[j]; ++r) {
                    float ref = 0.0f;
                    for (int64_t kk = 0; kk < k; ++kk) {
                        ref += ggml_bf16_to_fp32(wb[j][(size_t) (r * k + kk)]) * xf[(size_t) kk];
                    }
                    const float dr = std::fabs(g[off] - ref);
                    const float dc = std::fabs(g[off] - c[off]);
                    if (std::isnan(dr) || dr > max_ref) { max_ref = dr; }
                    if (std::isnan(dc) || dc > max_cpu) { max_cpu = dc; }
                    ++off;
                }
            }
            const bool ok = !std::isnan(max_ref) && max_ref <= 1e-4f && !std::isnan(max_cpu) && max_cpu <= 5e-3f;
            std::printf("Metal vs ref/CPU %-30s: ref=%.6g cpu=%.6g: %s\n", "MUL_MAT_MULTI bf16e 4-proj", max_ref, max_cpu, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // 4C. NVFP4 2^-6 prefill MAX UE4M3 (0x7E = 448.0f) stress test + subnormal UE4M3 (0x01..0x07) + 0x7F (0.0f)
        //     Tests BOTH mul_mm (N=64) and mul_mm_id (N=64) AND VALU decode (N=1 dense, id, id_s with per-expert scale)
        {
            struct nvfp4_blk {
                uint8_t d[4];
                uint8_t qs[32];
            };
            static_assert(sizeof(nvfp4_blk) == 36, "unexpected nvfp4 block size");
            constexpr int64_t qk_nvfp4 = 64;

            const ggml_type_traits * nv_traits = ggml_get_type_traits(GGML_TYPE_NVFP4);

            auto fill_stress_nvfp4 = [](std::vector<nvfp4_blk> & blks) {
                for (size_t b = 0; b < blks.size(); ++b) {
                    if (b < 8) {
                        // row 0: all max UE4M3 (0x7E = 448.0) and all +6.0 E2M1 (0x77) to stress FP16 overflow
                        blks[b].d[0] = blks[b].d[1] = blks[b].d[2] = blks[b].d[3] = 0x7Eu;
                        std::memset(blks[b].qs, 0x77, sizeof(blks[b].qs));
                        continue;
                    }
                    if (b < 16) {
                        // row 1: isolated +/-0.5 E2M1 nibbles (0x1/0x9, fp16 subnormals in e2m1_pk2) + min UE4M3 (0x01)
                        blks[b].d[0] = 0x01u; blks[b].d[1] = 0x07u; blks[b].d[2] = 0x38u; blks[b].d[3] = 0x7Eu;
                        std::memset(blks[b].qs, (b & 1) ? 0x99 : 0x11, sizeof(blks[b].qs));
                        continue;
                    }
                    const uint8_t d0 = (b % 4 == 0) ? 0x7Eu : (b % 4 == 1) ? 0x01u : (b % 4 == 2) ? 0x7Fu : (uint8_t) (0x20 + (b % 64));
                    const uint8_t d1 = (b % 4 == 0) ? 0x7Eu : (uint8_t) (0x01 + (b % 7));
                    const uint8_t d2 = (b % 3 == 0) ? 0x7Eu : (uint8_t) (0x40 + (b % 48));
                    const uint8_t d3 = (b % 5 == 0) ? 0x7Fu : 0x7Eu;
                    blks[b].d[0] = d0;
                    blks[b].d[1] = d1;
                    blks[b].d[2] = d2;
                    blks[b].d[3] = d3;
                    for (int j = 0; j < 32; ++j) {
                        // cover all 16 E2M1 nibbles (including 0x1/0x9 = +/-0.5 and 0x7/0xF = +/-6.0)
                        const uint8_t lo = (uint8_t) ((b + j) & 0xFu);
                        const uint8_t hi = (uint8_t) ((b * 3 + j + 1) & 0xFu);
                        blks[b].qs[j] = (uint8_t) (lo | (hi << 4));
                    }
                }
            };

            // dense mul_mm (N=64) and VALU decode mul_mv (N=1)
            for (int64_t n : { int64_t(1), int64_t(64) }) {
                const int64_t k = 512, m = 128;
                const float sc1 = 0.005f;
                std::vector<nvfp4_blk> blks((size_t) ((k / qk_nvfp4) * m));
                fill_stress_nvfp4(blks);
                std::vector<float> xf((size_t) (k * n));
                for (int64_t col = 0; col < n; ++col) {
                    for (int64_t kk = 0; kk < k; ++kk) {
                        // col 0 is +2.0 (unscaled 86016 > 65504), col 1 is +40.0 (prescaled 26880 < 65504)
                        xf[(size_t) (col * k + kk)] = (col == 0) ? 2.0f : (col == 1) ? 40.0f
                            : (0.5f * std::sin(0.029f * (float) (col * k + kk + 1)) + 0.25f * std::cos(0.073f * (float) kk));
                    }
                }

                auto eval_nv = [&](ggml_backend_t backend) {
                    ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, k, m);
                    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   k, n);
                    ggml_tensor * s   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,   1);
                    ggml_tensor * out = ggml_mul_mat_ext(ctx, w, x, s, nullptr);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                    ggml_backend_tensor_set(w, blks.data(), 0, ggml_nbytes(w));
                    ggml_backend_tensor_set(x, xf.data(),   0, ggml_nbytes(x));
                    ggml_backend_tensor_set(s, &sc1,        0, ggml_nbytes(s));

                    ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                    ggml_build_forward_expand(gf, out);
                    ggml_backend_graph_compute(backend, gf);

                    std::vector<float> res((size_t) ggml_nelements(out));
                    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                    ggml_free(ctx_gf);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return res;
                };
                const auto g = eval_nv(gpu);
                const auto c = eval_nv(cpu);
                std::vector<float> wdq((size_t) (k * m));
                nv_traits->to_float(blks.data(), wdq.data(), k * m);
                double sse_ref = 0.0, ssq_ref = 0.0, sse_cpu = 0.0, ssq_cpu = 0.0;
                bool finite = true;
                for (int64_t col = 0; col < n && finite; ++col) {
                    for (int64_t r = 0; r < m; ++r) {
                        double ref = 0.0;
                        for (int64_t kk = 0; kk < k; ++kk) {
                            ref += (double) wdq[(size_t) (r * k + kk)] * (double) xf[(size_t) (col * k + kk)];
                        }
                        ref *= (double) sc1;
                        const size_t idx = (size_t) (col * m + r);
                        if (!std::isfinite(g[idx])) { finite = false; break; }
                        const double dr = (double) g[idx] - ref;
                        const double dc = (double) g[idx] - (double) c[idx];
                        sse_ref += dr * dr; ssq_ref += ref * ref;
                        sse_cpu += dc * dc; ssq_cpu += (double) c[idx] * (double) c[idx];
                    }
                }
                const double nmse_ref = ssq_ref > 0.0 ? sse_ref / ssq_ref : sse_ref;
                const double nmse_cpu = ssq_cpu > 0.0 ? sse_cpu / ssq_cpu : sse_cpu;
                const double tol_ref  = (n == 1) ? 1e-10 : 1e-5;
                const bool ok = finite && nmse_ref <= tol_ref && nmse_cpu <= 5e-4;
                char label[64];
                std::snprintf(label, sizeof(label), "NVFP4 max-UE4M3 %s N=%lld", n == 1 ? "VALU mv" : "s6 mm", (long long) n);
                std::printf("Metal vs ref/CPU %-30s: nmse_ref=%.3e nmse_cpu=%.3e: %s\n", label, nmse_ref, nmse_cpu, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;
            }

            // mul_mat_id: per-channel scale N=1 (mul_mv_id_nvfp4_f32_w64), per-expert scale N=1 (w64_s), and N=64 s6 prefill
            struct nv_id_case { int64_t n; bool per_channel; const char * label; };
            const nv_id_case nvic[] = {
                {  1, true,  "NVFP4 max-UE4M3 VALU mvid N=1"   },
                {  1, false, "NVFP4 max-UE4M3 VALU mvid_s N=1" },
                { 64, false, "NVFP4 max-UE4M3 s6 mmid N=64"    },
            };
            for (const auto & ic : nvic) {
                const int64_t k = 512, m = 128, e = 8, u = 4;
                std::vector<nvfp4_blk> blks((size_t) ((k / qk_nvfp4) * m * e));
                fill_stress_nvfp4(blks);
                std::vector<float> xf((size_t) (k * ic.n));
                for (int64_t t = 0; t < ic.n; ++t) {
                    for (int64_t kk = 0; kk < k; ++kk) {
                        xf[(size_t) (t * k + kk)] = (t == 0) ? 2.0f : (0.4f * std::cos(0.037f * (float) (t * k + kk + 1)));
                    }
                }
                std::vector<int32_t> idv((size_t) (u * ic.n));
                for (int64_t t = 0; t < ic.n; ++t) {
                    for (int64_t j = 0; j < u; ++j) {
                        idv[(size_t) (t * u + j)] = (int32_t) ((t + j * 2) % e);
                    }
                }
                std::vector<float> sc((size_t) (ic.per_channel ? m * e : e));
                for (size_t i = 0; i < sc.size(); ++i) {
                    sc[i] = 0.002f * (float) ((i % 13) + 1);
                }

                auto eval_nvid = [&](ggml_backend_t backend) {
                    ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                    ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, k, m, e);
                    ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,   k, 1, ic.n);
                    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,   u, ic.n);
                    ggml_tensor * s   = ic.per_channel ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, m, e)
                                                       : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, e);
                    ggml_tensor * out = ggml_mul_mat_id_ext(ctx, w, x, ids, s, nullptr);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                    ggml_backend_tensor_set(w,   blks.data(), 0, ggml_nbytes(w));
                    ggml_backend_tensor_set(x,   xf.data(),   0, ggml_nbytes(x));
                    ggml_backend_tensor_set(ids, idv.data(),  0, ggml_nbytes(ids));
                    ggml_backend_tensor_set(s,   sc.data(),   0, ggml_nbytes(s));

                    ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                    ggml_build_forward_expand(gf, out);
                    ggml_backend_graph_compute(backend, gf);

                    std::vector<float> res((size_t) ggml_nelements(out));
                    ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                    ggml_free(ctx_gf);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return res;
                };
                const auto g = eval_nvid(gpu);
                const auto c = eval_nvid(cpu);
                std::vector<float> wdq((size_t) (k * m * e));
                nv_traits->to_float(blks.data(), wdq.data(), k * m * e);
                double sse_ref = 0.0, ssq_ref = 0.0, sse_cpu = 0.0, ssq_cpu = 0.0;
                bool finite = true;
                for (int64_t t = 0; t < ic.n && finite; ++t) {
                    for (int64_t j = 0; j < u && finite; ++j) {
                        const int64_t ex = idv[(size_t) (t * u + j)];
                        for (int64_t r = 0; r < m; ++r) {
                            double ref = 0.0;
                            for (int64_t kk = 0; kk < k; ++kk) {
                                ref += (double) wdq[(size_t) ((ex * m + r) * k + kk)] * (double) xf[(size_t) (t * k + kk)];
                            }
                            ref *= (double) (ic.per_channel ? sc[(size_t) (ex * m + r)] : sc[(size_t) ex]);
                            const size_t idx = (size_t) ((t * u + j) * m + r);
                            if (!std::isfinite(g[idx])) { finite = false; break; }
                            const double dr = (double) g[idx] - ref;
                            const double dc = (double) g[idx] - (double) c[idx];
                            sse_ref += dr * dr; ssq_ref += ref * ref;
                            sse_cpu += dc * dc; ssq_cpu += (double) c[idx] * (double) c[idx];
                        }
                    }
                }
                const double nmse_ref = ssq_ref > 0.0 ? sse_ref / ssq_ref : sse_ref;
                const double nmse_cpu = ssq_cpu > 0.0 ? sse_cpu / ssq_cpu : sse_cpu;
                const double tol_ref  = (ic.n == 1) ? 1e-10 : 1e-5;
                const bool ok = finite && nmse_ref <= tol_ref && nmse_cpu <= 5e-4;
                std::printf("Metal vs ref/CPU %-30s: nmse_ref=%.3e nmse_cpu=%.3e: %s\n", ic.label, nmse_ref, nmse_cpu, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;
            }
        }
    }

    // 5. Workstream 3 & 5: FA-AMD in-wave RPS merge (dk=64/128/256/512, wg32, sparse ne01=4/8, all-masked)
    //    and fa_w64.metal pre-load sh_any[3] empty-tile skip (SWA + non-multiple ne01/ne11)
    {
        struct fa_case {
            int64_t dk;
            int64_t nq;
            int64_t nkv;
            int64_t nh;
            int64_t nh_kv;
            int32_t sparse_max; // >0 => sparse QSA mask
            bool    all_masked_last;
            bool    swa_gaps;   // masked tiles before/between/after valid windows
            const char * label;
        };
        const fa_case fcases[] = {
            {  64,   1,  512, 16, 4,   0, false, false, "FA-AMD RPS=8 dk64 nq=1"          },
            { 128,   1, 4096, 24, 8,   0, false, false, "FA-AMD RPS=8 dk128 wg32 nkv=4096"},
            { 256,   1, 2048, 16, 2,   0, false, false, "FA-AMD RPS=4 dk256 wg32 nkv=2048"},
            { 512,   1, 1024,  8, 2,   0, false, false, "FA-AMD RPS=2 dk512 wg32 nkv=1024"},
            { 128,   4,  512,  8, 4,   0, true,  false, "FA-AMD RPS=8 dk128 all-masked"   },
            { 256,   4, 2048, 16, 2, 128, false, false, "FA-AMD sparse dk256 nq=4"        },
            { 256,   8, 2048, 16, 2, 128, false, false, "FA-AMD sparse dk256 nq=8"        },
            { 256,   4, 2048, 16, 2, 128, true,  false, "FA-AMD sparse dk256 all-masked"  },
            { 128,   1, 4096, 24, 8, 128, true,  false, "FA-AMD sparse dk128 all-masked"  },
            { 128, 130,  500,  8, 4,   0, false, true,  "fa_w64 sh_any[3] SWA 130x500"    },
            { 128, 130,  500,  8, 4,   0, true,  true,  "fa_w64 sh_any[3] SWA all-masked" },
            { 256,  66,  500,  8, 4,   0, true,  true,  "fa_w64 sh_any[3] dk256 66x500"   },
        };
        for (const auto & fc : fcases) {
            std::vector<float> qd((size_t) (fc.dk * fc.nq * fc.nh));
            for (size_t i = 0; i < qd.size(); ++i) { qd[i] = 0.25f * std::sin(0.031f * (float) (i + 1)); }
            std::vector<float> kd_f((size_t) (fc.dk * fc.nkv * fc.nh_kv));
            std::vector<float> vd_f((size_t) (fc.dk * fc.nkv * fc.nh_kv));
            for (size_t i = 0; i < kd_f.size(); ++i) {
                kd_f[i] = 0.25f * std::cos(0.019f * (float) (i + 1));
                vd_f[i] = 0.25f * std::sin(0.023f * (float) (i + 7));
            }
            std::vector<ggml_fp16_t> kd(kd_f.size()), vd(vd_f.size());
            ggml_fp32_to_fp16_row(kd_f.data(), kd.data(), (int64_t) kd_f.size());
            ggml_fp32_to_fp16_row(vd_f.data(), vd.data(), (int64_t) vd_f.size());

            const int64_t mask_nkv = fc.nkv;
            const int64_t mask_nq  = GGML_PAD(fc.nq, 16);
            std::vector<ggml_fp16_t> md((size_t) (mask_nkv * mask_nq), ggml_fp32_to_fp16(-INFINITY));
            for (int64_t q = 0; q < fc.nq; ++q) {
                if (fc.all_masked_last && q == fc.nq - 1) {
                    continue;
                }
                if (fc.sparse_max > 0) {
                    const int32_t stride = std::max<int32_t>(1, (int32_t) (fc.nkv / fc.sparse_max));
                    for (int32_t s = 0; s < fc.sparse_max; ++s) {
                        const int64_t kv = (s * stride + q * 3) % fc.nkv;
                        md[(size_t) (q * mask_nkv + kv)] = ggml_fp32_to_fp16(0.0f);
                    }
                } else if (fc.swa_gaps) {
                    // leave tiles 0 (0..63), 2 (128..191), and tail (384..499) fully masked to hit all 3 sh_any ring slots
                    for (int64_t kv = 64; kv < 128; ++kv) {
                        md[(size_t) (q * mask_nkv + kv)] = ggml_fp32_to_fp16(0.0f);
                    }
                    for (int64_t kv = 256; kv < 320; ++kv) {
                        if (kv - 256 <= q) {
                            md[(size_t) (q * mask_nkv + kv)] = ggml_fp32_to_fp16(0.0f);
                        }
                    }
                } else {
                    for (int64_t kv = 0; kv < fc.nkv; ++kv) {
                        md[(size_t) (q * mask_nkv + kv)] = ggml_fp32_to_fp16(0.0f);
                    }
                }
            }

            auto eval_fa = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, fc.dk, fc.nq,  fc.nh);
                ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, fc.dk, fc.nkv, fc.nh_kv);
                ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, fc.dk, fc.nkv, fc.nh_kv);
                ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, mask_nkv, mask_nq);
                ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt((float) fc.dk), 0.0f, 0.0f);
                if (fc.sparse_max > 0) {
                    ggml_flash_attn_ext_set_n_kv_max(out, fc.sparse_max);
                }
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(q, qd.data(), 0, ggml_nbytes(q));
                ggml_backend_tensor_set(k, kd.data(), 0, ggml_nbytes(k));
                ggml_backend_tensor_set(v, vd.data(), 0, ggml_nbytes(v));
                ggml_backend_tensor_set(m, md.data(), 0, ggml_nbytes(m));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            const auto g = eval_fa(gpu);
            const auto c = eval_fa(cpu);
            float max_diff = 0.0f;
            bool finite = true;
            for (size_t i = 0; i < g.size(); ++i) {
                if (!std::isfinite(g[i])) { finite = false; break; }
                max_diff = std::max(max_diff, std::fabs(g[i] - c[i]));
            }
            const bool ok = finite && max_diff <= 2e-3f;
            std::printf("Metal vs CPU %-34s: max_diff=%.6g (tol=0.002): %s\n", fc.label, max_diff, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // Edge case: fa_w64 non-multiple nkv=500 with real score < -65504 (catches -MAXHALF tail padding bug)
        {
            const int64_t dk = 128, nq = 64, nkv = 500, nh = 4, nh_kv = 2;
            const int64_t mask_nq = GGML_PAD(nq, 16);
            std::vector<float> qd((size_t) (dk * nq * nh), -32.0f);
            std::vector<float> kd_f((size_t) (dk * nkv * nh_kv), 16.0f);
            std::vector<float> vd_f((size_t) (dk * nkv * nh_kv), 1.0f);
            std::vector<ggml_fp16_t> kd(kd_f.size()), vd(vd_f.size());
            ggml_fp32_to_fp16_row(kd_f.data(), kd.data(), (int64_t) kd_f.size());
            ggml_fp32_to_fp16_row(vd_f.data(), vd.data(), (int64_t) vd_f.size());

            std::vector<ggml_fp16_t> md((size_t) (nkv * mask_nq), ggml_fp32_to_fp16(-INFINITY));
            // only kv=0 is unmasked with a valid large negative finite bias (-60000h) so Q.K*scale + mask = -65792 < -65504
            for (int64_t q = 0; q < nq; ++q) {
                md[(size_t) (q * nkv + 0)] = ggml_fp32_to_fp16(-60000.0f);
            }

            auto eval_tail = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dk, nq,  nh);
                ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dk, nkv, nh_kv);
                ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dk, nkv, nh_kv);
                ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv, mask_nq);
                ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt((float) dk), 0.0f, 0.0f);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(q, qd.data(), 0, ggml_nbytes(q));
                ggml_backend_tensor_set(k, kd.data(), 0, ggml_nbytes(k));
                ggml_backend_tensor_set(v, vd.data(), 0, ggml_nbytes(v));
                ggml_backend_tensor_set(m, md.data(), 0, ggml_nbytes(m));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };
            const auto g = eval_tail(gpu);
            const auto c = eval_tail(cpu);
            float max_diff = 0.0f;
            bool finite = true;
            for (size_t i = 0; i < g.size(); ++i) {
                if (!std::isfinite(g[i])) { finite = false; break; }
                max_diff = std::max(max_diff, std::fabs(g[i] - c[i]));
            }
            const bool ok = finite && max_diff <= 2e-3f;
            std::printf("Metal vs CPU %-34s: max_diff=%.6g (got[0]=%.4g cpu[0]=%.4g): %s\n",
                        "fa_w64 tail-pad -65504 vs -inf", max_diff, g[0], c[0], ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failures;
}

int main() {
    const bool fa_amd_env_before = std::getenv("TOSH_FA_AMD") != nullptr;
    const std::vector<device_case> devices = {
        { "native simdgroup matrices",       true,  true },
        { "probed or no simdgroup matrices", false, true },
    };
    int failures = run_pack_cases(devices) + (check_chained_pack_reader() ? 0 : 1) + run_row_independent_pack_cases() +
        (check_encoder_skips_weight_residual() ? 0 : 1) +
        (check_ssm_conv_res_broadcast_guard() ? 0 : 1) +
        (check_convolve_dec_guards() ? 0 : 1) +
        (check_pad_mm_sub_guards() ? 0 : 1) +
        (check_cont_mm_short_guards() ? 0 : 1) +
        (check_mul_mat_multi_guards() ? 0 : 1) +
        (check_convolve_silu_dec_guards() ? 0 : 1) +
        (check_convolve_dyn_dec_guards() ? 0 : 1) +
        (check_attn_res_mix_guards() ? 0 : 1) +
        (check_situ_guards() ? 0 : 1) +
        (check_unary_mul_guards() ? 0 : 1) +
        (check_sig_scale_hc_post_guards() ? 0 : 1) +
        (check_norm_mul_gated_guards() ? 0 : 1) +
        run_phase2_numerical_cases() +
        run_tier2a_numerical_cases();
    const bool fa_amd_env_ok = (std::getenv("TOSH_FA_AMD") != nullptr) == fa_amd_env_before;
    std::printf("TOSH_FA_AMD env untouched after Metal init: %s\n", fa_amd_env_ok ? "OK" : "FAIL");
    failures += fa_amd_env_ok ? 0 : 1;

    return failures == 0 ? 0 : 1;
}
