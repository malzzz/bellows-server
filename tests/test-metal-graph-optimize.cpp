// checks the MUL_MAT+ADD packs of the Metal graph reorder (devices, pack readers, src1 rows), and that the encoder fuses
// no MUL_MAT+ADD the reorder leaves unpacked
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-context.h"
#include "ggml-metal-device.h"
#include "ggml-metal-fusion.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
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
    const auto ok1   = run(1, 1, true,  true);
    const auto ok4   = run(1, 4, true,  false);
    const auto ok2   = run(2, 1, true,  true);
    const auto bad_u = run(1, 1, false, true);
    const auto bad_t = run(17, 1, true, true);
    const bool ok = ok1.first == 4 && ok1.second > 0 &&
                    ok4.first == 4 && ok4.second > 0 &&
                    ok2.first == 4 && ok2.second > 0 &&
                    bad_u.first == 0 && bad_t.first == 0;
    std::printf("CONVOLVE_SILU_DEC s1=%d s4=%d ntok2=%d sigmoid=%d ntok17=%d (expected 4,4,4,0,0): %s\n",
        ok1.first, ok4.first, ok2.first, bad_u.first, bad_t.first, ok ? "OK" : "FAIL");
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
    const auto ok1   = run(1, 1, false);
    const auto ok4   = run(1, 4, false);
    const auto ok_t4 = run(4, 1, false);
    const auto ok_t8 = run(8, 1, false);
    const auto bad_t = run(9, 1, false);
    const auto bad_l = run(1, 1, true);
    const bool ok = ok1.first == 17 && ok1.second > 0 &&
                    ok4.first == 17 && ok4.second > 0 &&
                    ok_t4.first == 17 && ok_t4.second > 0 &&
                    ok_t8.first == 17 && ok_t8.second > 0 &&
                    bad_t.first == 0 && bad_l.first == 0;
    std::printf("CONVOLVE_DYN_DEC s1=%d s4=%d t4=%d t8=%d t9=%d badlag=%d (expected 17,17,17,17,0,0): %s\n",
        ok1.first, ok4.first, ok_t4.first, ok_t8.first, bad_t.first, bad_l.first, ok ? "OK" : "FAIL");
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

    // unwritten-intermediate reuse guards (#34108 + NORM_MUL_GATED/NORM_MUL_SWIGLU):
    auto check_reuse_rejected = [](int mode) {
        ggml_context * ctx = graph_ctx(128);
        ggml_tensor * x   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 4, 2, 1);
        ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_tensor * rn  = ggml_rms_norm(ctx, x, norm_eps);
        ggml_tensor * out = nullptr;
        if (mode == 0) {
            // NORM_MUL: mul(rn, rn)
            out = ggml_mul(ctx, rn, rn);
        } else if (mode == 1) {
            // NORM_MUL_ADD: add(mul(rn, w), rn)
            ggml_tensor * mw = ggml_mul(ctx, rn, w);
            out = ggml_add(ctx, mw, rn);
        } else if (mode == 2) {
            // NORM_MUL_SWIGLU: swiglu_split(z=rn, mw)
            ggml_tensor * mw = ggml_mul(ctx, rn, w);
            out = ggml_swiglu_split(ctx, rn, mw);
        } else if (mode == 3) {
            // NORM_MUL_GATED: ug=silu(rn), out=mul(mw, ug)
            ggml_tensor * mw = ggml_mul(ctx, rn, w);
            ggml_tensor * ug = ggml_silu(ctx, rn);
            out = ggml_mul(ctx, mw, ug);
        } else {
            // NORM_MUL_GATED: ug=silu(mw), out=mul(mw, ug)
            ggml_tensor * mw = ggml_mul(ctx, rn, w);
            ggml_tensor * ug = ggml_silu(ctx, mw);
            out = ggml_mul(ctx, mw, ug);
        }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, rn, &len);
        const bool rejected = (mode == 4)
            ? (f == nullptr || (ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_NORM_MUL && len == 2))
            : (f == nullptr);
        ggml_free(ctx);
        return rejected;
    };
    const bool rej0 = check_reuse_rejected(0);
    const bool rej1 = check_reuse_rejected(1);
    const bool rej2 = check_reuse_rejected(2);
    const bool rej3 = check_reuse_rejected(3);
    const bool rej4 = check_reuse_rejected(4);

    const bool ok = sil.first == 4 && sil.second > 0 &&
                    sig.first == 4 && sig.second > 0 &&
                    tnh.first == 0 && bcz.first == 0 &&
                    rej0 && rej1 && rej2 && rej3 && rej4;
    std::printf("NORM_MUL_GATED silu=%d sig=%d tanh=%d bcast_z=%d reuse_rej=%d/%d/%d/%d/%d (expected 4,4,0,0,1/1/1/1/1): %s\n",
        sil.first, sig.first, tnh.first, bcz.first, (int) rej0, (int) rej1, (int) rej2, (int) rej3, (int) rej4, ok ? "OK" : "FAIL");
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

    // NORM_MUL_GATED (1-sg path: head_dim=128, 3D sigmoid matching KDA output gate)
    failures += run_metal_vs_cpu("NORM_MUL_GATED 1sg d=128 sig 3d", gpu, cpu, GGML_METAL_FUSION_NORM_MUL_GATED, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            ggml_tensor * x0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128 * 16, 82);
            ggml_tensor * w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
            ggml_tensor * z0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128 * 16, 82);
            inputs = { x0, w, z0 };
            ggml_tensor * x  = ggml_reshape_3d(ctx, x0, 128, 16, 82);
            ggml_tensor * z  = ggml_reshape_3d(ctx, z0, 128, 16, 82);
            ggml_tensor * rn = ggml_rms_norm(ctx, x, norm_eps);
            ggml_tensor * mw = ggml_mul(ctx, rn, w);
            ggml_tensor * ug = ggml_sigmoid(ctx, z);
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
            int64_t dv;
            int64_t nq;
            int64_t nkv;
            int64_t nh;
            int64_t nh_kv;
            int32_t sparse_max; // >0 => sparse QSA mask
            bool    all_masked_last;
            bool    swa_gaps;   // masked tiles before/between/after valid windows
            bool    sinks;
            const char * label;
        };
        const fa_case fcases[] = {
            {  64,  64,   1,  512, 16, 4,   0, false, false, false, "FA-AMD RPS=8 dk64 nq=1"               },
            { 128, 128,   1, 4096, 24, 8,   0, false, false, false, "FA-AMD RPS=8 dk128 wg32 nkv=4096"     },
            { 256, 256,   1, 2048, 16, 2,   0, false, false, false, "FA-AMD RPS=4 dk256 wg32 nkv=2048"     },
            { 512, 512,   1, 1024,  8, 2,   0, false, false, false, "FA-AMD RPS=2 dk512 wg32 nkv=1024"     },
            { 128, 128,   4,  512,  8, 4,   0, true,  false, false, "FA-AMD RPS=8 dk128 all-masked"        },
            { 256, 256,   4, 2048, 16, 2, 128, false, false, false, "FA-AMD sparse dk256 nq=4"             },
            { 256, 256,   8, 2048, 16, 2, 128, false, false, false, "FA-AMD sparse dk256 nq=8"             },
            { 256, 256,   4, 2048, 16, 2, 128, true,  false, false, "FA-AMD sparse dk256 all-masked"       },
            { 128, 128,   1, 4096, 24, 8, 128, true,  false, false, "FA-AMD sparse dk128 all-masked"       },
            { 128, 128, 130,  500,  8, 4,   0, false, true,  false, "fa_w64 sh_any[3] SWA 130x500"         },
            { 128, 128, 130,  500,  8, 4,   0, true,  true,  false, "fa_w64 sh_any[3] SWA all-masked"      },
            { 256, 256,  66,  500,  8, 4,   0, true,  true,  false, "fa_w64 sh_any[3] dk256 66x500"        },
            { 192, 128,   1,  384, 16, 2,   0, false, false, true,  "FA-AMD dk192/128 vec nq=1 kv=384"     },
            { 192, 128,   1, 4096, 16, 1,   0, false, false, true,  "FA-AMD dk192/128 gqa nq=1 kv=4096"    },
            { 192, 128,   1, 4096, 16, 1,   0, true,  false, true,  "FA-AMD dk192/128 gqa all-masked+sink" },
            { 192, 128,   4, 2048, 16, 1, 128, true,  false, true,  "FA-AMD dk192/128 sparse all-masked"   },
            { 192, 128, 130,  500, 16, 2,   0, true,  true,  true,  "fa_w64 dk192/128 SWA all-masked+sink" },
        };
        for (const auto & fc : fcases) {
            std::vector<float> qd((size_t) (fc.dk * fc.nq * fc.nh));
            for (size_t i = 0; i < qd.size(); ++i) { qd[i] = 0.25f * std::sin(0.031f * (float) (i + 1)); }
            std::vector<float> kd_f((size_t) (fc.dk * fc.nkv * fc.nh_kv));
            std::vector<float> vd_f((size_t) (fc.dv * fc.nkv * fc.nh_kv));
            for (size_t i = 0; i < kd_f.size(); ++i) {
                kd_f[i] = 0.25f * std::cos(0.019f * (float) (i + 1));
            }
            for (size_t i = 0; i < vd_f.size(); ++i) {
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

            std::vector<float> sd((size_t) fc.nh);
            for (size_t i = 0; i < sd.size(); ++i) {
                sd[i] = -2.0f + 0.35f * (float) i;
            }

            auto eval_fa = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, fc.dk, fc.nq,  fc.nh);
                ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, fc.dk, fc.nkv, fc.nh_kv);
                ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, fc.dv, fc.nkv, fc.nh_kv);
                ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, mask_nkv, mask_nq);
                ggml_tensor * s = fc.sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, fc.nh) : nullptr;
                ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt((float) fc.dk), 0.0f, 0.0f);
                if (s) {
                    ggml_flash_attn_ext_set_sinks(out, s);
                }
                if (fc.sparse_max > 0) {
                    ggml_flash_attn_ext_set_n_kv_max(out, fc.sparse_max);
                }
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(q, qd.data(), 0, ggml_nbytes(q));
                ggml_backend_tensor_set(k, kd.data(), 0, ggml_nbytes(k));
                ggml_backend_tensor_set(v, vd.data(), 0, ggml_nbytes(v));
                ggml_backend_tensor_set(m, md.data(), 0, ggml_nbytes(m));
                if (s) {
                    ggml_backend_tensor_set(s, sd.data(), 0, ggml_nbytes(s));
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

        // Edge case: dk192/128 large outlier Q/K/V channels whose Q.K and P.V partials exceed half max (65504)
        // while exact f32 dot products cancel to moderate logits; also tests masked +inf + (-inf) guard.
        for (int mode = 0; mode < 3; ++mode) {
            // mode 0: pf_amd_w64 (nq=64, nkv=256); mode 1: pf_amd fallback (nq=64, nkv=256); mode 2: fa_dec_w64 (nq=1, nkv=4096)
            const int64_t dk = 192, dv = 128;
            const int64_t nq = (mode == 2) ? 1 : 64;
            const int64_t nkv = (mode == 2) ? 4096 : 256;
            const int64_t nh = 16, nh_kv = (mode == 2) ? 1 : 2;
            const int64_t mask_nq = GGML_PAD(nq, 16);
            const char * label = mode == 0 ? "dk192/128 half2-ovf pf_amd_w64"
                               : mode == 1 ? "dk192/128 half2-ovf pf_amd"
                                           : "dk192/128 half2-ovf fa_dec_w64";

            // Channels 0..31 carry large +/-600 Q and +/-2500 K (|Q*scale*K| ~ 108253 > 65504) that cancel in f32.
            // Masked keys carry uncancelled +600/+2500 so naive sc += -inf would produce (+inf)+(-inf)=NaN.
            std::vector<float> qd((size_t) (dk * nq * nh), 0.0f);
            for (int64_t h = 0; h < nh; ++h) {
                for (int64_t q = 0; q < nq; ++q) {
                    float * row = qd.data() + (size_t) ((h * nq + q) * dk);
                    for (int64_t d = 0; d < 32; ++d) {
                        row[d] = (d & 1) ? -600.0f : 600.0f;
                    }
                    for (int64_t d = 32; d < dk; ++d) {
                        row[d] = 0.25f * std::sin(0.031f * (float) (d + q + h + 1));
                    }
                }
            }
            std::vector<float> kd_f((size_t) (dk * nkv * nh_kv), 0.0f);
            std::vector<float> vd_f((size_t) (dv * nkv * nh_kv), 0.0f);
            for (int64_t h = 0; h < nh_kv; ++h) {
                for (int64_t kv = 0; kv < nkv; ++kv) {
                    float * krow = kd_f.data() + (size_t) ((h * nkv + kv) * dk);
                    const bool masked_col = (kv >= 64 && kv < 128);
                    for (int64_t d = 0; d < 32; ++d) {
                        krow[d] = masked_col ? ((d & 1) ? -2500.0f : 2500.0f) : 2500.0f;
                    }
                    for (int64_t d = 32; d < dk; ++d) {
                        krow[d] = 0.25f * std::cos(0.019f * (float) (d + kv + h + 1));
                    }
                    float * vrow = vd_f.data() + (size_t) ((h * nkv + kv) * dv);
                    for (int64_t d = 0; d < dv; ++d) {
                        // V = 2500 on 64 near-equal-weight keys -> unnormalized P.V sum ~ 160000 > 65504
                        vrow[d] = (d == 0) ? 2500.0f : (0.5f * std::sin(0.023f * (float) (d + kv + h + 7)));
                    }
                }
            }
            std::vector<ggml_fp16_t> kd(kd_f.size()), vd(vd_f.size());
            ggml_fp32_to_fp16_row(kd_f.data(), kd.data(), (int64_t) kd_f.size());
            ggml_fp32_to_fp16_row(vd_f.data(), vd.data(), (int64_t) vd_f.size());

            std::vector<ggml_fp16_t> md((size_t) (nkv * mask_nq), ggml_fp32_to_fp16(-INFINITY));
            for (int64_t q = 0; q < nq; ++q) {
                for (int64_t kv = 0; kv < nkv; ++kv) {
                    if (kv < 64 || kv >= 128) {
                        md[(size_t) (q * nkv + kv)] = ggml_fp32_to_fp16(0.0f);
                    }
                }
            }

            std::vector<float> sd((size_t) nh);
            for (int64_t i = 0; i < nh; ++i) { sd[(size_t) i] = -1.5f + 0.2f * (float) i; }

            auto eval_ovf = [&](ggml_backend_t backend) {
                ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dk, nq,  nh);
                ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dk, nkv, nh_kv);
                ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dv, nkv, nh_kv);
                ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nkv, mask_nq);
                ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nh);
                ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt((float) dk), 0.0f, 0.0f);
                ggml_flash_attn_ext_set_sinks(out, s);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(q, qd.data(), 0, ggml_nbytes(q));
                ggml_backend_tensor_set(k, kd.data(), 0, ggml_nbytes(k));
                ggml_backend_tensor_set(v, vd.data(), 0, ggml_nbytes(v));
                ggml_backend_tensor_set(m, md.data(), 0, ggml_nbytes(m));
                ggml_backend_tensor_set(s, sd.data(), 0, ggml_nbytes(s));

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

            if (mode == 1) { setenv("TOSH_FA_PF_W64_DISABLE", "1", 1); }
            const auto g = eval_ovf(gpu);
            if (mode == 1) { unsetenv("TOSH_FA_PF_W64_DISABLE"); }
            const auto c = eval_ovf(cpu);
            float max_rel = 0.0f;
            bool finite = true;
            for (size_t i = 0; i < g.size(); ++i) {
                if (!std::isfinite(g[i])) { finite = false; break; }
                const float denom = std::max(1.0f, std::fabs(c[i]));
                max_rel = std::max(max_rel, std::fabs(g[i] - c[i]) / denom);
            }
            const bool ok = finite && max_rel <= 2e-2f;
            std::printf("Metal vs CPU %-34s: max_rel=%.6g (got[0]=%.4g cpu[0]=%.4g): %s\n",
                        label, max_rel, g[0], c[0], ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failures;
}

static bool check_tier2b_fusion_guards() {
    int ok_all = 1;

    // 1. 4-op SIG_SCALE_HC_POST (SCALE + SIGMOID + SCALE + DSV4_HC_POST) + non-zero bias rejection
    {
        auto run = [](bool bad_bias) {
            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
            ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 4, 4);
            ggml_tensor * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 260, 4);
            ggml_tensor * inj = ggml_view_2d(ctx, raw, 4, 4, raw->nb[1], 256 * sizeof(float));
            ggml_tensor * pre = bad_bias ? ggml_scale_bias(ctx, inj, 0.25f, 0.5f) : ggml_scale(ctx, inj, 0.25f);
            ggml_tensor * sig = ggml_sigmoid(ctx, pre);
            ggml_tensor * sc  = ggml_scale(ctx, sig, 2.0f);
            ggml_tensor * hc  = ggml_dsv4_hc_post(ctx, x, res, sc, nullptr);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, hc);
            int len = 1;
            const ggml_metal_fusion * f = structural_fusion_at(gf, pre, &len);
            const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_SIG_SCALE_HC_POST;
            const int deps = count_alloc_deps(gf, hc);
            ggml_free(ctx);
            return std::pair<int, int>{ matched ? len : 0, deps };
        };
        const auto good = run(false);
        const auto bad  = run(true);
        const bool ok = good.first == 4 && good.second > 0 && bad.first == 0;
        std::printf("SIG_SCALE_HC_POST 4-op good=%d (deps=%d) bad_bias=%d (expected 4,0): %s\n",
            good.first, good.second, bad.first, ok ? "OK" : "FAIL");
        ok_all &= ok;
    }

    // 2. Strided 2D SCALE_UNARY (SCALE + SILU)
    {
        ggml_context * ctx = graph_ctx(64);
        ggml_tensor * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 260, 8);
        ggml_tensor * lo  = ggml_view_2d(ctx, raw, 256, 8, raw->nb[1], 0);
        ggml_tensor * sc  = ggml_scale(ctx, lo, 0.25f);
        ggml_tensor * act = ggml_silu(ctx, sc);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, act);
        int len = 1;
        const ggml_metal_fusion * f = structural_fusion_at(gf, sc, &len);
        const bool ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_SCALE_UNARY && len == 2;
        std::printf("SCALE_UNARY strided 2D len=%d (expected 2): %s\n", ok ? len : 0, ok ? "OK" : "FAIL");
        ggml_free(ctx);
        ok_all &= ok;
    }

    // 3. CONCAT_RMS_MM guards (T=1, T=8 accept; T=9, wrong dim, Q8_0 unaligned d reject)
    {
        auto run = [](int64_t d, int64_t T, int dim, ggml_type wt) {
            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 1, T);
            ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 1, T);
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, wt, 2 * d, 32);
            ggml_tensor * cat = ggml_concat(ctx, a, b, dim);
            ggml_tensor * rms = ggml_rms_norm(ctx, cat, norm_eps);
            ggml_tensor * rsh = ggml_reshape_2d(ctx, rms, 2 * d, T);
            ggml_tensor * mm  = ggml_mul_mat(ctx, w, rsh);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mm);
            int len = 1;
            const ggml_metal_fusion * f = structural_fusion_at(gf, cat, &len);
            const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_CONCAT_RMS_MM;
            ggml_free(ctx);
            return matched ? len : 0;
        };
        const int g1   = run(128, 1, 1, GGML_TYPE_F32);
        const int g8   = run(128, 8, 1, GGML_TYPE_Q8_0);
        const int b9   = run(128, 9, 1, GGML_TYPE_F32);
        const int bdim = run(128, 1, 0, GGML_TYPE_F32);
        const bool ok = g1 == 3 && g8 == 3 && b9 == 0 && bdim == 0;
        std::printf("CONCAT_RMS_MM t1=%d t8_q8=%d t9=%d dim0=%d (expected 3,3,0,0): %s\n",
            g1, g8, b9, bdim, ok ? "OK" : "FAIL");
        ok_all &= ok;

        // huge projection (e.g. vocab) must not fuse into per-row CONCAT_RMS_MM
        {
            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 1, 1);
            ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 1, 1);
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 2048);
            ggml_tensor * cat = ggml_concat(ctx, a, b, 1);
            ggml_tensor * rms = ggml_rms_norm(ctx, cat, norm_eps);
            ggml_tensor * rsh = ggml_reshape_2d(ctx, rms, 256, 1);
            ggml_tensor * mm  = ggml_mul_mat(ctx, w, rsh);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mm);
            int len = 1;
            const ggml_metal_fusion * f = structural_fusion_at(gf, cat, &len);
            const bool rejected = f == nullptr || ggml_metal_fusion_get_id(f) != GGML_METAL_FUSION_CONCAT_RMS_MM;
            std::printf("CONCAT_RMS_MM huge_m=2048 rejected=%d (expected 1): %s\n", rejected, rejected ? "OK" : "FAIL");
            ggml_free(ctx);
            ok_all &= rejected;
        }

        // multi-hop view_src (reshape(view(base))) must extend alloc dep all the way to base
        {
            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * x0   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 4);
            ggml_tensor * base = ggml_scale(ctx, x0, 1.0f);
            ggml_tensor * v1   = ggml_view_2d(ctx, base, 128, 1, base->nb[1], base->nb[1]);
            ggml_tensor * v2   = ggml_reshape_3d(ctx, v1, 128, 1, 1);
            ggml_tensor * a    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 1, 1);
            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 32);
            ggml_tensor * cat  = ggml_concat(ctx, a, v2, 1);
            ggml_tensor * rms  = ggml_rms_norm(ctx, cat, norm_eps);
            ggml_tensor * rsh  = ggml_reshape_2d(ctx, rms, 256, 1);
            ggml_tensor * mm   = ggml_mul_mat(ctx, w, rsh);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mm);
            struct dep_rec { ggml_tensor * target; ggml_tensor * until; bool found; };
            dep_rec rec = { base, mm, false };
            ggml_metal_fusion_add_alloc_deps(&rec, [](void * ud, ggml_tensor * t, ggml_tensor * u) {
                auto * r = (dep_rec *) ud;
                if (t == r->target && u == r->until) {
                    r->found = true;
                }
            }, gf);
            std::printf("alloc_deps 2-hop view_src reaches base=%d (expected 1): %s\n", rec.found, rec.found ? "OK" : "FAIL");
            ggml_free(ctx);
            ok_all &= rec.found;
        }
    }

    // 4. REL_POS_MASK guards (F16 accept, F32 reject)
    {
        auto run = [](ggml_type cast_type) {
            ggml_context * ctx = graph_ctx(64);
            const int64_t nh = 8, n_kv = 32, T = 4;
            ggml_tensor * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_kv + 4, nh, T);
            ggml_tensor * idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, T);
            ggml_tensor * mask = ggml_new_tensor_4d(ctx, cast_type, n_kv, T, 1, 1);
            ggml_tensor * bt   = ggml_cont(ctx, ggml_permute(ctx, bias, 1, 0, 2, 3));
            ggml_tensor * gr   = ggml_get_rows(ctx, bt, idxs);
            ggml_tensor * rs   = ggml_reshape_4d(ctx, gr, nh, n_kv, T, 1);
            ggml_tensor * pm   = ggml_permute(ctx, rs, 2, 0, 1, 3);
            ggml_tensor * cp   = ggml_cast(ctx, pm, cast_type);
            ggml_tensor * out  = ggml_add(ctx, cp, mask);
            ggml_cgraph * gf   = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            int len = 1;
            const ggml_metal_fusion * f = structural_fusion_at(gf, bt, &len);
            const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_REL_POS_MASK;
            ggml_free(ctx);
            return matched ? len : 0;
        };
        const int g16 = run(GGML_TYPE_F16);
        const int b32 = run(GGML_TYPE_F32);
        const bool ok = g16 == 4 && b32 == 0;
        std::printf("REL_POS_MASK f16=%d f32=%d (expected 4,0): %s\n", g16, b32, ok ? "OK" : "FAIL");
        ok_all &= ok;
    }

    return ok_all != 0;
}

static int run_tier2b_numerical_cases() {
    ggml_backend_dev_t metal_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t cpu_dev   = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!metal_dev || !cpu_dev) {
        std::printf("Tier 2B numerical cases: missing GPU or CPU device, skipping\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(metal_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev,   nullptr);
    if (!gpu || !cpu) {
        if (gpu) { ggml_backend_free(gpu); }
        if (cpu) { ggml_backend_free(cpu); }
        return 1;
    }

    int failures = 0;

    // 1. 4-op SIG_SCALE_HC_POST (decode nt=1 and strided batched nt=16 matching Qwen4 lo_inject layout)
    for (int64_t nt : { (int64_t) 1, (int64_t) 16 }) {
        char label[64];
        std::snprintf(label, sizeof(label), "SIG_SCALE_HC_POST 4-op nt=%lld", (long long) nt);
        failures += run_metal_vs_cpu(label, gpu, cpu, GGML_METAL_FUSION_SIG_SCALE_HC_POST, 1e-5f,
            [nt](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
                GGML_UNUSED(pre);
                ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, nt);
                ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 4, nt);
                ggml_tensor * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 260, nt);
                inputs = { x, res, raw };
                ggml_tensor * inj = ggml_view_2d(ctx, raw, 4, nt, raw->nb[1], 256 * sizeof(float));
                ggml_tensor * pre_sc = ggml_scale(ctx, inj, 0.25f);
                ggml_tensor * sig    = ggml_sigmoid(ctx, pre_sc);
                ggml_tensor * sc     = ggml_scale(ctx, sig, 2.0f);
                ggml_tensor * hc     = ggml_dsv4_hc_post(ctx, x, res, sc, nullptr);
                outputs = { hc };
                fstart = pre_sc;
            }) ? 0 : 1;
    }

    // 2. Strided 2D SCALE_UNARY (aligned c4 stride=260*4 and unaligned scalar stride=10*4)
    {
        struct su_case { int64_t d; int64_t stride_elems; int64_t nt; const char * label; };
        const su_case cases[] = {
            { 256, 260, 16, "SCALE_UNARY strided c4"     },
            {   8,  10, 12, "SCALE_UNARY strided unalign" },
        };
        for (const auto & sc_case : cases) {
            failures += run_metal_vs_cpu(sc_case.label, gpu, cpu, GGML_METAL_FUSION_SCALE_UNARY, 1e-5f,
                [sc_case](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
                    GGML_UNUSED(pre);
                    ggml_tensor * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sc_case.stride_elems, sc_case.nt);
                    inputs = { raw };
                    ggml_tensor * lo  = ggml_view_2d(ctx, raw, sc_case.d, sc_case.nt, raw->nb[1], 0);
                    ggml_tensor * sc  = ggml_scale(ctx, lo, 0.25f);
                    ggml_tensor * act = ggml_silu(ctx, sc);
                    outputs = { act };
                    fstart = sc;
                }) ? 0 : 1;
        }
    }

    // 3. CONCAT_RMS_MM across F32, F16, BF16, Q8_0 (nsg=4 d=2048 and nsg=1 d=64; T=1 and T=8)
    // Compare fused Metal against exact dequantized FP64 reference (CPU Q8_0/BF16 matmul quantizes activations to Q8_0/BF16)
    {
        struct crm_case { ggml_type wt; int64_t d; int64_t m; int64_t T; const char * label; };
        const crm_case cases[] = {
            { GGML_TYPE_F32,  2048, 72, 1, "CONCAT_RMS_MM F32 d2048 T1"  },
            { GGML_TYPE_F32,  2048, 72, 8, "CONCAT_RMS_MM F32 d2048 T8"  },
            { GGML_TYPE_F16,   512, 48, 4, "CONCAT_RMS_MM F16 d512 T4"   },
            { GGML_TYPE_BF16, 2048, 72, 1, "CONCAT_RMS_MM BF16 d2048 T1" },
            { GGML_TYPE_BF16, 2048, 72, 8, "CONCAT_RMS_MM BF16 d2048 T8" },
            { GGML_TYPE_Q8_0,  256, 36, 4, "CONCAT_RMS_MM Q8_0 d256 T4"  },
            { GGML_TYPE_F32,    64, 16, 1, "CONCAT_RMS_MM F32 d64 T1"    },
            { GGML_TYPE_F32,    20, 16, 8, "CONCAT_RMS_MM F32 d20 T8"    },
            { GGML_TYPE_F16,   100, 24, 8, "CONCAT_RMS_MM F16 d100 T8"   },
            { GGML_TYPE_BF16,  100, 24, 8, "CONCAT_RMS_MM BF16 d100 T8"  },
        };
        for (const auto & cc : cases) {
            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cc.d, 1, cc.T);
            ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cc.d, 1, cc.T);
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, cc.wt, 2 * cc.d, cc.m);
            ggml_tensor * cat = ggml_concat(ctx, a, b, 1);
            ggml_tensor * rms = ggml_rms_norm(ctx, cat, norm_eps);
            ggml_tensor * rsh = ggml_reshape_2d(ctx, rms, 2 * cc.d, cc.T);
            ggml_tensor * mm  = ggml_mul_mat(ctx, w, rsh);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            fill_tensor_det(a, 1);
            fill_tensor_det(b, 2);
            fill_tensor_det(w, 3);

            std::vector<float> af((size_t) (cc.d * cc.T)), bf((size_t) (cc.d * cc.T));
            ggml_backend_tensor_get(a, af.data(), 0, ggml_nbytes(a));
            ggml_backend_tensor_get(b, bf.data(), 0, ggml_nbytes(b));
            std::vector<uint8_t> wraw(ggml_nbytes(w));
            ggml_backend_tensor_get(w, wraw.data(), 0, wraw.size());
            std::vector<float> wf((size_t) (2 * cc.d * cc.m));
            if (cc.wt == GGML_TYPE_F32) {
                std::memcpy(wf.data(), wraw.data(), wraw.size());
            } else {
                const auto * traits = ggml_get_type_traits(cc.wt);
                traits->to_float(wraw.data(), wf.data(), 2 * cc.d * cc.m);
            }

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, mm);
            const ggml_metal_fusion * f = fusion_at_mode(gf, cat, GGML_METAL_FUSION_FULL);
            const bool fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_CONCAT_RMS_MM;
            ggml_backend_graph_compute(gpu, gf);

            std::vector<float> got((size_t) (cc.m * cc.T));
            ggml_backend_tensor_get(mm, got.data(), 0, ggml_nbytes(mm));

            float max_rel = 0.0f;
            for (int64_t t = 0; t < cc.T; ++t) {
                double ssa = 0.0, ssb = 0.0;
                for (int64_t k = 0; k < cc.d; ++k) {
                    const double va = af[(size_t) (t * cc.d + k)];
                    const double vb = bf[(size_t) (t * cc.d + k)];
                    ssa += va * va;
                    ssb += vb * vb;
                }
                const double sa = 1.0 / std::sqrt(ssa / (double) cc.d + (double) norm_eps);
                const double sb = 1.0 / std::sqrt(ssb / (double) cc.d + (double) norm_eps);
                for (int64_t r = 0; r < cc.m; ++r) {
                    double da = 0.0, db = 0.0;
                    const float * wr = wf.data() + (size_t) (r * 2 * cc.d);
                    for (int64_t k = 0; k < cc.d; ++k) {
                        da += (double) wr[k]        * (double) af[(size_t) (t * cc.d + k)];
                        db += (double) wr[k + cc.d] * (double) bf[(size_t) (t * cc.d + k)];
                    }
                    const float ref = (float) (da * sa + db * sb);
                    const float g   = got[(size_t) (t * cc.m + r)];
                    const float denom = std::max(1.0f, std::fabs(ref));
                    max_rel = std::max(max_rel, std::fabs(g - ref) / denom);
                }
            }
            const bool ok = fused_ok && std::isfinite(max_rel) && max_rel <= 1e-4f;
            std::printf("Metal vs ref %-28s: fused=%d max_rel=%.6g (tol=0.0001): %s\n",
                cc.label, fused_ok, max_rel, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;

            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }

    // 4. REL_POS_MASK (T=1 n_stream=1 and T=4 n_stream=2, including -INFINITY mask entries)
    {
        struct rpm_case { int64_t n_kv; int64_t nh; int64_t T; int64_t ns; const char * label; };
        const rpm_case cases[] = {
            {  64, 16, 1, 1, "REL_POS_MASK T1 s1" },
            { 128,  8, 4, 2, "REL_POS_MASK T4 s2" },
        };
        for (const auto & rc : cases) {
            const int64_t n_bias = rc.n_kv + 7;
            const int64_t T_tot  = rc.T * rc.ns;
            std::vector<float> bias_d((size_t) (n_bias * rc.nh * T_tot));
            for (size_t i = 0; i < bias_d.size(); ++i) {
                bias_d[i] = 0.5f * std::sin(0.07f * (float) (i + 1));
            }
            std::vector<int32_t> idx_d((size_t) (rc.n_kv * T_tot));
            for (int64_t t = 0; t < T_tot; ++t) {
                for (int64_t kv = 0; kv < rc.n_kv; ++kv) {
                    idx_d[(size_t) (t * rc.n_kv + kv)] = (int32_t) ((kv * 3 + t * 5) % n_bias);
                }
            }
            std::vector<ggml_fp16_t> mask_d((size_t) (rc.n_kv * rc.T * rc.ns));
            for (int64_t s = 0; s < rc.ns; ++s) {
                for (int64_t t = 0; t < rc.T; ++t) {
                    for (int64_t kv = 0; kv < rc.n_kv; ++kv) {
                        const bool masked = (kv > rc.n_kv - 10 + t);
                        const float v = masked ? -INFINITY : (0.1f * (float) ((kv + s) % 5));
                        mask_d[(size_t) ((s * rc.T + t) * rc.n_kv + kv)] = ggml_fp32_to_fp16(v);
                    }
                }
            }

            auto eval_rpm = [&](ggml_backend_t backend, bool check_fusion, bool & fused_ok) {
                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * bias = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_bias, rc.nh, T_tot);
                ggml_tensor * idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, rc.n_kv, T_tot);
                ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, rc.n_kv, rc.T, 1, rc.ns);
                ggml_tensor * bt   = ggml_cont(ctx, ggml_permute(ctx, bias, 1, 0, 2, 3));
                ggml_tensor * gr   = ggml_get_rows(ctx, bt, idxs);
                ggml_tensor * rs   = ggml_reshape_4d(ctx, gr, rc.nh, rc.n_kv, rc.T, rc.ns);
                ggml_tensor * pm   = ggml_permute(ctx, rs, 2, 0, 1, 3);
                ggml_tensor * cp   = ggml_cast(ctx, pm, GGML_TYPE_F16);
                ggml_tensor * out  = ggml_add(ctx, cp, mask);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                ggml_backend_tensor_set(bias, bias_d.data(), 0, ggml_nbytes(bias));
                ggml_backend_tensor_set(idxs, idx_d.data(),  0, ggml_nbytes(idxs));
                ggml_backend_tensor_set(mask, mask_d.data(), 0, ggml_nbytes(mask));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                if (check_fusion) {
                    const ggml_metal_fusion * f = fusion_at_mode(gf, bt, GGML_METAL_FUSION_FULL);
                    fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_REL_POS_MASK;
                }
                ggml_backend_graph_compute(backend, gf);

                std::vector<ggml_fp16_t> raw((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, raw.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return raw;
            };

            bool fused_ok = false, dummy = false;
            const auto g = eval_rpm(gpu, true, fused_ok);
            const auto c = eval_rpm(cpu, false, dummy);
            float max_diff = 0.0f;
            bool inf_ok = true;
            for (size_t i = 0; i < g.size(); ++i) {
                const float gv = ggml_fp16_to_fp32(g[i]);
                const float cv = ggml_fp16_to_fp32(c[i]);
                if (std::isinf(cv)) {
                    if (!(std::isinf(gv) && std::signbit(gv) == std::signbit(cv))) {
                        inf_ok = false;
                    }
                } else {
                    const float d = std::fabs(gv - cv);
                    if (std::isnan(d) || d > max_diff) {
                        max_diff = d;
                    }
                }
            }
            const bool ok = fused_ok && inf_ok && max_diff <= 2e-3f;
            std::printf("Metal vs CPU %-28s: fused=%d inf_ok=%d max_diff=%.6g (tol=0.002): %s\n",
                rc.label, fused_ok, inf_ok, max_diff, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }

    // 5. SCALE_UNARY contiguous shifted-overlap must NOT fuse (while disjoint and exact-inplace DO fuse)
    {
        ggml_context * ctx = graph_ctx(32);
        ggml_tensor * src  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
        ggml_tensor * sc   = ggml_scale(ctx, src, 0.25f);
        ggml_tensor * act  = ggml_silu(ctx, sc);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, act);
        const ggml_metal_fusion * f_disj = fusion_at_mode(gf, sc, GGML_METAL_FUSION_FULL);
        const bool ok_disj = f_disj != nullptr && ggml_metal_fusion_get_id(f_disj) == GGML_METAL_FUSION_SCALE_UNARY;
        void * saved_data = act->data;
        act->data = src->data;
        const ggml_metal_fusion * f_inp = fusion_at_mode(gf, sc, GGML_METAL_FUSION_FULL);
        const bool ok_inp = f_inp != nullptr && ggml_metal_fusion_get_id(f_inp) == GGML_METAL_FUSION_SCALE_UNARY;
        act->data = (char *) src->data + 16 * sizeof(float);
        const ggml_metal_fusion * f_shift = fusion_at_mode(gf, sc, GGML_METAL_FUSION_FULL);
        const bool ok_shift = f_shift == nullptr || ggml_metal_fusion_get_id(f_shift) != GGML_METAL_FUSION_SCALE_UNARY;
        act->data = saved_data;
        const bool ok = ok_disj && ok_inp && ok_shift;
        std::printf("SCALE_UNARY contig disj=%d exact_inp=%d shift_rej=%d (expected 1,1,1): %s\n",
            ok_disj, ok_inp, ok_shift, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 6. CONCAT_RMS_MM with strided a/b views (nb[2] > D*4) and non-16B-aligned a/b offsets
    {
        ggml_context * ctx = graph_ctx(64);
        const int64_t d = 20, m = 16, T = 8;
        ggml_tensor * raw_a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d + 3, 2, T);
        ggml_tensor * raw_b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d + 5, 2, T);
        ggml_tensor * a     = ggml_view_3d(ctx, raw_a, d, 1, T, raw_a->nb[1], raw_a->nb[2], sizeof(float));
        ggml_tensor * b     = ggml_view_3d(ctx, raw_b, d, 1, T, raw_b->nb[1], raw_b->nb[2], 3 * sizeof(float));
        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * d, m);
        ggml_tensor * cat   = ggml_concat(ctx, a, b, 1);
        ggml_tensor * rms   = ggml_rms_norm(ctx, cat, norm_eps);
        ggml_tensor * rsh   = ggml_reshape_2d(ctx, rms, 2 * d, T);
        ggml_tensor * mm    = ggml_mul_mat(ctx, w, rsh);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        fill_tensor_det(raw_a, 7);
        fill_tensor_det(raw_b, 9);
        fill_tensor_det(w, 11);

        std::vector<float> ra((size_t) ggml_nelements(raw_a)), rb((size_t) ggml_nelements(raw_b)), wf((size_t) (2 * d * m));
        ggml_backend_tensor_get(raw_a, ra.data(), 0, ggml_nbytes(raw_a));
        ggml_backend_tensor_get(raw_b, rb.data(), 0, ggml_nbytes(raw_b));
        ggml_backend_tensor_get(w,     wf.data(), 0, ggml_nbytes(w));

        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, mm);
        const ggml_metal_fusion * f = fusion_at_mode(gf, cat, GGML_METAL_FUSION_FULL);
        const bool fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_CONCAT_RMS_MM;
        ggml_backend_graph_compute(gpu, gf);

        std::vector<float> got((size_t) (m * T));
        ggml_backend_tensor_get(mm, got.data(), 0, ggml_nbytes(mm));

        float max_rel = 0.0f;
        for (int64_t t = 0; t < T; ++t) {
            const float * pa = ra.data() + t * (d + 3) * 2 + 1;
            const float * pb = rb.data() + t * (d + 5) * 2 + 3;
            double ssa = 0.0, ssb = 0.0;
            for (int64_t k = 0; k < d; ++k) {
                ssa += (double) pa[k] * pa[k];
                ssb += (double) pb[k] * pb[k];
            }
            const double sa = 1.0 / std::sqrt(ssa / (double) d + (double) norm_eps);
            const double sb = 1.0 / std::sqrt(ssb / (double) d + (double) norm_eps);
            for (int64_t r = 0; r < m; ++r) {
                double da = 0.0, db = 0.0;
                const float * wr = wf.data() + r * 2 * d;
                for (int64_t k = 0; k < d; ++k) {
                    da += (double) wr[k]     * pa[k];
                    db += (double) wr[k + d] * pb[k];
                }
                const float ref = (float) (da * sa + db * sb);
                const float g   = got[(size_t) (t * m + r)];
                max_rel = std::max(max_rel, std::fabs(g - ref) / std::max(1.0f, std::fabs(ref)));
            }
        }
        const bool ok = fused_ok && std::isfinite(max_rel) && max_rel <= 1e-4f;
        std::printf("Metal vs ref CONCAT_RMS_MM strided/unalign : fused=%d max_rel=%.6g: %s\n",
            fused_ok, max_rel, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failures;
}

static int run_tier2b_tp2_cases() {
    std::vector<ggml_backend_dev_t> gpus;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpus.push_back(d);
        }
    }
    if (gpus.size() < 2) {
        std::printf("Tier 2B TP2 cases: only %zu GPU device(s) available, skipping\n", gpus.size());
        return 0;
    }

    std::printf("Tier 2B multi-GPU cases: %zu physical GPU device(s) detected\n", gpus.size());
    ggml_backend_dev_t devs[2] = { gpus[0], gpus[1] };
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        return 1;
    }
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    int failures = 0;

    // 1. Meta load batching bit-exact set_tensor / get_tensor roundtrip
    {
        struct split_map {
            std::vector<std::pair<std::string, ggml_backend_meta_split_state>> entries;
        };
        auto get_split = [](const ggml_tensor * t, void * ud) -> ggml_backend_meta_split_state {
            const auto * m = (const split_map *) ud;
            for (const auto & kv : m->entries) {
                if (kv.first == t->name) {
                    return kv.second;
                }
            }
            ggml_backend_meta_split_state s = {};
            s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
            s.nr[0] = 1;
            s.n_segments = 1;
            return s;
        };

        split_map sm;
        auto mk_single = [](ggml_backend_meta_split_axis ax, int64_t n0, int64_t n1) {
            ggml_backend_meta_split_state s = {};
            s.axis = ax;
            s.ne[0] = n0;
            s.ne[1] = n1;
            s.nr[0] = 1;
            s.n_segments = 1;
            return s;
        };
        auto mk_multi = [](ggml_backend_meta_split_axis ax, int64_t s0d0, int64_t s0d1, int64_t s1d0, int64_t s1d1) {
            ggml_backend_meta_split_state s = {};
            s.axis = ax;
            s.ne[0] = s0d0; s.ne[1] = s0d1;
            s.ne[2] = s1d0; s.ne[3] = s1d1;
            s.nr[0] = 1; s.nr[1] = 1;
            s.n_segments = 2;
            return s;
        };

        sm.entries.push_back({ "ax0_q8",       mk_single(GGML_BACKEND_SPLIT_AXIS_0, 256, 256) });
        sm.entries.push_back({ "ax1_big_f32",  mk_single(GGML_BACKEND_SPLIT_AXIS_1, 1024, 1024) }); // 2048x5120 f32 = 40 MiB (>32 MiB chunked!)
        sm.entries.push_back({ "ax2_f32",      mk_single(GGML_BACKEND_SPLIT_AXIS_2, 4, 4) });
        sm.entries.push_back({ "ax0_unbal",    mk_single(GGML_BACKEND_SPLIT_AXIS_0, 128, 0) });
        sm.entries.push_back({ "mseg_ax0",     mk_multi(GGML_BACKEND_SPLIT_AXIS_0, 64, 64, 96, 96) });
        sm.entries.push_back({ "mseg_ax1_big", mk_multi(GGML_BACKEND_SPLIT_AXIS_1, 128, 128, 128, 128) }); // 1024x512x20 f32 = 40 MiB (>32 MiB!)
        sm.entries.push_back({ "mirrored_big", [] {
            ggml_backend_meta_split_state s = {};
            s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
            s.nr[0] = 1;
            s.n_segments = 1;
            return s;
        }() });

        ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 2, get_split, &sm);
        ggml_backend_t meta = ggml_backend_dev_init(meta_dev, nullptr);
        ggml_context * ctx = graph_ctx(32);

        std::vector<ggml_tensor *> ts;
        auto add_t = [&](const char * name, ggml_type tp, int64_t n0, int64_t n1, int64_t n2) {
            ggml_tensor * t = ggml_new_tensor_3d(ctx, tp, n0, n1, n2);
            ggml_set_name(t, name);
            ts.push_back(t);
            return t;
        };
        add_t("ax0_q8",       GGML_TYPE_Q8_0, 512,  128,  1);
        add_t("ax1_big_f32",  GGML_TYPE_F32,  5120, 2048, 1);
        add_t("ax2_f32",      GGML_TYPE_F32,  64,   32,   8);
        add_t("ax0_unbal",    GGML_TYPE_F32,  128,  64,   1);
        add_t("mseg_ax0",     GGML_TYPE_F32,  320,  256,  1);
        ggml_tensor * t_mseg1 = add_t("mseg_ax1_big", GGML_TYPE_F32, 1024, 512, 20);
        add_t("mirrored_big", GGML_TYPE_F32,  1024, 1024, 1);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, meta);
        for (size_t idx = 0; idx < ts.size(); ++idx) {
            ggml_tensor * t = ts[idx];
            const size_t nb = ggml_nbytes(t);
            std::vector<uint8_t> src(nb);
            for (size_t k = 0; k < nb; ++k) {
                src[k] = (uint8_t) ((k * 131 + idx * 17 + 29) & 0xff);
            }
            if (t == t_mseg1) {
                // also exercise non-zero offset batched set_tensor (2 halves of 10 experts each)
                const size_t half = nb / 2;
                ggml_backend_tensor_set(t, src.data(),        0,    half);
                ggml_backend_tensor_set(t, src.data() + half, half, nb - half);
            } else {
                ggml_backend_tensor_set(t, src.data(), 0, nb);
            }
            std::vector<uint8_t> dst(nb, 0);
            ggml_backend_tensor_get(t, dst.data(), 0, nb);
            const bool ok = (std::memcmp(src.data(), dst.data(), nb) == 0);
            std::printf("TP2 meta load roundtrip %-16s (%6.2f MiB): %s\n",
                t->name, (double) nb / (1024.0 * 1024.0), ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(meta);
    }

    // 2. TP2 one-shot 2-slot ring collectives + deferred fb_residual (both F32 and inline F16 transport)
    for (int f16_mode = 0; f16_mode < 2; ++f16_mode) {
        const char * mode_name = f16_mode ? "F16" : "F32";
        const float tol = f16_mode ? 1.5e-2f : 1e-4f;
        const char * old_f32 = std::getenv("TOSH_MGPU_ONESHOT_F32");
        const char * old_f16 = std::getenv("TOSH_MGPU_ONESHOT_F16");
        std::string saved_f32 = old_f32 ? old_f32 : "";
        std::string saved_f16 = old_f16 ? old_f16 : "";
        if (f16_mode) {
            unsetenv("TOSH_MGPU_ONESHOT_F32");
            setenv("TOSH_MGPU_ONESHOT_F16", "1", 1);
        } else {
            setenv("TOSH_MGPU_ONESHOT_F32", "1", 1);
            unsetenv("TOSH_MGPU_ONESHOT_F16");
        }

        auto get_split = [](const ggml_tensor * t, void * ud) -> ggml_backend_meta_split_state {
            GGML_UNUSED(ud);
            ggml_backend_meta_split_state s = {};
            if (std::strcmp(t->name, "w_up") == 0) {
                s.axis = GGML_BACKEND_SPLIT_AXIS_1;
                s.ne[0] = t->ne[1] / 2;
                s.ne[1] = t->ne[1] - s.ne[0];
                s.nr[0] = 1;
                s.n_segments = 1;
            } else if (std::strcmp(t->name, "w_down") == 0) {
                s.axis = GGML_BACKEND_SPLIT_AXIS_0;
                s.ne[0] = t->ne[0] / 2;
                s.ne[1] = t->ne[0] - s.ne[0];
                s.nr[0] = 1;
                s.n_segments = 1;
            } else {
                s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                s.nr[0] = 1;
                s.n_segments = 1;
            }
            return s;
        };

        ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 2, get_split, (void *) (intptr_t) (0x100 + f16_mode));
        ggml_backend_t meta = ggml_backend_dev_init(meta_dev, nullptr);

        // Reuse ONE meta backend across multiple shapes and consumers to exercise:
        // - 2-slot ring alternation across >10 rounds without ev_x_done
        // - dynamic ring resize (small -> large -> small -> medium)
        // - arm_add src[0] + src[1] + add3_rms_mul (with mul->src[0] and mul->src[1])
        // - self-add ADD(partial, partial) anti-double-count
        // - 4-op SIG_SCALE_HC_POST with deferred peer partial
        // - non-vec4 partial (D=6)
        // - output-flagged partial (must NOT fold without writing partial)
        enum tp2_kind {
            TP2_ADD_SRC0_RMS,
            TP2_ADD_SRC1_RMS_COMM,
            TP2_SELF_ADD,
            TP2_HC_POST_4OP,
            TP2_TWO_CONSUMERS,
            TP2_NON_VEC4,
            TP2_ALIAS_OUTPUT,
            TP2_SHIFTED_OVERLAP_RMS,
            TP2_PREFILL_INTERLEAVE,
        };
        struct tp2_case { tp2_kind kind; int64_t D; int64_t H; int64_t nrows; const char * label; };
        const tp2_case cases[] = {
            { TP2_ADD_SRC0_RMS,        256, 512,  1, "add_src0+rms nt=1"       },
            { TP2_ADD_SRC1_RMS_COMM,   256, 512,  1, "add_src1+rms_c nt=1"     },
            { TP2_ADD_SRC1_RMS_COMM,   256, 512,  4, "add_src1+rms nt=4"       },
            { TP2_ADD_SRC0_RMS,        512, 512, 16, "add_src0+rms nt=16 rsz"  },
            { TP2_HC_POST_4OP,         256, 512,  1, "hc_post_4op nt=1"        },
            { TP2_HC_POST_4OP,         256, 512,  8, "hc_post_4op nt=8"        },
            { TP2_SELF_ADD,            256, 512,  4, "self_add nt=4"           },
            { TP2_TWO_CONSUMERS,       256, 512,  2, "two_consumers nt=2"      },
            { TP2_NON_VEC4,              6, 128,  1, "non_vec4 D=6 nt=1"       },
            { TP2_ALIAS_OUTPUT,        256, 512,  4, "alias_output nt=4"       },
            { TP2_SHIFTED_OVERLAP_RMS, 256, 512,  8, "shifted_overlap_rms nt=8"},
            { TP2_PREFILL_INTERLEAVE,  256, 512, 40, "prefill_interlv nt=40"   },
            { TP2_ADD_SRC1_RMS_COMM,   256, 512,  8, "add_src1+rms nt=8 r2"    },
            { TP2_HC_POST_4OP,         512, 512, 16, "hc_post_4op nt=16 rsz2"  },
        };

        for (const auto & tc : cases) {
            auto run_one = [&](ggml_backend_t backend) {
                ggml_context * ctx_in = graph_ctx(32);
                ggml_tensor * x      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.D, tc.nrows);
                ggml_tensor * w_up   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.D, tc.H);
                ggml_tensor * w_down = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.H, tc.D);
                ggml_set_name(x, "x");
                ggml_set_name(w_up, "w_up");
                ggml_set_name(w_down, "w_down");

                ggml_tensor * res  = nullptr;
                ggml_tensor * rw   = nullptr;
                ggml_tensor * hres = nullptr;
                ggml_tensor * hraw = nullptr;

                std::vector<ggml_tensor *> inps = { x, w_up, w_down };
                if (tc.kind == TP2_ADD_SRC0_RMS || tc.kind == TP2_ADD_SRC1_RMS_COMM || tc.kind == TP2_TWO_CONSUMERS ||
                    tc.kind == TP2_ALIAS_OUTPUT || tc.kind == TP2_SHIFTED_OVERLAP_RMS || tc.kind == TP2_PREFILL_INTERLEAVE) {
                    res = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.D, tc.nrows);
                    ggml_set_name(res, "res");
                    inps.push_back(res);
                }
                if (tc.kind == TP2_ADD_SRC0_RMS || tc.kind == TP2_ADD_SRC1_RMS_COMM ||
                    tc.kind == TP2_SHIFTED_OVERLAP_RMS || tc.kind == TP2_PREFILL_INTERLEAVE) {
                    rw = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, tc.D);
                    ggml_set_name(rw, "rw");
                    inps.push_back(rw);
                }
                if (tc.kind == TP2_HC_POST_4OP) {
                    hres = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, tc.D, 4, tc.nrows);
                    hraw = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 4, tc.nrows);
                    ggml_set_name(hres, "hres");
                    ggml_set_name(hraw, "hraw");
                    inps.push_back(hres);
                    inps.push_back(hraw);
                }

                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                for (size_t k = 0; k < inps.size(); ++k) {
                    fill_tensor_det(inps[k], (int) k + 11);
                }

                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * h    = ggml_mul_mat(ctx, w_up, x);
                ggml_tensor * part = ggml_mul_mat(ctx, w_down, h);
                std::vector<ggml_tensor *> outs;

                if (tc.kind == TP2_ADD_SRC0_RMS) {
                    ggml_tensor * a = ggml_add(ctx, part, res);
                    ggml_tensor * r = ggml_rms_norm(ctx, a, norm_eps);
                    ggml_tensor * y = ggml_mul(ctx, r, rw);
                    ggml_set_output(a);
                    ggml_set_output(y);
                    outs = { a, y };
                } else if (tc.kind == TP2_ADD_SRC1_RMS_COMM) {
                    ggml_tensor * a = ggml_add(ctx, res, part);
                    ggml_tensor * r = ggml_rms_norm(ctx, a, norm_eps);
                    ggml_tensor * y = tc.nrows == 1 ? ggml_mul(ctx, rw, r) : ggml_mul(ctx, r, rw);
                    ggml_set_output(a);
                    ggml_set_output(y);
                    outs = { a, y };
                } else if (tc.kind == TP2_SELF_ADD) {
                    ggml_tensor * a = ggml_add(ctx, part, part);
                    ggml_set_output(a);
                    outs = { a };
                } else if (tc.kind == TP2_HC_POST_4OP) {
                    ggml_tensor * pre = ggml_scale(ctx, hraw, 0.25f);
                    ggml_tensor * sig = ggml_sigmoid(ctx, pre);
                    ggml_tensor * sc  = ggml_scale(ctx, sig, 2.0f);
                    ggml_tensor * hc  = ggml_dsv4_hc_post(ctx, part, hres, sc, nullptr);
                    ggml_set_output(hc);
                    outs = { hc };
                } else if (tc.kind == TP2_TWO_CONSUMERS) {
                    ggml_tensor * a1 = ggml_add(ctx, part, res);
                    ggml_tensor * a2 = ggml_scale(ctx, part, 2.0f);
                    ggml_set_output(a1);
                    ggml_set_output(a2);
                    outs = { a1, a2 };
                } else if (tc.kind == TP2_ALIAS_OUTPUT) {
                    // view alias marked OUTPUT: fb_residual must NOT fold without reducing alias
                    ggml_tensor * alias = ggml_view_2d(ctx, part, tc.D, tc.nrows, part->nb[1], 0);
                    ggml_tensor * a     = ggml_add(ctx, alias, res);
                    ggml_set_output(alias);
                    ggml_set_output(a);
                    outs = { alias, a };
                } else if (tc.kind == TP2_SHIFTED_OVERLAP_RMS) {
                    // force gallocr to place y overlapping res_c at a non-zero offset (pad freed before res_c)
                    ggml_tensor * pad   = ggml_scale(ctx, ggml_view_1d(ctx, res, 16, 0), 1.0f);
                    ggml_tensor * res_c = ggml_scale(ctx, res, 1.0f);
                    ggml_tensor * p2    = ggml_add(ctx, ggml_view_1d(ctx, res_c, 16, 0), pad);
                    ggml_tensor * a     = ggml_add(ctx, part, res_c);
                    ggml_tensor * r     = ggml_rms_norm(ctx, a, norm_eps);
                    ggml_tensor * y     = ggml_mul(ctx, r, rw);
                    ggml_set_output(p2);
                    ggml_set_output(a);
                    ggml_set_output(y);
                    outs = { p2, a, y };
                } else if (tc.kind == TP2_PREFILL_INTERLEAVE) {
                    // keep values in half-accum range while testing peer-direct prefill (nt=40) between oneshot rounds
                    ggml_tensor * hs = ggml_scale(ctx, h, 1.0f / 64.0f);
                    ggml_tensor * ps = ggml_mul_mat(ctx, w_down, hs);
                    ggml_tensor * a  = ggml_add(ctx, ps, res);
                    ggml_tensor * r  = ggml_rms_norm(ctx, a, norm_eps);
                    ggml_tensor * y  = ggml_mul(ctx, r, rw);
                    ggml_set_output(a);
                    ggml_set_output(y);
                    outs = { a, y };
                } else {
                    ggml_tensor * y = ggml_scale(ctx, part, 1.5f);
                    ggml_set_output(y);
                    outs = { y };
                }

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                expand_all(gf, outs);

                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                ggml_backend_graph_compute(backend, gf);

                std::vector<std::vector<float>> vals(outs.size());
                for (size_t k = 0; k < outs.size(); ++k) {
                    vals[k].resize((size_t) ggml_nelements(outs[k]));
                    ggml_backend_tensor_get(outs[k], vals[k].data(), 0, ggml_nbytes(outs[k]));
                }
                ggml_gallocr_free(galloc);
                ggml_free(ctx_gf);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return vals;
            };

            const auto g = run_one(meta);
            const auto c = run_one(cpu);
            float max_diff = 0.0f;
            bool finite = true;
            for (size_t k = 0; k < g.size(); ++k) {
                for (size_t i = 0; i < g[k].size(); ++i) {
                    if (!std::isfinite(g[k][i])) { finite = false; break; }
                    const float denom = std::max(1.0f, std::fabs(c[k][i]));
                    max_diff = std::max(max_diff, std::fabs(g[k][i] - c[k][i]) / denom);
                }
            }
            const float tol_case = (tc.kind == TP2_PREFILL_INTERLEAVE) ? 1e-2f : tol;
            const bool ok = finite && max_diff <= tol_case;
            std::printf("TP2[%s] %-28s: max_rel=%.6g (tol=%.4g) g0=%.4g c0=%.4g: %s\n",
                mode_name, tc.label, max_diff, tol_case, g[0][0], c[0][0], ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        ggml_backend_free(meta);

        if (old_f32) { setenv("TOSH_MGPU_ONESHOT_F32", saved_f32.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F32"); }
        if (old_f16) { setenv("TOSH_MGPU_ONESHOT_F16", saved_f16.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F16"); }
    }

    // 3. Direct hardware tests of ggml_metal_allreduce_oneshot for n=2, 3, 4 (3x publish reduction,
    //    2-slot ring alternation, resize, zero_mask, unaligned offs%16!=0 with ne%4==0, F32 & F16)
    const char * env_oneshot = std::getenv("TOSH_MGPU_ONESHOT");
    const bool direct_oneshot_enabled = !(env_oneshot && env_oneshot[0] == '0');
    if (!direct_oneshot_enabled) {
        std::printf("Direct oneshot/TP3/TP4 tests: skipped (TOSH_MGPU_ONESHOT=0)\n");
    } else
    for (int f16_mode = 0; f16_mode < 2; ++f16_mode) {
        const char * mode_name = f16_mode ? "F16" : "F32";
        const float tol = f16_mode ? 5e-3f : 1e-5f;
        const char * old_f32 = std::getenv("TOSH_MGPU_ONESHOT_F32");
        const char * old_f16 = std::getenv("TOSH_MGPU_ONESHOT_F16");
        const char * old_fb  = std::getenv("TOSH_MGPU_FB_RESIDUAL");
        std::string saved_f32 = old_f32 ? old_f32 : "";
        std::string saved_f16 = old_f16 ? old_f16 : "";
        std::string saved_fb  = old_fb  ? old_fb  : "";
        if (f16_mode) {
            unsetenv("TOSH_MGPU_ONESHOT_F32");
            setenv("TOSH_MGPU_ONESHOT_F16", "1", 1);
        } else {
            setenv("TOSH_MGPU_ONESHOT_F32", "1", 1);
            unsetenv("TOSH_MGPU_ONESHOT_F16");
        }
        // Note: ggml_metal_fb_residual() caches env once, so n=3,4 on 2 physical devices uses distinct
        // contexts only if fb_residual is not armed (nrows=1 with TOSH_MGPU_HOLD=0 or checking n=2..4).
        // Even better: call ggml_metal_allreduce_oneshot with nrows=1 and flush before next round?
        // Actually for n=3,4 on 2 physical devs, two contexts share dev -> set nrows >= peer_min_batch
        // so os_fb_res=false while oneshot still runs all pl_pub + pl_red(n-1) kernels!
        for (size_t n_cards : { (size_t) 2, (size_t) 3, (size_t) 4 }) {
            const bool emulated = n_cards > gpus.size();
            ggml_backend_t bks[4] = {};
            ggml_metal_t   ctxs[4] = {};
            for (size_t i = 0; i < n_cards; ++i) {
                // use distinct physical GPUs when available; only fall back to "prefetch" queues when emulating
                bks[i]  = ggml_backend_dev_init(gpus[i % gpus.size()], i >= gpus.size() ? "prefetch" : nullptr);
                ctxs[i] = (ggml_metal_t) bks[i]->context;
            }
            struct ggml_metal_os_ring * ring = nullptr;

            struct os_round { int64_t ne0; int64_t ne1; uint32_t zmask; size_t unalign_elems; const char * tag; };
            const int64_t nr_no_fb = emulated ? 512 : 1; // avoid shared-dev fb_res collision only when emulating
            const os_round rounds[] = {
                {  256, nr_no_fb,     0u, 0, "basic_r1"     },
                {  256, nr_no_fb,     1u, 0, "zmask0_r2"    },
                {  512, nr_no_fb * 2, 2u, 0, "resize_z1_r3" },
                {  256, nr_no_fb,     0u, 0, "shrink_r4"    },
                {   64, 1,            0u, 1, "unalign4_r5"  }, // offs%16==4, ne%4==0 (exercises rb4 guard!)
                {  256, nr_no_fb,     0u, 0, "post_ua_r6"   },
            };

            bool group_ok = true;
            float worst_rel = 0.0f;
            for (size_t ri = 0; ri < sizeof(rounds) / sizeof(rounds[0]); ++ri) {
                const auto & rc = rounds[ri];
                if (emulated && rc.unalign_elems > 0) {
                    continue;
                }
                ggml_context * tctxs[4] = {};
                ggml_backend_buffer_t bufs[4] = {};
                ggml_tensor * ts[4] = {};
                const size_t n_elem = (size_t) (rc.ne0 * rc.ne1);
                std::vector<std::vector<float>> init_vals(n_cards, std::vector<float>(n_elem));

                for (size_t i = 0; i < n_cards; ++i) {
                    tctxs[i] = graph_ctx(8);
                    ggml_tensor * base = ggml_new_tensor_1d(tctxs[i], GGML_TYPE_F32, (int64_t) (n_elem + rc.unalign_elems));
                    ggml_tensor * t    = rc.unalign_elems > 0
                        ? ggml_view_2d(tctxs[i], base, rc.ne0, rc.ne1, (size_t) rc.ne0 * sizeof(float), rc.unalign_elems * sizeof(float))
                        : ggml_new_tensor_2d(tctxs[i], GGML_TYPE_F32, rc.ne0, rc.ne1);
                    bufs[i] = ggml_backend_alloc_ctx_tensors(tctxs[i], bks[i]);
                    for (size_t k = 0; k < n_elem; ++k) {
                        init_vals[i][k] = std::sin(0.03f * (float) (k + 1) + 1.3f * (float) (i + 1) + 0.7f * (float) ri);
                    }
                    ggml_backend_tensor_set(t, init_vals[i].data(), 0, n_elem * sizeof(float));
                    ts[i] = t;
                }

                const bool ran = ggml_metal_allreduce_oneshot(&ring, ctxs, ts, n_cards, (uint64_t) (ri + 1), rc.zmask);
                for (size_t i = 0; i < n_cards; ++i) {
                    ggml_metal_synchronize(ctxs[i]);
                }

                if (!ran) {
                    group_ok = false;
                } else {
                    for (size_t i = 0; i < n_cards; ++i) {
                        std::vector<float> got(n_elem);
                        ggml_backend_tensor_get(ts[i], got.data(), 0, n_elem * sizeof(float));
                        for (size_t k = 0; k < n_elem; ++k) {
                            double ref = 0.0;
                            for (size_t j = 0; j < n_cards; ++j) {
                                if (!(rc.zmask & (1u << j))) {
                                    ref += (double) init_vals[j][k];
                                }
                            }
                            const float rel = (float) (std::fabs((double) got[k] - ref) / std::max(1.0, std::fabs(ref)));
                            if (!std::isfinite(got[k]) || rel > tol) {
                                group_ok = false;
                            }
                            worst_rel = std::max(worst_rel, rel);
                        }
                    }
                }

                for (size_t i = 0; i < n_cards; ++i) {
                    ggml_backend_buffer_free(bufs[i]);
                    ggml_free(tctxs[i]);
                }
            }

            for (size_t i = 0; i < n_cards; ++i) {
                ggml_metal_synchronize(ctxs[i]);
            }
            ggml_metal_os_ring_free(ring);
            for (size_t i = 0; i < n_cards; ++i) {
                ggml_backend_free(bks[i]);
            }

            std::printf("oneshot[%s,%s] n=%zu (6 rounds+zmask+rsz+ua): worst_rel=%.6g (tol=%.4g): %s\n",
                mode_name, emulated ? "emu" : "phys", n_cards, worst_rel, tol, group_ok ? "OK" : "FAIL");
            failures += group_ok ? 0 : 1;
        }

        if (old_f32) { setenv("TOSH_MGPU_ONESHOT_F32", saved_f32.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F32"); }
        if (old_f16) { setenv("TOSH_MGPU_ONESHOT_F16", saved_f16.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F16"); }
        if (old_fb)  { setenv("TOSH_MGPU_FB_RESIDUAL", saved_fb.c_str(),  1); } else { unsetenv("TOSH_MGPU_FB_RESIDUAL"); }
    }

    // 3b. Direct adversarial TP2 fb_residual tests (both F32 and F16) + auto-F16 oneshot threshold test
    if (direct_oneshot_enabled) {
        bool pipes_ok = true;
        for (size_t gi = 0; gi < gpus.size(); ++gi) {
            ggml_metal_device_t mdev = (ggml_metal_device_t) gpus[gi]->context;
            pipes_ok &= ggml_metal_device_pipeline_cpy_fanout_f16(mdev).pipeline != nullptr;
            for (int np = 0; np <= 3; ++np) {
                for (int f16 = 0; f16 < 2; ++f16) {
                    if (np >= 1) {
                        pipes_ok &= ggml_metal_device_pipeline_add_inplace(mdev, np, f16 != 0).pipeline != nullptr;
                        pipes_ok &= ggml_metal_device_pipeline_add_dst    (mdev, np, f16 != 0).pipeline != nullptr;
                    }
                    pipes_ok &= ggml_metal_device_pipeline_add_rms_mul(mdev, np, f16 != 0).pipeline != nullptr;
                }
            }
        }
        std::printf("TP2/TP3/TP4 all 20 collective + n_peers=0 pipelines across %zu GPU(s) compiled=%d (expected 1): %s\n",
            gpus.size(), pipes_ok, pipes_ok ? "OK" : "FAIL");
        failures += pipes_ok ? 0 : 1;

        for (int f16_mode = 0; f16_mode < 2; ++f16_mode) {
            const char * mode_name = f16_mode ? "F16" : "F32";
            const float tol_fb = f16_mode ? 5e-3f : 1e-4f;
            const char * old_f32 = std::getenv("TOSH_MGPU_ONESHOT_F32");
            const char * old_f16 = std::getenv("TOSH_MGPU_ONESHOT_F16");
            std::string saved_f32 = old_f32 ? old_f32 : "";
            std::string saved_f16 = old_f16 ? old_f16 : "";
            if (f16_mode) {
                unsetenv("TOSH_MGPU_ONESHOT_F32");
                setenv("TOSH_MGPU_ONESHOT_F16", "1", 1);
            } else {
                setenv("TOSH_MGPU_ONESHOT_F32", "1", 1);
                unsetenv("TOSH_MGPU_ONESHOT_F16");
            }

            ggml_backend_t b0 = ggml_backend_dev_init(devs[0], nullptr);
            ggml_backend_t b1 = ggml_backend_dev_init(devs[1], nullptr);
            ggml_metal_t ctxs[2] = { (ggml_metal_t) b0->context, (ggml_metal_t) b1->context };
            struct ggml_metal_os_ring * ring = nullptr;

        // (a) alias marked OUTPUT: must reduce alias before/during graph compute
        {
            const int64_t D = 256, nt = 4;
            const size_t n_el = (size_t) (D * nt);
            std::vector<float> p0(n_el), p1(n_el), rv(n_el);
            for (size_t k = 0; k < n_el; ++k) {
                p0[k] = 0.5f + 0.1f * std::sin((float) k);
                p1[k] = 1.2f + 0.1f * std::cos((float) k);
                rv[k] = 0.3f * std::sin(0.2f * (float) k);
            }
            ggml_context * c0 = graph_ctx(16);
            ggml_context * c1 = graph_ctx(16);
            ggml_tensor * part0 = ggml_new_tensor_2d(c0, GGML_TYPE_F32, D, nt);
            ggml_tensor * res0  = ggml_new_tensor_2d(c0, GGML_TYPE_F32, D, nt);
            ggml_tensor * al0   = ggml_reshape_2d(c0, part0, D, nt);
            ggml_tensor * add0  = ggml_add(c0, al0, res0);
            ggml_set_output(al0);
            ggml_set_output(add0);

            ggml_tensor * part1 = ggml_new_tensor_2d(c1, GGML_TYPE_F32, D, nt);
            ggml_tensor * res1  = ggml_new_tensor_2d(c1, GGML_TYPE_F32, D, nt);
            ggml_tensor * al1   = ggml_reshape_2d(c1, part1, D, nt);
            ggml_tensor * add1  = ggml_add(c1, al1, res1);
            ggml_set_output(al1);
            ggml_set_output(add1);

            ggml_backend_buffer_t buf0 = ggml_backend_alloc_ctx_tensors(c0, b0);
            ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(c1, b1);
            ggml_backend_tensor_set(part0, p0.data(), 0, n_el * sizeof(float));
            ggml_backend_tensor_set(res0,  rv.data(), 0, n_el * sizeof(float));
            ggml_backend_tensor_set(part1, p1.data(), 0, n_el * sizeof(float));
            ggml_backend_tensor_set(res1,  rv.data(), 0, n_el * sizeof(float));

            ggml_tensor * ts[2] = { part0, part1 };
            const bool ran = ggml_metal_allreduce_oneshot(&ring, ctxs, ts, 2, 1, 0);

            ggml_cgraph * gf0 = ggml_new_graph(c0);
            ggml_cgraph * gf1 = ggml_new_graph(c1);
            ggml_build_forward_expand(gf0, add0);
            ggml_build_forward_expand(gf1, add1);
            ggml_metal_graph_compute(ctxs[0], gf0);
            ggml_metal_graph_compute(ctxs[1], gf1);
            ggml_metal_synchronize(ctxs[0]);
            ggml_metal_synchronize(ctxs[1]);

            std::vector<float> got_al(n_el), got_add(n_el);
            ggml_backend_tensor_get(al0,  got_al.data(),  0, n_el * sizeof(float));
            ggml_backend_tensor_get(add0, got_add.data(), 0, n_el * sizeof(float));

            float max_err_al = 0.0f, max_err_add = 0.0f;
            for (size_t k = 0; k < n_el; ++k) {
                const float ref_sum = p0[k] + p1[k];
                max_err_al  = std::max(max_err_al,  std::fabs(got_al[k]  - ref_sum));
                max_err_add = std::max(max_err_add, std::fabs(got_add[k] - (ref_sum + rv[k])));
            }
            const bool ok = ran && max_err_al <= tol_fb && max_err_add <= tol_fb;
            std::printf("fb_residual[%s] alias_output: err_alias=%.6g err_add=%.6g (expected <=%.4g): %s\n",
                mode_name, max_err_al, max_err_add, tol_fb, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;

            ggml_backend_buffer_free(buf0);
            ggml_backend_buffer_free(buf1);
            ggml_free(c0);
            ggml_free(c1);
        }

        // (b) add_rms_mul with y shifted-overlapping res (nrows=16, D=256): must NOT fuse and corrupt res/a/y
        {
            const int64_t D = 256, nt = 16;
            const size_t n_el = (size_t) (D * nt);
            std::vector<float> p0(n_el), p1(n_el), rv(n_el), wv((size_t) D);
            for (size_t k = 0; k < n_el; ++k) {
                p0[k] = 0.4f * std::sin(0.05f * (float) (k + 1));
                p1[k] = 0.6f * std::cos(0.07f * (float) (k + 1));
                rv[k] = 1.5f + 0.5f * std::sin(0.03f * (float) (k + 1));
            }
            for (size_t k = 0; k < (size_t) D; ++k) {
                wv[k] = 1.0f + 0.25f * std::cos(0.11f * (float) k);
            }

            ggml_context * c0 = graph_ctx(32);
            ggml_context * c1 = graph_ctx(32);
            auto build_overlap_side = [&](ggml_context * c, ggml_backend_t bk, const std::vector<float> & pv,
                                          ggml_tensor * & out_part, ggml_tensor * & out_a, ggml_tensor * & out_y,
                                          ggml_backend_buffer_t & out_buf) {
                ggml_tensor * part = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, nt);
                // pack res + 16 extra floats so y can overlap res at +16 floats (+64B, still 16B aligned!)
                ggml_tensor * rbig = ggml_new_tensor_1d(c, GGML_TYPE_F32, (int64_t) n_el + 16);
                ggml_tensor * res  = ggml_view_2d(c, rbig, D, nt, (size_t) D * sizeof(float), 0);
                ggml_tensor * w    = ggml_new_tensor_1d(c, GGML_TYPE_F32, D);
                ggml_tensor * a    = ggml_add(c, part, res);
                ggml_tensor * r    = ggml_rms_norm(c, a, norm_eps);
                ggml_tensor * y    = ggml_mul(c, r, w);
                out_buf = ggml_backend_alloc_ctx_tensors(c, bk);
                // simulate gallocr reusing res's freed memory for y at a shifted +64B offset
                y->data = (char *) rbig->data + 16 * sizeof(float);
                ggml_backend_tensor_set(part, pv.data(), 0, n_el * sizeof(float));
                ggml_backend_tensor_set(res,  rv.data(), 0, n_el * sizeof(float));
                ggml_backend_tensor_set(w,    wv.data(), 0, (size_t) D * sizeof(float));
                out_part = part;
                out_a    = a;
                out_y    = y;
            };

            ggml_tensor * part0, * a0, * y0, * part1, * a1, * y1;
            ggml_backend_buffer_t buf0, buf1;
            build_overlap_side(c0, b0, p0, part0, a0, y0, buf0);
            build_overlap_side(c1, b1, p1, part1, a1, y1, buf1);

            ggml_tensor * ts[2] = { part0, part1 };
            const bool ran = ggml_metal_allreduce_oneshot(&ring, ctxs, ts, 2, 2, 0);

            ggml_cgraph * gf0 = ggml_new_graph(c0);
            ggml_cgraph * gf1 = ggml_new_graph(c1);
            ggml_build_forward_expand(gf0, y0);
            ggml_build_forward_expand(gf1, y1);
            ggml_metal_graph_compute(ctxs[0], gf0);
            ggml_metal_graph_compute(ctxs[1], gf1);
            ggml_metal_synchronize(ctxs[0]);
            ggml_metal_synchronize(ctxs[1]);

            std::vector<float> got_a(n_el), got_y(n_el);
            ggml_backend_tensor_get(a0, got_a.data(), 0, n_el * sizeof(float));
            ggml_backend_tensor_get(y0, got_y.data(), 0, n_el * sizeof(float));

            float max_err_a = 0.0f, max_err_y = 0.0f;
            for (int64_t row = 0; row < nt; ++row) {
                double ss = 0.0;
                std::vector<float> ref_a((size_t) D);
                for (int64_t j = 0; j < D; ++j) {
                    const size_t idx = (size_t) (row * D + j);
                    ref_a[(size_t) j] = p0[idx] + p1[idx] + rv[idx];
                    ss += (double) ref_a[(size_t) j] * ref_a[(size_t) j];
                    max_err_a = std::max(max_err_a, std::fabs(got_a[idx] - ref_a[(size_t) j]));
                }
                const double sc = 1.0 / std::sqrt(ss / (double) D + (double) norm_eps);
                for (int64_t j = 0; j < D; ++j) {
                    const size_t idx = (size_t) (row * D + j);
                    const float ref_y = (float) ((double) ref_a[(size_t) j] * sc * (double) wv[(size_t) j]);
                    max_err_y = std::max(max_err_y, std::fabs(got_y[idx] - ref_y));
                }
            }
            const bool ok = ran && max_err_a <= tol_fb && max_err_y <= tol_fb;
            std::printf("fb_residual[%s] add_rms_mul shifted-overlap nt=16: err_a=%.6g err_y=%.6g (expected <=%.4g): %s\n",
                mode_name, max_err_a, max_err_y, tol_fb, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;

            ggml_backend_buffer_free(buf0);
            ggml_backend_buffer_free(buf1);
            ggml_free(c0);
            ggml_free(c1);
        }

        // (c) ring teardown while fb_residual is still pending (state == 1)
        {
            const int64_t D = 256, nt = 2;
            const size_t n_el = (size_t) (D * nt);
            std::vector<float> p0(n_el, 1.25f), p1(n_el, 2.50f);
            ggml_context * c0 = graph_ctx(8);
            ggml_context * c1 = graph_ctx(8);
            ggml_tensor * t0 = ggml_new_tensor_2d(c0, GGML_TYPE_F32, D, nt);
            ggml_tensor * t1 = ggml_new_tensor_2d(c1, GGML_TYPE_F32, D, nt);
            ggml_backend_buffer_t buf0 = ggml_backend_alloc_ctx_tensors(c0, b0);
            ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(c1, b1);
            ggml_backend_tensor_set(t0, p0.data(), 0, n_el * sizeof(float));
            ggml_backend_tensor_set(t1, p1.data(), 0, n_el * sizeof(float));
            ggml_tensor * ts[2] = { t0, t1 };
            const bool ran = ggml_metal_allreduce_oneshot(&ring, ctxs, ts, 2, 3, 0);
            // immediately sync and free ring without running a consumer graph
            ggml_metal_synchronize(ctxs[0]);
            ggml_metal_synchronize(ctxs[1]);
            ggml_metal_os_ring_free(ring);
            ring = nullptr;
            std::vector<float> got(n_el);
            ggml_backend_tensor_get(t0, got.data(), 0, n_el * sizeof(float));
            float max_err = 0.0f;
            for (size_t k = 0; k < n_el; ++k) {
                max_err = std::max(max_err, std::fabs(got[k] - 3.75f));
            }
            const bool ok = ran && max_err <= 1e-5f;
            std::printf("os_ring teardown with pending fb_residual: max_err=%.6g: %s\n", max_err, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
            ggml_backend_buffer_free(buf0);
            ggml_backend_buffer_free(buf1);
            ggml_free(c0);
            ggml_free(c1);
        }

        // (d) arm_add shifted overlap (a->data = res->data + 64B), consumer COMPUTE==0,
        //     and BIN_FUSE candidate a1=ADD(x0,x1); a2=ADD(a1, part) (src[1] armed)
        {
            const int64_t D = 256, nt = 8;
            const size_t n_el = (size_t) (D * nt);
            std::vector<float> p0(n_el), p1(n_el), rv(n_el);
            for (size_t k = 0; k < n_el; ++k) {
                p0[k] = 0.5f * std::sin(0.04f * (float) (k + 1));
                p1[k] = 0.7f * std::cos(0.06f * (float) (k + 1));
                rv[k] = 1.2f + 0.3f * std::sin(0.02f * (float) (k + 1));
            }

            // (d1) arm_add shifted overlap: a overlaps res at +64B
            {
                ggml_context * c0 = graph_ctx(16);
                ggml_context * c1 = graph_ctx(16);
                auto setup_d1 = [&](ggml_context * c, ggml_backend_t bk, const std::vector<float> & pv,
                                    ggml_tensor * & opart, ggml_tensor * & oa, ggml_backend_buffer_t & obuf) {
                    ggml_tensor * part = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, nt);
                    ggml_tensor * rbig = ggml_new_tensor_1d(c, GGML_TYPE_F32, (int64_t) n_el + 16);
                    ggml_tensor * res  = ggml_view_2d(c, rbig, D, nt, (size_t) D * sizeof(float), 0);
                    ggml_tensor * a    = ggml_add(c, res, part);
                    obuf = ggml_backend_alloc_ctx_tensors(c, bk);
                    a->data = (char *) rbig->data + 16 * sizeof(float);
                    ggml_backend_tensor_set(part, pv.data(), 0, n_el * sizeof(float));
                    ggml_backend_tensor_set(res,  rv.data(), 0, n_el * sizeof(float));
                    opart = part;
                    oa    = a;
                };
                ggml_tensor * part0, * a0, * part1, * a1;
                ggml_backend_buffer_t buf0, buf1;
                setup_d1(c0, b0, p0, part0, a0, buf0);
                setup_d1(c1, b1, p1, part1, a1, buf1);

                ggml_tensor * ts[2] = { part0, part1 };
                const bool ran = ggml_metal_allreduce_oneshot(&ring, ctxs, ts, 2, 4, 0);
                ggml_cgraph * gf0 = ggml_new_graph(c0);
                ggml_cgraph * gf1 = ggml_new_graph(c1);
                ggml_build_forward_expand(gf0, a0);
                ggml_build_forward_expand(gf1, a1);
                ggml_metal_graph_compute(ctxs[0], gf0);
                ggml_metal_graph_compute(ctxs[1], gf1);
                ggml_metal_synchronize(ctxs[0]);
                ggml_metal_synchronize(ctxs[1]);

                // part0 must have been committed in-place because arm_add rejected shifted overlap
                std::vector<float> got_p(n_el);
                ggml_backend_tensor_get(part0, got_p.data(), 0, n_el * sizeof(float));
                float max_err = 0.0f;
                for (size_t k = 0; k < n_el; ++k) {
                    max_err = std::max(max_err, std::fabs(got_p[k] - (p0[k] + p1[k])));
                }
                const bool ok = ran && max_err <= tol_fb;
                std::printf("fb_residual[%s] arm_add shifted-overlap commit: err_part=%.6g: %s\n", mode_name, max_err, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;
                ggml_backend_buffer_free(buf0);
                ggml_backend_buffer_free(buf1);
                ggml_free(c0);
                ggml_free(c1);
            }

            // (d2) consumer with COMPUTE==0: must NOT arm (would abort GGML_ASSERT(st->state != 2))
            {
                ggml_context * c0 = graph_ctx(16);
                ggml_context * c1 = graph_ctx(16);
                ggml_tensor * part0 = ggml_new_tensor_2d(c0, GGML_TYPE_F32, D, nt);
                ggml_tensor * res0  = ggml_new_tensor_2d(c0, GGML_TYPE_F32, D, nt);
                ggml_tensor * add0  = ggml_add(c0, part0, res0);

                ggml_tensor * part1 = ggml_new_tensor_2d(c1, GGML_TYPE_F32, D, nt);
                ggml_tensor * res1  = ggml_new_tensor_2d(c1, GGML_TYPE_F32, D, nt);
                ggml_tensor * add1  = ggml_add(c1, part1, res1);

                ggml_backend_buffer_t buf0 = ggml_backend_alloc_ctx_tensors(c0, b0);
                ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(c1, b1);
                ggml_backend_tensor_set(part0, p0.data(), 0, n_el * sizeof(float));
                ggml_backend_tensor_set(res0,  rv.data(), 0, n_el * sizeof(float));
                ggml_backend_tensor_set(part1, p1.data(), 0, n_el * sizeof(float));
                ggml_backend_tensor_set(res1,  rv.data(), 0, n_el * sizeof(float));

                ggml_tensor * ts[2] = { part0, part1 };
                const bool ran = ggml_metal_allreduce_oneshot(&ring, ctxs, ts, 2, 5, 0);
                ggml_cgraph * gf0 = ggml_new_graph(c0);
                ggml_cgraph * gf1 = ggml_new_graph(c1);
                ggml_build_forward_expand(gf0, add0);
                ggml_build_forward_expand(gf1, add1);
                // simulate ggml-backend-meta clearing COMPUTE after graph build
                add0->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                add1->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                ggml_metal_graph_compute(ctxs[0], gf0);
                ggml_metal_graph_compute(ctxs[1], gf1);
                ggml_metal_synchronize(ctxs[0]);
                ggml_metal_synchronize(ctxs[1]);

                std::vector<float> got_p(n_el);
                ggml_backend_tensor_get(part0, got_p.data(), 0, n_el * sizeof(float));
                float max_err = 0.0f;
                for (size_t k = 0; k < n_el; ++k) {
                    max_err = std::max(max_err, std::fabs(got_p[k] - (p0[k] + p1[k])));
                }
                const bool ok = ran && max_err <= tol_fb;
                std::printf("fb_residual[%s] consumer COMPUTE==0 safe: err_part=%.6g: %s\n", mode_name, max_err, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;
                ggml_backend_buffer_free(buf0);
                ggml_backend_buffer_free(buf1);
                ggml_free(c0);
                ggml_free(c1);
            }

            // (d3) BIN_FUSE candidate a1=ADD(x0,x1); a2=ADD(a1, part) (part in src[1])
            {
                ggml_context * c0 = graph_ctx(16);
                ggml_context * c1 = graph_ctx(16);
                ggml_tensor * part0 = ggml_new_tensor_2d(c0, GGML_TYPE_F32, D, nt);
                ggml_tensor * x00   = ggml_new_tensor_2d(c0, GGML_TYPE_F32, D, nt);
                ggml_tensor * x01   = ggml_new_tensor_2d(c0, GGML_TYPE_F32, D, nt);
                ggml_tensor * a10   = ggml_add(c0, x00, x01);
                ggml_tensor * a20   = ggml_add(c0, a10, part0);

                ggml_tensor * part1 = ggml_new_tensor_2d(c1, GGML_TYPE_F32, D, nt);
                ggml_tensor * x10   = ggml_new_tensor_2d(c1, GGML_TYPE_F32, D, nt);
                ggml_tensor * x11   = ggml_new_tensor_2d(c1, GGML_TYPE_F32, D, nt);
                ggml_tensor * a11   = ggml_add(c1, x10, x11);
                ggml_tensor * a21   = ggml_add(c1, a11, part1);

                ggml_backend_buffer_t buf0 = ggml_backend_alloc_ctx_tensors(c0, b0);
                ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(c1, b1);
                ggml_backend_tensor_set(part0, p0.data(), 0, n_el * sizeof(float));
                ggml_backend_tensor_set(x00,   rv.data(), 0, n_el * sizeof(float));
                ggml_backend_tensor_set(x01,   rv.data(), 0, n_el * sizeof(float));
                ggml_backend_tensor_set(part1, p1.data(), 0, n_el * sizeof(float));
                ggml_backend_tensor_set(x10,   rv.data(), 0, n_el * sizeof(float));
                ggml_backend_tensor_set(x11,   rv.data(), 0, n_el * sizeof(float));

                ggml_tensor * ts[2] = { part0, part1 };
                const bool ran = ggml_metal_allreduce_oneshot(&ring, ctxs, ts, 2, 6, 0);
                ggml_cgraph * gf0 = ggml_new_graph(c0);
                ggml_cgraph * gf1 = ggml_new_graph(c1);
                ggml_build_forward_expand(gf0, a20);
                ggml_build_forward_expand(gf1, a21);
                ggml_metal_graph_compute(ctxs[0], gf0);
                ggml_metal_graph_compute(ctxs[1], gf1);
                ggml_metal_synchronize(ctxs[0]);
                ggml_metal_synchronize(ctxs[1]);

                std::vector<float> got(n_el);
                ggml_backend_tensor_get(a20, got.data(), 0, n_el * sizeof(float));
                float max_err = 0.0f;
                for (size_t k = 0; k < n_el; ++k) {
                    max_err = std::max(max_err, std::fabs(got[k] - (2.0f * rv[k] + p0[k] + p1[k])));
                }
                const bool ok = ran && max_err <= tol_fb;
                std::printf("fb_residual[%s] bin_fuse ADD+ADD(a1,part): max_err=%.6g: %s\n", mode_name, max_err, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;
                ggml_backend_buffer_free(buf0);
                ggml_backend_buffer_free(buf1);
                ggml_free(c0);
                ggml_free(c1);
            }
        }

            ggml_metal_os_ring_free(ring);
            ggml_backend_free(b0);
            ggml_backend_free(b1);

            if (old_f32) { setenv("TOSH_MGPU_ONESHOT_F32", saved_f32.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F32"); }
            if (old_f16) { setenv("TOSH_MGPU_ONESHOT_F16", saved_f16.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F16"); }
        }

        // auto-F16 oneshot threshold check (batch < 4 stays F32, batch >= 4 uses F16, mixed rounds on one ring)
        {
            const char * old_f32 = std::getenv("TOSH_MGPU_ONESHOT_F32");
            const char * old_f16 = std::getenv("TOSH_MGPU_ONESHOT_F16");
            std::string saved_f32 = old_f32 ? old_f32 : "";
            std::string saved_f16 = old_f16 ? old_f16 : "";
            unsetenv("TOSH_MGPU_ONESHOT_F32");
            unsetenv("TOSH_MGPU_ONESHOT_F16");

            const size_t n_cards = gpus.size() >= 4 ? 4 : 2;
            ggml_backend_t bks[4] = {};
            ggml_metal_t   ctxs[4] = {};
            for (size_t i = 0; i < n_cards; ++i) {
                bks[i]  = ggml_backend_dev_init(gpus[i], nullptr);
                ctxs[i] = (ggml_metal_t) bks[i]->context;
            }
            struct ggml_metal_os_ring * ring = nullptr;
            struct auto_round { int64_t ne0; int64_t ne1; uint32_t zmask; float tol; const char * tag; };
            const auto_round rounds[] = {
                { 256,  1, 0u, 1e-5f, "nt=1 (F32)"   },
                { 256,  3, 0u, 1e-5f, "nt=3 (F32)"   },
                { 256,  4, 0u, 5e-3f, "nt=4 (F16)"   },
                { 256,  1, 0u, 1e-5f, "nt=1 r2(F32)" },
                { 256, 16, n_cards == 4 ? 5u : 1u, 5e-3f, "nt=16 zm(F16)"},
                { 256,  2, 0u, 1e-5f, "nt=2 r3(F32)" },
            };
            bool all_ok = true;
            for (size_t ri = 0; ri < sizeof(rounds) / sizeof(rounds[0]); ++ri) {
                const auto & rc = rounds[ri];
                const size_t n_el = (size_t) (rc.ne0 * rc.ne1);
                ggml_context * tctxs[4] = {};
                ggml_backend_buffer_t bufs[4] = {};
                ggml_tensor * ts[4] = {};
                std::vector<std::vector<float>> init_vals(n_cards, std::vector<float>(n_el));
                for (size_t i = 0; i < n_cards; ++i) {
                    tctxs[i] = graph_ctx(8);
                    ts[i] = ggml_new_tensor_2d(tctxs[i], GGML_TYPE_F32, rc.ne0, rc.ne1);
                    bufs[i] = ggml_backend_alloc_ctx_tensors(tctxs[i], bks[i]);
                    for (size_t k = 0; k < n_el; ++k) {
                        init_vals[i][k] = 0.7f + 0.3f * std::sin(0.031f * (float) (k + 1) + 1.1f * (float) (i + 1) + 0.4f * (float) ri);
                    }
                    ggml_backend_tensor_set(ts[i], init_vals[i].data(), 0, n_el * sizeof(float));
                }
                const bool ran = ggml_metal_allreduce_oneshot(&ring, ctxs, ts, n_cards, (uint64_t) (ri + 1), rc.zmask);
                for (size_t i = 0; i < n_cards; ++i) {
                    ggml_metal_synchronize(ctxs[i]);
                }
                float max_rel = 0.0f;
                bool finite = true;
                for (size_t i = 0; i < n_cards; ++i) {
                    std::vector<float> got(n_el);
                    ggml_backend_tensor_get(ts[i], got.data(), 0, n_el * sizeof(float));
                    for (size_t k = 0; k < n_el; ++k) {
                        double ref = 0.0;
                        for (size_t j = 0; j < n_cards; ++j) {
                            if (!(rc.zmask & (1u << j))) {
                                ref += (double) init_vals[j][k];
                            }
                        }
                        if (!std::isfinite(got[k])) { finite = false; }
                        max_rel = std::max(max_rel, (float) (std::fabs((double) got[k] - ref) / std::max(1.0, std::fabs(ref))));
                    }
                }
                const bool ok = ran && finite && max_rel <= rc.tol;
                if (!ok) {
                    std::printf("oneshot[auto] n=%zu %-14s: max_rel=%.6g (tol=%.4g): FAIL\n", n_cards, rc.tag, max_rel, rc.tol);
                    all_ok = false;
                }
                for (size_t i = 0; i < n_cards; ++i) {
                    ggml_backend_buffer_free(bufs[i]);
                    ggml_free(tctxs[i]);
                }
            }
            std::printf("oneshot[auto] n=%zu (mixed F32<4 / F16>=4 rounds on 1 ring): %s\n", n_cards, all_ok ? "OK" : "FAIL");
            failures += all_ok ? 0 : 1;

            ggml_metal_os_ring_free(ring);
            for (size_t i = 0; i < n_cards; ++i) {
                ggml_backend_free(bks[i]);
            }
            if (old_f32) { setenv("TOSH_MGPU_ONESHOT_F32", saved_f32.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F32"); }
            if (old_f16) { setenv("TOSH_MGPU_ONESHOT_F16", saved_f16.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F16"); }
        }
    }

    // 3c. Real GPU hardware execution of TP3 (n_peers=2) and TP4 (n_peers=3) deferred-residual kernels:
    //     add4_rms_mul, add5_rms_mul, add_dst2, add_dst3, and 4-op SIG_SCALE_HC_POST(n_peers=2, 3),
    //     both F32 and F16 peer transport, src[0] and src[1] matching, nt=1 and nt=8, and zero_mask!=0!
    if (direct_oneshot_enabled)
    for (int f16_mode = 0; f16_mode < 2; ++f16_mode) {
        const char * mode_name = f16_mode ? "F16" : "F32";
        const float tol = f16_mode ? 5e-3f : 1e-4f;
        const char * old_f32 = std::getenv("TOSH_MGPU_ONESHOT_F32");
        const char * old_f16 = std::getenv("TOSH_MGPU_ONESHOT_F16");
        std::string saved_f32 = old_f32 ? old_f32 : "";
        std::string saved_f16 = old_f16 ? old_f16 : "";
        if (f16_mode) {
            unsetenv("TOSH_MGPU_ONESHOT_F32");
            setenv("TOSH_MGPU_ONESHOT_F16", "1", 1);
        } else {
            setenv("TOSH_MGPU_ONESHOT_F32", "1", 1);
            unsetenv("TOSH_MGPU_ONESHOT_F16");
        }

        for (size_t n_cards : { (size_t) 2, (size_t) 3, (size_t) 4 }) {
            const bool emulated = n_cards > gpus.size();
            ggml_backend_t bks[4]  = {};
            ggml_metal_t   ctxs[4] = {};
            for (size_t i = 0; i < n_cards; ++i) {
                bks[i]  = ggml_backend_dev_init(gpus[i % gpus.size()], i >= gpus.size() ? "prefetch" : nullptr);
                ctxs[i] = (ggml_metal_t) bks[i]->context;
            }
            struct ggml_metal_os_ring * ring = nullptr;

            enum tp_fb_kind {
                TPFB_ADD_RMS_SRC0,
                TPFB_ADD_RMS_SRC1,
                TPFB_ADD_DST,
                TPFB_HC_POST_4OP,
                TPFB_GATE_ADD3_Y,
                TPFB_GATE_ADD4_Y,
                TPFB_GATE_ADD4_R,
                TPFB_GATE_ADD3_OVLP,
            };
            struct tp_fb_case { tp_fb_kind kind; int64_t D; int64_t nt; uint32_t zmask; const char * tag; };
            const tp_fb_case cases[] = {
                { TPFB_ADD_RMS_SRC0,   256, 1, 0u, "add_rms_src0 nt=1"   },
                { TPFB_ADD_RMS_SRC1,   256, 1, 0u, "add_rms_src1c nt=1"  },
                { TPFB_ADD_RMS_SRC1,   256, 8, 0u, "add_rms_src1 nt=8"   },
                { TPFB_ADD_RMS_SRC1,   256, 4, 1u, "add_rms_zmask nt=4"  },
                { TPFB_ADD_DST,        256, 8, 0u, "add_dst nt=8"        },
                { TPFB_HC_POST_4OP,    256, 4, 0u, "hc_post_4op nt=4"    },
                { TPFB_GATE_ADD3_Y,    256, 1, 0u, "gate_add3_y nt=1"    },
                { TPFB_GATE_ADD3_Y,    256, 4, 1u, "gate_add3_y zm nt=4" },
                { TPFB_GATE_ADD4_Y,    256, 4, 0u, "gate_add4_y nt=4"    },
                { TPFB_GATE_ADD4_R,    256, 1, 0u, "gate_add4_r nt=1"    },
                { TPFB_GATE_ADD3_OVLP, 256, 4, 0u, "gate_add3_ovlp nt=4" },
            };

            uint64_t round_id = 1;
            for (const auto & tc : cases) {
                const size_t n_el = (size_t) (tc.D * tc.nt);
                std::vector<std::vector<float>> pvals(n_cards, std::vector<float>(n_el));
                std::vector<float> rv(n_el), wv((size_t) tc.D), xv(n_el), gv((size_t) tc.nt);
                std::vector<float> hrv(n_el * 4), hraw((size_t) (4 * tc.nt));
                for (size_t i = 0; i < n_cards; ++i) {
                    for (size_t k = 0; k < n_el; ++k) {
                        pvals[i][k] = 0.25f * std::sin(0.03f * (float) (k + 1) + 1.1f * (float) (i + 1) + 0.5f * (float) round_id);
                    }
                }
                for (size_t k = 0; k < n_el; ++k) {
                    rv[k] = 0.8f * std::cos(0.05f * (float) (k + 1));
                    xv[k] = 0.4f * std::sin(0.07f * (float) (k + 1));
                }
                for (size_t k = 0; k < (size_t) tc.nt; ++k) {
                    gv[k] = 0.5f * std::cos(0.31f * (float) (k + 1));
                }
                for (size_t k = 0; k < (size_t) tc.D; ++k) {
                    wv[k] = 1.0f + 0.2f * std::sin(0.09f * (float) k);
                }
                for (size_t k = 0; k < hrv.size(); ++k) {
                    hrv[k] = 0.3f * std::sin(0.017f * (float) (k + 1));
                }
                for (size_t k = 0; k < hraw.size(); ++k) {
                    hraw[k] = 0.6f * std::cos(0.23f * (float) (k + 1));
                }

                ggml_context * gcs[4] = {};
                ggml_backend_buffer_t bufs[4] = {};
                ggml_tensor * parts[4] = {};
                ggml_tensor * out_a[4] = {};
                ggml_tensor * out_y[4] = {};
                ggml_cgraph * gfs[4]   = {};

                for (size_t i = 0; i < n_cards; ++i) {
                    gcs[i] = graph_ctx(32);
                    ggml_tensor * part = ggml_new_tensor_2d(gcs[i], GGML_TYPE_F32, tc.D, tc.nt);
                    parts[i] = part;
                    if (tc.kind == TPFB_ADD_RMS_SRC0 || tc.kind == TPFB_ADD_RMS_SRC1) {
                        ggml_tensor * res = ggml_new_tensor_2d(gcs[i], GGML_TYPE_F32, tc.D, tc.nt);
                        ggml_tensor * w   = ggml_new_tensor_1d(gcs[i], GGML_TYPE_F32, tc.D);
                        ggml_tensor * a   = tc.kind == TPFB_ADD_RMS_SRC0 ? ggml_add(gcs[i], part, res) : ggml_add(gcs[i], res, part);
                        ggml_tensor * r   = ggml_rms_norm(gcs[i], a, norm_eps);
                        ggml_tensor * y   = (tc.kind == TPFB_ADD_RMS_SRC1 && tc.nt == 1) ? ggml_mul(gcs[i], w, r) : ggml_mul(gcs[i], r, w);
                        ggml_set_output(a);
                        ggml_set_output(y);
                        bufs[i] = ggml_backend_alloc_ctx_tensors(gcs[i], bks[i]);
                        ggml_backend_tensor_set(part, pvals[i].data(), 0, n_el * sizeof(float));
                        ggml_backend_tensor_set(res,  rv.data(),       0, n_el * sizeof(float));
                        ggml_backend_tensor_set(w,    wv.data(),       0, (size_t) tc.D * sizeof(float));
                        out_a[i] = a;
                        out_y[i] = y;
                        gfs[i] = ggml_new_graph(gcs[i]);
                        ggml_build_forward_expand(gfs[i], y);
                    } else if (tc.kind == TPFB_ADD_DST) {
                        ggml_tensor * res = ggml_new_tensor_2d(gcs[i], GGML_TYPE_F32, tc.D, tc.nt);
                        ggml_tensor * a   = ggml_add(gcs[i], res, part);
                        ggml_set_output(a);
                        bufs[i] = ggml_backend_alloc_ctx_tensors(gcs[i], bks[i]);
                        ggml_backend_tensor_set(part, pvals[i].data(), 0, n_el * sizeof(float));
                        ggml_backend_tensor_set(res,  rv.data(),       0, n_el * sizeof(float));
                        out_a[i] = a;
                        gfs[i] = ggml_new_graph(gcs[i]);
                        ggml_build_forward_expand(gfs[i], a);
                    } else if (tc.kind == TPFB_HC_POST_4OP) {
                        ggml_tensor * hres = ggml_new_tensor_3d(gcs[i], GGML_TYPE_F32, tc.D, 4, tc.nt);
                        ggml_tensor * raw  = ggml_new_tensor_2d(gcs[i], GGML_TYPE_F32, 4, tc.nt);
                        ggml_tensor * pre  = ggml_scale(gcs[i], raw, 0.25f);
                        ggml_tensor * sig  = ggml_sigmoid(gcs[i], pre);
                        ggml_tensor * sc   = ggml_scale(gcs[i], sig, 2.0f);
                        ggml_tensor * hc   = ggml_dsv4_hc_post(gcs[i], part, hres, sc, nullptr);
                        ggml_set_output(hc);
                        bufs[i] = ggml_backend_alloc_ctx_tensors(gcs[i], bks[i]);
                        ggml_backend_tensor_set(part, pvals[i].data(), 0, n_el * sizeof(float));
                        ggml_backend_tensor_set(hres, hrv.data(),      0, hrv.size() * sizeof(float));
                        ggml_backend_tensor_set(raw,  hraw.data(),     0, hraw.size() * sizeof(float));
                        out_a[i] = hc;
                        gfs[i] = ggml_new_graph(gcs[i]);
                        ggml_build_forward_expand(gfs[i], hc);
                    } else {
                        ggml_tensor * x = ggml_new_tensor_2d(gcs[i], GGML_TYPE_F32, tc.D, tc.nt);
                        ggml_tensor * g = ggml_new_tensor_2d(gcs[i], GGML_TYPE_F32, 1, tc.nt);
                        ggml_tensor * r = ggml_new_tensor_2d(gcs[i], GGML_TYPE_F32, tc.D, tc.nt);
                        ggml_tensor * x_in = tc.kind == TPFB_GATE_ADD3_OVLP ? ggml_scale(gcs[i], x, 1.5f) : x;
                        ggml_tensor * sg = ggml_sigmoid(gcs[i], g);
                        ggml_tensor * ml = ggml_mul(gcs[i], x_in, sg);
                        ggml_tensor * o = nullptr;
                        if (tc.kind == TPFB_GATE_ADD3_Y || tc.kind == TPFB_GATE_ADD3_OVLP) {
                            o = ggml_add(gcs[i], ml, part);
                        } else if (tc.kind == TPFB_GATE_ADD4_Y) {
                            ggml_tensor * a1 = ggml_add(gcs[i], ml, part);
                            o = ggml_add(gcs[i], a1, r);
                        } else {
                            ggml_tensor * a1 = ggml_add(gcs[i], ml, r);
                            o = ggml_add(gcs[i], a1, part);
                        }
                        ggml_set_output(o);
                        bufs[i] = ggml_backend_alloc_ctx_tensors(gcs[i], bks[i]);
                        ggml_backend_tensor_set(part, pvals[i].data(), 0, n_el * sizeof(float));
                        ggml_backend_tensor_set(x,    xv.data(),       0, n_el * sizeof(float));
                        ggml_backend_tensor_set(g,    gv.data(),       0, (size_t) tc.nt * sizeof(float));
                        ggml_backend_tensor_set(r,    rv.data(),       0, n_el * sizeof(float));
                        out_a[i] = o;
                        gfs[i] = ggml_new_graph(gcs[i]);
                        ggml_build_forward_expand(gfs[i], o);
                    }
                }

                // cards arm fb_residual with n_peers = n_cards - 1 (including tosh_gate_add_f32 and deferred wait overlap)
                const bool ran = ggml_metal_allreduce_oneshot(&ring, ctxs, parts, n_cards, round_id++, tc.zmask);
                for (size_t i = 0; i < n_cards; ++i) {
                    ggml_metal_graph_compute(ctxs[i], gfs[i]);
                }
                for (size_t i = 0; i < n_cards; ++i) {
                    ggml_metal_synchronize(ctxs[i]);
                }

                // compute FP64 reference across all n_cards (respecting zero_mask)
                std::vector<double> sum_p(n_el, 0.0);
                for (size_t j = 0; j < n_cards; ++j) {
                    if (tc.zmask & (1u << j)) {
                        continue;
                    }
                    for (size_t k = 0; k < n_el; ++k) {
                        sum_p[k] += (double) pvals[j][k];
                    }
                }

                float max_rel = 0.0f;
                bool finite = true;
                for (size_t i = 0; i < n_cards; ++i) {
                    if (tc.kind == TPFB_ADD_RMS_SRC0 || tc.kind == TPFB_ADD_RMS_SRC1) {
                        std::vector<float> ga(n_el), gy(n_el);
                        ggml_backend_tensor_get(out_a[i], ga.data(), 0, n_el * sizeof(float));
                        ggml_backend_tensor_get(out_y[i], gy.data(), 0, n_el * sizeof(float));
                        for (int64_t row = 0; row < tc.nt; ++row) {
                            double ss = 0.0;
                            std::vector<double> ra((size_t) tc.D);
                            for (int64_t j = 0; j < tc.D; ++j) {
                                const size_t idx = (size_t) (row * tc.D + j);
                                ra[(size_t) j] = sum_p[idx] + (double) rv[idx];
                                ss += ra[(size_t) j] * ra[(size_t) j];
                                if (!std::isfinite(ga[idx])) { finite = false; }
                                max_rel = std::max(max_rel, (float) (std::fabs((double) ga[idx] - ra[(size_t) j]) / std::max(1.0, std::fabs(ra[(size_t) j]))));
                            }
                            const double sc = 1.0 / std::sqrt(ss / (double) tc.D + (double) norm_eps);
                            for (int64_t j = 0; j < tc.D; ++j) {
                                const size_t idx = (size_t) (row * tc.D + j);
                                const double ry = ra[(size_t) j] * sc * (double) wv[(size_t) j];
                                if (!std::isfinite(gy[idx])) { finite = false; }
                                max_rel = std::max(max_rel, (float) (std::fabs((double) gy[idx] - ry) / std::max(1.0, std::fabs(ry))));
                            }
                        }
                    } else if (tc.kind == TPFB_ADD_DST) {
                        std::vector<float> ga(n_el);
                        ggml_backend_tensor_get(out_a[i], ga.data(), 0, n_el * sizeof(float));
                        for (size_t k = 0; k < n_el; ++k) {
                            const double ra = sum_p[k] + (double) rv[k];
                            if (!std::isfinite(ga[k])) { finite = false; }
                            max_rel = std::max(max_rel, (float) (std::fabs((double) ga[k] - ra) / std::max(1.0, std::fabs(ra))));
                        }
                    } else if (tc.kind == TPFB_HC_POST_4OP) {
                        std::vector<float> ghc(hrv.size());
                        ggml_backend_tensor_get(out_a[i], ghc.data(), 0, hrv.size() * sizeof(float));
                        for (int64_t t = 0; t < tc.nt; ++t) {
                            for (int64_t s = 0; s < 4; ++s) {
                                const double pv = 2.0 / (1.0 + std::exp(-0.25 * (double) hraw[(size_t) (t * 4 + s)]));
                                for (int64_t j = 0; j < tc.D; ++j) {
                                    const size_t hidx = (size_t) ((t * 4 + s) * tc.D + j);
                                    const double ref  = (double) hrv[hidx] + pv * sum_p[(size_t) (t * tc.D + j)];
                                    if (!std::isfinite(ghc[hidx])) { finite = false; }
                                    max_rel = std::max(max_rel, (float) (std::fabs((double) ghc[hidx] - ref) / std::max(1.0, std::fabs(ref))));
                                }
                            }
                        }
                    } else {
                        std::vector<float> go(n_el);
                        ggml_backend_tensor_get(out_a[i], go.data(), 0, n_el * sizeof(float));
                        const double xscale = tc.kind == TPFB_GATE_ADD3_OVLP ? 1.5 : 1.0;
                        const bool has_r = (tc.kind == TPFB_GATE_ADD4_Y || tc.kind == TPFB_GATE_ADD4_R);
                        for (int64_t row = 0; row < tc.nt; ++row) {
                            const double sv = 1.0 / (1.0 + std::exp(-(double) gv[(size_t) row]));
                            for (int64_t j = 0; j < tc.D; ++j) {
                                const size_t idx = (size_t) (row * tc.D + j);
                                const double ref = (double) xv[idx] * xscale * sv + sum_p[idx] + (has_r ? (double) rv[idx] : 0.0);
                                if (!std::isfinite(go[idx])) { finite = false; }
                                max_rel = std::max(max_rel, (float) (std::fabs((double) go[idx] - ref) / std::max(1.0, std::fabs(ref))));
                            }
                        }
                    }
                }

                const bool ok = ran && finite && max_rel <= tol;
                std::printf("TP%zu-fb[%s,%s] %-22s: max_rel=%.6g (tol=%.4g): %s\n",
                    n_cards, mode_name, emulated ? "emu" : "phys", tc.tag, max_rel, tol, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;

                for (size_t i = 0; i < n_cards; ++i) {
                    ggml_backend_buffer_free(bufs[i]);
                    ggml_free(gcs[i]);
                }
            }

            ggml_metal_os_ring_free(ring);
            for (size_t i = 0; i < n_cards; ++i) {
                ggml_backend_free(bks[i]);
            }
        }

        if (old_f32) { setenv("TOSH_MGPU_ONESHOT_F32", saved_f32.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F32"); }
        if (old_f16) { setenv("TOSH_MGPU_ONESHOT_F16", saved_f16.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F16"); }
    }

    // 4. Meta load batching stress tests for n_bufs=3 and n_bufs=4 (uneven/empty shards, size==0,
    //    partial offset>0, multi-segment axis0/axis1, MIRRORED, giant row > max_dev_chunk)
    {
        ggml_backend_dev_t devs4[4] = {
            gpus[0],
            gpus[1],
            gpus.size() > 2 ? gpus[2] : cpu_dev,
            gpus.size() > 3 ? gpus[3] : cpu_dev,
        };
        for (size_t nb_devs : { (size_t) 3, (size_t) 4 }) {
            struct split_map4 {
                std::vector<std::pair<std::string, ggml_backend_meta_split_state>> entries;
            };
            auto get_split4 = [](const ggml_tensor * t, void * ud) -> ggml_backend_meta_split_state {
                const auto * m = (const split_map4 *) ud;
                for (const auto & kv : m->entries) {
                    if (kv.first == t->name) {
                        return kv.second;
                    }
                }
                ggml_backend_meta_split_state s = {};
                s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                s.nr[0] = 1;
                s.n_segments = 1;
                return s;
            };

            split_map4 sm;
            auto mk1 = [nb_devs](ggml_backend_meta_split_axis ax, const int64_t * ns) {
                ggml_backend_meta_split_state s = {};
                s.axis = ax;
                for (size_t j = 0; j < nb_devs; ++j) { s.ne[j] = ns[j]; }
                s.nr[0] = 1;
                s.n_segments = 1;
                return s;
            };
            auto mk2 = [nb_devs](ggml_backend_meta_split_axis ax, const int64_t * s0, const int64_t * s1) {
                ggml_backend_meta_split_state s = {};
                s.axis = ax;
                for (size_t j = 0; j < nb_devs; ++j) {
                    s.ne[j]           = s0[j];
                    s.ne[nb_devs + j] = s1[j];
                }
                s.nr[0] = 1; s.nr[1] = 1;
                s.n_segments = 2;
                return s;
            };

            const int64_t ax0_empty[4]  = { 128, 0, 64, 64 };
            const int64_t ax1_empty[4]  = { 64, 128, 0, 64 };
            const int64_t m0_s0[4]      = { 32, 0, 32, 64 };
            const int64_t m0_s1[4]      = { 64, 0, 64, 32 };
            const int64_t m1_s0[4]      = { 16, 32, 0, 16 };
            const int64_t m1_s1[4]      = { 32, 16, 0, 16 };
            const int64_t giant_row[4]  = { 3 * 1024 * 1024, 1024 * 1024, 1024 * 1024, 1024 * 1024 }; // dev0 row = 12 MiB > max_dev_chunk (8-10.67 MiB)

            int64_t sum_ax0 = 0, sum_ax1 = 0, sum_m0 = 0, sum_m1 = 0, sum_giant = 0;
            for (size_t j = 0; j < nb_devs; ++j) {
                sum_ax0   += ax0_empty[j];
                sum_ax1   += ax1_empty[j];
                sum_m0    += m0_s0[j] + m0_s1[j];
                sum_m1    += m1_s0[j] + m1_s1[j];
                sum_giant += giant_row[j];
            }

            sm.entries.push_back({ "ax0_emp",    mk1(GGML_BACKEND_SPLIT_AXIS_0, ax0_empty) });
            sm.entries.push_back({ "ax1_emp",    mk1(GGML_BACKEND_SPLIT_AXIS_1, ax1_empty) });
            sm.entries.push_back({ "mseg0_emp",  mk2(GGML_BACKEND_SPLIT_AXIS_0, m0_s0, m0_s1) });
            sm.entries.push_back({ "mseg1_emp",  mk2(GGML_BACKEND_SPLIT_AXIS_1, m1_s0, m1_s1) });
            sm.entries.push_back({ "giant_row",  mk1(GGML_BACKEND_SPLIT_AXIS_0, giant_row) });
            sm.entries.push_back({ "mirrored4",  [] {
                ggml_backend_meta_split_state s = {};
                s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                s.nr[0] = 1;
                s.n_segments = 1;
                return s;
            }() });

            ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs4, nb_devs, get_split4, &sm);
            ggml_backend_t meta = ggml_backend_dev_init(meta_dev, nullptr);
            ggml_context * ctx = graph_ctx(32);

            std::vector<ggml_tensor *> ts;
            auto add_t = [&](const char * name, ggml_type tp, int64_t n0, int64_t n1, int64_t n2) {
                ggml_tensor * t = ggml_new_tensor_3d(ctx, tp, n0, n1, n2);
                ggml_set_name(t, name);
                ts.push_back(t);
                return t;
            };
            add_t("ax0_emp",   GGML_TYPE_Q8_0, sum_ax0,   64, 1);
            add_t("ax1_emp",   GGML_TYPE_F32,  128, sum_ax1, 8);
            add_t("mseg0_emp", GGML_TYPE_F32,  sum_m0,    64, 1);
            add_t("mseg1_emp", GGML_TYPE_F32,  64,  sum_m1,  8);
            add_t("giant_row", GGML_TYPE_F32,  sum_giant,  2, 1);
            add_t("mirrored4", GGML_TYPE_F32,  1024,     512, 1);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, meta);
            bool all_ok = true;
            for (size_t idx = 0; idx < ts.size(); ++idx) {
                ggml_tensor * t = ts[idx];
                const size_t nb = ggml_nbytes(t);
                std::vector<uint8_t> src(nb);
                for (size_t k = 0; k < nb; ++k) {
                    src[k] = (uint8_t) ((k * 73 + idx * 31 + nb_devs * 13) & 0xff);
                }
                // exercise size==0 no-op and split offset writes
                ggml_backend_tensor_set(t, src.data(), 0, 0);
                if (std::strcmp(t->name, "ax0_emp") == 0 || std::strcmp(t->name, "mseg1_emp") == 0) {
                    const size_t half = nb / 2;
                    ggml_backend_tensor_set(t, src.data(),        0,    half);
                    ggml_backend_tensor_set(t, src.data() + half, half, nb - half);
                } else {
                    ggml_backend_tensor_set(t, src.data(), 0, nb);
                }
                std::vector<uint8_t> dst(nb, 0);
                ggml_backend_tensor_get(t, dst.data(), 0, nb);
                if (std::memcmp(src.data(), dst.data(), nb) != 0) {
                    std::printf("Meta load n_bufs=%zu %-12s: FAIL\n", nb_devs, t->name);
                    all_ok = false;
                }
            }
            std::printf("Meta load n_bufs=%zu (6 tensors incl empty-shard, size=0, giant-row): %s\n",
                nb_devs, all_ok ? "OK" : "FAIL");
            failures += all_ok ? 0 : 1;

            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_free(meta);
        }
    }

    // 5. Physical 4-GPU TP4 end-to-end Meta-backend tests:
    //    - oneshot auto-F32 (nt=1), auto-F16 (nt=4, nt=32)
    //    - hierarchical Phase-1 zero_mask skip/direct-copy + Phase-2 F16/F32 + one-way group copy + Phase-3 broadcast
    //    - non-vec4 scalar fallback in hierarchical F16 (D=6, nt=513)
    if (gpus.size() >= 4) {
        ggml_backend_dev_t devs4[4] = { gpus[0], gpus[1], gpus[2], gpus[3] };
        for (int hier_f16 = 0; hier_f16 < 2; ++hier_f16) {
            const char * old_sf16 = std::getenv("TOSH_MGPU_STAGE_F16");
            const char * old_f32  = std::getenv("TOSH_MGPU_ONESHOT_F32");
            const char * old_f16  = std::getenv("TOSH_MGPU_ONESHOT_F16");
            std::string saved_sf16 = old_sf16 ? old_sf16 : "";
            std::string saved_f32  = old_f32  ? old_f32  : "";
            std::string saved_f16  = old_f16  ? old_f16  : "";
            unsetenv("TOSH_MGPU_ONESHOT_F32");
            unsetenv("TOSH_MGPU_ONESHOT_F16");
            if (hier_f16) {
                unsetenv("TOSH_MGPU_STAGE_F16"); // default: enabled for hierarchical
            } else {
                setenv("TOSH_MGPU_STAGE_F16", "0", 1);
            }

            struct tp4_case {
                int64_t D;
                int64_t nt;
                int64_t shards[4];
                bool    expect_f16;
                const char * label;
            };
            const tp4_case cases[] = {
                { 256,   1, {  64,  64,  64,  64 }, false,           "oneshot nt=1 (auto F32)"  },
                { 256,   4, {  64,  64,  64,  64 }, true,            "oneshot nt=4 (auto F16)"  },
                { 256,  32, {  64,  64,  64,  64 }, true,            "oneshot nt=32 (auto F16)" },
                { 256, 512, {  64,  64,  64,  64 }, true,            "oneshot 131K<328K autoF16"},
                { 640, 512, {  64,  64,  64,  64 }, hier_f16 != 0,   "hier balanced 328K"       },
                { 640, 512, {   0, 128,   0, 128 }, hier_f16 != 0,   "hier leaders_zero 328K"   },
                { 640, 512, { 128,   0, 128,   0 }, hier_f16 != 0,   "hier foll_zero 328K"      },
                { 640, 512, {   0,  64,  64, 128 }, hier_f16 != 0,   "hier lead0_zero 328K"     },
                { 640, 512, {  64,   0,  64, 128 }, hier_f16 != 0,   "hier foll0_zero 328K"     },
                { 640, 512, {   0,   0, 128, 128 }, hier_f16 != 0,   "hier grp0_zero 328K"      },
                { 640, 512, { 128, 128,   0,   0 }, hier_f16 != 0,   "hier grp1_zero 328K"      },
                { 640, 512, {   0, 256,   0,   0 }, false,           "hier only_foll0 328K"     },
                { 640, 512, {   0,   0, 256,   0 }, false,           "hier only_lead1 328K"     },
            };

            struct tp4_split_ud { int64_t shards[4]; };
            tp4_split_ud ud = { { 64, 64, 64, 64 } };
            auto get_split_tp4 = [](const ggml_tensor * t, void * p) -> ggml_backend_meta_split_state {
                const auto * u = (const tp4_split_ud *) p;
                ggml_backend_meta_split_state s = {};
                if (std::strcmp(t->name, "w_up") == 0) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_1;
                    for (int j = 0; j < 4; ++j) { s.ne[j] = u->shards[j]; }
                    s.nr[0] = 1;
                    s.n_segments = 1;
                } else if (std::strcmp(t->name, "w_down") == 0) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_0;
                    for (int j = 0; j < 4; ++j) { s.ne[j] = u->shards[j]; }
                    s.nr[0] = 1;
                    s.n_segments = 1;
                } else {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                    s.nr[0] = 1;
                    s.n_segments = 1;
                }
                return s;
            };

            ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs4, 4, get_split_tp4, &ud);
            ggml_backend_t meta = ggml_backend_dev_init(meta_dev, nullptr);
            ggml_backend_t gpu0 = ggml_backend_dev_init(gpus[0], nullptr);

            for (const auto & tc : cases) {
                for (int j = 0; j < 4; ++j) { ud.shards[j] = tc.shards[j]; }
                const int64_t H = tc.shards[0] + tc.shards[1] + tc.shards[2] + tc.shards[3];

                auto run_tp4 = [&](ggml_backend_t backend) {
                    ggml_context * ctx_in = graph_ctx(32);
                    ggml_tensor * x      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.D, tc.nt);
                    ggml_tensor * w_up   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.D, H);
                    ggml_tensor * w_down = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, H, tc.D);
                    ggml_tensor * res    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.D, tc.nt);
                    ggml_set_name(x, "x");
                    ggml_set_name(w_up, "w_up");
                    ggml_set_name(w_down, "w_down");
                    ggml_set_name(res, "res");

                    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                    fill_tensor_det(x,      17);
                    fill_tensor_det(w_up,   23);
                    fill_tensor_det(w_down, 31);
                    fill_tensor_det(res,    37);

                    ggml_context * ctx = graph_ctx(32);
                    ggml_tensor * h    = ggml_mul_mat(ctx, w_up, x);
                    ggml_tensor * hs   = ggml_scale(ctx, h, 1.0f / 64.0f);
                    ggml_tensor * part = ggml_mul_mat(ctx, w_down, hs);
                    ggml_tensor * out  = ggml_add(ctx, part, res);
                    ggml_set_output(out);

                    ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                    ggml_build_forward_expand(gf, out);

                    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                    ggml_gallocr_alloc_graph(galloc, gf);
                    ggml_backend_graph_compute(backend, gf);

                    std::vector<float> vals((size_t) ggml_nelements(out));
                    ggml_backend_tensor_get(out, vals.data(), 0, ggml_nbytes(out));

                    ggml_gallocr_free(galloc);
                    ggml_free(ctx_gf);
                    ggml_free(ctx);
                    ggml_backend_buffer_free(buf_in);
                    ggml_free(ctx_in);
                    return vals;
                };

                const auto g  = run_tp4(meta);
                const auto g1 = run_tp4(gpu0);
                const auto c  = run_tp4(cpu);
                float max_rel_cpu = 0.0f;
                float max_rel_gpu = 0.0f;
                bool finite = true;
                for (size_t k = 0; k < g.size(); ++k) {
                    if (!std::isfinite(g[k])) { finite = false; break; }
                    max_rel_cpu = std::max(max_rel_cpu, std::fabs(g[k] - c[k])  / std::max(1.0f, std::fabs(c[k])));
                    max_rel_gpu = std::max(max_rel_gpu, std::fabs(g[k] - g1[k]) / std::max(1.0f, std::fabs(g1[k])));
                }
                // mul_mm on wave64 uses fp16 accumulation for nt>=32; compare strictly against 1-GPU Metal too
                const float tol_cpu = (tc.expect_f16 || tc.nt >= 32) ? 1.5e-2f : 1e-4f;
                const float tol_gpu = tc.expect_f16 ? 5e-3f : 1e-4f;
                const bool ok = finite && max_rel_cpu <= tol_cpu && max_rel_gpu <= tol_gpu;
                std::printf("TP4[%s] %-26s: vs_gpu=%.6g (<=%.4g) vs_cpu=%.6g (<=%.4g): %s\n",
                    hier_f16 ? "hier-F16" : "hier-F32", tc.label, max_rel_gpu, tol_gpu, max_rel_cpu, tol_cpu, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;
            }

            // Force hierarchical on non-vec4 D=6 nt=513 (3078 elems) via TOSH_MGPU_PEER_MIN_ELEMS=0
            {
                const char * old_pme = std::getenv("TOSH_MGPU_PEER_MIN_ELEMS");
                std::string saved_pme = old_pme ? old_pme : "";
                setenv("TOSH_MGPU_PEER_MIN_ELEMS", "0", 1);
                ggml_backend_t meta_nv4 = ggml_backend_dev_init(meta_dev, nullptr);
                if (old_pme) { setenv("TOSH_MGPU_PEER_MIN_ELEMS", saved_pme.c_str(), 1); } else { unsetenv("TOSH_MGPU_PEER_MIN_ELEMS"); }

                const tp4_case tc = { 6, 513, { 64, 64, 64, 64 }, hier_f16 != 0, "hier non_vec4 D=6 nt=513" };
                for (int j = 0; j < 4; ++j) { ud.shards[j] = tc.shards[j]; }
                const int64_t H = 256;
                auto run_nv4 = [&](ggml_backend_t backend) {
                    ggml_context * ctx_in = graph_ctx(32);
                    ggml_tensor * x      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.D, tc.nt);
                    ggml_tensor * w_up   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.D, H);
                    ggml_tensor * w_down = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, H, tc.D);
                    ggml_tensor * res    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.D, tc.nt);
                    ggml_set_name(x, "x");
                    ggml_set_name(w_up, "w_up");
                    ggml_set_name(w_down, "w_down");
                    ggml_set_name(res, "res");
                    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                    fill_tensor_det(x,      17);
                    fill_tensor_det(w_up,   23);
                    fill_tensor_det(w_down, 31);
                    fill_tensor_det(res,    37);
                    ggml_context * ctx = graph_ctx(32);
                    ggml_tensor * h    = ggml_mul_mat(ctx, w_up, x);
                    ggml_tensor * hs   = ggml_scale(ctx, h, 1.0f / 64.0f);
                    ggml_tensor * part = ggml_mul_mat(ctx, w_down, hs);
                    ggml_tensor * out  = ggml_add(ctx, part, res);
                    ggml_set_output(out);
                    ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                    ggml_build_forward_expand(gf, out);
                    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                    ggml_gallocr_alloc_graph(galloc, gf);
                    ggml_backend_graph_compute(backend, gf);
                    std::vector<float> vals((size_t) ggml_nelements(out));
                    ggml_backend_tensor_get(out, vals.data(), 0, ggml_nbytes(out));
                    ggml_gallocr_free(galloc);
                    ggml_free(ctx_gf);
                    ggml_free(ctx);
                    ggml_backend_buffer_free(buf_in);
                    ggml_free(ctx_in);
                    return vals;
                };
                const auto g  = run_nv4(meta_nv4);
                const auto g1 = run_nv4(gpu0);
                const auto c  = run_nv4(cpu);
                float max_rel_cpu = 0.0f, max_rel_gpu = 0.0f;
                bool finite = true;
                for (size_t k = 0; k < g.size(); ++k) {
                    if (!std::isfinite(g[k])) { finite = false; break; }
                    max_rel_cpu = std::max(max_rel_cpu, std::fabs(g[k] - c[k])  / std::max(1.0f, std::fabs(c[k])));
                    max_rel_gpu = std::max(max_rel_gpu, std::fabs(g[k] - g1[k]) / std::max(1.0f, std::fabs(g1[k])));
                }
                const float tol_cpu = 1.5e-2f;
                const float tol_gpu = tc.expect_f16 ? 5e-3f : 1e-4f;
                const bool ok = finite && max_rel_cpu <= tol_cpu && max_rel_gpu <= tol_gpu;
                std::printf("TP4[%s] %-26s: vs_gpu=%.6g (<=%.4g) vs_cpu=%.6g (<=%.4g): %s\n",
                    hier_f16 ? "hier-F16" : "hier-F32", tc.label, max_rel_gpu, tol_gpu, max_rel_cpu, tol_cpu, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;
                ggml_backend_free(meta_nv4);
            }

            ggml_backend_free(gpu0);
            ggml_backend_free(meta);

            if (old_sf16) { setenv("TOSH_MGPU_STAGE_F16", saved_sf16.c_str(), 1); } else { unsetenv("TOSH_MGPU_STAGE_F16"); }
            if (old_f32)  { setenv("TOSH_MGPU_ONESHOT_F32", saved_f32.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F32"); }
            if (old_f16)  { setenv("TOSH_MGPU_ONESHOT_F16", saved_f16.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F16"); }
        }

        // 5b. Multi-layer single-graph alternating zero_mask (balanced <-> grp0_zero <-> grp1_zero <-> leaders_zero <-> only_foll0)
        //     plus dynamic tmp_f16 growth on one comm_ctx without intervening sync, verifying cross-path link ordering.
        {
            const char * old_sf16 = std::getenv("TOSH_MGPU_STAGE_F16");
            const char * old_f32  = std::getenv("TOSH_MGPU_ONESHOT_F32");
            const char * old_f16  = std::getenv("TOSH_MGPU_ONESHOT_F16");
            std::string saved_sf16 = old_sf16 ? old_sf16 : "";
            std::string saved_f32  = old_f32  ? old_f32  : "";
            std::string saved_f16  = old_f16  ? old_f16  : "";
            unsetenv("TOSH_MGPU_STAGE_F16");
            unsetenv("TOSH_MGPU_ONESHOT_F32");
            unsetenv("TOSH_MGPU_ONESHOT_F16");

            struct ml_ud {
                int64_t layer_shards[6][4];
            };
            ml_ud ud = {{
                {  64,  64,  64,  64 }, // L0: balanced (exchange_reduce F16)
                {   0,   0, 128, 128 }, // L1: grp0_zero (cpy_xdev_async 2->0)
                {  64,  64,  64,  64 }, // L2: balanced (exchange_reduce F16)
                { 128, 128,   0,   0 }, // L3: grp1_zero (cpy_xdev_async 0->2)
                {   0, 128,   0, 128 }, // L4: leaders_zero (phase-1 copy + exchange_reduce F16)
                {   0, 256,   0,   0 }, // L5: only_foll0 (phase-1 copy + cpy_xdev_async + phase-3)
            }};
            auto get_split_ml = [](const ggml_tensor * t, void * p) -> ggml_backend_meta_split_state {
                const auto * u = (const ml_ud *) p;
                ggml_backend_meta_split_state s = {};
                int li = -1;
                if (std::sscanf(t->name, "w_up_%d", &li) == 1 && li >= 0 && li < 6) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_1;
                    for (int j = 0; j < 4; ++j) { s.ne[j] = u->layer_shards[li][j]; }
                    s.nr[0] = 1;
                    s.n_segments = 1;
                    return s;
                }
                if (std::sscanf(t->name, "w_dn_%d", &li) == 1 && li >= 0 && li < 6) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_0;
                    for (int j = 0; j < 4; ++j) { s.ne[j] = u->layer_shards[li][j]; }
                    s.nr[0] = 1;
                    s.n_segments = 1;
                    return s;
                }
                s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                s.nr[0] = 1;
                s.n_segments = 1;
                return s;
            };

            ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs4, 4, get_split_ml, &ud);
            ggml_backend_t meta = ggml_backend_dev_init(meta_dev, nullptr);
            ggml_backend_t gpu0 = ggml_backend_dev_init(gpus[0], nullptr);

            auto run_ml = [&](ggml_backend_t backend, int64_t D, int64_t nt) {
                ggml_context * ctx_in = graph_ctx(64);
                ggml_tensor * x = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, nt);
                ggml_set_name(x, "x");
                ggml_tensor * w_up[6] = {};
                ggml_tensor * w_dn[6] = {};
                char name[32];
                for (int li = 0; li < 6; ++li) {
                    w_up[li] = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, 256);
                    w_dn[li] = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 256, D);
                    std::snprintf(name, sizeof(name), "w_up_%d", li);
                    ggml_set_name(w_up[li], name);
                    std::snprintf(name, sizeof(name), "w_dn_%d", li);
                    ggml_set_name(w_dn[li], name);
                }
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_tensor_det(x, 11);
                for (int li = 0; li < 6; ++li) {
                    fill_tensor_det(w_up[li], 101 + li * 7);
                    fill_tensor_det(w_dn[li], 211 + li * 13);
                }

                ggml_context * ctx = graph_ctx(128);
                ggml_tensor * cur = x;
                for (int li = 0; li < 6; ++li) {
                    ggml_tensor * h  = ggml_mul_mat(ctx, w_up[li], cur);
                    ggml_tensor * hs = ggml_scale(ctx, h, 1.0f / (float) D);
                    ggml_tensor * p  = ggml_mul_mat(ctx, w_dn[li], hs);
                    ggml_tensor * ps = ggml_scale(ctx, p, 1.0f / 256.0f);
                    cur = ggml_add(ctx, cur, ps);
                }
                ggml_set_output(cur);

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, cur);

                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> vals((size_t) ggml_nelements(cur));
                ggml_backend_tensor_get(cur, vals.data(), 0, ggml_nbytes(cur));

                ggml_gallocr_free(galloc);
                ggml_free(ctx_gf);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return vals;
            };

            // run D=640 (327680 elems) then D=1024 (524288 elems) on the same meta comm_ctx to exercise tmp_f16 growth + alternating link sync
            for (int64_t D : { (int64_t) 640, (int64_t) 1024 }) {
                const auto g  = run_ml(meta, D, 512);
                const auto g1 = run_ml(gpu0, D, 512);
                float max_rel = 0.0f;
                bool finite = true;
                for (size_t k = 0; k < g.size(); ++k) {
                    if (!std::isfinite(g[k])) { finite = false; break; }
                    max_rel = std::max(max_rel, std::fabs(g[k] - g1[k]) / std::max(1.0f, std::fabs(g1[k])));
                }
                const bool ok = finite && max_rel <= 5e-3f;
                std::printf("TP4[hier-F16] 6-layer alternating zmask D=%lld nt=512: vs_gpu=%.6g (<=0.005): %s\n",
                    (long long) D, max_rel, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;
            }

            ggml_backend_free(gpu0);
            ggml_backend_free(meta);

            if (old_sf16) { setenv("TOSH_MGPU_STAGE_F16", saved_sf16.c_str(), 1); } else { unsetenv("TOSH_MGPU_STAGE_F16"); }
            if (old_f32)  { setenv("TOSH_MGPU_ONESHOT_F32", saved_f32.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F32"); }
            if (old_f16)  { setenv("TOSH_MGPU_ONESHOT_F16", saved_f16.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F16"); }
        }

        // 5c. Flat butterfly F16 on physical 4 GPUs (TOSH_MGPU_HIERARCHICAL=0 TOSH_MGPU_STAGE_F16=1)
        {
            const char * old_hier = std::getenv("TOSH_MGPU_HIERARCHICAL");
            const char * old_sf16 = std::getenv("TOSH_MGPU_STAGE_F16");
            std::string saved_hier = old_hier ? old_hier : "";
            std::string saved_sf16 = old_sf16 ? old_sf16 : "";
            setenv("TOSH_MGPU_HIERARCHICAL", "0", 1);
            setenv("TOSH_MGPU_STAGE_F16", "1", 1);

            struct fb_ud { int64_t shards[4]; };
            fb_ud ud = { { 64, 64, 64, 64 } };
            auto get_split_fb = [](const ggml_tensor * t, void * p) -> ggml_backend_meta_split_state {
                const auto * u = (const fb_ud *) p;
                ggml_backend_meta_split_state s = {};
                if (std::strcmp(t->name, "w_up") == 0) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_1;
                    for (int j = 0; j < 4; ++j) { s.ne[j] = u->shards[j]; }
                } else if (std::strcmp(t->name, "w_down") == 0) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_0;
                    for (int j = 0; j < 4; ++j) { s.ne[j] = u->shards[j]; }
                } else {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                }
                s.nr[0] = 1;
                s.n_segments = 1;
                return s;
            };

            ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs4, 4, get_split_fb, &ud);
            ggml_backend_t meta = ggml_backend_dev_init(meta_dev, nullptr);
            ggml_backend_t gpu0 = ggml_backend_dev_init(gpus[0], nullptr);

            const int64_t patterns[2][4] = { { 64, 64, 64, 64 }, { 0, 128, 0, 128 } };
            const char *  plabels[2]     = { "balanced", "leaders_zero" };
            for (int pi = 0; pi < 2; ++pi) {
                for (int j = 0; j < 4; ++j) { ud.shards[j] = patterns[pi][j]; }
                auto run_fb = [&](ggml_backend_t backend) {
                    ggml_context * ctx_in = graph_ctx(32);
                    ggml_tensor * x      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 640, 512);
                    ggml_tensor * w_up   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 640, 256);
                    ggml_tensor * w_down = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 256, 640);
                    ggml_tensor * res    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 640, 512);
                    ggml_set_name(x, "x");
                    ggml_set_name(w_up, "w_up");
                    ggml_set_name(w_down, "w_down");
                    ggml_set_name(res, "res");
                    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                    fill_tensor_det(x, 19);
                    fill_tensor_det(w_up, 29);
                    fill_tensor_det(w_down, 41);
                    fill_tensor_det(res, 43);

                    ggml_context * ctx = graph_ctx(32);
                    ggml_tensor * h    = ggml_mul_mat(ctx, w_up, x);
                    ggml_tensor * hs   = ggml_scale(ctx, h, 1.0f / 64.0f);
                    ggml_tensor * part = ggml_mul_mat(ctx, w_down, hs);
                    ggml_tensor * out  = ggml_add(ctx, part, res);
                    ggml_set_output(out);

                    ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                    ggml_build_forward_expand(gf, out);

                    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                    ggml_gallocr_alloc_graph(galloc, gf);
                    ggml_backend_graph_compute(backend, gf);

                    std::vector<float> vals((size_t) ggml_nelements(out));
                    ggml_backend_tensor_get(out, vals.data(), 0, ggml_nbytes(out));

                    ggml_gallocr_free(galloc);
                    ggml_free(ctx_gf);
                    ggml_free(ctx);
                    ggml_backend_buffer_free(buf_in);
                    ggml_free(ctx_in);
                    return vals;
                };
                const auto g  = run_fb(meta);
                const auto g1 = run_fb(gpu0);
                float max_rel = 0.0f;
                bool finite = true;
                for (size_t k = 0; k < g.size(); ++k) {
                    if (!std::isfinite(g[k])) { finite = false; break; }
                    max_rel = std::max(max_rel, std::fabs(g[k] - g1[k]) / std::max(1.0f, std::fabs(g1[k])));
                }
                const bool ok = finite && max_rel <= 5e-3f;
                std::printf("TP4[flat-F16] %-14s nt=512: vs_gpu=%.6g (<=0.005): %s\n",
                    plabels[pi], max_rel, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;
            }

            ggml_backend_free(gpu0);
            ggml_backend_free(meta);

            if (old_hier) { setenv("TOSH_MGPU_HIERARCHICAL", saved_hier.c_str(), 1); } else { unsetenv("TOSH_MGPU_HIERARCHICAL"); }
            if (old_sf16) { setenv("TOSH_MGPU_STAGE_F16", saved_sf16.c_str(), 1); } else { unsetenv("TOSH_MGPU_STAGE_F16"); }
        }

        // 5d. Pack 4B: multi-layer (6 layers > FUSE_BATCH=4) fused pl_pub + shared-expert deferred wait overlap
        //     + tosh_gate_add_f32 (3-op and 4-op, y and r) + non-folded multi-consumer overlap + mirrored sampling
        {
            struct p4b_ud { int64_t shards[4]; };
            p4b_ud ud = { { 64, 64, 64, 64 } };
            auto get_split_p4b = [](const ggml_tensor * t, void * p) -> ggml_backend_meta_split_state {
                const auto * u = (const p4b_ud *) p;
                ggml_backend_meta_split_state s = {};
                if (std::strncmp(t->name, "w_up_", 5) == 0) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_1;
                    for (int j = 0; j < 4; ++j) { s.ne[j] = u->shards[j]; }
                } else if (std::strncmp(t->name, "w_dn_", 5) == 0) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_0;
                    for (int j = 0; j < 4; ++j) { s.ne[j] = u->shards[j]; }
                } else {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                }
                s.nr[0] = 1;
                s.n_segments = 1;
                return s;
            };

            ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs4, 4, get_split_p4b, &ud);
            ggml_backend_t meta = ggml_backend_dev_init(meta_dev, nullptr);
            ggml_backend_t gpu0 = ggml_backend_dev_init(gpus[0], nullptr);

            const int64_t D = 256, H = 256, V = 1024;
            for (int64_t nt : { (int64_t) 1, (int64_t) 4 }) {
                auto run_p4b = [&](ggml_backend_t backend, std::vector<int32_t> & out_top_ids, std::vector<float> & out_top_vals, int32_t & out_argmax) {
                    ggml_context * ctx_in = graph_ctx(128);
                    ggml_tensor * x = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, nt);
                    ggml_set_name(x, "x");
                    ggml_tensor * w_up[6] = {}, * w_dn[6] = {}, * w_sh[6] = {}, * w_g[6] = {};
                    char nm[32];
                    for (int li = 0; li < 6; ++li) {
                        w_up[li] = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, H);
                        w_dn[li] = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, H, D);
                        w_sh[li] = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, D);
                        w_g[li]  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, 1);
                        std::snprintf(nm, sizeof(nm), "w_up_%d", li); ggml_set_name(w_up[li], nm);
                        std::snprintf(nm, sizeof(nm), "w_dn_%d", li); ggml_set_name(w_dn[li], nm);
                        std::snprintf(nm, sizeof(nm), "w_sh_%d", li); ggml_set_name(w_sh[li], nm);
                        std::snprintf(nm, sizeof(nm), "w_g_%d",  li); ggml_set_name(w_g[li],  nm);
                    }
                    ggml_tensor * w_out = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, V);
                    ggml_set_name(w_out, "w_out_mirrored");

                    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                    fill_tensor_det(x, 13);
                    for (int li = 0; li < 6; ++li) {
                        fill_tensor_det(w_up[li], 31 + li * 11);
                        fill_tensor_det(w_dn[li], 61 + li * 17);
                        fill_tensor_det(w_sh[li], 97 + li * 19);
                        fill_tensor_det(w_g[li],  131 + li * 7);
                    }
                    fill_tensor_det(w_out, 211);

                    ggml_context * ctx = graph_ctx(256);
                    ggml_tensor * cur = x;
                    for (int li = 0; li < 6; ++li) {
                        ggml_tensor * h  = ggml_mul_mat(ctx, w_up[li], cur);
                        ggml_tensor * hs = ggml_scale(ctx, h, 1.0f / (float) D);
                        ggml_tensor * p  = ggml_mul_mat(ctx, w_dn[li], hs);
                        ggml_tensor * ps = ggml_scale(ctx, p, 1.0f / (float) H);

                        // independent shared-expert work before consuming ps -> exercises deferred wait overlap
                        ggml_tensor * sh = ggml_scale(ctx, ggml_mul_mat(ctx, w_sh[li], cur), 1.0f / (float) D);
                        ggml_tensor * gt = ggml_scale(ctx, ggml_mul_mat(ctx, w_g[li], cur), 1.0f / (float) D);
                        ggml_tensor * sg = ggml_sigmoid(ctx, gt);
                        ggml_tensor * ml = ggml_mul(ctx, sh, sg);

                        if (li == 4) {
                            // two consumers of ps after sh -> exercises non-folded (arm == false) deferred wait overlap
                            ggml_tensor * a1 = ggml_add(ctx, ml, ps);
                            ggml_tensor * a2 = ggml_scale(ctx, ps, 0.25f);
                            cur = ggml_add(ctx, a1, a2);
                        } else if (li % 3 == 0) {
                            // 3-op gate_add with fb_residual on y
                            cur = ggml_add(ctx, ml, ps);
                        } else if (li % 3 == 1) {
                            // 4-op gate_add with fb_residual on y
                            ggml_tensor * a1 = ggml_add(ctx, ml, ps);
                            cur = ggml_add(ctx, a1, cur);
                        } else {
                            // 4-op gate_add with fb_residual on r
                            ggml_tensor * a1 = ggml_add(ctx, ml, cur);
                            cur = ggml_add(ctx, a1, ps);
                        }
                    }

                    // mirrored output projection + backend sampling ops (pad, view, top_k, get_rows, argmax, softmax, cumsum)
                    ggml_tensor * logits = ggml_mul_mat(ctx, w_out, cur);
                    ggml_tensor * lpad   = ggml_pad(ctx, logits, 0, 1, 0, 0);
                    ggml_tensor * lrow   = ggml_view_1d(ctx, lpad, V, (size_t) (nt - 1) * lpad->nb[1]);
                    ggml_tensor * topk   = ggml_top_k(ctx, lrow, 10);
                    ggml_tensor * l2d    = ggml_reshape_2d(ctx, lrow, 1, V);
                    ggml_tensor * topv   = ggml_get_rows(ctx, l2d, topk);
                    ggml_tensor * probs  = ggml_soft_max(ctx, ggml_reshape_1d(ctx, topv, 10));
                    ggml_tensor * csum   = ggml_cumsum(ctx, probs);
                    ggml_tensor * best   = ggml_argmax(ctx, lrow);
                    ggml_set_output(cur);
                    ggml_set_output(topk);
                    ggml_set_output(csum);
                    ggml_set_output(best);

                    ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                    ggml_build_forward_expand(gf, cur);
                    ggml_build_forward_expand(gf, topk);
                    ggml_build_forward_expand(gf, csum);
                    ggml_build_forward_expand(gf, best);

                    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                    ggml_gallocr_alloc_graph(galloc, gf);
                    ggml_backend_graph_compute(backend, gf);

                    std::vector<float> vals((size_t) ggml_nelements(cur));
                    out_top_ids.resize(10);
                    out_top_vals.resize(10);
                    ggml_backend_tensor_get(cur,  vals.data(),         0, ggml_nbytes(cur));
                    ggml_backend_tensor_get(topk, out_top_ids.data(),  0, ggml_nbytes(topk));
                    ggml_backend_tensor_get(csum, out_top_vals.data(), 0, ggml_nbytes(csum));
                    ggml_backend_tensor_get(best, &out_argmax,         0, ggml_nbytes(best));

                    ggml_gallocr_free(galloc);
                    ggml_free(ctx_gf);
                    ggml_free(ctx);
                    ggml_backend_buffer_free(buf_in);
                    ggml_free(ctx_in);
                    return vals;
                };

                std::vector<int32_t> id_m, id_g1;
                std::vector<float>   cs_m, cs_g1;
                int32_t arg_m = -1, arg_g1 = -1;
                const auto g  = run_p4b(meta, id_m, cs_m, arg_m);
                const auto g1 = run_p4b(gpu0, id_g1, cs_g1, arg_g1);
                float max_rel = 0.0f;
                bool finite = true;
                for (size_t k = 0; k < g.size(); ++k) {
                    if (!std::isfinite(g[k])) { finite = false; break; }
                    max_rel = std::max(max_rel, std::fabs(g[k] - g1[k]) / std::max(1.0f, std::fabs(g1[k])));
                }
                float cs_diff = 0.0f;
                for (size_t k = 0; k < cs_m.size(); ++k) {
                    if (!std::isfinite(cs_m[k])) { finite = false; break; }
                    cs_diff = std::max(cs_diff, std::fabs(cs_m[k] - cs_g1[k]));
                }
                const float tol = nt >= 4 ? 5e-3f : 5e-4f;
                const bool ids_ok = (arg_m == arg_g1) && (id_m == id_g1);
                const bool ok = finite && max_rel <= tol && cs_diff <= 1e-2f && ids_ok;
                std::printf("TP4[pack4b] 6-layer ovlp+fuse+sample nt=%lld: vs_gpu=%.6g (<=%.4g) csum=%.4g arg=%d/%d ids=%d: %s\n",
                    (long long) nt, max_rel, tol, cs_diff, arg_m, arg_g1, ids_ok ? 1 : 0, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;
            }

            // pad of an empty [V, 0] tensor on Meta BEFORE first consumer of a pending fb_residual
            // (exercises fb_residual_before overlap scan against an empty NULL-buffer source)
            {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * x0    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, 1);
                ggml_tensor * w_up0 = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, H);
                ggml_tensor * w_dn0 = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, H, D);
                ggml_set_name(x0,    "x");
                ggml_set_name(w_up0, "w_up_0");
                ggml_set_name(w_dn0, "w_dn_0");
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, meta);
                fill_tensor_det(x0,    19);
                fill_tensor_det(w_up0, 37);
                fill_tensor_det(w_dn0, 73);

                ggml_context * ctx = graph_ctx(32);
                ggml_tensor * h  = ggml_scale(ctx, ggml_mul_mat(ctx, w_up0, x0), 1.0f / (float) D);
                ggml_tensor * ps = ggml_scale(ctx, ggml_mul_mat(ctx, w_dn0, h),  1.0f / (float) H);
                ggml_tensor * empty_logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, 0);
                ggml_tensor * padded = ggml_pad(ctx, empty_logits, 0, 1, 0, 0);
                ggml_tensor * row0   = ggml_view_1d(ctx, padded, V, 0);
                ggml_tensor * out_y  = ggml_add(ctx, ps, x0);
                ggml_set_output(row0);
                ggml_set_output(out_y);

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                // expand ps first so the allreduce boundary runs before subgraph 1, then row0 before out_y
                ggml_build_forward_expand(gf, ps);
                ggml_build_forward_expand(gf, row0);
                ggml_build_forward_expand(gf, out_y);

                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(meta));
                ggml_gallocr_alloc_graph(galloc, gf);
                ggml_backend_graph_compute(meta, gf);

                std::vector<float> got((size_t) V, 1.0f);
                std::vector<float> got_y((size_t) D, 0.0f);
                ggml_backend_tensor_get(row0,  got.data(),   0, ggml_nbytes(row0));
                ggml_backend_tensor_get(out_y, got_y.data(), 0, ggml_nbytes(out_y));
                bool all_zero = true;
                for (float v : got) {
                    if (v != 0.0f) { all_zero = false; break; }
                }
                bool y_finite = true;
                for (float v : got_y) {
                    if (!std::isfinite(v)) { y_finite = false; break; }
                }
                const bool ok = all_zero && y_finite;
                std::printf("TP4[pack4b] pad empty [V,0]->[V,1] after AR on Meta: all_zero=%d y_finite=%d: %s\n",
                    all_zero ? 1 : 0, y_finite ? 1 : 0, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;

                ggml_gallocr_free(galloc);
                ggml_free(ctx_gf);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
            }

            // 4-op tosh_gate_add with unaligned r (offs % 16 == 4) must safely fall back
            {
                ggml_context * ctx = graph_ctx(32);
                ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, 2);
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 2);
                ggml_tensor * y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 2);
                ggml_tensor * r_base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D * 2 + 1);
                ggml_tensor * r_ua   = ggml_view_2d(ctx, r_base, D, 2, (size_t) D * sizeof(float), sizeof(float));
                ggml_tensor * sg = ggml_sigmoid(ctx, g);
                ggml_tensor * ml = ggml_mul(ctx, x, sg);
                ggml_tensor * a1 = ggml_add(ctx, y, ml);
                ggml_tensor * a2 = ggml_add(ctx, a1, r_ua);
                ggml_set_output(a2);

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, a2);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu0);
                std::vector<float> gv = { 0.3f, -0.7f };
                std::vector<float> xv((size_t) D * 2), yv((size_t) D * 2), rbv((size_t) D * 2 + 1);
                for (size_t k = 0; k < xv.size(); ++k) {
                    xv[k] = 0.5f * std::sin(0.03f * (float) (k + 1));
                    yv[k] = 0.4f * std::cos(0.05f * (float) (k + 1));
                }
                for (size_t k = 0; k < rbv.size(); ++k) {
                    rbv[k] = 0.3f * std::sin(0.07f * (float) (k + 1));
                }
                ggml_backend_tensor_set(g,      gv.data(),  0, gv.size() * sizeof(float));
                ggml_backend_tensor_set(x,      xv.data(),  0, xv.size() * sizeof(float));
                ggml_backend_tensor_set(y,      yv.data(),  0, yv.size() * sizeof(float));
                ggml_backend_tensor_set(r_base, rbv.data(), 0, rbv.size() * sizeof(float));

                ggml_backend_graph_compute(gpu0, gf);
                std::vector<float> got((size_t) D * 2);
                ggml_backend_tensor_get(a2, got.data(), 0, got.size() * sizeof(float));
                float max_err = 0.0f;
                for (size_t k = 0; k < got.size(); ++k) {
                    const float s = 1.0f / (1.0f + std::exp(-gv[k / (size_t) D]));
                    const float ref = yv[k] + xv[k] * s + rbv[k + 1];
                    max_err = std::max(max_err, std::fabs(got[k] - ref));
                }
                const bool ok = std::isfinite(max_err) && max_err < 1e-5f;
                std::printf("TP4[pack4b] gate_add4 unaligned r fallback: max_err=%.6g: %s\n",
                    max_err, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;

                ggml_backend_buffer_free(buf);
                ggml_free(ctx_gf);
                ggml_free(ctx);
            }

            ggml_backend_free(gpu0);
            ggml_backend_free(meta);
        }
    }

    // 6. Env parsing, element-threshold TP4 collective policy, precision decoupling, and pl_v4 add_inplace checks
    {
        const char * old_pmb = std::getenv("TOSH_MGPU_PEER_MIN_BATCH");
        const char * old_pme = std::getenv("TOSH_MGPU_PEER_MIN_ELEMS");
        const char * old_f32 = std::getenv("TOSH_MGPU_ONESHOT_F32");
        const char * old_f16 = std::getenv("TOSH_MGPU_ONESHOT_F16");
        std::string saved_pmb = old_pmb ? old_pmb : "";
        std::string saved_pme = old_pme ? old_pme : "";
        std::string saved_f32 = old_f32 ? old_f32 : "";
        std::string saved_f16 = old_f16 ? old_f16 : "";

        bool ok = true;
        unsetenv("TOSH_MGPU_PEER_MIN_BATCH");
        unsetenv("TOSH_MGPU_PEER_MIN_ELEMS");
        unsetenv("TOSH_MGPU_ONESHOT_F32");
        unsetenv("TOSH_MGPU_ONESHOT_F16");
        ok &= ggml_metal_peer_min_batch_for(2, true)  == 32;
        ok &= ggml_metal_peer_min_batch_for(2, false) == 32;
        ok &= ggml_metal_peer_min_batch_for(4, true)  == 128;
        ok &= ggml_metal_peer_min_batch_for(4, false) == 128;
        ok &= ggml_metal_peer_min_elems_for(2)        == -1;
        ok &= ggml_metal_peer_min_elems_for(4)        == 327680;
        ok &= ggml_metal_peer_min_batch_cpy()         == 128;
        ok &= ggml_metal_oneshot_f16_active()         == direct_oneshot_enabled;

        // Precision policy (ONESHOT_F32 / per-model hint) must not alter collective size threshold
        ok &= ggml_metal_oneshot_f16_mode_for(false)  == -1;
        ok &= ggml_metal_oneshot_f16_mode_for(true)   ==  0;

        setenv("TOSH_MGPU_ONESHOT_F32", "1", 1);
        ok &= !ggml_metal_oneshot_f16_active();
        ok &= ggml_metal_oneshot_f16_mode_for(false)  ==  0;
        ok &= ggml_metal_oneshot_f16_mode_for(true)   ==  0;
        ok &= ggml_metal_peer_min_elems_for(4)        == 327680;
        ok &= ggml_metal_peer_min_batch_for(4, false) == 128;

        // TOSH_MGPU_ONESHOT_F32=0 explicitly opts out of per-model FP32 hint -> auto-f16 batch>=4
        setenv("TOSH_MGPU_ONESHOT_F32", "0", 1);
        ok &= ggml_metal_oneshot_f16_active()         == direct_oneshot_enabled;
        ok &= ggml_metal_oneshot_f16_mode_for(false)  == -1;
        ok &= ggml_metal_oneshot_f16_mode_for(true)   == -1;
        unsetenv("TOSH_MGPU_ONESHOT_F32");

        setenv("TOSH_MGPU_PEER_MIN_BATCH", "", 1);
        setenv("TOSH_MGPU_PEER_MIN_ELEMS", "", 1);
        setenv("TOSH_MGPU_ONESHOT_F32", "", 1);
        setenv("TOSH_MGPU_ONESHOT_F16", "", 1);
        ok &= ggml_metal_peer_min_elems_for(4)        == 327680;
        ok &= ggml_metal_peer_min_batch_for(4, true)  == 128;
        ok &= ggml_metal_peer_min_batch_cpy()         == 128;
        ok &= ggml_metal_oneshot_f16_active()         == direct_oneshot_enabled;
        ok &= ggml_metal_oneshot_f16_mode_for(false)  == -1;
        ok &= ggml_metal_oneshot_f16_mode_for(true)   ==  0;

        setenv("TOSH_MGPU_ONESHOT_F16", "0", 1);
        ok &= !ggml_metal_oneshot_f16_active();
        ok &= ggml_metal_oneshot_f16_mode_for(false)  ==  0;
        ok &= ggml_metal_oneshot_f16_mode_for(true)   ==  0;
        setenv("TOSH_MGPU_ONESHOT_F16", "1", 1);
        ok &= ggml_metal_oneshot_f16_active()         == direct_oneshot_enabled;
        ok &= ggml_metal_oneshot_f16_mode_for(false)  ==  1;
        ok &= ggml_metal_oneshot_f16_mode_for(true)   ==  1;
        // ONESHOT_F32=1 takes precedence over ONESHOT_F16=1; ONESHOT_F32=0 defers to ONESHOT_F16=0/1
        setenv("TOSH_MGPU_ONESHOT_F32", "1", 1);
        ok &= ggml_metal_oneshot_f16_mode_for(false)  ==  0;
        ok &= ggml_metal_oneshot_f16_mode_for(true)   ==  0;
        setenv("TOSH_MGPU_ONESHOT_F32", "0", 1);
        ok &= ggml_metal_oneshot_f16_mode_for(false)  ==  1;
        ok &= ggml_metal_oneshot_f16_mode_for(true)   ==  1;
        setenv("TOSH_MGPU_ONESHOT_F16", "0", 1);
        ok &= ggml_metal_oneshot_f16_mode_for(false)  ==  0;
        ok &= ggml_metal_oneshot_f16_mode_for(true)   ==  0;
        unsetenv("TOSH_MGPU_ONESHOT_F32");
        unsetenv("TOSH_MGPU_ONESHOT_F16");

        // Backward-compatible row-count override disables element gate when PEER_MIN_ELEMS is unset
        setenv("TOSH_MGPU_PEER_MIN_BATCH", "256", 1);
        ok &= ggml_metal_peer_min_elems_for(4)        == -1;
        ok &= ggml_metal_peer_min_batch_for(4, true)  == 256;
        ok &= ggml_metal_peer_min_batch_cpy()         == 256;
        setenv("TOSH_MGPU_PEER_MIN_BATCH", "-5", 1);
        ok &= ggml_metal_peer_min_elems_for(4)        == -1;
        ok &= ggml_metal_peer_min_batch_for(4, true)  == 0;
        ok &= ggml_metal_peer_min_batch_cpy()         == 0;

        // Explicit PEER_MIN_ELEMS takes precedence over PEER_MIN_BATCH
        setenv("TOSH_MGPU_PEER_MIN_ELEMS", "262144", 1);
        ok &= ggml_metal_peer_min_elems_for(4) == 262144;
        ok &= ggml_metal_peer_min_elems_for(2) == 262144;
        setenv("TOSH_MGPU_PEER_MIN_ELEMS", "-7", 1);
        ok &= ggml_metal_peer_min_elems_for(4) == 0;

        // Collective prefer_events predicate boundary checks across model widths
        {
            ggml_context * c = graph_ctx(16);
            ggml_tensor * t_q4_128  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, 128); // 262144 < 327680
            ggml_tensor * t_q38_64  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 5120,  64); // 327680 >= 327680
            ggml_tensor * t_nc_lat  = ggml_new_tensor_2d(c, GGML_TYPE_F32,  768, 256); // 196608 < 327680
            ggml_tensor * t_nc_main = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3072, 128); // 393216 >= 327680
            ggml_tensor * t_1d_lo   = ggml_new_tensor_1d(c, GGML_TYPE_F32, 327676);
            ggml_tensor * t_1d_hi   = ggml_new_tensor_1d(c, GGML_TYPE_F32, 327680);
            ggml_tensor * t_tp2_31  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4096,  31);
            ggml_tensor * t_tp2_32  = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4096,  32);

            ok &=  ggml_metal_collective_prefer_events(4, t_q4_128,  128, 327680);
            ok &= !ggml_metal_collective_prefer_events(4, t_q38_64,  128, 327680);
            ok &=  ggml_metal_collective_prefer_events(4, t_nc_lat,  128, 327680);
            ok &= !ggml_metal_collective_prefer_events(4, t_nc_main, 128, 327680);
            ok &=  ggml_metal_collective_prefer_events(4, t_1d_lo,   128, 327680);
            ok &= !ggml_metal_collective_prefer_events(4, t_1d_hi,   128, 327680);
            // Row-count override (peer_min_elems == -1)
            ok &=  ggml_metal_collective_prefer_events(4, t_q38_64,  512, -1);
            ok &= !ggml_metal_collective_prefer_events(4, t_nc_lat,  256, -1);
            // TP2 stays row-based (32 rows)
            ok &=  ggml_metal_collective_prefer_events(2, t_tp2_31,   32, -1);
            ok &= !ggml_metal_collective_prefer_events(2, t_tp2_32,   32, -1);
            ggml_free(c);
        }

        if (old_pmb) { setenv("TOSH_MGPU_PEER_MIN_BATCH", saved_pmb.c_str(), 1); } else { unsetenv("TOSH_MGPU_PEER_MIN_BATCH"); }
        if (old_pme) { setenv("TOSH_MGPU_PEER_MIN_ELEMS", saved_pme.c_str(), 1); } else { unsetenv("TOSH_MGPU_PEER_MIN_ELEMS"); }
        if (old_f32) { setenv("TOSH_MGPU_ONESHOT_F32",    saved_f32.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F32"); }
        if (old_f16) { setenv("TOSH_MGPU_ONESHOT_F16",    saved_f16.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F16"); }

        std::printf("PEER_MIN_ELEMS/BATCH & oneshot F16 env policy checks: %s\n", ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // 6b. Direct ggml_metal_add_inplace_async pl_v4 (aligned 1D/2D + partial TG tail) & scalar fallback tests
    {
        ggml_backend_t b0 = ggml_backend_dev_init(gpus[0], nullptr);
        ggml_metal_t mctx = (ggml_metal_t) b0->context;

        struct add_case {
            int64_t ne0;
            int64_t ne1;
            size_t  acc_ua; // extra float offset on acc (0 = aligned, 1 = offs%16==4)
            size_t  add_ua; // extra float offset on add
            const char * label;
        };
        const add_case cases[] = {
            {      4,   1, 0, 0, "1D pl_v4 min ne=4"        },
            {   1020,   1, 0, 0, "1D pl_v4 tail ne=1020"    },
            {   1024,   1, 0, 0, "1D pl_v4 exact1TG ne=1024"},
            {   1028,   1, 0, 0, "1D pl_v4 2TG ne=1028"     },
            { 262144,   1, 0, 0, "1D pl_v4 large ne=262144" },
            {   5120,  64, 0, 0, "2D pl_v4 5120x64"         },
            {      6,   2, 0, 0, "2D pl_v4 odd-ne0 6x2"     },
            {      6,   1, 0, 0, "1D scalar fallback ne=6"  },
            {   1027,   1, 0, 0, "1D scalar fallback ne=1027"},
            {    256,   1, 1, 0, "1D unaligned acc fallback" },
            {    256,   1, 0, 1, "1D unaligned add fallback" },
            {    256,   1, 2, 3, "1D unaligned both fallback"},
        };

        bool all_ok = true;
        for (const auto & ac : cases) {
            const size_t n_el = (size_t) (ac.ne0 * ac.ne1);
            ggml_context * tc = graph_ctx(16);
            ggml_tensor * b_acc = ggml_new_tensor_1d(tc, GGML_TYPE_F32, (int64_t) (n_el + ac.acc_ua));
            ggml_tensor * b_add = ggml_new_tensor_1d(tc, GGML_TYPE_F32, (int64_t) (n_el + ac.add_ua));
            ggml_tensor * t_acc = ac.acc_ua > 0
                ? ggml_view_2d(tc, b_acc, ac.ne0, ac.ne1, (size_t) ac.ne0 * sizeof(float), ac.acc_ua * sizeof(float))
                : ggml_new_tensor_2d(tc, GGML_TYPE_F32, ac.ne0, ac.ne1);
            ggml_tensor * t_add = ac.add_ua > 0
                ? ggml_view_2d(tc, b_add, ac.ne0, ac.ne1, (size_t) ac.ne0 * sizeof(float), ac.add_ua * sizeof(float))
                : ggml_new_tensor_2d(tc, GGML_TYPE_F32, ac.ne0, ac.ne1);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(tc, b0);

            std::vector<float> va(n_el), vb(n_el), got(n_el);
            for (size_t k = 0; k < n_el; ++k) {
                va[k] = 0.7f * std::sin(0.017f * (float) (k + 1));
                vb[k] = 0.9f * std::cos(0.023f * (float) (k + 1));
            }
            ggml_backend_tensor_set(t_acc, va.data(), 0, n_el * sizeof(float));
            ggml_backend_tensor_set(t_add, vb.data(), 0, n_el * sizeof(float));

            const bool ran = ggml_metal_add_inplace_async(mctx, t_acc, t_add);
            ggml_metal_synchronize(mctx);
            ggml_backend_tensor_get(t_acc, got.data(), 0, n_el * sizeof(float));

            float max_err = 0.0f;
            bool finite = true;
            for (size_t k = 0; k < n_el; ++k) {
                if (!std::isfinite(got[k])) { finite = false; break; }
                max_err = std::max(max_err, std::fabs(got[k] - (va[k] + vb[k])));
            }
            const bool ok = ran && finite && max_err <= 1e-6f;
            std::printf("add_inplace[%s]: ran=%d max_err=%.6g: %s\n", ac.label, ran, max_err, ok ? "OK" : "FAIL");
            all_ok &= ok;

            ggml_backend_buffer_free(buf);
            ggml_free(tc);
        }

        // Empty (0-element) no-op and non-contiguous rejection checks
        {
            ggml_context * tc = graph_ctx(16);
            ggml_tensor * b0_base = ggml_new_tensor_2d(tc, GGML_TYPE_F32, 8, 4);
            ggml_tensor * b1_base = ggml_new_tensor_2d(tc, GGML_TYPE_F32, 8, 4);
            ggml_tensor * t_emp0  = ggml_view_2d(tc, b0_base, 4, 0, 4 * sizeof(float), 0);
            ggml_tensor * t_emp1  = ggml_view_2d(tc, b1_base, 4, 0, 4 * sizeof(float), 0);
            ggml_tensor * t_nc0   = ggml_view_2d(tc, b0_base, 4, 4, 8 * sizeof(float), 0);
            ggml_tensor * t_nc1   = ggml_view_2d(tc, b1_base, 4, 4, 8 * sizeof(float), 0);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(tc, b0);

            const bool emp_ok = ggml_metal_add_inplace_async(mctx, t_emp0, t_emp1);
            ggml_metal_synchronize(mctx);
            const bool nc_rej = !ggml_metal_add_inplace_supported(mctx, t_nc0, t_nc1) &&
                                !ggml_metal_add_inplace_async(mctx, t_nc0, t_nc1);
            std::printf("add_inplace[empty 4x0 + non-contig reject]: emp=%d nc_rej=%d: %s\n",
                        emp_ok, nc_rej, (emp_ok && nc_rej) ? "OK" : "FAIL");
            all_ok &= emp_ok && nc_rej;

            ggml_backend_buffer_free(buf);
            ggml_free(tc);
        }
        failures += all_ok ? 0 : 1;
        ggml_backend_free(b0);
    }

    // 6c. Hardware per-backend FP32 AllReduce policy (ggml_backend_meta_set_allreduce_f32):
    // Cancelling F32 partials at batch=4 lose 100% of signal under F16 one-shot (half ULP at 1024 is 1.0)
    // while exact FP32 one-shot recovers max_err == 0.0. Tests global default, hinted F32, concurrent
    // backend isolation, dynamic post-alloc toggle with ring->cap growth (64 KiB -> 128 KiB), and env opt-outs.
    if (gpus.size() >= 2 && direct_oneshot_enabled) {
        const char * old_f32 = std::getenv("TOSH_MGPU_ONESHOT_F32");
        const char * old_f16 = std::getenv("TOSH_MGPU_ONESHOT_F16");
        std::string saved_f32 = old_f32 ? old_f32 : "";
        std::string saved_f16 = old_f16 ? old_f16 : "";

        // Null, non-meta (single GPU / CPU), and 1-GPU Meta (comm_ctx == nullptr) backends must be safe no-ops
        ggml_backend_t b_single = ggml_backend_dev_init(gpus[0], nullptr);
        auto get_split_single = [](const ggml_tensor *, void *) -> ggml_backend_meta_split_state {
            ggml_backend_meta_split_state s = {};
            s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
            s.nr[0] = 1;
            s.n_segments = 1;
            return s;
        };
        ggml_backend_dev_t mdev_1 = ggml_backend_meta_device(gpus.data(), 1, get_split_single, nullptr);
        ggml_backend_t meta_1 = ggml_backend_dev_init(mdev_1, nullptr);
        ggml_backend_meta_set_allreduce_f32(nullptr,  true);
        ggml_backend_meta_set_allreduce_f32(b_single, true);
        ggml_backend_meta_set_allreduce_f32(cpu,      true);
        ggml_backend_meta_set_allreduce_f32(meta_1,   true);
        ggml_backend_free(meta_1);
        ggml_backend_free(b_single);

        auto run_cancel_case = [&](size_t n_devs) -> bool {
            std::vector<ggml_backend_dev_t> devs(gpus.begin(), gpus.begin() + n_devs);
            const int64_t D  = 4096; // 4096 x 4 x 4B = 65536 B: F16 ring cap=64KiB, F32 toggle grows to 128KiB
            const int64_t nt = 4;    // batch >= 4 triggers auto-f16 when F32 policy is off
            const int64_t K  = (int64_t) n_devs;

            struct cancel_ud { size_t n_devs; };
            cancel_ud ud_a = { n_devs };
            cancel_ud ud_b = { n_devs };
            cancel_ud ud_c = { n_devs };
            cancel_ud ud_d = { n_devs };
            cancel_ud ud_e = { n_devs };
            auto get_split_cancel = [](const ggml_tensor * t, void * p) -> ggml_backend_meta_split_state {
                const auto * u = (const cancel_ud *) p;
                ggml_backend_meta_split_state s = {};
                if (std::strcmp(t->name, "x_split") == 0 || std::strcmp(t->name, "w_split") == 0) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_0;
                    for (size_t j = 0; j < u->n_devs; ++j) { s.ne[j] = 1; }
                } else {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                }
                s.nr[0] = 1;
                s.n_segments = 1;
                return s;
            };

            // Exact powers-of-two per-die partials: large cancelling terms + small signal below half ULP
            const float partials[4] = {
                 1024.0f + 0.125f,
                -1024.0f + 0.0625f,
                  512.0f + 0.03125f,
                 -512.0f + 0.015625f,
            };
            float expected = 0.0f;
            for (size_t j = 0; j < n_devs; ++j) { expected += partials[j]; }

            auto eval_err = [&](ggml_backend_t meta, bool toggle_async_f32 = false) -> float {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * x = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K, nt);
                ggml_tensor * w = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, K, D);
                ggml_tensor * r = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, nt);
                ggml_set_name(x, "x_split");
                ggml_set_name(w, "w_split");
                ggml_set_name(r, "res");

                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, meta);
                std::vector<float> vx((size_t) (K * nt), 1.0f);
                std::vector<float> vw((size_t) (K * D), 0.0f);
                std::vector<float> vr((size_t) (D * nt), 0.0f);
                for (int64_t d = 0; d < D; ++d) {
                    for (size_t j = 0; j < n_devs; ++j) {
                        vw[(size_t) (d * K + (int64_t) j)] = partials[j];
                    }
                }
                ggml_backend_tensor_set(x, vx.data(), 0, vx.size() * sizeof(float));
                ggml_backend_tensor_set(w, vw.data(), 0, vw.size() * sizeof(float));
                ggml_backend_tensor_set(r, vr.data(), 0, vr.size() * sizeof(float));

                ggml_context * ctx = graph_ctx(16);
                ggml_tensor * part = ggml_mul_mat(ctx, w, x);
                ggml_tensor * out  = ggml_add(ctx, part, r);
                ggml_set_output(out);

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);

                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(meta));
                ggml_gallocr_alloc_graph(galloc, gf);
                if (toggle_async_f32) {
                    // Submit async under current policy, flip to F32 mid-flight without syncing, then recompute
                    ggml_backend_graph_compute_async(meta, gf);
                    ggml_backend_meta_set_allreduce_f32(meta, true);
                    ggml_backend_graph_compute_async(meta, gf);
                    ggml_backend_synchronize(meta);
                } else {
                    ggml_backend_graph_compute(meta, gf);
                }

                std::vector<float> got((size_t) (D * nt));
                ggml_backend_tensor_get(out, got.data(), 0, got.size() * sizeof(float));

                float max_err = 0.0f;
                for (float v : got) {
                    max_err = std::max(max_err, std::fabs(v - expected));
                }

                ggml_gallocr_free(galloc);
                ggml_free(ctx_gf);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return max_err;
            };

            unsetenv("TOSH_MGPU_ONESHOT_F32");
            unsetenv("TOSH_MGPU_ONESHOT_F16");

            ggml_backend_dev_t mdev_a = ggml_backend_meta_device(devs.data(), n_devs, get_split_cancel, &ud_a);
            ggml_backend_dev_t mdev_b = ggml_backend_meta_device(devs.data(), n_devs, get_split_cancel, &ud_b);
            ggml_backend_t meta_a = ggml_backend_dev_init(mdev_a, nullptr);
            ggml_backend_t meta_b = ggml_backend_dev_init(mdev_b, nullptr);
            ggml_backend_meta_set_allreduce_f32(meta_b, true);

            const float err_def_1 = eval_err(meta_a); // global default: auto-f16 truncates
            const float err_f32_1 = eval_err(meta_b); // per-model hint: exact FP32
            const float err_iso   = eval_err(meta_a); // isolation: meta_a still F16

            // Mid-flight async toggle on meta_a: F16 (cap=64KiB) -> F32 (grows cap=128KiB without intermediate sync)
            const float err_grow1 = eval_err(meta_a, /*toggle_async_f32 =*/ true);
            const float err_grow2 = eval_err(meta_a); // F32 fused pub path
            ggml_backend_meta_set_allreduce_f32(meta_a, false);
            const float err_back  = eval_err(meta_a);

            ggml_backend_free(meta_a);
            ggml_backend_free(meta_b);

            // Env opt-out: TOSH_MGPU_ONESHOT_F32=0 reverts hinted backend to auto-f16
            setenv("TOSH_MGPU_ONESHOT_F32", "0", 1);
            ggml_backend_dev_t mdev_c = ggml_backend_meta_device(devs.data(), n_devs, get_split_cancel, &ud_c);
            ggml_backend_t meta_c = ggml_backend_dev_init(mdev_c, nullptr);
            ggml_backend_meta_set_allreduce_f32(meta_c, true);
            const float err_optout = eval_err(meta_c);
            ggml_backend_free(meta_c);
            unsetenv("TOSH_MGPU_ONESHOT_F32");

            // Explicit F16 override: TOSH_MGPU_ONESHOT_F16=1 overrides hinted backend to F16
            setenv("TOSH_MGPU_ONESHOT_F16", "1", 1);
            ggml_backend_dev_t mdev_d = ggml_backend_meta_device(devs.data(), n_devs, get_split_cancel, &ud_d);
            ggml_backend_t meta_d = ggml_backend_dev_init(mdev_d, nullptr);
            ggml_backend_meta_set_allreduce_f32(meta_d, true);
            const float err_force16 = eval_err(meta_d);
            ggml_backend_free(meta_d);
            unsetenv("TOSH_MGPU_ONESHOT_F16");

            // Explicit F32 override: TOSH_MGPU_ONESHOT_F32=1 upgrades unhinted backend to exact FP32
            setenv("TOSH_MGPU_ONESHOT_F32", "1", 1);
            ggml_backend_dev_t mdev_e = ggml_backend_meta_device(devs.data(), n_devs, get_split_cancel, &ud_e);
            ggml_backend_t meta_e = ggml_backend_dev_init(mdev_e, nullptr);
            const float err_force32 = eval_err(meta_e);
            ggml_backend_free(meta_e);
            unsetenv("TOSH_MGPU_ONESHOT_F32");

            // Card 0 keeps its own partial in F32; peers j >= 1 round to F16 (ULP at 1024 is 1.0, at 512 is 0.5).
            float expected_f16_err = 0.0f;
            for (size_t j = 1; j < n_devs; ++j) {
                const float f16_peer = ggml_fp16_to_fp32(ggml_fp32_to_fp16(partials[j]));
                expected_f16_err += partials[j] - f16_peer;
            }
            expected_f16_err = std::fabs(expected_f16_err);

            auto is_f16_err = [&](float e) { return std::fabs(e - expected_f16_err) < 1e-6f; };
            const bool ok = is_f16_err(err_def_1) &&
                            (err_f32_1 == 0.0f) &&
                            is_f16_err(err_iso) &&
                            (err_grow1 == 0.0f) &&
                            (err_grow2 == 0.0f) &&
                            is_f16_err(err_back) &&
                            is_f16_err(err_optout) &&
                            is_f16_err(err_force16) &&
                            (err_force32 == 0.0f);
            std::printf("meta_allreduce_f32[%zu-GPU]: def=%.5f f32=%.5f iso=%.5f grow=%.5f/%.5f back=%.5f optout=%.5f f16=%.5f env32=%.5f: %s\n",
                        n_devs, err_def_1, err_f32_1, err_iso, err_grow1, err_grow2, err_back, err_optout, err_force16, err_force32,
                        ok ? "OK" : "FAIL");
            return ok;
        };

        bool ok6c = run_cancel_case(2);
        if (gpus.size() >= 3) {
            ok6c &= run_cancel_case(3);
        }
        if (gpus.size() >= 4) {
            ok6c &= run_cancel_case(4);
        }

        if (old_f32) { setenv("TOSH_MGPU_ONESHOT_F32", saved_f32.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F32"); }
        if (old_f16) { setenv("TOSH_MGPU_ONESHOT_F16", saved_f16.c_str(), 1); } else { unsetenv("TOSH_MGPU_ONESHOT_F16"); }

        failures += ok6c ? 0 : 1;
    }

    ggml_backend_free(cpu);
    return failures;
}

static int run_pre4c_bugfix_cases() {
    ggml_backend_dev_t metal_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t cpu_dev   = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!metal_dev || !cpu_dev) {
        std::printf("Pre-4C bugfix cases: missing GPU or CPU device, skipping\n");
        return 0;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(metal_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev,   nullptr);
    if (!gpu || !cpu) {
        if (gpu) { ggml_backend_free(gpu); }
        if (cpu) { ggml_backend_free(cpu); }
        return 1;
    }

    int failures = 0;

    // 1. i02 == -1 zeroing under mul_mv_id (both mul_mv_w64 and mul_mv.metal paths, large ne01 with many tgpig.x tiles,
    //    pre-poisoned output buffer with NaN/non-zero sentinel, mixed valid + -1 and all -1)
    {
        struct neg1_case { ggml_type wt; int64_t m; int64_t k; int64_t n_exp; int64_t n_used; int64_t n_tok; bool all_neg1; const char * label; };
        const neg1_case cases[] = {
            { GGML_TYPE_Q4_K, 2048,  256, 8, 4, 2, false, "mvid_w64 -1 Q4_K M=2048 mixed"  },
            { GGML_TYPE_Q4_K, 2051,  256, 8, 4, 1, true,  "mvid_w64 -1 Q4_K M=2051 all"    },
            { GGML_TYPE_Q8_0, 2048,  256, 8, 4, 2, false, "mvid_w64 -1 Q8_0 M=2048 mixed"  },
            { GGML_TYPE_F16,  2051,  192, 8, 4, 2, false, "mvid_w64 -1 F16 sw16 K=192"     },
            { GGML_TYPE_F16,  2048, 1024, 8, 4, 1, false, "mvid_w64 -1 F16 full K=1024"    },
            { GGML_TYPE_F32,  2051,  384, 8, 4, 2, false, "mvid_w64 -1 F32 sw32 K=384"     },
            { GGML_TYPE_BF16, 2051,  192, 8, 4, 2, false, "mvid_w64 -1 BF16 sw16 K=192"    },
            { GGML_TYPE_Q3_K, 2051,  256, 8, 4, 2, false, "mvid_32  -1 Q3_K M=2051 mixed"  },
            { GGML_TYPE_F16,  2051,  130, 8, 4, 2, false, "mvid_32  -1 F16 unaligned K130" },
        };
        for (const auto & tc : cases) {
            std::vector<int32_t> idv((size_t) (tc.n_used * tc.n_tok));
            for (int64_t t = 0; t < tc.n_tok; ++t) {
                for (int64_t u = 0; u < tc.n_used; ++u) {
                    if (tc.all_neg1 || ((t + u) % 2 == 0)) {
                        idv[(size_t) (t * tc.n_used + u)] = -1;
                    } else {
                        idv[(size_t) (t * tc.n_used + u)] = (int32_t) ((t * 3 + u * 2) % tc.n_exp);
                    }
                }
            }

            auto eval_mvid = [&](ggml_backend_t backend, bool poison_out) {
                ggml_context * ctx = graph_ctx(32);
                ggml_tensor * w   = ggml_new_tensor_3d(ctx, tc.wt,         tc.k, tc.m, tc.n_exp);
                ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.k, 1,    tc.n_tok);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, tc.n_used,  tc.n_tok);
                ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                fill_tensor_det(w, 13);
                fill_tensor_det(x, 29);
                ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));
                if (poison_out) {
                    std::vector<float> poison((size_t) ggml_nelements(out));
                    for (size_t i = 0; i < poison.size(); ++i) {
                        poison[i] = (i & 1) ? std::numeric_limits<float>::quiet_NaN() : 12345.678f;
                    }
                    ggml_backend_tensor_set(out, poison.data(), 0, ggml_nbytes(out));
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

            const auto g = eval_mvid(gpu, true);
            const auto c = eval_mvid(cpu, false);
            bool zero_exact = true;
            double sse = 0.0, ssq = 0.0;
            bool finite = true;
            for (int64_t t = 0; t < tc.n_tok; ++t) {
                for (int64_t u = 0; u < tc.n_used; ++u) {
                    const bool is_neg1 = idv[(size_t) (t * tc.n_used + u)] == -1;
                    for (int64_t r = 0; r < tc.m; ++r) {
                        const size_t i = (size_t) ((t * tc.n_used + u) * tc.m + r);
                        if (!std::isfinite(g[i])) { finite = false; break; }
                        if (is_neg1) {
                            if (g[i] != 0.0f) { zero_exact = false; }
                        } else {
                            const double d = (double) g[i] - (double) c[i];
                            sse += d * d;
                            ssq += (double) c[i] * (double) c[i];
                        }
                    }
                }
            }
            const double nmse = ssq > 0.0 ? sse / ssq : sse;
            const bool ok = finite && zero_exact && nmse <= 5e-4;
            std::printf("Pre4C %-32s: zero_ok=%d nmse=%.3e: %s\n", tc.label, zero_exact, nmse, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }

    // 2. MOE_REDUCE fusion up to 16 experts (2..16 match, 17 reject) + float4 fast path & scalar fallback
    {
        auto build_moe_reduce = [](ggml_context * ctx, ggml_tensor * experts, ggml_tensor * weights, int64_t n_exp,
                                   std::vector<ggml_tensor *> & pre_expand) {
            ggml_tensor * mul = ggml_mul(ctx, experts, weights);
            pre_expand.push_back(mul);
            std::vector<ggml_tensor *> views((size_t) n_exp);
            for (int64_t e = 0; e < n_exp; ++e) {
                views[(size_t) e] = ggml_view_2d(ctx, mul, experts->ne[0], experts->ne[2], mul->nb[2], (size_t) e * mul->nb[1]);
                pre_expand.push_back(views[(size_t) e]);
            }
            ggml_tensor * cur = views[0];
            for (int64_t e = 1; e < n_exp; ++e) {
                cur = ggml_add(ctx, cur, views[(size_t) e]);
                pre_expand.push_back(cur);
            }
            return std::pair<ggml_tensor *, ggml_tensor *>{ mul, cur };
        };

        for (int64_t n_exp : { (int64_t) 2, (int64_t) 8, (int64_t) 9, (int64_t) 10, (int64_t) 12, (int64_t) 16, (int64_t) 17 }) {
            ggml_context * ctx = graph_ctx(128);
            ggml_tensor * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, n_exp, 4);
            ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1,  n_exp, 4);
            std::vector<ggml_tensor *> pre_expand;
            const auto [mul, out] = build_moe_reduce(ctx, experts, weights, n_exp, pre_expand);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            for (ggml_tensor * p : pre_expand) {
                ggml_build_forward_expand(gf, p);
            }
            ggml_build_forward_expand(gf, out);
            int len = 1;
            const ggml_metal_fusion * f = structural_fusion_at(gf, mul, &len);
            const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_MOE_REDUCE;
            const bool expect = n_exp <= 16;
            const bool ok = (matched == expect) && (!expect || len == (int) n_exp);
            std::printf("Pre4C MOE_REDUCE structural n_exp=%2lld matched=%d len=%2d (expect %d): %s\n",
                (long long) n_exp, matched, matched ? len : 0, expect, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
            ggml_free(ctx);
        }

        struct mr_num_case { int64_t ne00; int64_t n_exp; int64_t n_tok; bool unaligned_view; const char * label; };
        const mr_num_case mcases[] = {
            { 4096, 10,  1, false, "MOE_REDUCE vec4 10E d4096 T1"  },
            { 4096, 10, 16, false, "MOE_REDUCE vec4 10E d4096 T16" },
            {  256, 16,  4, false, "MOE_REDUCE vec4 16E d256 T4"   },
            {    4, 10,  2, false, "MOE_REDUCE vec4 10E d4 T2"     },
            {  130, 10,  4, false, "MOE_REDUCE scalar 10E d130 T4" },
            {   64, 10,  4, true,  "MOE_REDUCE scalar 10E unalign" },
        };
        for (const auto & mc : mcases) {
            failures += run_metal_vs_cpu(mc.label, gpu, cpu, GGML_METAL_FUSION_MOE_REDUCE, 1e-5f,
                [mc, &build_moe_reduce](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
                    ggml_tensor * experts = nullptr;
                    if (mc.unaligned_view) {
                        ggml_tensor * raw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, mc.ne00 * mc.n_exp * mc.n_tok + 1);
                        inputs.push_back(raw);
                        experts = ggml_view_3d(ctx, raw, mc.ne00, mc.n_exp, mc.n_tok,
                                               (size_t) mc.ne00 * sizeof(float),
                                               (size_t) (mc.ne00 * mc.n_exp) * sizeof(float),
                                               sizeof(float));
                    } else {
                        experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, mc.ne00, mc.n_exp, mc.n_tok);
                        inputs.push_back(experts);
                    }
                    ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, mc.n_exp, mc.n_tok);
                    inputs.push_back(weights);
                    const auto [mul, out] = build_moe_reduce(ctx, experts, weights, mc.n_exp, pre);
                    outputs = { out };
                    fstart  = mul;
                }) ? 0 : 1;
        }

        // MOE_REDUCE n_tokens == 0 empty batch must match structurally and compute cleanly
        {
            ggml_context * ctx = graph_ctx(128);
            ggml_tensor * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 10, 0);
            ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1,  10, 0);
            std::vector<ggml_tensor *> pre;
            const auto [mul, out] = build_moe_reduce(ctx, experts, weights, 10, pre);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            for (ggml_tensor * p : pre) { ggml_build_forward_expand(gf, p); }
            ggml_build_forward_expand(gf, out);
            int len = 1;
            const ggml_metal_fusion * f = structural_fusion_at(gf, mul, &len);
            const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_MOE_REDUCE && len == 10;
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            const enum ggml_status st = ggml_backend_graph_compute(gpu, gf);
            const bool ok = matched && st == GGML_STATUS_SUCCESS;
            std::printf("Pre4C MOE_REDUCE n_tokens=0 empty batch: matched=%d status=%d: %s\n", matched ? 1 : 0, (int) st, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
            if (buf) { ggml_backend_buffer_free(buf); }
            ggml_free(ctx);
        }

        // MOE_REDUCE 4B-unaligned dst buffer offset must fall back to scalar kernel and match CPU
        {
            const int64_t ne00 = 64, n_exp = 10, n_tok = 4;
            ggml_context * ctx = graph_ctx(128);
            ggml_tensor * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne00, n_exp, n_tok);
            ggml_tensor * weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1,    n_exp, n_tok);
            std::vector<ggml_tensor *> pre;
            const auto [mul, out] = build_moe_reduce(ctx, experts, weights, n_exp, pre);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            for (ggml_tensor * p : pre) { ggml_build_forward_expand(gf, p); }
            ggml_build_forward_expand(gf, out);

            ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(gpu);
            const size_t align = ggml_backend_buft_get_alignment(buft);
            auto pad_up = [align](size_t sz) { return (sz + align - 1) / align * align; };
            size_t total = 0;
            std::vector<ggml_tensor *> non_views;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (!t->view_src) {
                    non_views.push_back(t);
                    total += pad_up(ggml_backend_buft_get_alloc_size(buft, t) + (t == out ? sizeof(float) : 0));
                }
            }
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, total + align);
            char * base = (char *) ggml_backend_buffer_get_base(buf);
            size_t off = 0;
            for (ggml_tensor * t : non_views) {
                const size_t extra = (t == out) ? sizeof(float) : 0; // force 4B-unaligned dst offset
                ggml_backend_tensor_alloc(buf, t, base + off + extra);
                off += pad_up(ggml_backend_buft_get_alloc_size(buft, t) + extra);
            }
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                if (t->view_src && !t->buffer) {
                    ggml_backend_view_init(t);
                }
            }
            fill_tensor_det(experts, 61);
            fill_tensor_det(weights, 67);
            ggml_backend_graph_compute(gpu, gf);
            std::vector<float> got((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

            std::vector<float> hexp((size_t) ggml_nelements(experts));
            std::vector<float> hwts((size_t) ggml_nelements(weights));
            ggml_backend_tensor_get(experts, hexp.data(), 0, ggml_nbytes(experts));
            ggml_backend_tensor_get(weights, hwts.data(), 0, ggml_nbytes(weights));
            float max_diff = 0.0f;
            bool finite = true;
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t c = 0; c < ne00; ++c) {
                    float ref = 0.0f;
                    for (int64_t e = 0; e < n_exp; ++e) {
                        ref += hexp[(size_t) ((t * n_exp + e) * ne00 + c)] * hwts[(size_t) (t * n_exp + e)];
                    }
                    const float gv = got[(size_t) (t * ne00 + c)];
                    if (!std::isfinite(gv)) { finite = false; break; }
                    max_diff = std::max(max_diff, std::fabs(gv - ref));
                }
            }
            const bool ok = finite && ((uintptr_t) out->data % 16 == 4) && max_diff <= 1e-5f;
            std::printf("Pre4C MOE_REDUCE scalar 10E unaligned dst: max_diff=%.3e: %s\n", max_diff, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }

    // 3. Short-K looped sub-wave mat-vec (MUL_MAT and MUL_MAT_ID) + boundary & non-contiguous acc_f32 cases
    {
        struct sw_case { ggml_type wt; int64_t m; int64_t k; int64_t ne11; bool is_id; const char * label; };
        const sw_case scases[] = {
            { GGML_TYPE_BF16, 2051,  192, 1, true,  "short-K mvid BF16 K=192"   },
            { GGML_TYPE_BF16, 2051,  384, 1, true,  "short-K mvid BF16 K=384"   },
            { GGML_TYPE_BF16, 2051,  512, 1, true,  "short-K mvid BF16 K=512"   },
            { GGML_TYPE_F16,  2051,  192, 1, true,  "short-K mvid F16  K=192"   },
            { GGML_TYPE_F32,  2051,  512, 1, true,  "short-K mvid F32  K=512"   },
            { GGML_TYPE_BF16, 2051,  192, 1, false, "short-K mv   BF16 K=192"   },
            { GGML_TYPE_F16,  2051,  384, 1, false, "short-K mv   F16  K=384"   },
            { GGML_TYPE_F32,  2051,  512, 1, false, "short-K mv   F32  K=512"   },
            { GGML_TYPE_BF16,  259, 1284, 1, true,  "full-K mvid  BF16 K=1284"  },
            { GGML_TYPE_F16,   259, 1284, 1, true,  "full-K mvid  F16  K=1284"  },
            { GGML_TYPE_F32,   259, 1284, 1, true,  "full-K mvid  F32  K=1284"  },
            { GGML_TYPE_F16,     1,  192, 1, true,  "edge mvid F16  M=1 K=192"  },
            { GGML_TYPE_F16,     3,  256, 1, true,  "edge mvid F16  M=3 K=256"  },
            { GGML_TYPE_F32,     5,  260, 1, true,  "edge mvid F32  M=5 K=260"  },
            { GGML_TYPE_BF16,    2,  516, 1, true,  "edge mvid BF16 M=2 K=516"  },
            { GGML_TYPE_F16,    64,  194, 1, true,  "edge mvid F16  K=194 fb"   },
            { GGML_TYPE_F32,    64,  514, 1, true,  "edge mvid F32  K=514 fb"   },
            { GGML_TYPE_BF16,  257,  192, 4, true,  "edge mvid BF16 ne11=4"     },
            { GGML_TYPE_F16,   257,  512, 4, true,  "edge mvid F16  ne11=4"     },
            { GGML_TYPE_F32,   257,  640, 4, true,  "edge mvid F32  ne11=4"     },
        };
        for (const auto & sc : scases) {
            auto eval_sw = [&](ggml_backend_t backend) {
                ggml_context * ctx = graph_ctx(32);
                ggml_tensor * out = nullptr;
                ggml_tensor * w   = nullptr;
                ggml_tensor * x   = nullptr;
                ggml_tensor * ids = nullptr;
                if (sc.is_id) {
                    w   = ggml_new_tensor_3d(ctx, sc.wt,         sc.k, sc.m, 8);
                    x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, sc.k, sc.ne11, 1);
                    ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4,          1);
                    out = ggml_mul_mat_id(ctx, w, x, ids);
                } else {
                    w   = ggml_new_tensor_2d(ctx, sc.wt,         sc.k, sc.m);
                    x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sc.k, sc.ne11);
                    out = ggml_mul_mat(ctx, w, x);
                }
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                fill_tensor_det(w, 7);
                fill_tensor_det(x, 11);
                if (ids) {
                    const int32_t idv[4] = { 1, 5, 2, 7 };
                    ggml_backend_tensor_set(ids, idv, 0, sizeof(idv));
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
            const auto g = eval_sw(gpu);
            const auto c = eval_sw(cpu);
            double sse = 0.0, ssq = 0.0;
            bool finite = true;
            for (size_t i = 0; i < g.size(); ++i) {
                if (!std::isfinite(g[i])) { finite = false; break; }
                const double d = (double) g[i] - (double) c[i];
                sse += d * d;
                ssq += (double) c[i] * (double) c[i];
            }
            const double nmse = ssq > 0.0 ? sse / ssq : sse;
            const bool ok = finite && nmse <= 1e-4;
            std::printf("Pre4C %-32s: nmse=%.3e: %s\n", sc.label, nmse, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // 3b. kernel_mul_mm_id_w64 with FC_mul_mm_acc_f32=1 (non-contiguous src0 view) across NLR=4 and NLR=8 (Q6_K)
        for (ggml_type wt : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K }) {
            const int64_t k = 256, m_full = 192, m = 128, n_exp = 4, n_used = 2, n_tok = 64;
            std::vector<int32_t> idv((size_t) (n_used * n_tok));
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t u = 0; u < n_used; ++u) {
                    idv[(size_t) (t * n_used + u)] = (int32_t) ((t + u) % n_exp);
                }
            }
            auto eval_af = [&](ggml_backend_t backend) {
                ggml_context * ctx = graph_ctx(32);
                ggml_tensor * w_raw = ggml_new_tensor_3d(ctx, wt, k, m_full, n_exp);
                ggml_tensor * w = ggml_view_3d(ctx, w_raw, k, m, n_exp, w_raw->nb[1], w_raw->nb[2], 0);
                ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, n_tok);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                fill_tensor_det(w_raw, 71);
                fill_tensor_det(x, 73);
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
            const auto g = eval_af(gpu);
            const auto c = eval_af(cpu);
            double sse = 0.0, ssq = 0.0;
            bool finite = true;
            for (size_t i = 0; i < g.size(); ++i) {
                if (!std::isfinite(g[i])) { finite = false; break; }
                const double d = (double) g[i] - (double) c[i];
                sse += d * d;
                ssq += (double) c[i] * (double) c[i];
            }
            const double nmse = ssq > 0.0 ? sse / ssq : sse;
            const bool ok = finite && nmse <= 5e-4;
            std::printf("Pre4C mmid_w64 acc_f32 %-6s        : nmse=%.3e: %s\n", ggml_type_name(wt), nmse, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }

    // 4. Meta backend graph_optimize alloc_deps: 10-expert MOE_REDUCE via ggml_backend_sched
    //    must keep experts alive until dst so dst does not overlap experts on TP2/TP4
    {
        std::vector<ggml_backend_dev_t> gpus;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpus.push_back(d);
            }
        }
        if (gpus.size() >= 2) {
            const size_t n_dev = gpus.size() >= 4 ? 4 : 2;
            const int64_t D = 256, H = 256, n_exp = 16, n_used = 10, n_tok = 4;
            struct meta_mr_ud { size_t n; int64_t shard; };
            meta_mr_ud ud = { n_dev, H / (int64_t) n_dev };
            auto get_split = [](const ggml_tensor * t, void * user_data) -> ggml_backend_meta_split_state {
                const auto * u = (const meta_mr_ud *) user_data;
                ggml_backend_meta_split_state s = {};
                if (std::strcmp(t->name, "w_up") == 0) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_1;
                    for (size_t j = 0; j < u->n; ++j) { s.ne[j] = u->shard; }
                } else if (std::strcmp(t->name, "w_dn") == 0) {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_0;
                    for (size_t j = 0; j < u->n; ++j) { s.ne[j] = u->shard; }
                } else {
                    s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                }
                s.nr[0] = 1;
                s.n_segments = 1;
                return s;
            };

            ggml_backend_dev_t meta_dev = ggml_backend_meta_device(gpus.data(), n_dev, get_split, &ud);
            ggml_backend_t meta = ggml_backend_dev_init(meta_dev, nullptr);

            ggml_context * ctx_in = graph_ctx(32);
            ggml_tensor * x    = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, 1, n_tok);
            ggml_tensor * w_up = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, H, n_exp);
            ggml_tensor * w_dn = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, H, D, n_exp);
            ggml_tensor * ids  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * wts  = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, 1, n_used, n_tok);
            ggml_set_name(x,    "x");
            ggml_set_name(w_up, "w_up");
            ggml_set_name(w_dn, "w_dn");
            ggml_set_name(ids,  "ids");
            ggml_set_name(wts,  "wts");
            ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, meta);
            fill_tensor_det(x,    5);
            fill_tensor_det(w_up, 17);
            fill_tensor_det(w_dn, 23);
            fill_tensor_det(wts,  31);
            std::vector<int32_t> idv((size_t) (n_used * n_tok));
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t u = 0; u < n_used; ++u) {
                    idv[(size_t) (t * n_used + u)] = (int32_t) ((t * 3 + u) % n_exp);
                }
            }
            ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

            ggml_context * ctx = graph_ctx(128);
            ggml_tensor * h       = ggml_mul_mat_id(ctx, w_up, x, ids);
            ggml_tensor * experts = ggml_mul_mat_id(ctx, w_dn, h, ids);
            ggml_tensor * mul     = ggml_mul(ctx, experts, wts);
            ggml_cgraph * gf      = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mul);
            std::vector<ggml_tensor *> views((size_t) n_used);
            for (int64_t e = 0; e < n_used; ++e) {
                views[(size_t) e] = ggml_view_2d(ctx, mul, D, n_tok, mul->nb[2], (size_t) e * mul->nb[1]);
                ggml_build_forward_expand(gf, views[(size_t) e]);
            }
            ggml_tensor * out = views[0];
            for (int64_t e = 1; e < n_used; ++e) {
                out = ggml_add(ctx, out, views[(size_t) e]);
                ggml_build_forward_expand(gf, out);
            }
            // consume out once (like residual add in a real MoE layer) so Meta delays AllReduce past MOE_REDUCE
            ggml_tensor * out_scaled = ggml_scale(ctx, out, 1.0f);
            ggml_build_forward_expand(gf, out_scaled);
            ggml_set_output(out_scaled);

            auto * reg = ggml_backend_dev_backend_reg(gpus[0]);
            using fusion_get_t         = void * (*)(ggml_backend_dev_t);
            using fusion_stats_init_t  = void (*)(void *);
            using fusion_stats_reset_t = void (*)(void *);
            using fusion_stats_get_t   = int (*)(void *, const char **, uint64_t *, int);
            auto api_get         = (fusion_get_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_get");
            auto api_stats_init  = (fusion_stats_init_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_init");
            auto api_stats_reset = (fusion_stats_reset_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_reset");
            auto api_stats_get   = (fusion_stats_get_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_get");
            for (size_t j = 0; j < n_dev; ++j) {
                if (api_get && api_stats_init && api_stats_reset) {
                    void * fi = api_get(gpus[j]);
                    api_stats_init(fi);
                    api_stats_reset(fi);
                }
            }

            ggml_backend_t backends[2] = { meta, cpu };
            ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, 1024, false, true);
            ggml_backend_sched_alloc_graph(sched, gf);
            const uintptr_t exp_lo = (uintptr_t) experts->data;
            const uintptr_t exp_hi = exp_lo + ggml_nbytes(experts);
            const uintptr_t dst_lo = (uintptr_t) out->data;
            const uintptr_t dst_hi = dst_lo + ggml_nbytes(out);
            const bool no_overlap = (dst_hi <= exp_lo) || (exp_hi <= dst_lo);

            ggml_backend_sched_graph_compute(sched, gf);
            std::vector<float> got((size_t) ggml_nelements(out_scaled));
            ggml_backend_tensor_get(out_scaled, got.data(), 0, ggml_nbytes(out_scaled));

            size_t fused_devs = 0;
            if (api_get && api_stats_get) {
                for (size_t j = 0; j < n_dev; ++j) {
                    void * fi = api_get(gpus[j]);
                    const int nf = api_stats_get(fi, nullptr, nullptr, 0);
                    std::vector<const char *> labels((size_t) nf, nullptr);
                    std::vector<uint64_t> counts((size_t) nf, 0);
                    api_stats_get(fi, labels.data(), counts.data(), nf);
                    for (int k = 0; k < nf; ++k) {
                        if (labels[(size_t) k] &&
                            std::strcmp(labels[(size_t) k], "MUL+ADD+ADD+ADD+ADD+ADD+ADD+ADD+ADD+ADD") == 0 &&
                            counts[(size_t) k] > 0) {
                            fused_devs++;
                            break;
                        }
                    }
                }
            }

            // reference on CPU
            ggml_context * ctx_ref_in = graph_ctx(32);
            ggml_tensor * rx    = ggml_new_tensor_3d(ctx_ref_in, GGML_TYPE_F32, D, 1, n_tok);
            ggml_tensor * rw_up = ggml_new_tensor_3d(ctx_ref_in, GGML_TYPE_F32, D, H, n_exp);
            ggml_tensor * rw_dn = ggml_new_tensor_3d(ctx_ref_in, GGML_TYPE_F32, H, D, n_exp);
            ggml_tensor * rids  = ggml_new_tensor_2d(ctx_ref_in, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * rwts  = ggml_new_tensor_3d(ctx_ref_in, GGML_TYPE_F32, 1, n_used, n_tok);
            ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(ctx_ref_in, cpu);
            fill_tensor_det(rx,    5);
            fill_tensor_det(rw_up, 17);
            fill_tensor_det(rw_dn, 23);
            fill_tensor_det(rwts,  31);
            ggml_backend_tensor_set(rids, idv.data(), 0, ggml_nbytes(rids));

            ggml_context * ctx_ref = graph_ctx(128);
            ggml_tensor * rh   = ggml_mul_mat_id(ctx_ref, rw_up, rx, rids);
            ggml_tensor * rexp = ggml_mul_mat_id(ctx_ref, rw_dn, rh, rids);
            ggml_tensor * rmul = ggml_mul(ctx_ref, rexp, rwts);
            ggml_cgraph * rgf  = ggml_new_graph(ctx_ref);
            ggml_build_forward_expand(rgf, rmul);
            std::vector<ggml_tensor *> rviews((size_t) n_used);
            for (int64_t e = 0; e < n_used; ++e) {
                rviews[(size_t) e] = ggml_view_2d(ctx_ref, rmul, D, n_tok, rmul->nb[2], (size_t) e * rmul->nb[1]);
                ggml_build_forward_expand(rgf, rviews[(size_t) e]);
            }
            ggml_tensor * rout = rviews[0];
            for (int64_t e = 1; e < n_used; ++e) {
                rout = ggml_add(ctx_ref, rout, rviews[(size_t) e]);
                ggml_build_forward_expand(rgf, rout);
            }
            ggml_gallocr_t rgalloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
            ggml_gallocr_alloc_graph(rgalloc, rgf);
            ggml_backend_graph_compute(cpu, rgf);
            std::vector<float> ref((size_t) ggml_nelements(rout));
            ggml_backend_tensor_get(rout, ref.data(), 0, ggml_nbytes(rout));

            double sse = 0.0, ssq = 0.0;
            bool finite = true;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) { finite = false; break; }
                const double d = (double) got[i] - (double) ref[i];
                sse += d * d;
                ssq += (double) ref[i] * (double) ref[i];
            }
            const double nmse = ssq > 0.0 ? sse / ssq : sse;
            const bool ok = finite && no_overlap && fused_devs == n_dev && nmse <= 1e-5;
            std::printf("Pre4C Meta(%zu) 10E MOE_REDUCE sched: no_overlap=%d fused_devs=%zu/%zu nmse=%.3e: %s\n",
                n_dev, no_overlap ? 1 : 0, fused_devs, n_dev, nmse, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;

            ggml_gallocr_free(rgalloc);
            ggml_free(ctx_ref);
            ggml_backend_buffer_free(rbuf);
            ggml_free(ctx_ref_in);
            ggml_backend_sched_free(sched);
            ggml_free(ctx);
            ggml_backend_buffer_free(buf_in);
            ggml_free(ctx_in);

            // 4b. Meta alloc_dep stress: >256 fused ops whose keep[0] lives in a 1-tensor static Meta buffer
            //     must not exhaust stc_compute headroom (compute_headroom_min = 256)
            {
                ggml_context * ctx_w = graph_ctx(8);
                ggml_tensor * w = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, 64, 2);
                ggml_set_name(w, "w_scale");
                ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, meta);
                fill_tensor_det(w, 41);

                ggml_context * ctx_g = graph_ctx(2048);
                ggml_tensor * acc = nullptr;
                for (int l = 0; l < 280; ++l) {
                    ggml_tensor * s = ggml_scale(ctx_g, w, 0.01f * (float) (l + 1));
                    ggml_tensor * u = ggml_silu(ctx_g, s);
                    acc = acc ? ggml_add(ctx_g, acc, u) : u;
                }
                ggml_set_output(acc);
                ggml_cgraph * gf2 = ggml_new_graph_custom(ctx_g, 2048, false);
                ggml_build_forward_expand(gf2, acc);

                ggml_backend_sched_t sched2 = ggml_backend_sched_new(backends, nullptr, 2, 2048, false, true);
                const bool alloc_ok = ggml_backend_sched_alloc_graph(sched2, gf2);
                bool finite2 = alloc_ok;
                if (alloc_ok) {
                    ggml_backend_sched_graph_compute(sched2, gf2);
                    std::vector<float> got2((size_t) ggml_nelements(acc));
                    ggml_backend_tensor_get(acc, got2.data(), 0, ggml_nbytes(acc));
                    for (float v : got2) {
                        if (!std::isfinite(v)) { finite2 = false; break; }
                    }
                }
                std::printf("Pre4C Meta(%zu) 280x SCALE+SILU alloc_dep headroom: %s\n", n_dev, finite2 ? "OK" : "FAIL");
                failures += finite2 ? 0 : 1;

                ggml_backend_sched_free(sched2);
                ggml_free(ctx_g);
                ggml_backend_buffer_free(buf_w);
                ggml_free(ctx_w);
            }

            // 4c. Meta alloc_dep on a reshaped + offset-viewed slice of a split tensor entering RMS_NORM+MUL
            {
                const int64_t D2 = 256, H2 = 256;
                meta_mr_ud ud2 = { n_dev, H2 / (int64_t) n_dev };
                auto get_split2 = [](const ggml_tensor * t, void * user_data) -> ggml_backend_meta_split_state {
                    const auto * u = (const meta_mr_ud *) user_data;
                    ggml_backend_meta_split_state s = {};
                    if (std::strcmp(t->name, "w_q") == 0) {
                        s.axis = GGML_BACKEND_SPLIT_AXIS_1;
                        for (size_t j = 0; j < u->n; ++j) { s.ne[j] = u->shard; }
                    } else {
                        s.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                    }
                    s.nr[0] = 1;
                    s.n_segments = 1;
                    return s;
                };
                ggml_backend_dev_t meta_dev2 = ggml_backend_meta_device(gpus.data(), n_dev, get_split2, &ud2);
                ggml_backend_t meta2 = ggml_backend_dev_init(meta_dev2, nullptr);

                ggml_context * ctx_in2 = graph_ctx(16);
                ggml_tensor * x2 = ggml_new_tensor_2d(ctx_in2, GGML_TYPE_F32, D2, 4);
                ggml_tensor * wq = ggml_new_tensor_2d(ctx_in2, GGML_TYPE_F32, D2, H2);
                ggml_tensor * wn = ggml_new_tensor_1d(ctx_in2, GGML_TYPE_F32, 32);
                ggml_set_name(x2, "x2");
                ggml_set_name(wq, "w_q");
                ggml_set_name(wn, "w_n");
                ggml_backend_buffer_t buf_in2 = ggml_backend_alloc_ctx_tensors(ctx_in2, meta2);
                fill_tensor_det(x2, 51);
                fill_tensor_det(wq, 53);
                fill_tensor_det(wn, 59);

                ggml_context * ctx_g2 = graph_ctx(64);
                ggml_tensor * q   = ggml_mul_mat(ctx_g2, wq, x2); // [256, 4], split axis 0
                ggml_tensor * q3  = ggml_reshape_3d(ctx_g2, q, 32, 8, 4); // split axis 1
                ggml_tensor * qv  = ggml_view_3d(ctx_g2, q3, 32, 8, 2, q3->nb[1], q3->nb[2], 2 * q3->nb[2]);
                ggml_tensor * qn  = ggml_rms_norm(ctx_g2, qv, 1e-5f);
                ggml_tensor * qm  = ggml_mul(ctx_g2, qn, wn);
                ggml_set_output(qm);
                ggml_cgraph * gf3 = ggml_new_graph(ctx_g2);
                ggml_build_forward_expand(gf3, qm);

                ggml_backend_t backends2[2] = { meta2, cpu };
                ggml_backend_sched_t sched3 = ggml_backend_sched_new(backends2, nullptr, 2, 1024, false, true);
                ggml_backend_sched_alloc_graph(sched3, gf3);
                ggml_backend_sched_graph_compute(sched3, gf3);
                std::vector<float> got3((size_t) ggml_nelements(qm));
                ggml_backend_tensor_get(qm, got3.data(), 0, ggml_nbytes(qm));

                // CPU reference
                ggml_context * ctx_r2_in = graph_ctx(16);
                ggml_tensor * rx2 = ggml_new_tensor_2d(ctx_r2_in, GGML_TYPE_F32, D2, 4);
                ggml_tensor * rwq = ggml_new_tensor_2d(ctx_r2_in, GGML_TYPE_F32, D2, H2);
                ggml_tensor * rwn = ggml_new_tensor_1d(ctx_r2_in, GGML_TYPE_F32, 32);
                ggml_backend_buffer_t rbuf2 = ggml_backend_alloc_ctx_tensors(ctx_r2_in, cpu);
                fill_tensor_det(rx2, 51);
                fill_tensor_det(rwq, 53);
                fill_tensor_det(rwn, 59);
                ggml_context * ctx_r2 = graph_ctx(64);
                ggml_tensor * rq  = ggml_mul_mat(ctx_r2, rwq, rx2);
                ggml_tensor * rq3 = ggml_reshape_3d(ctx_r2, rq, 32, 8, 4);
                ggml_tensor * rqv = ggml_view_3d(ctx_r2, rq3, 32, 8, 2, rq3->nb[1], rq3->nb[2], 2 * rq3->nb[2]);
                ggml_tensor * rqn = ggml_rms_norm(ctx_r2, rqv, 1e-5f);
                ggml_tensor * rqm = ggml_mul(ctx_r2, rqn, rwn);
                ggml_cgraph * rgf2 = ggml_new_graph(ctx_r2);
                ggml_build_forward_expand(rgf2, rqm);
                ggml_gallocr_t rgalloc2 = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
                ggml_gallocr_alloc_graph(rgalloc2, rgf2);
                ggml_backend_graph_compute(cpu, rgf2);
                std::vector<float> ref3((size_t) ggml_nelements(rqm));
                ggml_backend_tensor_get(rqm, ref3.data(), 0, ggml_nbytes(rqm));

                double sse3 = 0.0, ssq3 = 0.0;
                bool finite3 = true;
                for (size_t i = 0; i < got3.size(); ++i) {
                    if (!std::isfinite(got3[i])) { finite3 = false; break; }
                    const double d = (double) got3[i] - (double) ref3[i];
                    sse3 += d * d;
                    ssq3 += (double) ref3[i] * (double) ref3[i];
                }
                const double nmse3 = ssq3 > 0.0 ? sse3 / ssq3 : sse3;
                const bool ok3 = finite3 && nmse3 <= 1e-5;
                std::printf("Pre4C Meta(%zu) split-reshape-view alloc_dep: nmse=%.3e: %s\n", n_dev, nmse3, ok3 ? "OK" : "FAIL");
                failures += ok3 ? 0 : 1;

                ggml_gallocr_free(rgalloc2);
                ggml_free(ctx_r2);
                ggml_backend_buffer_free(rbuf2);
                ggml_free(ctx_r2_in);
                ggml_backend_sched_free(sched3);
                ggml_free(ctx_g2);
                ggml_backend_buffer_free(buf_in2);
                ggml_free(ctx_in2);
                ggml_backend_free(meta2);
            }

            ggml_backend_free(meta);
        }
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failures;
}

static int run_pack4c1_moe_cases() {
    ggml_backend_dev_t metal_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t cpu_dev   = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!metal_dev || !cpu_dev) {
        std::printf("Pack 4C-1 MoE cases: missing GPU or CPU device, skipping\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(metal_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev,   nullptr);
    if (!gpu || !cpu) {
        if (gpu) { ggml_backend_free(gpu); }
        if (cpu) { ggml_backend_free(cpu); }
        return 1;
    }

    int failures = 0;

    auto run_mmid_case = [&](const char * label, ggml_type wt, int64_t K, int64_t N,
                             int64_t n_exp, int64_t n_used, int64_t n_tok,
                             bool bcast_src1, bool with_drops, bool all_drops,
                             bool with_dups, double nmse_tol) {
        const int64_t ne11 = bcast_src1 ? 1 : n_used;
        std::vector<int32_t> idv((size_t) (n_used * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t u = 0; u < n_used; ++u) {
                if (all_drops) {
                    idv[(size_t) (t * n_used + u)] = -1;
                } else if (with_drops && ((t * 7 + u * 3) % 9 == 0)) {
                    idv[(size_t) (t * n_used + u)] = -1;
                } else if (with_dups && u == n_used - 1) {
                    // duplicate slot 0 so dup=1 is exercised, plus Zipfian hot experts
                    idv[(size_t) (t * n_used + u)] = idv[(size_t) (t * n_used + 0)];
                } else if ((t + u) % 5 == 0) {
                    idv[(size_t) (t * n_used + u)] = (int32_t) ((u % 3) % n_exp);
                } else {
                    idv[(size_t) (t * n_used + u)] = (int32_t) ((t * 11 + u * 5 + 3) % n_exp);
                }
            }
        }

        auto eval = [&](ggml_backend_t backend) {
            ggml_context * ctx_in = graph_ctx(16);
            ggml_tensor * w     = ggml_new_tensor_3d(ctx_in, wt, K, N, n_exp);
            ggml_tensor * x     = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, K, ne11, n_tok);
            ggml_tensor * ids   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * scale = wt == GGML_TYPE_NVFP4 ? ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, n_exp) : nullptr;
            ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
            fill_tensor_det(w, 13);
            fill_tensor_det(x, 29);
            if (scale) {
                std::vector<float> sc((size_t) n_exp);
                for (int64_t e = 0; e < n_exp; ++e) { sc[(size_t) e] = 0.5f + 0.02f * (float) (e % 17); }
                ggml_backend_tensor_set(scale, sc.data(), 0, ggml_nbytes(scale));
            }
            ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

            ggml_context * ctx = graph_ctx(32);
            ggml_tensor * out = scale
                ? ggml_mul_mat_id_ext(ctx, w, x, ids, scale, nullptr)
                : ggml_mul_mat_id(ctx, w, x, ids);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            ggml_gallocr_alloc_graph(galloc, gf);
            ggml_backend_graph_compute(backend, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));

            ggml_gallocr_free(galloc);
            ggml_free(ctx);
            ggml_backend_buffer_free(buf_in);
            ggml_free(ctx_in);
            return res;
        };

        const auto got = eval(gpu);
        const auto ref = eval(cpu);

        double sse = 0.0, ssq = 0.0, max_abs = 0.0;
        bool finite = true;
        bool drop_zero_ok = true;
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t u = 0; u < n_used; ++u) {
                const bool dropped = idv[(size_t) (t * n_used + u)] < 0;
                for (int64_t r = 0; r < N; ++r) {
                    const size_t idx = (size_t) ((t * n_used + u) * N + r);
                    const float g = got[idx];
                    const float f = ref[idx];
                    if (!std::isfinite(g)) { finite = false; break; }
                    if (dropped && g != 0.0f) { drop_zero_ok = false; }
                    const double d = (double) g - (double) f;
                    max_abs = std::max(max_abs, std::fabs(d));
                    sse += d * d;
                    ssq += (double) f * (double) f;
                }
            }
        }
        const double nmse = ssq > 0.0 ? sse / ssq : sse;
        const bool ok = finite && drop_zero_ok && (all_drops ? max_abs == 0.0 : nmse <= nmse_tol);
        std::printf("Pack4C1 %-42s: nmse=%.3e max_abs=%.3e drop0=%d: %s\n",
            label, nmse, max_abs, drop_zero_ok ? 1 : 0, ok ? "OK" : "FAIL");
        if (!ok) {
            int printed = 0;
            for (int64_t t = 0; t < n_tok && printed < 8; ++t) {
                for (int64_t u = 0; u < n_used && printed < 8; ++u) {
                    for (int64_t r = 0; r < N && printed < 8; ++r) {
                        const size_t idx = (size_t) ((t * n_used + u) * N + r);
                        if (std::fabs(got[idx] - ref[idx]) > 1.0f) {
                            std::printf("  diff t=%lld u=%lld id=%d r=%lld got=%.4f ref=%.4f\n",
                                (long long) t, (long long) u, idv[(size_t) (t * n_used + u)],
                                (long long) r, got[idx], ref[idx]);
                            printed++;
                        }
                    }
                }
            }
        }
        failures += ok ? 0 : 1;
    };

    // 1. Tier 1 FM=4 across all 10 supported types (non-multiple-of-8 N=75, dup=1, partial -1 drops, both ne11=1 and ne11=n_used)
    {
        struct t1_case { ggml_type wt; int64_t K; double tol; const char * name; };
        const t1_case cases[] = {
            { GGML_TYPE_Q8_0,   256, 1e-4, "T1 Q8_0 K256"   },
            { GGML_TYPE_Q4_K,   256, 2e-4, "T1 Q4_K K256"   },
            { GGML_TYPE_Q5_K,   512, 2e-4, "T1 Q5_K K512"   },
            { GGML_TYPE_Q6_K,   256, 2e-4, "T1 Q6_K K256"   },
            { GGML_TYPE_IQ4_NL, 256, 2e-4, "T1 IQ4_NL K256" },
            { GGML_TYPE_IQ4_XS, 256, 2e-4, "T1 IQ4_XS K256" },
            { GGML_TYPE_NVFP4,  256, 5e-4, "T1 NVFP4 K256"  },
            { GGML_TYPE_BF16,   128, 2e-4, "T1 BF16 sw8"    },
            { GGML_TYPE_BF16,   256, 2e-4, "T1 BF16 sw16"   },
            { GGML_TYPE_BF16,  1024, 2e-4, "T1 BF16 sw32"   },
            { GGML_TYPE_F16,   1024, 2e-4, "T1 F16 sw32"    },
            { GGML_TYPE_F32,    512, 1e-5, "T1 F32 sw16"    },
            { GGML_TYPE_F32,   1024, 1e-5, "T1 F32 sw32"    },
        };
        for (const auto & tc : cases) {
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "%s bcast", tc.name);
            run_mmid_case(lbl, tc.wt, tc.K, 75, 32, 4, 12, true,  true, false, true, tc.tol);
            std::snprintf(lbl, sizeof(lbl), "%s per-slot", tc.name);
            run_mmid_case(lbl, tc.wt, tc.K, 75, 32, 4, 12, false, true, false, true, tc.tol);
        }
        // all -1 dropped slots on Tier 1
        run_mmid_case("T1 Q4_K all-dropped",  GGML_TYPE_Q4_K, 256, 75, 32, 4, 12, true, true, true, false, 1e-6);
        run_mmid_case("T1 BF16 all-dropped",  GGML_TYPE_BF16, 256, 75, 32, 4, 12, true, true, true, false, 1e-6);
    }

    // 2. Tier 2 TM=16 narrow tile across quantized + BF16 + F16 (N=75, dup=1, -1 drops, both ne11 modes)
    {
        struct tm16_case { ggml_type wt; int64_t K; int64_t n_exp; int64_t n_tok; double tol; const char * name; };
        const tm16_case cases[] = {
            { GGML_TYPE_Q4_K,   256, 32, 20, 5e-4, "TM16 Q4_K"   },
            { GGML_TYPE_Q5_K,   256, 32, 20, 5e-4, "TM16 Q5_K"   },
            { GGML_TYPE_Q6_K,   256, 32, 20, 5e-4, "TM16 Q6_K"   },
            { GGML_TYPE_Q8_0,   256, 32, 20, 5e-4, "TM16 Q8_0"   },
            { GGML_TYPE_IQ4_NL, 256, 48, 34, 5e-4, "TM16 IQ4_NL" },
            { GGML_TYPE_IQ4_XS, 256, 32, 20, 5e-4, "TM16 IQ4_XS" },
            { GGML_TYPE_NVFP4,  256, 32, 20, 1e-3, "TM16 NVFP4"  },
            { GGML_TYPE_BF16,   256, 32, 20, 5e-4, "TM16 BF16"   },
            { GGML_TYPE_F16,    256, 32, 20, 5e-4, "TM16 F16"    },
        };
        for (const auto & tc : cases) {
            run_mmid_case(tc.name, tc.wt, tc.K, 75, tc.n_exp, 4, tc.n_tok, true, true, false, true, tc.tol);
        }
        run_mmid_case("TM16 Q8_0 per-slot",    GGML_TYPE_Q8_0, 256, 75, 32, 4, 20, false, true, false, true, 5e-4);
        run_mmid_case("TM16 Q8_0 all-dropped", GGML_TYPE_Q8_0, 256, 75, 32, 4, 20, true,  true, true,  false, 1e-6);
    }

    // 3. Multi-WG 3-pass scatter + blockmap (T > 4096) including TM=32 and TM=64 (Q6_K)
    run_mmid_case("MultiWG T=5120 Q8_0 TM32", GGML_TYPE_Q8_0, 128, 64, 64, 8, 640, true, true, false, true, 5e-4);
    run_mmid_case("MultiWG T=5120 Q6_K TM64", GGML_TYPE_Q6_K, 256, 64, 64, 8, 640, true, true, false, true, 5e-4);

    // 4. Max-expert ne=1024 LDS boundary (both 1-WG Tier 1 and multi-WG Tier 2)
    run_mmid_case("ne=1024 1WG T1 Q8_0",      GGML_TYPE_Q8_0, 128, 32, 1024, 4,  16, true, true, false, true, 1e-4);
    run_mmid_case("ne=1024 MultiWG T2 Q8_0",  GGML_TYPE_Q8_0, 128, 32, 1024, 8, 520, true, true, false, true, 5e-4);

    // 5. Cross-op moe_cache reuse (gate + up + swiglu + down) across Tier 1, TM=16, and mixed TM32/TM64 partial hit
    {
        struct ffn_case { ggml_type w_gu; ggml_type w_dn; int64_t n_exp; int64_t n_used; int64_t n_tok; const char * label; };
        const ffn_case cases[] = {
            { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 32, 4,  12, "MoE cache T1 gate+up+down"     },
            { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 32, 4,  20, "MoE cache TM16 gate+up+down"   },
            { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K,  8, 4, 120, "MoE cache TM32+TM64 partial"   },
        };
        for (const auto & fc : cases) {
            const int64_t D = 256, H = 256;
            std::vector<int32_t> idv((size_t) (fc.n_used * fc.n_tok));
            for (int64_t t = 0; t < fc.n_tok; ++t) {
                for (int64_t u = 0; u < fc.n_used; ++u) {
                    idv[(size_t) (t * fc.n_used + u)] = (t + u) % 11 == 0 ? -1 : (int32_t) ((t * 5 + u * 3) % fc.n_exp);
                }
            }
            auto eval_ffn = [&](ggml_backend_t backend) {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * x    = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, 1, fc.n_tok);
                ggml_tensor * wg   = ggml_new_tensor_3d(ctx_in, fc.w_gu, D, H, fc.n_exp);
                ggml_tensor * wu   = ggml_new_tensor_3d(ctx_in, fc.w_gu, D, H, fc.n_exp);
                ggml_tensor * wd   = ggml_new_tensor_3d(ctx_in, fc.w_dn, H, D, fc.n_exp);
                ggml_tensor * ids  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, fc.n_used, fc.n_tok);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_tensor_det(x,  7);
                fill_tensor_det(wg, 11);
                fill_tensor_det(wu, 19);
                fill_tensor_det(wd, 23);
                ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * g   = ggml_mul_mat_id(ctx, wg, x, ids);
                ggml_tensor * u   = ggml_mul_mat_id(ctx, wu, x, ids);
                ggml_tensor * act = ggml_swiglu_split(ctx, g, u);
                ggml_tensor * out = ggml_mul_mat_id(ctx, wd, act, ids);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };
            const auto got = eval_ffn(gpu);
            const auto ref = eval_ffn(cpu);
            double sse = 0.0, ssq = 0.0;
            bool finite = true;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) { finite = false; break; }
                const double d = (double) got[i] - (double) ref[i];
                sse += d * d;
                ssq += (double) ref[i] * (double) ref[i];
            }
            const double nmse = ssq > 0.0 ? sse / ssq : sse;
            const bool ok = finite && nmse <= 1e-3;
            std::printf("Pack4C1 %-42s: nmse=%.3e: %s\n", fc.label, nmse, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }

    // 6. Cross-op moe_cache invalidation when ids is mutated in-place between two MUL_MAT_ID nodes
    {
        const int64_t K = 256, N = 64, n_exp = 32, n_used = 4, n_tok = 12;
        std::vector<int32_t> idv_a((size_t) (n_used * n_tok));
        std::vector<int32_t> idv_b((size_t) (n_used * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t u = 0; u < n_used; ++u) {
                idv_a[(size_t) (t * n_used + u)] = (int32_t) ((t + u) % n_exp);
                idv_b[(size_t) (t * n_used + u)] = (int32_t) ((n_exp - 1 - ((t * 3 + u * 5) % n_exp)) % n_exp);
            }
        }
        auto eval_mut = [&](ggml_backend_t backend) {
            ggml_context * ctx_in = graph_ctx(16);
            ggml_tensor * w     = ggml_new_tensor_3d(ctx_in, GGML_TYPE_Q8_0, K, N, n_exp);
            ggml_tensor * x     = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, K, 1, n_tok);
            ggml_tensor * ids_a = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * ids_b = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, n_used, n_tok);
            ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
            fill_tensor_det(w, 37);
            fill_tensor_det(x, 43);
            ggml_backend_tensor_set(ids_a, idv_a.data(), 0, ggml_nbytes(ids_a));
            ggml_backend_tensor_set(ids_b, idv_b.data(), 0, ggml_nbytes(ids_b));

            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * m0  = ggml_mul_mat_id(ctx, w, x, ids_a);
            ggml_tensor * mut = ggml_cpy(ctx, ids_b, ids_a);
            ggml_tensor * m1  = ggml_mul_mat_id(ctx, w, x, ids_a);
            ggml_tensor * sum = ggml_add(ctx, m0, m1);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, m0);
            ggml_build_forward_expand(gf, mut);
            ggml_build_forward_expand(gf, sum);
            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            ggml_gallocr_alloc_graph(galloc, gf);
            ggml_backend_graph_compute(backend, gf);

            std::vector<float> res((size_t) ggml_nelements(sum));
            ggml_backend_tensor_get(sum, res.data(), 0, ggml_nbytes(sum));
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
            ggml_backend_buffer_free(buf_in);
            ggml_free(ctx_in);
            return res;
        };
        const auto got = eval_mut(gpu);
        const auto ref = eval_mut(cpu);
        double sse = 0.0, ssq = 0.0;
        bool finite = true;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) { finite = false; break; }
            const double d = (double) got[i] - (double) ref[i];
            sse += d * d;
            ssq += (double) ref[i] * (double) ref[i];
        }
        const double nmse = ssq > 0.0 ? sse / ssq : sse;
        const bool ok = finite && nmse <= 1e-4;
        std::printf("Pack4C1 %-42s: nmse=%.3e: %s\n", "MoE cache ids-overwrite invalidation", nmse, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // 7. Cross-op moe_cache invalidation when an empty-src MUL_MAT zeroes over cached scratch
    {
        const int64_t K = 256, N = 64, n_exp = 16, n_used = 4, n_tok = 6;
        std::vector<int32_t> idv((size_t) (n_used * n_tok));
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t u = 0; u < n_used; ++u) {
                idv[(size_t) (t * n_used + u)] = (int32_t) ((t * 3 + u * 5) % n_exp);
            }
        }
        auto eval_empty_zero = [&](ggml_backend_t backend, bool with_empty_zero) {
            ggml_context * ctx_in = graph_ctx(16);
            ggml_tensor * w     = ggml_new_tensor_3d(ctx_in, GGML_TYPE_Q8_0, K, N, n_exp);
            ggml_tensor * x     = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, K, 1, n_tok);
            ggml_tensor * ids   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, n_used, n_tok);
            ggml_tensor * ew    = with_empty_zero ? ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 0, 162) : nullptr;
            ggml_tensor * ex    = with_empty_zero ? ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 0, 10)  : nullptr;
            ggml_tensor * c0buf = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, N, n_used, n_tok);
            if (ew) { ew->nb[1] = sizeof(float); ex->nb[1] = sizeof(float); }
            ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
            fill_tensor_det(w, 53);
            fill_tensor_det(x, 59);
            ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * m0  = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_tensor * c0  = ggml_cpy(ctx, m0, c0buf);
            // put >4 ops between c0 and z so c0's lookahead does not hide empty-src bug
            ggml_tensor * d1  = ggml_scale_inplace(ctx, c0, 1.0f);
            ggml_tensor * d2  = ggml_scale_inplace(ctx, d1, 1.0f);
            ggml_tensor * d3  = ggml_scale_inplace(ctx, d2, 1.0f);
            ggml_tensor * d4  = ggml_scale_inplace(ctx, d3, 1.0f);
            ggml_tensor * z   = with_empty_zero ? ggml_mul_mat(ctx, ew, ex) : nullptr;
            ggml_tensor * m1  = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_tensor * sum = ggml_add(ctx, d4, m1);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, d4);
            if (z) {
                ggml_build_forward_expand(gf, z);
            }
            ggml_build_forward_expand(gf, sum);
            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            ggml_gallocr_alloc_graph(galloc, gf);
            ggml_backend_graph_compute(backend, gf);

            std::vector<float> res((size_t) ggml_nelements(sum));
            ggml_backend_tensor_get(sum, res.data(), 0, ggml_nbytes(sum));
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
            ggml_backend_buffer_free(buf_in);
            ggml_free(ctx_in);
            return res;
        };
        const auto got = eval_empty_zero(gpu, true);
        const auto ref = eval_empty_zero(cpu, false);
        double sse = 0.0, ssq = 0.0;
        bool finite = true;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) { finite = false; break; }
            const double d = (double) got[i] - (double) ref[i];
            sse += d * d;
            ssq += (double) ref[i] * (double) ref[i];
        }
        const double nmse = ssq > 0.0 ? sse / ssq : sse;
        const bool ok = finite && nmse <= 1e-4;
        std::printf("Pack4C1 %-42s: nmse=%.3e: %s\n", "MoE cache empty-src zero invalidation", nmse, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // 8. Non-contiguous ids (nb21 > ne20 * 4), odd n_used=3, F16 src1, and unaligned Q4_K view
    {
        // 8a. Odd n_used=3 + non-contiguous ids (strided nb21) on Tier 1 and Multi-WG Tier 2
        struct strided_case {
            const char * label;
            ggml_type    wt;
            int64_t      K, N, n_exp, n_used, n_tok;
        };
        const strided_case scases[] = {
            { "Strided ids n_used=3 1WG T1 Q8_0",    GGML_TYPE_Q8_0, 256, 64, 32, 3, 12  },
            { "Strided ids n_used=3 MultiWG T2 Q8_0",GGML_TYPE_Q8_0, 256, 64, 32, 3, 1500 },
        };
        for (const auto & sc : scases) {
            const int64_t pad_used = sc.n_used + 3; // stride > ne20 * 4
            std::vector<int32_t> idv((size_t) (pad_used * sc.n_tok), -1);
            for (int64_t t = 0; t < sc.n_tok; ++t) {
                for (int64_t u = 0; u < sc.n_used; ++u) {
                    idv[(size_t) (t * pad_used + u)] = ((t + u) % 11 == 0) ? -1 : (int32_t) ((t * 7 + u * 5) % sc.n_exp);
                }
            }
            auto eval_s = [&](ggml_backend_t backend) {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * w    = ggml_new_tensor_3d(ctx_in, sc.wt, sc.K, sc.N, sc.n_exp);
                ggml_tensor * x    = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, sc.K, 1, sc.n_tok);
                ggml_tensor * idsp = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, pad_used, sc.n_tok);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_tensor_det(w, 61);
                fill_tensor_det(x, 67);
                ggml_backend_tensor_set(idsp, idv.data(), 0, ggml_nbytes(idsp));

                ggml_context * ctx = graph_ctx(32);
                ggml_tensor * ids = ggml_view_2d(ctx, idsp, sc.n_used, sc.n_tok, idsp->nb[1], 0);
                ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };
            const auto got = eval_s(gpu);
            const auto ref = eval_s(cpu);
            double sse = 0.0, ssq = 0.0;
            bool finite = true;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) { finite = false; break; }
                const double d = (double) got[i] - (double) ref[i];
                sse += d * d;
                ssq += (double) ref[i] * (double) ref[i];
            }
            const double nmse = ssq > 0.0 ? sse / ssq : sse;
            const bool ok = finite && nmse <= 1e-4;
            std::printf("Pack4C1 %-42s: nmse=%.3e: %s\n", sc.label, nmse, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // 8b. Unaligned Q4_K src0 view (offset=4 bytes, breaks 16B uint4 alignment)
        {
            const int64_t K = 256, N = 64, n_exp = 16, n_used = 4, n_tok = 12;
            const size_t row_bytes = ggml_row_size(GGML_TYPE_Q4_K, K);
            const size_t exp_bytes = row_bytes * (size_t) N;
            const size_t total_bytes = (size_t) (K * N * n_exp) + 16;
            std::vector<int32_t> idv((size_t) (n_used * n_tok));
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int64_t u = 0; u < n_used; ++u) {
                    idv[(size_t) (t * n_used + u)] = (int32_t) ((t * 5 + u * 3) % n_exp);
                }
            }
            // build deterministic Q4_K weight payload once on host
            std::vector<uint8_t> raw_w(total_bytes, 0);
            {
                ggml_context * ctmp = graph_ctx(8);
                ggml_tensor * wtmp = ggml_new_tensor_3d(ctmp, GGML_TYPE_Q4_K, K, N, n_exp);
                ggml_backend_buffer_t btmp = ggml_backend_alloc_ctx_tensors(ctmp, cpu);
                fill_tensor_det(wtmp, 71);
                memcpy(raw_w.data() + 4, wtmp->data, ggml_nbytes(wtmp));
                ggml_backend_buffer_free(btmp);
                ggml_free(ctmp);
            }
            auto eval_unalign = [&](ggml_backend_t backend) {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * raw = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I8, (int64_t) total_bytes);
                ggml_tensor * x   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, K, 1, n_tok);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, n_used, n_tok);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                ggml_backend_tensor_set(raw, raw_w.data(), 0, total_bytes);
                fill_tensor_det(x, 73);
                ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

                ggml_context * ctx = graph_ctx(32);
                ggml_tensor * w   = ggml_view_3d(ctx, raw, K, N, n_exp, row_bytes, exp_bytes, 4);
                w->type = GGML_TYPE_Q4_K;
                w->nb[0] = ggml_type_size(GGML_TYPE_Q4_K);
                ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };
            const auto got = eval_unalign(gpu);
            const auto ref = eval_unalign(cpu);
            double sse = 0.0, ssq = 0.0;
            bool finite = true;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) { finite = false; break; }
                const double d = (double) got[i] - (double) ref[i];
                sse += d * d;
                ssq += (double) ref[i] * (double) ref[i];
            }
            const double nmse = ssq > 0.0 ? sse / ssq : sse;
            const bool ok = finite && nmse <= 1e-4;
            std::printf("Pack4C1 %-42s: nmse=%.3e: %s\n", "Q4_K unaligned-view src0 guard", nmse, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // 8c. F16 src1 on Tier 2 TM=16 (_f16_n_w64) and TM=32 (_f16_w64)
        struct f16_src1_case {
            const char * label;
            ggml_type    wt;
            int64_t      K, N, n_exp, n_used, n_tok;
        };
        const f16_src1_case f16_cases[] = {
            { "F16 src1 TM=16 Q8_0",  GGML_TYPE_Q8_0, 256, 64, 32, 2, 32 },
            { "F16 src1 TM=16 Q4_K",  GGML_TYPE_Q4_K, 256, 64, 32, 2, 32 },
            { "F16 src1 TM=16 F16",   GGML_TYPE_F16,  256, 64, 32, 2, 32 },
            { "F16 src1 TM=32 Q8_0",  GGML_TYPE_Q8_0, 256, 64, 16, 4, 32 },
        };
        for (const auto & fc : f16_cases) {
            std::vector<int32_t> idv((size_t) (fc.n_used * fc.n_tok));
            for (int64_t t = 0; t < fc.n_tok; ++t) {
                for (int64_t u = 0; u < fc.n_used; ++u) {
                    idv[(size_t) (t * fc.n_used + u)] = ((t + u) % 9 == 0) ? -1 : (int32_t) ((t * 5 + u * 3) % fc.n_exp);
                }
            }
            auto eval_f16s1 = [&](ggml_backend_t backend, bool f16_src1) {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * w   = ggml_new_tensor_3d(ctx_in, fc.wt, fc.K, fc.N, fc.n_exp);
                ggml_tensor * xf  = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F16, fc.K, 1, fc.n_tok);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, fc.n_used, fc.n_tok);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_tensor_det(w, 79);
                fill_tensor_det(xf, 83);
                ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

                ggml_context * ctx = graph_ctx(32);
                ggml_tensor * x   = f16_src1 ? xf : ggml_cast(ctx, xf, GGML_TYPE_F32);
                ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };
            const auto got = eval_f16s1(gpu, true);
            const auto ref = eval_f16s1(cpu, false);
            double sse = 0.0, ssq = 0.0;
            bool finite = true;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) { finite = false; break; }
                const double d = (double) got[i] - (double) ref[i];
                sse += d * d;
                ssq += (double) ref[i] * (double) ref[i];
            }
            const double nmse = ssq > 0.0 ? sse / ssq : sse;
            const bool ok = finite && nmse <= 1e-4;
            std::printf("Pack4C1 %-42s: nmse=%.3e: %s\n", fc.label, nmse, ok ? "OK" : "FAIL");
            failures += ok ? 0 : 1;
        }

        // 8d. Heavy-collision / uneven-count / determinism stress (1-WG Tier 1 + Multi-WG Tier 2)
        {
            const int64_t K = 512, N = 256, n_exp = 256, n_used = 8, n_tok = 16;
            std::vector<int32_t> idv((size_t) (n_used * n_tok));
            // uneven Zipfian counts hitting nr = 1, 2, 3, 4 and multi-block hot experts on default Tier 1
            for (int64_t t = 0; t < n_tok; ++t) {
                idv[(size_t) (t * n_used + 0)] = (t < 15) ? 0 : 10;
                idv[(size_t) (t * n_used + 1)] = (t < 13) ? 1 : (int32_t)(20 + t);
                idv[(size_t) (t * n_used + 2)] = (t < 6)  ? 2 : (int32_t)(40 + t);
                idv[(size_t) (t * n_used + 3)] = (int32_t) (70 + (t % 7));
                idv[(size_t) (t * n_used + 4)] = (int32_t) (90 + (t % 5));
                idv[(size_t) (t * n_used + 5)] = (int32_t) (110 + (t % 11));
                idv[(size_t) (t * n_used + 6)] = (int32_t) (150 + t);
                idv[(size_t) (t * n_used + 7)] = (int32_t) (200 + (t % 9));
            }
            const ggml_type dtypes[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_BF16 };
            for (int per_slot = 0; per_slot < 2; ++per_slot) {
                for (ggml_type wt : dtypes) {
                    const int64_t ne11 = per_slot ? n_used : 1;
                    ggml_context * ctx_c = graph_ctx(16);
                    ggml_tensor * wc   = ggml_new_tensor_3d(ctx_c, wt, K, N, n_exp);
                    ggml_tensor * xc   = ggml_new_tensor_3d(ctx_c, GGML_TYPE_F32, K, ne11, n_tok);
                    ggml_tensor * idsc = ggml_new_tensor_2d(ctx_c, GGML_TYPE_I32, n_used, n_tok);
                    ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, cpu);
                    fill_tensor_det(wc, 89);
                    fill_tensor_det(xc, 97);
                    ggml_backend_tensor_set(idsc, idv.data(), 0, ggml_nbytes(idsc));

                    std::vector<float> ref((size_t) (N * n_used * n_tok));
                    {
                        ggml_context * cg = graph_ctx(32);
                        ggml_tensor * out = ggml_mul_mat_id(cg, wc, xc, idsc);
                        ggml_cgraph * gf  = ggml_new_graph(cg);
                        ggml_build_forward_expand(gf, out);
                        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
                        ggml_gallocr_alloc_graph(ga, gf);
                        ggml_backend_graph_compute(cpu, gf);
                        ggml_backend_tensor_get(out, ref.data(), 0, ggml_nbytes(out));
                        ggml_gallocr_free(ga);
                        ggml_free(cg);
                    }

                    ggml_context * ctx_g = graph_ctx(16);
                    ggml_tensor * wg   = ggml_new_tensor_3d(ctx_g, wt, K, N, n_exp);
                    ggml_tensor * xg   = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, K, ne11, n_tok);
                    ggml_tensor * idsg = ggml_new_tensor_2d(ctx_g, GGML_TYPE_I32, n_used, n_tok);
                    ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors(ctx_g, gpu);
                    ggml_backend_tensor_set(wg,   wc->data,   0, ggml_nbytes(wg));
                    ggml_backend_tensor_set(xg,   xc->data,   0, ggml_nbytes(xg));
                    ggml_backend_tensor_set(idsg, idv.data(), 0, ggml_nbytes(idsg));

                    ggml_context * cg = graph_ctx(32);
                    ggml_tensor * out = ggml_mul_mat_id(cg, wg, xg, idsg);
                    ggml_cgraph * gf  = ggml_new_graph(cg);
                    ggml_build_forward_expand(gf, out);
                    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
                    ggml_gallocr_alloc_graph(ga, gf);

                    std::vector<float> r0((size_t) ggml_nelements(out));
                    std::vector<float> r ((size_t) ggml_nelements(out));
                    double max_nmse = 0.0;
                    double max_diff_r0 = 0.0;
                    int n_nondet = 0;
                    for (int rep = 0; rep < 10; ++rep) {
                        ggml_backend_graph_compute(gpu, gf);
                        ggml_backend_tensor_get(out, r.data(), 0, ggml_nbytes(out));
                        if (rep == 0) {
                            r0 = r;
                        }
                        double sse = 0.0, ssq = 0.0;
                        bool diff = false;
                        for (size_t i = 0; i < r.size(); ++i) {
                            const double d = (double) r[i] - (double) ref[i];
                            sse += d * d;
                            ssq += (double) ref[i] * (double) ref[i];
                            const double dr = std::fabs((double) r[i] - (double) r0[i]);
                            if (dr > 0.0) { diff = true; max_diff_r0 = std::max(max_diff_r0, dr); }
                        }
                        if (diff) { n_nondet++; }
                        max_nmse = std::max(max_nmse, ssq > 0.0 ? sse / ssq : sse);
                    }
                    const bool ok = max_nmse <= 1e-4 && n_nondet == 0;
                    std::printf("Pack4C1 Zipf %-6s %-22s: max_nmse=%.3e nondet=%d/10 max_dr=%.3e: %s\n",
                        ggml_type_name(wt), per_slot ? "per-slot" : "bcast", max_nmse, n_nondet, max_diff_r0, ok ? "OK" : "FAIL");
                    failures += ok ? 0 : 1;

                    ggml_gallocr_free(ga);
                    ggml_free(cg);
                    ggml_backend_buffer_free(buf_g);
                    ggml_free(ctx_g);
                    ggml_backend_buffer_free(buf_c);
                    ggml_free(ctx_c);
                }
            }

            // Multi-WG scatter_place determinism (T = 5120 > 4096)
            {
                const int64_t K2 = 256, N2 = 64, n_exp2 = 64, n_used2 = 8, n_tok2 = 640;
                std::vector<int32_t> idv2((size_t) (n_used2 * n_tok2));
                for (int64_t t = 0; t < n_tok2; ++t) {
                    for (int64_t u = 0; u < n_used2; ++u) {
                        idv2[(size_t) (t * n_used2 + u)] = (u == 0) ? 0 : (int32_t) ((t * 7 + u * 13) % n_exp2);
                    }
                }
                ggml_context * ctx_g = graph_ctx(16);
                ggml_tensor * wg   = ggml_new_tensor_3d(ctx_g, GGML_TYPE_Q8_0, K2, N2, n_exp2);
                ggml_tensor * xg   = ggml_new_tensor_3d(ctx_g, GGML_TYPE_F32, K2, 1, n_tok2);
                ggml_tensor * idsg = ggml_new_tensor_2d(ctx_g, GGML_TYPE_I32, n_used2, n_tok2);
                ggml_backend_buffer_t buf_g = ggml_backend_alloc_ctx_tensors(ctx_g, gpu);
                fill_tensor_det(wg, 101);
                fill_tensor_det(xg, 103);
                ggml_backend_tensor_set(idsg, idv2.data(), 0, ggml_nbytes(idsg));

                ggml_context * cg = graph_ctx(32);
                ggml_tensor * out = ggml_mul_mat_id(cg, wg, xg, idsg);
                ggml_cgraph * gf  = ggml_new_graph(cg);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
                ggml_gallocr_alloc_graph(ga, gf);

                std::vector<float> r0((size_t) ggml_nelements(out));
                std::vector<float> r ((size_t) ggml_nelements(out));
                double max_dr = 0.0;
                int n_nondet = 0;
                for (int rep = 0; rep < 5; ++rep) {
                    ggml_backend_graph_compute(gpu, gf);
                    ggml_backend_tensor_get(out, r.data(), 0, ggml_nbytes(out));
                    if (rep == 0) { r0 = r; }
                    bool diff = false;
                    for (size_t i = 0; i < r.size(); ++i) {
                        const double dr = std::fabs((double) r[i] - (double) r0[i]);
                        if (dr > 0.0) { diff = true; max_dr = std::max(max_dr, dr); }
                    }
                    if (diff) { n_nondet++; }
                }
                const bool ok = n_nondet == 0;
                std::printf("Pack4C1 MultiWG T=5120 Q8_0 determinism          : nondet=%d/5 max_dr=%.3e: %s\n",
                    n_nondet, max_dr, ok ? "OK" : "FAIL");
                failures += ok ? 0 : 1;

                ggml_gallocr_free(ga);
                ggml_free(cg);
                ggml_backend_buffer_free(buf_g);
                ggml_free(ctx_g);
            }
        }
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failures;
}

// CONVOLVE_SILU_REPLAY, CONV1D_DW_SILU, and GDN rs_replay fusion verification
// (use_prows + use_l2q/l2k + use_raw_fuse + fold_dst + has_store_pend + chunk-64 WY replay).
static int run_gdn_conv_replay_cases() {
    int failures = 0;

    // 1. Structural guard checks for CONVOLVE_SILU_REPLAY
    {
        auto run_csr_guard = [](int64_t n_conv, int64_t n_tok, bool use_silu, ggml_metal_fusion_mode mode) {
            ggml_context * ctx = graph_ctx(128);
            const int64_t C = 64, n_hist = n_conv + 6, S = 1;
            ggml_tensor * hist_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C * n_hist, 2);
            ggml_tensor * hist     = ggml_view_3d(ctx, ggml_reshape_3d(ctx, hist_all, C, n_hist, 2), C, n_hist, S, C * sizeof(float), C * n_hist * sizeof(float), 0);
            ggml_tensor * win_cols = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_conv);
            ggml_tensor * x        = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, n_tok, S);
            ggml_tensor * w        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv + 1, C);

            ggml_tensor * gr   = ggml_get_rows(ctx, hist, win_cols);
            ggml_tensor * cols = ggml_concat(ctx, gr, x, 1);
            ggml_tensor * tail = ggml_view_3d(ctx, cols, C, n_conv, S, cols->nb[1], cols->nb[2], n_tok * cols->nb[1]);
            ggml_tensor * hdst = ggml_view_3d(ctx, ggml_reshape_3d(ctx, hist_all, C, n_hist, 2), C, n_conv, S, C * sizeof(float), C * n_hist * sizeof(float), 0);
            ggml_tensor * cpy  = ggml_cpy(ctx, tail, hdst);
            ggml_tensor * cont = ggml_cont(ctx, ggml_transpose(ctx, cols));
            ggml_tensor * conv = ggml_ssm_conv(ctx, cont, w);
            ggml_tensor * out  = use_silu ? ggml_silu(ctx, ggml_reshape_2d(ctx, conv, C, n_tok * S))
                                          : ggml_sigmoid(ctx, ggml_reshape_2d(ctx, conv, C, n_tok * S));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, cpy);
            ggml_build_forward_expand(gf, out);
            int len = 1;
            const ggml_metal_fusion * f = fusion_at_mode(gf, gr, mode, &len);
            const bool matched = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_CONVOLVE_SILU_REPLAY;
            ggml_free(ctx);
            return matched ? len : 0;
        };

        // structural mode matches across T so graph_optimize packing stays invariant between reserve (T=512) and decode;
        // full mode rejects n_tok > 16 or n_conv + n_tok > 24 at runtime
        const int ok_t1  = run_csr_guard(3, 1,   true,  GGML_METAL_FUSION_STRUCTURAL);
        const int ok_t4  = run_csr_guard(3, 4,   true,  GGML_METAL_FUSION_STRUCTURAL);
        const int ok_512 = run_csr_guard(3, 512, true,  GGML_METAL_FUSION_STRUCTURAL);
        const int bad_sg = run_csr_guard(3, 4,   false, GGML_METAL_FUSION_STRUCTURAL);
        const int bad_t  = run_csr_guard(3, 17,  true,  GGML_METAL_FUSION_FULL);
        const int bad_sm = run_csr_guard(12, 13, true,  GGML_METAL_FUSION_FULL);
        const bool ok = ok_t1 == 6 && ok_t4 == 6 && ok_512 == 6 && bad_sg == 0 && bad_t == 0 && bad_sm == 0;
        std::printf("CONVOLVE_SILU_REPLAY guards t1=%d t4=%d t512=%d sig=%d full_t17=%d full_sum25=%d (expected 6,6,6,0,0,0): %s\n",
            ok_t1, ok_t4, ok_512, bad_sg, bad_t, bad_sm, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev_gpu) {
        return failures;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    if (!gpu || !cpu) {
        if (gpu) ggml_backend_free(gpu);
        if (cpu) ggml_backend_free(cpu);
        return failures + 1;
    }

    // 2. Metal vs CPU numerical tests for CONVOLVE_SILU_REPLAY (in-place hist_dst == hist, T=1/4, S=1/2, keep=0/1)
    for (int tc = 0; tc < 3; ++tc) {
        const int64_t C      = 128;
        const int64_t n_conv = 3;
        const int64_t n_tok  = tc == 0 ? 1 : 4;
        const int64_t S      = tc == 2 ? 2 : 1;
        const bool    keep   = tc != 0;
        const int64_t n_hist = n_conv + 6;
        const int64_t n_dst  = keep ? (n_conv + n_tok) : n_conv;
        const int64_t n_cells = 4;

        auto eval_csr = [&](ggml_backend_t backend, bool & fused_out) {
            ggml_context * ctx = graph_ctx(128);
            ggml_tensor * hist_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C * n_hist, n_cells);
            ggml_tensor * win_cols   = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_conv, S);
            ggml_tensor * x          = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, n_tok, S);
            ggml_tensor * w          = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv + 1, C);

            ggml_tensor * h3   = ggml_reshape_3d(ctx, hist_cache, C, n_hist, n_cells);
            ggml_tensor * hist = ggml_view_3d(ctx, h3, C, n_hist, S, h3->nb[1], h3->nb[2], 1 * h3->nb[2]);
            ggml_tensor * gr   = ggml_get_rows(ctx, hist, win_cols);
            ggml_tensor * cols = ggml_concat(ctx, gr, x, 1);
            ggml_tensor * tail = ggml_view_3d(ctx, cols, C, n_dst, S, cols->nb[1], cols->nb[2], (n_conv + n_tok - n_dst) * cols->nb[1]);
            ggml_tensor * hdst = ggml_view_3d(ctx, h3, C, n_dst, S, h3->nb[1], h3->nb[2], 1 * h3->nb[2]);
            ggml_tensor * cpy  = ggml_cpy(ctx, tail, hdst);
            ggml_tensor * cont = ggml_cont(ctx, ggml_transpose(ctx, cols));
            ggml_tensor * conv = ggml_ssm_conv(ctx, cont, w);
            ggml_tensor * out  = ggml_silu(ctx, ggml_reshape_2d(ctx, conv, C, n_tok * S));

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            fill_tensor_det(hist_cache, 11 + tc);
            fill_tensor_det(x, 23 + tc);
            fill_tensor_det(w, 37 + tc);
            std::vector<int32_t> wc((size_t) (n_conv * S));
            for (int64_t s = 0; s < S; ++s) {
                const int32_t base = (int32_t) (s == 0 ? 2 : 1);
                for (int64_t j = 0; j < n_conv; ++j) {
                    wc[(size_t) (s * n_conv + j)] = base + (int32_t) j;
                }
            }
            ggml_backend_tensor_set(win_cols, wc.data(), 0, ggml_nbytes(win_cols));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, cpy);
            ggml_build_forward_expand(gf, out);

            if (backend == gpu) {
                const ggml_metal_fusion * f = fusion_at_mode(gf, gr, GGML_METAL_FUSION_FULL);
                fused_out = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_CONVOLVE_SILU_REPLAY;
            }
            ggml_backend_graph_compute(backend, gf);

            std::vector<float> res((size_t) (ggml_nelements(out) + ggml_nelements(hist_cache)));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_backend_tensor_get(hist_cache, res.data() + ggml_nelements(out), 0, ggml_nbytes(hist_cache));

            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        bool fused = false;
        const auto g = eval_csr(gpu, fused);
        bool dummy = false;
        const auto c = eval_csr(cpu, dummy);
        float max_diff = 0.0f;
        for (size_t i = 0; i < g.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(g[i] - c[i]));
        }
        const bool ok = fused && max_diff <= 1e-4f;
        char label[64];
        std::snprintf(label, sizeof(label), "CONVOLVE_SILU_REPLAY T=%lld S=%lld", (long long) n_tok, (long long) S);
        std::printf("Metal vs CPU %-28s: fused=%d max_diff=%.6g (tol=0.0001): %s\n",
            label, fused, max_diff, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // 3. Metal vs CPU numerical test for CONV1D_DW_SILU (PLE dilated conv d0=3 pattern)
    failures += run_metal_vs_cpu("CONV1D_DW_SILU d0=3 C=128 T=32", gpu, cpu, GGML_METAL_FUSION_CONV1D_DW_SILU, 1e-4f,
        [](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
            GGML_UNUSED(pre);
            const int64_t C = 128, T = 32, K = 4, D = 3;
            const int64_t L = T + (K - 1) * D;
            ggml_tensor * x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, L, 1, C);
            ggml_tensor * w      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, C);
            ggml_tensor * kshape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
            inputs = { x, w, kshape };
            ggml_tensor * im  = ggml_im2col(ctx, kshape, x, 1, 0, 0, 0, D, 0, false, GGML_TYPE_F32);
            ggml_tensor * ir  = ggml_reshape_4d(ctx, im, K, T, C, 1);
            ggml_tensor * mm  = ggml_mul_mat(ctx, w, ir);
            ggml_tensor * pr  = ggml_cont(ctx, ggml_permute(ctx, mm, 2, 1, 0, 3));
            ggml_tensor * res = ggml_silu(ctx, ggml_reshape_3d(ctx, pr, C, T, 1));
            outputs = { res };
            fstart = im;
        }) ? 0 : 1;

    // 4. Full GDN rs_replay fusion: rows_src + fold_dst + use_prows + use_l2q/l2k + use_raw_fuse + has_store_pend
    //    Includes T=1 (keep=0), T=4 (keep=1, B=1 and B=2), T=260 (chunk-64 + replay + raw + fold), and n_rs > B guard.
    struct gdn_replay_cfg {
        const char * name;
        int64_t      Hk, Hv, T, B;
        int64_t      n_rs; // rows gathered from spk/spv/spgb (> B exercises extra-row guard disabling use_prows)
        bool         keep;
        bool         expect_l2;
        bool         expect_prows;
        bool         expect_rows;
        bool         expect_fold;
        bool         run_opt;
    };
    const gdn_replay_cfg cfgs[] = {
        { "GDN replay T=1 B=1 keep=0",       2,  4,   1, 1, 1, false, true,  true,  true,  true, false },
        { "GDN replay T=4 B=1 keep=1",       2,  4,   4, 1, 1, true,  true,  true,  true,  true, false },
        { "GDN replay T=4 B=2 keep=1",       2,  4,   4, 2, 2, true,  true,  true,  false, true, false },
        { "GDN replay T=34 opt keep=0",      2,  4,  34, 1, 1, false, false, true,  true,  true, true  },
        { "GDN replay T=260 chunk64",       16, 32, 260, 1, 1, false, false, true,  true,  true, true  },
        { "GDN replay T=260 keep=1 chunk",  16, 32, 260, 1, 1, true,  false, true,  true,  true, true  },
        { "GDN replay T=769 Hv=8 bv16",      4,  8, 769, 1, 1, false, false, true,  true,  true, true  },
        { "GDN replay n_rs>B guard",         2,  4,   4, 2, 3, true,  true,  false, false, true, false },
    };

    for (const auto & cfg : cfgs) {
        const int64_t S       = 128;
        const int64_t n_pend  = 4;
        const int64_t n_cells = 4;
        const int64_t kv_head = 1;
        const int64_t n_embd_s = S * S * cfg.Hv;

        auto eval_gdn_rep = [&](ggml_backend_t backend, ggml_metal_gdn_plan * plan_out) {
            ggml_context * ctx = graph_ctx(256);
            ggml_tensor * s_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_s, n_cells);
            ggml_tensor * spk     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * cfg.Hk * n_pend, n_cells);
            ggml_tensor * spv     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * cfg.Hv * n_pend, n_cells);
            ggml_tensor * spgb    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.Hv * 2 * n_pend, n_cells);
            ggml_tensor * s_idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cfg.B);
            ggml_tensor * p_idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cfg.n_rs);
            ggml_tensor * rep_n   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cfg.B);
            // packed qkv and ba buffers matching qwen4exp strided views
            const int64_t qkv_ch = S * cfg.Hk * 2 + S * cfg.Hv;
            ggml_tensor * qkv_buf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, qkv_ch, cfg.T * cfg.B);
            ggml_tensor * ba_buf  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * cfg.Hv, cfg.T * cfg.B);
            ggml_tensor * dt_bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cfg.Hv);
            ggml_tensor * ssm_a   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cfg.Hv);

            const size_t nb1_qkv = qkv_buf->nb[1];
            ggml_tensor * q_raw = ggml_view_4d(ctx, qkv_buf, S, cfg.Hk, cfg.T, cfg.B,
                    S * sizeof(float), nb1_qkv, nb1_qkv * cfg.T, 0);
            ggml_tensor * k_raw = ggml_view_4d(ctx, qkv_buf, S, cfg.Hk, cfg.T, cfg.B,
                    S * sizeof(float), nb1_qkv, nb1_qkv * cfg.T, (size_t) (S * cfg.Hk) * sizeof(float));
            ggml_tensor * v_in  = ggml_view_4d(ctx, qkv_buf, S, cfg.Hv, cfg.T, cfg.B,
                    S * sizeof(float), nb1_qkv, nb1_qkv * cfg.T, (size_t) (2 * S * cfg.Hk) * sizeof(float));

            ggml_tensor * beta_in = ggml_view_4d(ctx, ba_buf, 1, cfg.Hv, cfg.T, cfg.B,
                    sizeof(float), ba_buf->nb[1], ba_buf->nb[1] * cfg.T, 0);
            ggml_tensor * alpha   = ggml_view_3d(ctx, ba_buf, cfg.Hv, cfg.T, cfg.B,
                    ba_buf->nb[1], ba_buf->nb[1] * cfg.T, (size_t) cfg.Hv * sizeof(float));

            // state gather (matching build_rs)
            ggml_tensor * st_rows = ggml_get_rows(ctx, s_cache, s_idx);
            ggml_tensor * st_4d   = ggml_reshape_4d(ctx, st_rows, S, S, cfg.Hv, cfg.B);

            // pending gathers with build_rs extra-row copy (empty when n_rs == B, non-empty when n_rs > B)
            auto build_pend = [&](ggml_tensor * cache, int64_t d0, int64_t d1, int64_t d2, ggml_tensor * & extra_cpy) {
                ggml_tensor * gr = ggml_get_rows(ctx, cache, p_idx);
                ggml_tensor * extra_src = ggml_view_2d(ctx, gr, cache->ne[0], cfg.n_rs - cfg.B, gr->nb[1], cfg.B * gr->nb[1]);
                ggml_tensor * extra_dst = ggml_view_2d(ctx, cache, cache->ne[0], cfg.n_rs - cfg.B, cache->nb[1], (kv_head + cfg.B) * cache->nb[1]);
                extra_cpy = ggml_cpy(ctx, extra_src, extra_dst);
                ggml_tensor * main_v = ggml_view_2d(ctx, gr, cache->ne[0], cfg.B, gr->nb[1], 0);
                return ggml_reshape_4d(ctx, main_v, d0, d1, d2, cfg.B);
            };
            ggml_tensor * ex_k = nullptr, * ex_v = nullptr, * ex_gb = nullptr;
            ggml_tensor * pk  = build_pend(spk,  S, cfg.Hk, n_pend,     ex_k);
            ggml_tensor * pv  = build_pend(spv,  S, cfg.Hv, n_pend,     ex_v);
            ggml_tensor * pgb = build_pend(spgb, 1, cfg.Hv, 2 * n_pend, ex_gb);

            // L2 norm on Q and K matching build_gdn_l2_norm (RMS_NORM(eps/S) + SCALE(1/sqrt(S)))
            const float fn = (float) S;
            ggml_tensor * q_n = ggml_scale(ctx, ggml_rms_norm(ctx, q_raw, 1e-6f / fn), 1.0f / std::sqrt(fn));
            ggml_tensor * k_n = ggml_scale(ctx, ggml_rms_norm(ctx, k_raw, 1e-6f / fn), 1.0f / std::sqrt(fn));

            // raw gate/beta activation chain matching qwen4exp
            ggml_tensor * g_act = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt_bias)), ssm_a);
            ggml_tensor * b_4d  = ggml_sigmoid(ctx, beta_in);
            ggml_tensor * g_4d  = ggml_reshape_4d(ctx, g_act, 1, cfg.Hv, cfg.T, cfg.B);

            ggml_tensor * res = ggml_gated_delta_net_ext(ctx, q_n, k_n, v_in, g_4d, b_4d, st_4d, pk, pv, pgb, rep_n, cfg.keep);
            ggml_tensor * out = ggml_view_4d(ctx, res, S, cfg.Hv, cfg.T, cfg.B,
                    S * sizeof(float), S * cfg.Hv * sizeof(float), S * cfg.Hv * cfg.T * sizeof(float), 0);
            ggml_tensor * new_st = ggml_view_2d(ctx, res, n_embd_s, cfg.B,
                    n_embd_s * sizeof(float), S * cfg.Hv * cfg.T * cfg.B * sizeof(float));
            ggml_tensor * st_dst = ggml_view_2d(ctx, s_cache, n_embd_s, cfg.B, s_cache->nb[1], kv_head * s_cache->nb[1]);
            ggml_tensor * cpy_st = ggml_cpy(ctx, new_st, st_dst);

            // store_inputs(): 4 CPYs into spk/spv/spgb
            const int64_t n_st = std::min(cfg.T, n_pend);
            ggml_tensor * ck  = ggml_reshape_4d(ctx, spk,  S, cfg.Hk, n_pend,     n_cells);
            ggml_tensor * cv  = ggml_reshape_4d(ctx, spv,  S, cfg.Hv, n_pend,     n_cells);
            ggml_tensor * cgb = ggml_reshape_4d(ctx, spgb, 1, cfg.Hv, 2 * n_pend, n_cells);
            auto mk_store = [&](ggml_tensor * src, ggml_tensor * cache4, int64_t t0) {
                ggml_tensor * xs = ggml_view_4d(ctx, src, src->ne[0], src->ne[1], n_st, cfg.B, src->nb[1], src->nb[2], src->nb[3], 0);
                ggml_tensor * ds = ggml_view_4d(ctx, cache4, src->ne[0], src->ne[1], n_st, cfg.B, cache4->nb[1], cache4->nb[2], cache4->nb[3],
                        kv_head * cache4->nb[3] + t0 * cache4->nb[2]);
                return ggml_cpy(ctx, xs, ds);
            };
            ggml_tensor * cpy_k = mk_store(k_n,  ck,  0);
            ggml_tensor * cpy_v = mk_store(v_in, cv,  0);
            ggml_tensor * cpy_g = mk_store(g_4d, cgb, 0);
            ggml_tensor * cpy_b = mk_store(b_4d, cgb, n_pend);
            // trailing independent op to exercise ggml_graph_optimize reorder across gdn+store_inputs
            ggml_tensor * indep = cfg.run_opt ? ggml_scale(ctx, qkv_buf, 1.0f) : nullptr;

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            fill_tensor_det(s_cache, 101);
            fill_tensor_det(spk,     103);
            fill_tensor_det(spv,     107);
            // fill spgb with valid log-gates (< 0) and betas (in (0, 1))
            {
                std::vector<float> gbv((size_t) ggml_nelements(spgb));
                for (int64_t c = 0; c < n_cells; ++c) {
                    for (int64_t t = 0; t < 2 * n_pend; ++t) {
                        for (int64_t h = 0; h < cfg.Hv; ++h) {
                            const size_t idx = (size_t) ((c * 2 * n_pend + t) * cfg.Hv + h);
                            const float p = (float) (idx + 1);
                            gbv[idx] = (t < n_pend) ? (-0.05f - 0.5f * std::fabs(std::sin(0.23f * p)))
                                                    : (0.1f + 0.7f * std::fabs(std::cos(0.31f * p)));
                        }
                    }
                }
                ggml_backend_tensor_set(spgb, gbv.data(), 0, ggml_nbytes(spgb));
            }
            fill_tensor_det(qkv_buf, 109);
            fill_tensor_det(ba_buf,  131);
            {
                std::vector<float> dtv((size_t) cfg.Hv), av((size_t) cfg.Hv);
                for (int64_t h = 0; h < cfg.Hv; ++h) {
                    dtv[(size_t) h] = 0.1f + 0.05f * std::sin((float) (h + 1));
                    av[(size_t) h]  = -0.4f - 0.1f * std::fabs(std::cos((float) (h + 1)));
                }
                ggml_backend_tensor_set(dt_bias, dtv.data(), 0, ggml_nbytes(dt_bias));
                ggml_backend_tensor_set(ssm_a,   av.data(),  0, ggml_nbytes(ssm_a));
            }
            std::vector<int32_t> sidx_v((size_t) cfg.B), pidx_v((size_t) cfg.n_rs), rep_v((size_t) cfg.B);
            for (int64_t b = 0; b < cfg.B; ++b) {
                sidx_v[(size_t) b] = (int32_t) (kv_head + b);
                pidx_v[(size_t) b] = (int32_t) (kv_head + b);
                rep_v[(size_t) b]  = (int32_t) (b == 0 ? 2 : 1);
            }
            for (int64_t b = cfg.B; b < cfg.n_rs; ++b) {
                pidx_v[(size_t) b] = 0;
            }
            ggml_backend_tensor_set(s_idx, sidx_v.data(), 0, ggml_nbytes(s_idx));
            ggml_backend_tensor_set(p_idx, pidx_v.data(), 0, ggml_nbytes(p_idx));
            ggml_backend_tensor_set(rep_n, rep_v.data(),  0, ggml_nbytes(rep_n));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, ex_k);
            ggml_build_forward_expand(gf, ex_v);
            ggml_build_forward_expand(gf, ex_gb);
            ggml_build_forward_expand(gf, out);
            ggml_build_forward_expand(gf, cpy_st);
            ggml_build_forward_expand(gf, cpy_k);
            ggml_build_forward_expand(gf, cpy_v);
            ggml_build_forward_expand(gf, cpy_g);
            ggml_build_forward_expand(gf, cpy_b);
            if (indep) {
                ggml_build_forward_expand(gf, indep);
            }

            if (cfg.run_opt && plan_out != nullptr) {
                ggml_graph_optimize(gf);
            }

            if (plan_out != nullptr) {
                const int gidx = node_index(gf, res);
                *plan_out = ggml_metal_gdn_analyze(gf, gidx, true);
            }

            ggml_backend_graph_compute(backend, gf);

            const size_t n_all = (size_t) (ggml_nelements(out) + ggml_nelements(s_cache) +
                                           ggml_nelements(spk) + ggml_nelements(spv) + ggml_nelements(spgb));
            std::vector<float> dump(n_all);
            size_t off = 0;
            auto grab = [&](ggml_tensor * t) {
                ggml_backend_tensor_get(t, dump.data() + off, 0, ggml_nbytes(t));
                off += (size_t) ggml_nelements(t);
            };
            grab(out);
            grab(s_cache);
            grab(spk);
            grab(spv);
            grab(spgb);

            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return dump;
        };

        ggml_metal_gdn_plan plan = {};
        const auto g = eval_gdn_rep(gpu, &plan);
        const auto c = eval_gdn_rep(cpu, nullptr);
        float max_diff = 0.0f;
        bool finite = true;
        for (size_t i = 0; i < g.size(); ++i) {
            if (!std::isfinite(g[i])) {
                finite = false;
            }
            max_diff = std::max(max_diff, std::fabs(g[i] - c[i]));
        }
        const bool plan_ok =
            ((plan.rows_src != nullptr) == cfg.expect_rows) &&
            ((plan.fold_dst != nullptr) == cfg.expect_fold) &&
            (plan.use_prows == cfg.expect_prows) &&
            (plan.use_l2q == cfg.expect_l2) &&
            (plan.use_l2k == cfg.expect_l2) &&
            plan.use_raw_fuse &&
            plan.has_store_pend;
        const float tol = cfg.T >= 64 ? 1e-3f : 2e-4f;
        const bool ok = finite && plan_ok && max_diff <= tol;
        std::printf("Metal vs CPU %-28s: plan=%d(r=%d,f=%d,pr=%d,l2=%d%d,raw=%d,sp=%d) max_diff=%.6g (tol=%.4g): %s\n",
            cfg.name, plan_ok,
            plan.rows_src != nullptr, plan.fold_dst != nullptr, plan.use_prows,
            plan.use_l2q, plan.use_l2k, plan.use_raw_fuse, plan.has_store_pend,
            max_diff, tol, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // 5. Regression: H=1, B=2 raw-fuse [1,1,T,B] skips add/sp/mul consistently (no uninit read on mul)
    {
        auto eval_h1b2 = [&](ggml_backend_t backend, bool check_skip, bool & raw_ok, bool & skipped_ok) {
            ggml_context * ctx = graph_ctx(128);
            const int64_t S = 128, H = 1, T = 4, B = 2;
            ggml_tensor * q  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * s  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, B);
            ggml_tensor * al = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, B);
            ggml_tensor * bt = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, B);
            ggml_tensor * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor * ga = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);

            ggml_tensor * add = ggml_add(ctx, al, dt);
            ggml_tensor * sp  = ggml_softplus(ctx, add);
            ggml_tensor * g   = ggml_mul(ctx, sp, ga);
            ggml_tensor * b   = ggml_sigmoid(ctx, bt);
            ggml_tensor * res = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            fill_tensor_det(q,  201);
            fill_tensor_det(k,  202);
            fill_tensor_det(v,  203);
            fill_tensor_det(s,  204);
            fill_tensor_det(al, 205);
            fill_tensor_det(bt, 206);
            float dtv = 0.2f, gav = -0.5f;
            ggml_backend_tensor_set(dt, &dtv, 0, sizeof(dtv));
            ggml_backend_tensor_set(ga, &gav, 0, sizeof(gav));
            // fill g/sp/add with sentinel so executing mul while skipping sp would overwrite or produce NaN
            std::vector<float> sentinel((size_t) ggml_nelements(g), 12345.0f);
            ggml_backend_tensor_set(add, sentinel.data(), 0, ggml_nbytes(add));
            ggml_backend_tensor_set(sp,  sentinel.data(), 0, ggml_nbytes(sp));
            ggml_backend_tensor_set(g,   sentinel.data(), 0, ggml_nbytes(g));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, res);

            if (check_skip) {
                const ggml_metal_gdn_plan plan = ggml_metal_gdn_analyze(gf, node_index(gf, res), true);
                raw_ok = plan.use_raw_fuse;
            }
            ggml_backend_graph_compute(backend, gf);

            if (check_skip) {
                std::vector<float> g_after((size_t) ggml_nelements(g));
                ggml_backend_tensor_get(g, g_after.data(), 0, ggml_nbytes(g));
                skipped_ok = true;
                for (float val : g_after) {
                    if (val != 12345.0f) {
                        skipped_ok = false;
                        break;
                    }
                }
            }

            std::vector<float> out((size_t) ggml_nelements(res));
            ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        bool raw_ok = false, skipped_ok = false, d1 = false, d2 = false;
        const auto g = eval_h1b2(gpu, true, raw_ok, skipped_ok);
        const auto c = eval_h1b2(cpu, false, d1, d2);
        float max_diff = 0.0f;
        for (size_t i = 0; i < g.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(g[i] - c[i]));
        }
        const bool ok = raw_ok && skipped_ok && std::isfinite(max_diff) && max_diff <= 2e-4f;
        std::printf("Metal vs CPU GDN raw H=1 B=2 4D    : raw=%d skipped=%d max_diff=%.6g: %s\n",
            raw_ok, skipped_ok, max_diff, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // 6. Regression: non-16B-aligned l2q_x/l2k_x (nb1=129*4, view_offs=4) with lpr16
    {
        auto eval_unaligned_l2 = [&](ggml_backend_t backend, bool check_l2, bool & l2_ok) {
            ggml_context * ctx = graph_ctx(128);
            const int64_t S = 128, Hk = 2, Hv = 4, T = 4, B = 1;
            const int64_t pad = 129;
            ggml_tensor * q_buf = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, pad, Hk, T, B);
            ggml_tensor * k_buf = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, pad, Hk, T, B);
            ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,   Hv, T, B);
            ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   Hv, T, B);
            ggml_tensor * b     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   Hv, T, B);
            ggml_tensor * s     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S,   S, Hv, B);

            ggml_tensor * q_v = ggml_view_4d(ctx, q_buf, S, Hk, T, B, q_buf->nb[1], q_buf->nb[2], q_buf->nb[3], sizeof(float));
            ggml_tensor * k_v = ggml_view_4d(ctx, k_buf, S, Hk, T, B, k_buf->nb[1], k_buf->nb[2], k_buf->nb[3], sizeof(float));
            const float fn = (float) S;
            ggml_tensor * q_n = ggml_scale(ctx, ggml_rms_norm(ctx, q_v, 1e-6f / fn), 1.0f / std::sqrt(fn));
            ggml_tensor * k_n = ggml_scale(ctx, ggml_rms_norm(ctx, k_v, 1e-6f / fn), 1.0f / std::sqrt(fn));
            ggml_tensor * res = ggml_gated_delta_net_ext(ctx, q_n, k_n, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
            fill_tensor_det(q_buf, 211);
            fill_tensor_det(k_buf, 212);
            fill_tensor_det(v,     213);
            fill_tensor_det(s,     214);
            std::vector<float> gv((size_t) ggml_nelements(g), -0.25f), bv((size_t) ggml_nelements(b), 0.3f);
            ggml_backend_tensor_set(g, gv.data(), 0, ggml_nbytes(g));
            ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, res);
            if (check_l2) {
                const ggml_metal_gdn_plan plan = ggml_metal_gdn_analyze(gf, node_index(gf, res), true);
                l2_ok = plan.use_l2q && plan.use_l2k;
            }
            ggml_backend_graph_compute(backend, gf);

            std::vector<float> out((size_t) ggml_nelements(res));
            ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };
        bool l2_ok = false, dummy = false;
        const auto g = eval_unaligned_l2(gpu, true, l2_ok);
        const auto c = eval_unaligned_l2(cpu, false, dummy);
        float max_diff = 0.0f;
        for (size_t i = 0; i < g.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(g[i] - c[i]));
        }
        const bool ok = l2_ok && std::isfinite(max_diff) && max_diff <= 2e-4f;
        std::printf("Metal vs CPU GDN unaligned l2q/l2k : l2=%d max_diff=%.6g: %s\n", l2_ok, max_diff, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    // 7. Regression: CONVOLVE_SILU_REPLAY rejects in-place broadcasted hist (nb[1] == 0)
    {
        ggml_context * ctx = graph_ctx(64);
        const int64_t C = 64, n_conv = 3, n_tok = 4, n_hist = 7, S = 2;
        ggml_tensor * raw_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, S);
        ggml_tensor * hist  = ggml_view_3d(ctx, raw_h, C, n_hist, S, 0, raw_h->nb[1], 0);
        ggml_tensor * cols  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_conv, S);
        ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, n_tok, S);
        ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_conv + 1, C);

        ggml_tensor * gr   = ggml_get_rows(ctx, hist, cols);
        ggml_tensor * cat  = ggml_concat(ctx, gr, x, 1);
        ggml_tensor * tail = ggml_view_3d(ctx, cat, C, n_conv, S, cat->nb[1], cat->nb[2], (size_t) n_tok * cat->nb[1]);
        ggml_tensor * hdst = ggml_view_3d(ctx, raw_h, C, n_conv, S, 0, raw_h->nb[1], 0);
        ggml_tensor * cpy  = ggml_cpy(ctx, tail, hdst);
        ggml_tensor * cont = ggml_cont(ctx, ggml_transpose(ctx, cat));
        ggml_tensor * conv = ggml_ssm_conv(ctx, cont, w);
        ggml_tensor * silu = ggml_silu(ctx, ggml_reshape_2d(ctx, conv, C, n_tok * S));

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, x);
        ggml_build_forward_expand(gf, cpy);
        ggml_build_forward_expand(gf, silu);

        const bool rejected = fusion_at_mode(gf, gr, GGML_METAL_FUSION_FULL) == nullptr;
        std::printf("CONVOLVE_SILU_REPLAY nb1=0 guard   : rejected=%d: %s\n", rejected, rejected ? "OK" : "FAIL");
        failures += rejected ? 0 : 1;

        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 8. Regression: fixpoint loop safely clears has_store_pend without null-deref when store target overlaps v
    {
        ggml_context * ctx = graph_ctx(128);
        const int64_t S = 128, Hk = 2, Hv = 4, T = 4, B = 1, n_pend = 4, n_cells = 2;
        ggml_tensor * s_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * S * Hv, n_cells);
        ggml_tensor * spk     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * Hk * n_pend, n_cells);
        ggml_tensor * spv     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * Hv * n_pend, n_cells);
        ggml_tensor * spgb    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Hv * 2 * n_pend, n_cells);
        ggml_tensor * p_idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        ggml_tensor * rep_n   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
        ggml_tensor * q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
        ggml_tensor * k_raw   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
        // intentionally alias v into spv so clobbered_by_post(v) triggers inside the fixpoint loop
        ggml_tensor * cv      = ggml_reshape_4d(ctx, spv, S, Hv, n_pend, n_cells);
        ggml_tensor * v_alias = ggml_view_4d(ctx, cv, S, Hv, T, B, cv->nb[1], cv->nb[2], cv->nb[3], 0);
        ggml_tensor * alpha   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Hv, T, B);
        ggml_tensor * beta_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, T, B);
        ggml_tensor * dt      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Hv);
        ggml_tensor * ga      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Hv);

        const float fn = (float) S;
        ggml_tensor * k_n  = ggml_scale(ctx, ggml_rms_norm(ctx, k_raw, 1e-6f / fn), 1.0f / std::sqrt(fn));
        ggml_tensor * g_4d = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), ga), 1, Hv, T, B);
        ggml_tensor * b_4d = ggml_sigmoid(ctx, beta_in);
        ggml_tensor * pk   = ggml_reshape_4d(ctx, ggml_get_rows(ctx, spk,  p_idx), S, Hk, n_pend,     B);
        ggml_tensor * pv   = ggml_reshape_4d(ctx, ggml_get_rows(ctx, spv,  p_idx), S, Hv, n_pend,     B);
        ggml_tensor * pgb  = ggml_reshape_4d(ctx, ggml_get_rows(ctx, spgb, p_idx), 1, Hv, 2 * n_pend, B);
        ggml_tensor * st   = ggml_reshape_4d(ctx, ggml_view_2d(ctx, s_cache, S * S * Hv, B, s_cache->nb[1], 0), S, S, Hv, B);
        ggml_tensor * res  = ggml_gated_delta_net_ext(ctx, q, k_n, v_alias, g_4d, b_4d, st, pk, pv, pgb, rep_n, true);

        ggml_tensor * ck  = ggml_reshape_4d(ctx, spk,  S, Hk, n_pend,     n_cells);
        ggml_tensor * cgb = ggml_reshape_4d(ctx, spgb, 1, Hv, 2 * n_pend, n_cells);
        auto mk_st = [&](ggml_tensor * src, ggml_tensor * c4, int64_t t0) {
            ggml_tensor * xs = ggml_view_4d(ctx, src, src->ne[0], src->ne[1], T, B, src->nb[1], src->nb[2], src->nb[3], 0);
            ggml_tensor * ds = ggml_view_4d(ctx, c4, src->ne[0], src->ne[1], T, B, c4->nb[1], c4->nb[2], c4->nb[3], t0 * c4->nb[2]);
            return ggml_cpy(ctx, xs, ds);
        };
        ggml_tensor * cpy_k = mk_st(k_n,     ck,  0);
        ggml_tensor * cpy_v = mk_st(v_alias, cv,  0);
        ggml_tensor * cpy_g = mk_st(g_4d,    cgb, 0);
        ggml_tensor * cpy_b = mk_st(b_4d,    cgb, n_pend);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, res);
        ggml_build_forward_expand(gf, cpy_k);
        ggml_build_forward_expand(gf, cpy_v);
        ggml_build_forward_expand(gf, cpy_g);
        ggml_build_forward_expand(gf, cpy_b);

        const ggml_metal_gdn_plan plan = ggml_metal_gdn_analyze(gf, node_index(gf, res), true);
        const bool ok = !plan.has_store_pend && !plan.use_l2k && !plan.use_raw_fuse;
        std::printf("GDN fixpoint clobber safety        : sp=%d l2k=%d raw=%d: %s\n",
            plan.has_store_pend, plan.use_l2k, plan.use_raw_fuse, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;

        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 9. Regression: chunk-64 min_t threshold (Hv < 24 -> 768, Hv >= 24 -> 256)
    if (std::getenv("TOSH_GDN_CHUNK_DISABLE") == nullptr && std::getenv("TOSH_GDN_CHUNK_MIN_T") == nullptr) {
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev_gpu);
        auto uses_chunk = [&](int64_t Hk, int64_t Hv, int64_t T) {
            ggml_context * ctx = graph_ctx(32);
            ggml_tensor * q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, Hk, T, 1);
            ggml_tensor * k   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, Hk, T, 1);
            ggml_tensor * v   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, Hv, T, 1);
            ggml_tensor * g   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   Hv, T, 1);
            ggml_tensor * b   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   Hv, T, 1);
            ggml_tensor * s   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 128, Hv, 1);
            ggml_tensor * res = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
            const bool has_extra = ggml_backend_buft_get_alloc_size(buft, res) > ggml_nbytes(res);
            ggml_free(ctx);
            return has_extra;
        };
        const bool tp4_511 = uses_chunk(4,   8, 511);
        const bool tp4_512 = uses_chunk(4,   8, 512);
        const bool d1_255  = uses_chunk(16, 32, 255);
        const bool d1_256  = uses_chunk(16, 32, 256);
        const bool ok = !tp4_511 && tp4_512 && !d1_255 && d1_256;
        std::printf("GDN chunk-64 min_t threshold       : h8_511=%d h8_512=%d h32_255=%d h32_256=%d: %s\n",
            tp4_511, tp4_512, d1_255, d1_256, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;

        // 4B-aligned (non-16B-aligned) state view must run chunk-64 cleanly against CPU via packed_float4
        {
            auto eval_unaligned_chunk_s = [&](ggml_backend_t backend, bool & used_chunk) {
                ggml_context * ctx = graph_ctx(64);
                const int64_t S = 128, Hk = 16, Hv = 32, T = 256, B = 1;
                ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
                ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
                ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hv, T, B);
                ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, T, B);
                ggml_tensor * b     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, T, B);
                ggml_tensor * s_buf = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S * S * Hv + 1);
                ggml_tensor * s_v   = ggml_view_4d(ctx, s_buf, S, S, Hv, B,
                        S * sizeof(float), S * S * sizeof(float), S * S * Hv * sizeof(float), sizeof(float));
                ggml_tensor * res   = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s_v, nullptr, nullptr, nullptr, nullptr, false);

                if (backend == gpu) {
                    used_chunk = ggml_backend_buft_get_alloc_size(buft, res) > ggml_nbytes(res);
                }
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                fill_tensor_det(q, 301);
                fill_tensor_det(k, 302);
                fill_tensor_det(v, 303);
                fill_tensor_det(s_buf, 304);
                std::vector<float> gv((size_t) ggml_nelements(g), -0.25f), bv((size_t) ggml_nelements(b), 0.2f);
                ggml_backend_tensor_set(g, gv.data(), 0, ggml_nbytes(g));
                ggml_backend_tensor_set(b, bv.data(), 0, ggml_nbytes(b));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, res);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> out((size_t) ggml_nelements(res));
                ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            bool used_chunk = false, dummy = false;
            const auto g_out = eval_unaligned_chunk_s(gpu, used_chunk);
            const auto c_out = eval_unaligned_chunk_s(cpu, dummy);
            float max_diff = 0.0f;
            for (size_t i = 0; i < g_out.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(g_out[i] - c_out[i]));
            }
            const bool ok_u = used_chunk && std::isfinite(max_diff) && max_diff <= 1e-3f;
            std::printf("Metal vs CPU GDN chunk unaligned s : chunk=%d max_diff=%.6g: %s\n",
                used_chunk, max_diff, ok_u ? "OK" : "FAIL");
            failures += ok_u ? 0 : 1;
        }
    }

    // 10. Regression: gdn dst aliasing deferred l2q/l2k/raw inputs without store_pend must disable those fusions
    {
        ggml_context * ctx = graph_ctx(128);
        const int64_t S = 128, Hk = 2, Hv = 4, T = 4, B = 1;
        ggml_tensor * q_raw   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
        ggml_tensor * k_raw   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
        ggml_tensor * v       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hv, T, B);
        ggml_tensor * alpha   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Hv, T, B);
        ggml_tensor * beta_in = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, T, B);
        ggml_tensor * dt      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Hv);
        ggml_tensor * ga      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, Hv);
        ggml_tensor * st      = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, Hv, B);

        const float fn = (float) S;
        ggml_tensor * q_n  = ggml_scale(ctx, ggml_rms_norm(ctx, q_raw, 1e-6f / fn), 1.0f / std::sqrt(fn));
        ggml_tensor * k_n  = ggml_scale(ctx, ggml_rms_norm(ctx, k_raw, 1e-6f / fn), 1.0f / std::sqrt(fn));
        ggml_tensor * g_4d = ggml_reshape_4d(ctx, ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, dt)), ga), 1, Hv, T, B);
        ggml_tensor * b_4d = ggml_sigmoid(ctx, beta_in);
        ggml_tensor * res  = ggml_gated_delta_net_ext(ctx, q_n, k_n, v, g_4d, b_4d, st, nullptr, nullptr, nullptr, nullptr, false);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, res);

        // point deferred inputs into res storage to simulate allocator reuse without alloc_deps
        q_raw->data = res->data;
        k_raw->data = res->data;
        alpha->data = res->data;
        const ggml_metal_gdn_plan plan = ggml_metal_gdn_analyze(gf, node_index(gf, res), true);
        const bool ok = !plan.use_l2q && !plan.use_l2k && !plan.use_raw_fuse;
        std::printf("GDN dst-alias deferred input guard : l2q=%d l2k=%d raw=%d: %s\n",
            plan.use_l2q, plan.use_l2k, plan.use_raw_fuse, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;

        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 11. Regression: partial overlap between dg and db in store_pend, and misaligned fold_dst on rows_src
    {
        auto run_guard11 = [&](bool misalign_fold, bool overlap_gb) {
            ggml_context * ctx = graph_ctx(128);
            const int64_t S = 128, Hk = 2, Hv = 4, T = 4, B = 1, n_pend = 4, n_cells = 2;
            const int64_t n_embd_s = S * S * Hv;
            ggml_tensor * s_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_s, n_cells);
            ggml_tensor * spk     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * Hk * n_pend, n_cells);
            ggml_tensor * spv     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * Hv * n_pend, n_cells);
            ggml_tensor * spgb    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, Hv * 2 * n_pend, n_cells);
            ggml_tensor * s_idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
            ggml_tensor * p_idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
            ggml_tensor * rep_n   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
            ggml_tensor * q       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
            ggml_tensor * k       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hk, T, B);
            ggml_tensor * v       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hv, T, B);
            ggml_tensor * g       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, T, B);
            ggml_tensor * b       = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, T, B);

            ggml_tensor * st   = ggml_reshape_4d(ctx, ggml_get_rows(ctx, s_cache, s_idx), S, S, Hv, B);
            ggml_tensor * pk   = ggml_reshape_4d(ctx, ggml_get_rows(ctx, spk,  p_idx), S, Hk, n_pend,     B);
            ggml_tensor * pv   = ggml_reshape_4d(ctx, ggml_get_rows(ctx, spv,  p_idx), S, Hv, n_pend,     B);
            ggml_tensor * pgb  = ggml_reshape_4d(ctx, ggml_get_rows(ctx, spgb, p_idx), 1, Hv, 2 * n_pend, B);
            ggml_tensor * res  = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, st, pk, pv, pgb, rep_n, true);

            ggml_tensor * new_st = ggml_view_2d(ctx, res, n_embd_s, B, n_embd_s * sizeof(float), (size_t) (S * Hv * T * B) * sizeof(float));
            ggml_tensor * sd     = ggml_view_2d(ctx, s_cache, n_embd_s, B, s_cache->nb[1], misalign_fold ? sizeof(float) : 0);
            ggml_tensor * cpy_st = ggml_cpy(ctx, new_st, sd);

            ggml_tensor * ck  = ggml_reshape_4d(ctx, spk,  S, Hk, n_pend,     n_cells);
            ggml_tensor * cv  = ggml_reshape_4d(ctx, spv,  S, Hv, n_pend,     n_cells);
            ggml_tensor * cgb = ggml_reshape_4d(ctx, spgb, 1, Hv, 2 * n_pend, n_cells);
            auto mk_st = [&](ggml_tensor * src, ggml_tensor * c4, int64_t t0) {
                ggml_tensor * xs = ggml_view_4d(ctx, src, src->ne[0], src->ne[1], T, B, src->nb[1], src->nb[2], src->nb[3], 0);
                ggml_tensor * ds = ggml_view_4d(ctx, c4, src->ne[0], src->ne[1], T, B, c4->nb[1], c4->nb[2], c4->nb[3], (size_t) t0 * c4->nb[2]);
                return ggml_cpy(ctx, xs, ds);
            };
            ggml_tensor * cpy_k = mk_st(k, ck,  0);
            ggml_tensor * cpy_v = mk_st(v, cv,  0);
            ggml_tensor * cpy_g = mk_st(g, cgb, 0);
            ggml_tensor * cpy_b = mk_st(b, cgb, overlap_gb ? 1 : n_pend);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, res);
            ggml_build_forward_expand(gf, cpy_st);
            ggml_build_forward_expand(gf, cpy_k);
            ggml_build_forward_expand(gf, cpy_v);
            ggml_build_forward_expand(gf, cpy_g);
            ggml_build_forward_expand(gf, cpy_b);

            const int gidx = node_index(gf, res);
            const ggml_metal_gdn_plan plan = ggml_metal_gdn_analyze(gf, gidx, true);
            const bool has_fold = plan.fold_dst != nullptr;
            const bool has_sp   = plan.has_store_pend;
            const bool last_ok  = misalign_fold ? (plan.last_idx == gidx) : (plan.last_idx == node_index(gf, cpy_st));

            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return std::tuple<bool, bool, bool>(has_fold, has_sp, last_ok);
        };
        const auto [f1, sp1, l1] = run_guard11(true,  false);
        const auto [f2, sp2, l2] = run_guard11(false, true);
        const bool ok = !f1 && l1 && f2 && !sp2 && l2;
        std::printf("GDN misaligned fold / gb overlap   : bad_fold=(f=%d,l=%d) bad_gb=(f=%d,sp=%d,l=%d): %s\n",
            f1, l1, f2, sp2, l2, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failures;
}

static int run_kpool_update_cases() {
    int failures = 0;

    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu) {
        std::printf("kpool_update: no GPU backend, skipping\n");
        return 0;
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu != nullptr);

    auto run_case = [&](ggml_type ktype, ggml_type rtype, int64_t idx_dim, int64_t kpool, int64_t n_new,
            int rope_mode, bool all_same_dummy, bool with_ff_yarn, float tol, const char * label) {
        const int64_t n_cells = std::max<int64_t>(64, n_new * kpool + 16);
        int sections[4] = { 11, 11, 10, 0 };
        const int n_dims = 64;
        const bool is_multi_pos = rope_mode == GGML_ROPE_TYPE_MROPE || rope_mode == GGML_ROPE_TYPE_IMROPE;

        auto eval = [&](ggml_backend_t backend, bool & matched_full) {
            ggml_context * ctx = graph_ctx(128);
            ggml_tensor * k_store = ggml_new_tensor_3d(ctx, ktype, 2 * idx_dim, n_cells, 1);
            ggml_tensor * flat_i  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kpool * n_new);
            ggml_tensor * w_norm  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, idx_dim);
            ggml_tensor * pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (is_multi_pos ? 4 : 1) * n_new);
            ggml_tensor * rep     = ggml_new_tensor_1d(ctx, rtype, n_new);
            ggml_tensor * ff      = with_ff_yarn ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_dims / 2) : nullptr;

            ggml_tensor * key_gate = ggml_view_2d(ctx, k_store, idx_dim, n_cells, k_store->nb[1], 0);
            ggml_tensor * pooled   = ggml_view_2d(ctx, k_store, idx_dim, n_cells, k_store->nb[1], ggml_row_size(ktype, idx_dim));

            ggml_tensor * rows = ggml_get_rows(ctx, key_gate, flat_i);
            rows = ggml_reshape_3d(ctx, rows, idx_dim, kpool, n_new);

            ggml_tensor * pooled_new = nullptr;
            for (int64_t i = 0; i < kpool; ++i) {
                ggml_tensor * sl = ggml_view_2d(ctx, rows, idx_dim, n_new, rows->nb[2], (size_t) i * rows->nb[1]);
                pooled_new = pooled_new ? ggml_add(ctx, pooled_new, sl) : ggml_cont(ctx, sl);
            }
            pooled_new = ggml_scale(ctx, pooled_new, 1.0f / (float) kpool);
            pooled_new = ggml_mul(ctx, ggml_rms_norm(ctx, pooled_new, 1e-6f), w_norm);
            pooled_new = ggml_reshape_3d(ctx, pooled_new, idx_dim, 1, n_new);
            const float freq_scale = with_ff_yarn ? 0.5f : 1.0f;
            const float ext_factor = with_ff_yarn ? 1.0f : 0.0f;
            if (is_multi_pos) {
                pooled_new = ggml_rope_multi(ctx, pooled_new, pos, ff, n_dims, sections,
                        rope_mode, 32768, 1000000.0f, freq_scale, ext_factor, 1.0f, 32.0f, 1.0f);
            } else {
                pooled_new = ggml_rope_ext(ctx, pooled_new, pos, ff, n_dims,
                        rope_mode, 32768, 1000000.0f, freq_scale, ext_factor, 1.0f, 32.0f, 1.0f);
            }
            pooled_new = ggml_reshape_2d(ctx, pooled_new, idx_dim, n_new);
            ggml_tensor * out = ggml_set_rows(ctx, pooled, pooled_new, rep);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

            if (ff) {
                std::vector<float> ffv((size_t) (n_dims / 2));
                for (int i = 0; i < n_dims / 2; ++i) {
                    ffv[(size_t) i] = 1.0f + 0.05f * (float) i;
                }
                ggml_backend_tensor_set(ff, ffv.data(), 0, ggml_nbytes(ff));
            }

            // fill k_store (raw keys + initial pooled markers)
            std::vector<float> kf((size_t) (2 * idx_dim * n_cells));
            for (int64_t r = 0; r < n_cells; ++r) {
                for (int64_t d = 0; d < idx_dim; ++d) {
                    kf[(size_t) (r * 2 * idx_dim + d)]           = 0.7f * std::sin(0.037f * (float) (r * idx_dim + d + 1));
                    kf[(size_t) (r * 2 * idx_dim + idx_dim + d)] = -0.125f * std::cos(0.023f * (float) (r * idx_dim + d + 1));
                }
            }
            std::vector<uint8_t> kraw(ggml_nbytes(k_store));
            if (ktype == GGML_TYPE_F32) {
                std::memcpy(kraw.data(), kf.data(), kraw.size());
            } else if (ktype == GGML_TYPE_F16) {
                ggml_fp32_to_fp16_row(kf.data(), (ggml_fp16_t *) kraw.data(), (int64_t) kf.size());
            } else if (ktype == GGML_TYPE_BF16) {
                ggml_fp32_to_bf16_row(kf.data(), (ggml_bf16_t *) kraw.data(), (int64_t) kf.size());
            } else if (ktype == GGML_TYPE_F8_E4M3) {
                ggml_get_type_traits(ktype)->from_float_ref(kf.data(), kraw.data(), (int64_t) kf.size());
            } else {
                ggml_quantize_chunk(ktype, kf.data(), kraw.data(), 0, n_cells, 2 * idx_dim, nullptr);
            }
            ggml_backend_tensor_set(k_store, kraw.data(), 0, kraw.size());

            std::vector<float> wn((size_t) idx_dim);
            for (int64_t d = 0; d < idx_dim; ++d) {
                wn[(size_t) d] = 1.0f + 0.3f * std::cos(0.09f * (float) (d + 1));
            }
            ggml_backend_tensor_set(w_norm, wn.data(), 0, ggml_nbytes(w_norm));

            std::vector<int32_t> iv((size_t) (kpool * n_new));
            std::vector<int64_t> rv64((size_t) n_new);
            std::vector<int32_t> rv32((size_t) n_new);
            for (int64_t p = 0; p < n_new; ++p) {
                if (all_same_dummy && p == n_new - 1) {
                    const int64_t pad_c = n_cells - 1;
                    for (int64_t k = 0; k < kpool; ++k) {
                        iv[(size_t) (p * kpool + k)] = (int32_t) pad_c;
                    }
                    rv64[(size_t) p] = pad_c;
                    rv32[(size_t) p] = (int32_t) pad_c;
                } else {
                    for (int64_t k = 0; k < kpool; ++k) {
                        iv[(size_t) (p * kpool + k)] = (int32_t) (p * kpool + k);
                    }
                    const int64_t rc = p * kpool + kpool - 1;
                    rv64[(size_t) p] = rc;
                    rv32[(size_t) p] = (int32_t) rc;
                }
            }
            ggml_backend_tensor_set(flat_i, iv.data(), 0, ggml_nbytes(flat_i));
            if (rtype == GGML_TYPE_I64) {
                ggml_backend_tensor_set(rep, rv64.data(), 0, ggml_nbytes(rep));
            } else {
                ggml_backend_tensor_set(rep, rv32.data(), 0, ggml_nbytes(rep));
            }

            std::vector<int32_t> pv((size_t) ((is_multi_pos ? 4 : 1) * n_new));
            for (int64_t p = 0; p < n_new; ++p) {
                pv[(size_t) (0 * n_new + p)] = (int32_t) (p * 4 + 3);
                if (is_multi_pos) {
                    pv[(size_t) (1 * n_new + p)] = (int32_t) (p * 2 + 7);
                    pv[(size_t) (2 * n_new + p)] = (int32_t) (p * 3 + 11);
                    pv[(size_t) (3 * n_new + p)] = (int32_t) (p * 4 + 3);
                }
            }
            ggml_backend_tensor_set(pos, pv.data(), 0, ggml_nbytes(pos));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);

            if (backend == gpu) {
                std::vector<int> ne_idxs;
                for (int i = 0; i < gf->n_nodes; ++i) {
                    if (!ggml_op_is_empty(gf->nodes[i]->op)) {
                        ne_idxs.push_back(i);
                    }
                }
                int n_out = 1;
                const ggml_metal_fusion * f = ggml_metal_fusion_next(
                        gf, ne_idxs.data(), (int) ne_idxs.size(), 0, GGML_METAL_FUSION_FULL, &n_out);
                matched_full = f != nullptr &&
                    ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_KPOOL_UPDATE &&
                    n_out == (int) kpool + 6;
            }

            ggml_backend_graph_compute(backend, gf);

            std::vector<uint8_t> out_raw(ggml_nbytes(k_store));
            ggml_backend_tensor_get(k_store, out_raw.data(), 0, out_raw.size());

            std::vector<float> out_f((size_t) (2 * idx_dim * n_cells));
            if (ktype == GGML_TYPE_F32) {
                std::memcpy(out_f.data(), out_raw.data(), out_raw.size());
            } else {
                ggml_get_type_traits(ktype)->to_float(out_raw.data(), out_f.data(), (int64_t) out_f.size());
            }

            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out_f;
        };

        bool matched_full = false, dummy = false;
        const auto g = eval(gpu, matched_full);
        const auto c = eval(cpu, dummy);

        float max_diff = 0.0f;
        for (size_t i = 0; i < g.size(); ++i) {
            const float d = std::fabs(g[i] - c[i]);
            if (std::isnan(d) || d > max_diff) {
                max_diff = d;
            }
        }
        const bool ok = matched_full && !std::isnan(max_diff) && max_diff <= tol;
        std::printf("KPOOL_UPDATE %-30s: fused=%d max_diff=%.6g (tol=%.6g): %s\n",
                label, matched_full, max_diff, tol, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    };

    run_case(GGML_TYPE_F16,     GGML_TYPE_I64, 128, 4,   1, GGML_ROPE_TYPE_IMROPE, false, false, 2e-3f, "f16 i64 k4 n1 imrope");
    run_case(GGML_TYPE_F16,     GGML_TYPE_I64, 128, 4,   1, GGML_ROPE_TYPE_IMROPE, true,  false, 2e-3f, "f16 i64 k4 n1 dummy");
    run_case(GGML_TYPE_F16,     GGML_TYPE_I64, 128, 4, 129, GGML_ROPE_TYPE_IMROPE, true,  false, 2e-3f, "f16 i64 k4 n129 imrope");
    run_case(GGML_TYPE_F32,     GGML_TYPE_I64, 128, 4,   4, GGML_ROPE_TYPE_IMROPE, true,  false, 1e-5f, "f32 i64 k4 n4 imrope");
    run_case(GGML_TYPE_F32,     GGML_TYPE_I32, 128, 4,   4, GGML_ROPE_TYPE_MROPE,  false, false, 1e-5f, "f32 i32 k4 n4 mrope");
    run_case(GGML_TYPE_F32,     GGML_TYPE_I64, 128, 4,   4, GGML_ROPE_TYPE_NEOX,   false, false, 1e-5f, "f32 i64 k4 n4 neox");
    run_case(GGML_TYPE_F32,     GGML_TYPE_I64, 128, 4,   4, GGML_ROPE_TYPE_NORMAL, false, false, 1e-5f, "f32 i64 k4 n4 normal");
    run_case(GGML_TYPE_F16,     GGML_TYPE_I64, 128, 2,   3, GGML_ROPE_TYPE_IMROPE, false, false, 2e-3f, "f16 i64 k2 n3 imrope");
    run_case(GGML_TYPE_F16,     GGML_TYPE_I64, 128, 8,   3, GGML_ROPE_TYPE_IMROPE, true,  false, 2e-3f, "f16 i64 k8 n3 imrope");
    run_case(GGML_TYPE_F32,     GGML_TYPE_I64, 128, 4,   4, GGML_ROPE_TYPE_IMROPE, false, true,  1e-5f, "f32 i64 k4 n4 ff+yarn");
    run_case(GGML_TYPE_BF16,    GGML_TYPE_I64, 128, 4,   4, GGML_ROPE_TYPE_IMROPE, false, false, 2e-2f, "bf16 i64 k4 n4 imrope");
    run_case(GGML_TYPE_F8_E4M3, GGML_TYPE_I64, 128, 4,   4, GGML_ROPE_TYPE_IMROPE, false, false, 2e-1f, "f8_e4m3 i64 k4 n4 imrope");
    run_case(GGML_TYPE_Q8_0,    GGML_TYPE_I64, 128, 4,   4, GGML_ROPE_TYPE_IMROPE, false, false, 2e-2f, "q8_0 i64 k4 n4 imrope");
    run_case(GGML_TYPE_Q4_0,    GGML_TYPE_I64, 128, 4,   4, GGML_ROPE_TYPE_IMROPE, false, false, 3e-1f, "q4_0 i64 k4 n4 imrope");

    // Negative guards: overlapping columns, external output, nonzero bias, overlapping dst rows, dst/leaf overlap, negative sect
    {
        auto check_guard = [&](bool overlap_cols, bool ext_output, bool nonzero_bias,
                               bool bad_dst_stride, bool overlap_rep, bool neg_sect) {
            const int64_t idx_dim = 128, kpool = 4, n_new = 2, n_cells = 32;
            int sections[4] = { 11, neg_sect ? -1 : 11, 10, 0 };
            ggml_context * ctx = graph_ctx(128);
            ggml_tensor * k_store = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 2 * idx_dim, n_cells, 1);
            ggml_tensor * flat_i  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kpool * n_new);
            ggml_tensor * w_norm  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, idx_dim);
            ggml_tensor * pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4 * n_new);
            ggml_tensor * rep     = overlap_rep
                ? ggml_view_1d(ctx, k_store, n_new, ggml_row_size(GGML_TYPE_F16, idx_dim))
                : ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_new);
            if (overlap_rep) {
                rep->type = GGML_TYPE_I64;
                rep->nb[0] = sizeof(int64_t);
            }

            ggml_tensor * key_gate = ggml_view_2d(ctx, k_store, idx_dim, n_cells, k_store->nb[1], 0);
            const size_t pooled_off = overlap_cols ? ggml_row_size(GGML_TYPE_F16, idx_dim / 2) : ggml_row_size(GGML_TYPE_F16, idx_dim);
            const size_t pooled_nb1 = bad_dst_stride ? ggml_row_size(GGML_TYPE_F16, idx_dim / 2) : k_store->nb[1];
            ggml_tensor * pooled   = ggml_view_2d(ctx, k_store, idx_dim, n_cells, pooled_nb1, pooled_off);

            ggml_tensor * rows = ggml_reshape_3d(ctx, ggml_get_rows(ctx, key_gate, flat_i), idx_dim, kpool, n_new);
            ggml_tensor * pn   = nullptr;
            for (int64_t i = 0; i < kpool; ++i) {
                ggml_tensor * sl = ggml_view_2d(ctx, rows, idx_dim, n_new, rows->nb[2], (size_t) i * rows->nb[1]);
                pn = pn ? ggml_add(ctx, pn, sl) : ggml_cont(ctx, sl);
            }
            pn = nonzero_bias ? ggml_scale_bias(ctx, pn, 0.25f, 1.0f) : ggml_scale(ctx, pn, 0.25f);
            pn = ggml_mul(ctx, ggml_rms_norm(ctx, pn, 1e-6f), w_norm);
            if (ext_output) {
                ggml_set_output(pn);
            }
            pn = ggml_reshape_3d(ctx, pn, idx_dim, 1, n_new);
            pn = ggml_rope_multi(ctx, pn, pos, nullptr, 64, sections,
                    GGML_ROPE_TYPE_IMROPE, 32768, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            pn = ggml_reshape_2d(ctx, pn, idx_dim, n_new);
            ggml_tensor * out = ggml_set_rows(ctx, pooled, pn, rep);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);

            std::vector<int> ne_idxs;
            for (int i = 0; i < gf->n_nodes; ++i) {
                if (!ggml_op_is_empty(gf->nodes[i]->op)) {
                    ne_idxs.push_back(i);
                }
            }
            int n_out = 1;
            const ggml_metal_fusion * f = ggml_metal_fusion_next(
                    gf, ne_idxs.data(), (int) ne_idxs.size(), 0, GGML_METAL_FUSION_FULL, &n_out);
            const bool fused = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_KPOOL_UPDATE;

            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return !fused;
        };

        const bool g1 = check_guard(true,  false, false, false, false, false);
        const bool g2 = check_guard(false, true,  false, false, false, false);
        const bool g3 = check_guard(false, false, true,  false, false, false);
        const bool g4 = check_guard(false, false, false, true,  false, false);
        const bool g5 = check_guard(false, false, false, false, true,  false);
        const bool g6 = check_guard(false, false, false, false, false, true);
        const bool ok = g1 && g2 && g3 && g4 && g5 && g6;
        std::printf("KPOOL_UPDATE negative guards       : overlap=%d ext_out=%d bias=%d stride=%d rep=%d sect=%d: %s\n",
                g1, g2, g3, g4, g5, g6, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failures;
}

static int run_conv_dec_rollback_cases() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev_gpu || !dev_cpu) {
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(dev_cpu, nullptr);
    if (!gpu || !cpu) {
        if (gpu) ggml_backend_free(gpu);
        if (cpu) ggml_backend_free(cpu);
        return 1;
    }
    int failures = 0;

    auto build_rb_store = [](ggml_context * ctx, ggml_tensor * state, ggml_tensor * cat,
            int64_t n_cols, int64_t n_tok, int64_t C, int64_t S, int64_t K, int64_t Kw,
            int64_t n_cells, int64_t head, bool bad_arange, bool bad_scale, bool bad_slot_stride,
            bool direct_slot_order = false, bool kw1_alt_nb1 = false, ggml_tensor ** cast_out = nullptr) {
        const size_t row_size  = state->nb[1];
        const size_t cell_offs = (size_t) head * row_size;
        ggml_tensor * rev = bad_arange
                ? ggml_arange(ctx, 1.0f, (float) (K + 1), 1.0f)
                : ggml_arange(ctx, 0.0f, (float) K, 1.0f);
        rev = ggml_scale_bias(ctx, rev, -1.0f, bad_scale ? (float) K : (float) (K - 1));
        rev = ggml_cast(ctx, rev, GGML_TYPE_I32);
        if (cast_out) {
            *cast_out = rev;
        }
        ggml_tensor * slot_order = (direct_slot_order && Kw == K)
                ? rev
                : ggml_view_1d(ctx, rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));
        const size_t win_nb1 = (kw1_alt_nb1 && Kw == 1) ? (size_t) n_cols * sizeof(float) : sizeof(float);
        ggml_tensor * windows = ggml_view_4d(ctx, cat,
                n_cols, Kw, C, S,
                win_nb1, cat->nb[1], cat->nb[2],
                (size_t) (n_tok - (Kw - 1)) * sizeof(float));
        const size_t slot_stride = bad_slot_stride ? (size_t) n_cols * sizeof(float) : (size_t) n_cells * row_size;
        const size_t seq_stride  = bad_slot_stride ? 0 : row_size;
        ggml_tensor * slots = ggml_view_4d(ctx, state,
                n_cols, K, C, S,
                slot_stride, (size_t) n_cols * sizeof(float), seq_stride,
                cell_offs);
        return ggml_set_rows(ctx, slots, windows, slot_order);
    };

    // 1. CONVOLVE_DEC numerical cases (CPY and rollback SET_ROWS, nc=2/4/6/16, T=2/4/6/8, S=1/2, Kw<=K, Kw<=T)
    struct conv_dec_cfg {
        const char * name;
        int64_t nc, T, S, K, Kw, head;
        bool use_rb, has_res2, direct_order, kw1_alt, sep_slots;
    };
    const conv_dec_cfg dec_cfgs[] = {
        { "CONVOLVE_DEC cpy T4 S1",       4, 4, 1, 1, 1, 0, false, false, false, false, false },
        { "CONVOLVE_DEC cpy T4 S2 r2",    4, 4, 2, 1, 1, 1, false, true,  false, false, false },
        { "CONVOLVE_DEC rb T4 S1 h1",     4, 4, 1, 4, 4, 1, true,  false, false, false, false },
        { "CONVOLVE_DEC rb T4 S2 r2 h1",  4, 4, 2, 4, 4, 1, true,  true,  false, false, false },
        { "CONVOLVE_DEC rb T2 Kw2 K4",    4, 2, 1, 4, 2, 0, true,  true,  false, false, false },
        { "CONVOLVE_DEC rb T6 Kw4 K4",    4, 6, 1, 4, 4, 0, true,  false, false, false, false },
        { "CONVOLVE_DEC rb T4 Kw2 K2 dir",4, 4, 1, 2, 2, 0, true,  true,  true,  false, false },
        { "CONVOLVE_DEC rb T4 Kw1 K4",    4, 4, 1, 4, 1, 0, true,  false, false, true,  false },
        { "CONVOLVE_DEC rb T4 nc6",       6, 4, 1, 4, 4, 0, true,  false, false, false, false },
        { "CONVOLVE_DEC rb T8 nc2",       2, 8, 1, 4, 4, 0, true,  false, false, false, false },
        { "CONVOLVE_DEC rb T8 nc16",     16, 8, 1, 4, 4, 0, true,  false, false, false, false },
        { "CONVOLVE_DEC rb T8 S1",        4, 8, 1, 8, 8, 0, true,  false, false, false, false },
        { "CONVOLVE_DEC rb T4 sep",       4, 4, 2, 4, 4, 0, true,  false, false, false, true  },
    };
    for (const auto & cfg : dec_cfgs) {
        failures += run_metal_vs_cpu(cfg.name, gpu, cpu, GGML_METAL_FUSION_CONVOLVE_DEC, 1e-4f,
            [&](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
                const int64_t C       = 64;
                const int64_t n_cols  = cfg.nc - 1;
                const int64_t n_cells = cfg.head + cfg.S + 1;
                const int64_t TS      = cfg.T * cfg.S;
                ggml_tensor * state     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols * C, n_cells * cfg.K);
                ggml_tensor * state_dst = cfg.sep_slots ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols * C, n_cells * cfg.K) : state;
                ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, TS);
                ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.nc, C);
                ggml_tensor * r1    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, TS);
                ggml_tensor * r2    = cfg.has_res2 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, TS) : nullptr;
                inputs = { state, cur, w, r1 };
                if (cfg.sep_slots) {
                    inputs.push_back(state_dst);
                }
                if (r2) {
                    inputs.push_back(r2);
                }
                const size_t row_size  = state->nb[1];
                const size_t cell_offs = (size_t) cfg.head * row_size;
                ggml_tensor * past = ggml_view_3d(ctx, state, n_cols, C, cfg.S,
                        (size_t) n_cols * sizeof(float), row_size, cell_offs);
                ggml_tensor * cur_t = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, cfg.T, cfg.S));
                ggml_tensor * cat   = ggml_concat(ctx, past, cur_t, 0);
                ggml_tensor * st_op = nullptr;
                if (cfg.use_rb) {
                    st_op = build_rb_store(ctx, state_dst, cat, n_cols, cfg.T, C, cfg.S, cfg.K, cfg.Kw,
                            n_cells, cfg.head, false, false, false, cfg.direct_order, cfg.kw1_alt);
                } else {
                    ggml_tensor * last = ggml_view_3d(ctx, cat, n_cols, C, cfg.S,
                            cat->nb[1], cat->nb[2], (size_t) cfg.T * sizeof(float));
                    ggml_tensor * cell = ggml_view_2d(ctx, state_dst, n_cols * C, cfg.S, row_size, cell_offs);
                    st_op = ggml_cpy(ctx, last, cell);
                }
                ggml_tensor * conv = ggml_ssm_conv(ctx, cat, w);
                ggml_tensor * rv   = ggml_reshape_2d(ctx, conv, C, TS);
                ggml_tensor * out  = ggml_scale(ctx, ggml_add(ctx, rv, r1), 0.5f);
                if (r2) {
                    out = ggml_add(ctx, r2, out);
                }
                pre     = { st_op };
                outputs = { out, state_dst };
                fstart  = cat;
            }) ? 0 : 1;
    }

    // 2. CONVOLVE_DYN_DEC numerical cases (CPY and rollback SET_ROWS, T=2/4/6/8, S=1/2, Kw<=K, Kw<=T)
    struct conv_dyn_cfg {
        const char * name;
        int64_t T, S, K, Kw, head;
        bool use_rb, kw1_alt;
    };
    const conv_dyn_cfg dyn_cfgs[] = {
        { "CONVOLVE_DYN_DEC cpy T4 S1",  4, 1, 1, 1, 0, false, false },
        { "CONVOLVE_DYN_DEC rb T4 S1",   4, 1, 4, 4, 1, true,  false },
        { "CONVOLVE_DYN_DEC rb T4 S2",   4, 2, 4, 4, 1, true,  false },
        { "CONVOLVE_DYN_DEC rb T2 Kw2",  2, 1, 4, 2, 0, true,  false },
        { "CONVOLVE_DYN_DEC rb T6 Kw4",  6, 1, 4, 4, 0, true,  false },
        { "CONVOLVE_DYN_DEC rb T4 Kw1",  4, 1, 4, 1, 0, true,  true  },
        { "CONVOLVE_DYN_DEC rb T8 S1",   8, 1, 8, 8, 0, true,  false },
    };
    for (const auto & cfg : dyn_cfgs) {
        failures += run_metal_vs_cpu(cfg.name, gpu, cpu, GGML_METAL_FUSION_CONVOLVE_DYN_DEC, 1e-4f,
            [&](ggml_context * ctx, auto & inputs, auto & pre, auto & outputs, ggml_tensor * & fstart) {
                const int64_t nc      = 4;
                const int64_t n_cols  = nc - 1;
                const int64_t n_heads = 4;
                const int64_t C       = 64;
                const int64_t n_cells = cfg.head + cfg.S + 1;
                const int64_t TS      = cfg.T * cfg.S;
                ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols * C, n_cells * cfg.K);
                ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, TS);
                ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
                ggml_tensor * dyn   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc * n_heads, TS);
                inputs = { state, cur, w, dyn };
                const size_t row_size  = state->nb[1];
                const size_t cell_offs = (size_t) cfg.head * row_size;
                ggml_tensor * past = ggml_view_3d(ctx, state, n_cols, C, cfg.S,
                        (size_t) n_cols * sizeof(float), row_size, cell_offs);
                ggml_tensor * x    = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, cfg.T, cfg.S));
                ggml_tensor * cat  = ggml_concat(ctx, past, x, 0);
                ggml_tensor * st_op = nullptr;
                if (cfg.use_rb) {
                    st_op = build_rb_store(ctx, state, cat, n_cols, cfg.T, C, cfg.S, cfg.K, cfg.Kw,
                            n_cells, cfg.head, false, false, false, false, cfg.kw1_alt);
                } else {
                    ggml_tensor * last = ggml_view_3d(ctx, cat, n_cols, C, cfg.S,
                            cat->nb[1], cat->nb[2], (size_t) cfg.T * sizeof(float));
                    ggml_tensor * cell = ggml_view_2d(ctx, state, n_cols * C, cfg.S, row_size, cell_offs);
                    st_op = ggml_cpy(ctx, last, cell);
                }
                ggml_tensor * out = ggml_reshape_2d(ctx, ggml_ssm_conv(ctx, cat, w), C, TS);
                ggml_tensor * d3  = ggml_reshape_3d(ctx, dyn, nc, n_heads, TS);
                for (int64_t lag = 0; lag < nc; ++lag) {
                    ggml_tensor * tap  = ggml_view_3d(ctx, d3, 1, n_heads, TS, d3->nb[1], d3->nb[2], lag * d3->nb[0]);
                    ggml_tensor * win  = ggml_view_3d(ctx, cat, cfg.T, C, cfg.S, cat->nb[1], cat->nb[2], (nc - 1 - lag) * cat->nb[0]);
                    win = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_transpose(ctx, win)), C / n_heads, n_heads, TS);
                    ggml_tensor * term = ggml_reshape_2d(ctx, ggml_mul(ctx, win, tap), C, TS);
                    out = ggml_add(ctx, out, term);
                }
                ggml_tensor * sc = ggml_scale(ctx, ggml_add(ctx, cur, out), 1.0f / 3.0f);
                pre     = { st_op };
                outputs = { sc, state };
                fstart  = cat;
            }) ? 0 : 1;
    }

    // 3. Negative guards for CONVOLVE_DEC rollback
    {
        auto check_rb_guard = [&](int64_t T, int64_t nc, int64_t S, bool bad_arange, bool bad_scale,
                bool shifted_past, bool bad_stride, bool s2_tight_slot, bool sep_ovlp, bool ext_cast) {
            const int64_t C = 32, K = 4, Kw = std::min<int64_t>(T, K), n_cols = nc - 1, n_cells = S + 1;
            const int64_t TS = T * S;
            ggml_context * ctx = graph_ctx(128);
            ggml_tensor * state     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols * C, n_cells * K);
            ggml_tensor * state_dst = sep_ovlp ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols * C, n_cells * K) : state;
            ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, TS);
            ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
            ggml_tensor * r1    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, TS);
            const size_t row_size  = state->nb[1];
            const size_t past_offs = shifted_past ? (size_t) n_cells * row_size : 0;
            ggml_tensor * past  = ggml_view_3d(ctx, state, n_cols, C, S,
                    (size_t) n_cols * sizeof(float), row_size, past_offs);
            ggml_tensor * cur_t = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, C, T, S));
            ggml_tensor * cat   = ggml_concat(ctx, past, cur_t, 0);
            ggml_tensor * cast_t = nullptr;
            ggml_tensor * st_op  = nullptr;
            if (s2_tight_slot) {
                // slot_stride == row_size (< S * row_size): slot 1 of seq 0 clobbers past of seq 1
                ggml_tensor * rev = ggml_cast(ctx, ggml_scale_bias(ctx, ggml_arange(ctx, 0.0f, (float) K, 1.0f), -1.0f, (float) (K - 1)), GGML_TYPE_I32);
                ggml_tensor * slot_order = ggml_view_1d(ctx, rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));
                ggml_tensor * windows = ggml_view_4d(ctx, cat, n_cols, Kw, C, S, sizeof(float), cat->nb[1], cat->nb[2], (size_t) (T - (Kw - 1)) * sizeof(float));
                ggml_tensor * slots = ggml_view_4d(ctx, state, n_cols, K, C, S, row_size, (size_t) n_cols * sizeof(float), row_size, 0);
                st_op = ggml_set_rows(ctx, slots, windows, slot_order);
            } else {
                st_op = build_rb_store(ctx, state_dst, cat, n_cols, T, C, S, K, Kw,
                        n_cells, 0, bad_arange, bad_scale, bad_stride || sep_ovlp, false, false, &cast_t);
            }
            ggml_tensor * conv  = ggml_ssm_conv(ctx, cat, w);
            ggml_tensor * sc    = ggml_scale(ctx, ggml_add(ctx, ggml_reshape_2d(ctx, conv, C, TS), r1), 0.5f);
            ggml_tensor * ext   = ext_cast ? ggml_scale(ctx, ggml_cast(ctx, cast_t, GGML_TYPE_F32), 2.0f) : nullptr;

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, st_op);
            ggml_build_forward_expand(gf, sc);
            if (ext) {
                ggml_build_forward_expand(gf, ext);
            }
            const ggml_metal_fusion * f = fusion_at_mode(gf, cat, GGML_METAL_FUSION_FULL);
            const bool fused = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_CONVOLVE_DEC;

            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return !fused;
        };

        const bool g_t9      = check_rb_guard(9,  4, 1, false, false, false, false, false, false, false);
        const bool g_arange  = check_rb_guard(4,  4, 1, true,  false, false, false, false, false, false);
        const bool g_scale   = check_rb_guard(4,  4, 1, false, true,  false, false, false, false, false);
        const bool g_alias   = check_rb_guard(4,  4, 1, false, false, true,  false, false, false, false);
        const bool g_stride  = check_rb_guard(4,  4, 1, false, false, false, true,  false, false, false);
        const bool g_nc17    = check_rb_guard(4, 17, 1, false, false, false, false, false, false, false);
        const bool g_s2_slot = check_rb_guard(4,  4, 2, false, false, false, false, true,  false, false);
        const bool g_sep_ovl = check_rb_guard(4,  4, 1, false, false, false, false, false, true,  false);
        const bool g_ext_cst = check_rb_guard(4,  4, 1, false, false, false, false, false, false, true );
        const bool ok = g_t9 && g_arange && g_scale && g_alias && g_stride && g_nc17 && g_s2_slot && g_sep_ovl && g_ext_cst;
        std::printf("CONVOLVE_DEC rollback guards       : t9=%d arange=%d scale=%d alias=%d stride=%d nc17=%d s2slot=%d sepovl=%d extcst=%d: %s\n",
                g_t9, g_arange, g_scale, g_alias, g_stride, g_nc17, g_s2_slot, g_sep_ovl, g_ext_cst, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failures;
}

static int run_iq_q5k_w64_cases() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev_gpu) {
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    if (!gpu) {
        return 1;
    }

    auto xorshift = [](uint32_t & s) -> uint32_t {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    };

    auto make_quant_and_ref = [&](ggml_type type, int64_t nrows, int64_t ncols, uint32_t seed,
            std::vector<uint8_t> & qout, std::vector<float> & dqout) {
        const size_t tsz  = ggml_type_size(type);
        const int64_t nblk = (nrows * ncols) / ggml_blck_size(type);
        qout.resize((size_t) nblk * tsz);
        uint32_t st = seed ? seed : 1u;
        for (int64_t b = 0; b < nblk; ++b) {
            uint8_t * p = qout.data() + (size_t) b * tsz;
            for (size_t j = 0; j < tsz; ++j) {
                p[j] = (uint8_t) (xorshift(st) & 0xFFu);
            }
            const float d0 = ((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f;
            const ggml_fp16_t h0 = ggml_fp32_to_fp16(d0);
            if (type == GGML_TYPE_IQ1_M) {
                uint16_t sc[4];
                std::memcpy(sc, p + 48, sizeof(sc));
                sc[0] = (sc[0] & 0x0FFFu) | (((uint16_t) h0 & 0x000Fu) << 12);
                sc[1] = (sc[1] & 0x0FFFu) | (((uint16_t) h0 & 0x00F0u) << 8);
                sc[2] = (sc[2] & 0x0FFFu) | (((uint16_t) h0 & 0x0F00u) << 4);
                sc[3] = (sc[3] & 0x0FFFu) | (((uint16_t) h0 & 0xF000u));
                std::memcpy(p + 48, sc, sizeof(sc));
            } else {
                std::memcpy(p, &h0, sizeof(h0));
            }
            if (type == GGML_TYPE_Q5_K) {
                const float d1 = ((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f;
                const ggml_fp16_t h1 = ggml_fp32_to_fp16(d1);
                std::memcpy(p + 2, &h1, sizeof(h1));
            }
        }
        const ggml_type_traits * tr = ggml_get_type_traits(type);
        const size_t rbytes = ggml_row_size(type, ncols);
        dqout.resize((size_t) nrows * ncols);
        for (int64_t r = 0; r < nrows; ++r) {
            tr->to_float(qout.data() + (size_t) r * rbytes, dqout.data() + (size_t) r * ncols, ncols);
        }
    };

    int failures = 0;
    int passed   = 0;

    auto check_mm = [&](const char * name, ggml_type t, int64_t k, int64_t m, int64_t n, int64_t ne12 = 1) {
        std::vector<uint8_t> aq;
        std::vector<float> adq;
        make_quant_and_ref(t, m, k, (uint32_t) (101 + k + m * 7 + n * 19 + (int) t), aq, adq);

        uint32_t st = (uint32_t) (777 + k + m + n * 13 + ne12);
        std::vector<float> bf((size_t) (k * n * ne12));
        for (float & v : bf) {
            v = ((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f;
        }

        ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * a = ggml_new_tensor_2d(ctx, t, k, m);
        ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, n, ne12);
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_backend_tensor_set(a, aq.data(), 0, aq.size());
        ggml_backend_tensor_set(b, bf.data(), 0, ggml_nbytes(b));

        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, out);
        ggml_backend_graph_compute(gpu, gf);

        std::vector<float> got((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        double sse = 0.0, ssq = 0.0;
        bool finite = true;
        for (int64_t i2 = 0; i2 < ne12 && finite; ++i2) {
            for (int64_t c = 0; c < n && finite; ++c) {
                const float * bp = bf.data() + (size_t) (i2 * n + c) * k;
                for (int64_t r = 0; r < m; ++r) {
                    const float * ap = adq.data() + (size_t) r * k;
                    double ref = 0.0;
                    for (int64_t kk = 0; kk < k; ++kk) {
                        ref += (double) ap[kk] * (double) bp[kk];
                    }
                    const float gv = got[(size_t) ((i2 * n + c) * m + r)];
                    if (!std::isfinite(gv)) {
                        finite = false;
                        break;
                    }
                    const double d = (double) gv - ref;
                    sse += d * d;
                    ssq += ref * ref;
                }
            }
        }
        const double nmse = ssq > 0.0 ? sse / ssq : sse;
        const bool ok = finite && nmse <= 1e-7;
        if (!ok) {
            std::printf("IQ/Q5K w64 MM  %-28s: finite=%d nmse=%.3e: FAIL\n", name, (int) finite, nmse);
            failures++;
        } else {
            passed++;
        }
    };

    auto check_id = [&](const char * name, ggml_type t, int64_t k, int64_t m, int64_t n_tok,
            int n_exp, int n_used, bool bcast, int skip_mode, bool dmoe_skip) {
        std::vector<uint8_t> aq;
        std::vector<float> adq;
        make_quant_and_ref(t, m * n_exp, k, (uint32_t) (503 + k + m * 3 + n_tok * 11 + (int) t), aq, adq);

        const int64_t b_ne11 = bcast ? 1 : n_used;
        uint32_t st = (uint32_t) (911 + k + m + n_tok * 7 + skip_mode * 37);
        std::vector<float> bf((size_t) (k * b_ne11 * n_tok));
        for (float & v : bf) {
            v = ((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f;
        }
        std::vector<int32_t> idv((size_t) (n_used * n_tok));
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            for (int u = 0; u < n_used; ++u) {
                int32_t eid = (int32_t) ((tok * 3 + u * 2) % n_exp);
                if (skip_mode == 2 || (skip_mode == 1 && ((tok + u) % 2 == 0))) {
                    eid = -1;
                }
                idv[(size_t) (tok * n_used + u)] = eid;
            }
        }

        ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * as  = ggml_new_tensor_3d(ctx, t, k, m, n_exp);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, b_ne11, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);

        ggml_backend_tensor_set(as,  aq.data(),  0, aq.size());
        ggml_backend_tensor_set(b,   bf.data(),  0, ggml_nbytes(b));
        ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));
        const float sentinel = dmoe_skip ? 42.25f : std::numeric_limits<float>::quiet_NaN();
        std::vector<float> init_dst((size_t) ggml_nelements(out), sentinel);
        ggml_backend_tensor_set(out, init_dst.data(), 0, ggml_nbytes(out));

        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, out);
        if (dmoe_skip) {
            ids->op = GGML_OP_TOSH_DMOE_PUBLISH;
            std::memset(ids->op_params, 0, sizeof(ids->op_params));
        }
        ggml_backend_graph_compute(gpu, gf);

        std::vector<float> got((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        double sse = 0.0, ssq = 0.0;
        int bad_skip = 0;
        bool finite  = true;
        for (int64_t tok = 0; tok < n_tok && finite; ++tok) {
            for (int u = 0; u < n_used && finite; ++u) {
                const int32_t eid = idv[(size_t) (tok * n_used + u)];
                const size_t off  = (size_t) ((tok * n_used + u) * m);
                if (eid < 0) {
                    const float exp_v = dmoe_skip ? 42.25f : 0.0f;
                    for (int64_t r = 0; r < m; ++r) {
                        const float gv = got[off + (size_t) r];
                        if (std::isnan(gv) || gv != exp_v) {
                            bad_skip++;
                        }
                    }
                } else {
                    const float * bp = bf.data() + (size_t) (tok * b_ne11 + (bcast ? 0 : u)) * k;
                    for (int64_t r = 0; r < m; ++r) {
                        const float * ap = adq.data() + (size_t) ((int64_t) eid * m + r) * k;
                        double ref = 0.0;
                        for (int64_t kk = 0; kk < k; ++kk) {
                            ref += (double) ap[kk] * (double) bp[kk];
                        }
                        const float gv = got[off + (size_t) r];
                        if (!std::isfinite(gv)) {
                            finite = false;
                            break;
                        }
                        const double d = (double) gv - ref;
                        sse += d * d;
                        ssq += ref * ref;
                    }
                }
            }
        }
        const double nmse = ssq > 0.0 ? sse / ssq : sse;
        const bool ok = finite && bad_skip == 0 && nmse <= 1e-7;
        if (!ok) {
            std::printf("IQ/Q5K w64 ID  %-28s: finite=%d bad_skip=%d nmse=%.3e: FAIL\n", name, (int) finite, bad_skip, nmse);
            failures++;
        } else {
            passed++;
        }
    };

    for (ggml_type t : { GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S,
                         GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q5_0, GGML_TYPE_Q5_K }) {
        check_id("m17_skip1_zero",    t, 512,  17,    1, 6, 4, true,  1, false);
        check_id("m129_skip2_zero",   t, 512,  129,   1, 6, 4, false, 2, false);
        check_id("m577_sw32_skip1",   t, 2048, 577,   1, 8, 6, true,  1, false);
        check_id("m577_sw32_dmoe",    t, 2048, 577,   1, 8, 6, false, 1, true);
        check_id("m33025_pers_zero",  t, 256,  33025, 1, 6, 6, true,  1, false);
        check_id("m33025_pers_dmoe",  t, 256,  33025, 1, 6, 6, false, 1, true);
        // Tier 1 FM=4 streaming (T = n_tok * n_used > 16, avg <= 2, covers nr=1..4 + odd M + tail -1 zeroing)
        check_id("t1_fm4_m17_bcast",  t, 512,  17,    4, 32, 8, true,  0, false);
        check_id("t1_fm4_m129_nb",    t, 768,  129,   6, 32, 8, false, 0, false);
        check_id("t1_fm4_m577_skip1", t, 1024, 577,   8, 64, 8, true,  1, false);
    }
    // Q5_0 short-K edge cases (ne00 = 32, 64, 128 < 256)
    check_mm("q5_0_k32_m17",     GGML_TYPE_Q5_0, 32,  17,  1);
    check_mm("q5_0_k64_m513",    GGML_TYPE_Q5_0, 64,  513, 1);
    check_id("q5_0_t1_k64_m33",  GGML_TYPE_Q5_0, 64,  33,  4, 32, 8, true, 0, false);
    for (ggml_type t : { GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S,
                         GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q5_0 }) {
        check_mm("iq_m1_n1",       t, 768,  1,     1);
        check_mm("iq_m577_sw32",   t, 2048, 577,   2);
        check_mm("iq_m2049_n5",    t, 1280, 2049,  5);
        check_mm("iq_m33025_pers", t, 256,  33025, 1);
    }
    check_mm("q5k_sw16",     GGML_TYPE_Q5_K, 512,  513,  1);
    check_mm("q5k_sw16r8",   GGML_TYPE_Q5_K, 1280, 4097, 1);
    check_mm("q5k_fw16r1",   GGML_TYPE_Q5_K, 1024, 17,   1);
    check_mm("q5k_fw16r2",   GGML_TYPE_Q5_K, 1024, 513,  1);
    check_mm("q5k_fw16r4",   GGML_TYPE_Q5_K, 1024, 2049, 1);
    check_mm("q5k_ext_sw16", GGML_TYPE_Q5_K, 512,  513,  5);
    check_mm("q5k_ext_r0_2", GGML_TYPE_Q5_K, 1024, 257,  2, 4);
    check_mm("q5k_ext_r0_4", GGML_TYPE_Q5_K, 1280, 1025, 5);
    check_mm("q5k_ext_r0_8", GGML_TYPE_Q5_K, 1024, 4097, 7);

    std::printf("IQ1_S/IQ2_XXS/Q5_K w64 cases       : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(gpu);
    return failures;
}

static int run_dsv4_hc_mix_cases() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev_gpu || !dev_cpu) {
        std::printf("skipping DSV4_HC_MIX cases (missing backend)\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(dev_cpu, nullptr);

    int failures = 0;
    int passed   = 0;

    auto eval_case = [&](ggml_backend_t backend, int64_t nt, int64_t n_embd, float eps, float pre_eps, bool fused) {
        constexpr int64_t hc = 4;
        constexpr int64_t mix_dim = (2 + hc)*hc;

        ggml_context * ctx = graph_ctx(256);
        ggml_tensor * mixes = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mix_dim, nt);
        ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
        ggml_tensor * base  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, mix_dim);
        ggml_tensor * x     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
        ggml_tensor * y     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);

        ggml_tensor * pre  = nullptr;
        ggml_tensor * post = nullptr;
        ggml_tensor * comb = nullptr;
        if (fused) {
            ggml_tensor * packed = ggml_dsv4_hc_mix(ctx, mixes, scale, base, eps, pre_eps, 20);
            const size_t el_sz = ggml_type_size(packed->type);
            pre  = ggml_view_2d(ctx, packed, hc, nt, hc*el_sz, 0);
            post = ggml_view_2d(ctx, packed, hc, nt, hc*el_sz, hc*nt*el_sz);
            comb = ggml_view_3d(ctx, packed, hc, hc, nt, hc*el_sz, hc*hc*el_sz, 2*hc*nt*el_sz);
            GGML_ASSERT(ggml_is_contiguous(pre));
            GGML_ASSERT(ggml_is_contiguous(post));
            GGML_ASSERT(ggml_is_contiguous(comb));
        } else {
            ggml_tensor * scale_pre  = ggml_view_1d(ctx, scale, 1, 0);
            ggml_tensor * scale_post = ggml_view_1d(ctx, scale, 1, scale->nb[0]);
            ggml_tensor * base_pre   = ggml_view_1d(ctx, base, hc, 0);
            ggml_tensor * base_post  = ggml_view_1d(ctx, base, hc, hc*base->nb[0]);

            pre = ggml_view_2d(ctx, mixes, hc, nt, mixes->nb[1], 0);
            pre = ggml_add(ctx, ggml_mul(ctx, pre, scale_pre), base_pre);
            pre = ggml_sigmoid(ctx, pre);
            if (pre_eps != 0.0f) {
                pre = ggml_scale_bias(ctx, pre, 1.0f, pre_eps);
            }

            post = ggml_view_2d(ctx, mixes, hc, nt, mixes->nb[1], hc*mixes->nb[0]);
            post = ggml_add(ctx, ggml_mul(ctx, post, scale_post), base_post);
            post = ggml_scale(ctx, ggml_sigmoid(ctx, post), 2.0f);

            comb = ggml_dsv4_hc_comb(ctx, mixes, scale, base, eps, 20);
        }

        ggml_tensor * out_pre  = ggml_dsv4_hc_pre(ctx, x, pre);
        ggml_tensor * out_post = ggml_dsv4_hc_post(ctx, y, x, post, comb);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        fill_tensor_det(mixes, 1);
        fill_tensor_det(scale, 2);
        fill_tensor_det(base,  3);
        fill_tensor_det(x,     4);
        fill_tensor_det(y,     5);

        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, out_pre);
        ggml_build_forward_expand(gf, out_post);
        ggml_backend_graph_compute(backend, gf);

        std::vector<float> res((size_t) (ggml_nelements(out_pre) + ggml_nelements(out_post)));
        ggml_backend_tensor_get(out_pre,  res.data(), 0, ggml_nbytes(out_pre));
        ggml_backend_tensor_get(out_post, res.data() + ggml_nelements(out_pre), 0, ggml_nbytes(out_post));

        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    };

    for (int64_t nt : { 1, 2, 4, 5, 17, 65 }) {
        for (float pre_eps : { 1e-6f, 0.0f }) {
            const auto ref_cpu   = eval_case(cpu, nt, 64, 1e-6f, pre_eps, false);
            const auto fused_cpu = eval_case(cpu, nt, 64, 1e-6f, pre_eps, true);
            const auto fused_gpu = eval_case(gpu, nt, 64, 1e-6f, pre_eps, true);
            const auto ref_gpu   = eval_case(gpu, nt, 64, 1e-6f, pre_eps, false);

            auto max_abs = [](const std::vector<float> & a, const std::vector<float> & b) {
                float mx = 0.0f;
                for (size_t i = 0; i < a.size(); ++i) {
                    const float d = std::fabs(a[i] - b[i]);
                    if (std::isnan(d) || d > mx) {
                        mx = d;
                    }
                }
                return mx;
            };

            const float d_cpu     = max_abs(fused_cpu, ref_cpu);
            const float d_gpu_cpu = max_abs(fused_gpu, ref_cpu);
            const float d_gpu_ref = max_abs(fused_gpu, ref_gpu);
            const bool ok = !std::isnan(d_cpu) && !std::isnan(d_gpu_cpu) && !std::isnan(d_gpu_ref) &&
                            d_cpu <= 1e-5f && d_gpu_cpu <= 1e-5f && d_gpu_ref <= 1e-5f;
            if (!ok) {
                std::printf("DSV4_HC_MIX nt=%lld pre_eps=%.1e: d_cpu=%.3e d_gpu_cpu=%.3e d_gpu_ref=%.3e: FAIL\n",
                        (long long) nt, pre_eps, d_cpu, d_gpu_cpu, d_gpu_ref);
                failures++;
            } else {
                passed++;
            }
        }
    }

    std::printf("DSV4_HC_MIX fused vs decomposed    : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return failures;
}

static int run_dense_gu_act_cases() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        std::printf("DENSE_GU_ACT cases                 : SKIP (no GPU)\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    if (!gpu) {
        std::printf("DENSE_GU_ACT cases                 : FAIL (GPU init)\n");
        return 1;
    }

    auto xorshift = [](uint32_t & s) -> uint32_t {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    };

    auto make_quant_and_ref = [&](ggml_type type, int64_t nrows, int64_t ncols, uint32_t seed,
            std::vector<uint8_t> & qout, std::vector<float> & dqout) {
        const size_t  tsz  = ggml_type_size(type);
        const int64_t nblk = (nrows * ncols) / ggml_blck_size(type);
        qout.resize((size_t) nblk * tsz);
        uint32_t st = seed ? seed : 1u;
        for (int64_t b = 0; b < nblk; ++b) {
            uint8_t * p = qout.data() + (size_t) b * tsz;
            for (size_t j = 0; j < tsz; ++j) {
                p[j] = (uint8_t) (xorshift(st) & 0xFFu);
            }
            const float d0 = (((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f) * 0.25f;
            const ggml_fp16_t h0 = ggml_fp32_to_fp16(d0);
            if (type == GGML_TYPE_NVFP4) {
                for (int j = 0; j < 4; ++j) {
                    p[j] = (uint8_t) (0x18u + (xorshift(st) & 0x37u));
                }
            } else if (type == GGML_TYPE_Q6_K) {
                std::memcpy(p + 208, &h0, sizeof(h0));
            } else {
                std::memcpy(p, &h0, sizeof(h0));
            }
            if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
                const float d1 = (((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f) * 0.25f;
                const ggml_fp16_t h1 = ggml_fp32_to_fp16(d1);
                std::memcpy(p + 2, &h1, sizeof(h1));
            }
        }
        const ggml_type_traits * tr = ggml_get_type_traits(type);
        const size_t rbytes = ggml_row_size(type, ncols);
        dqout.resize((size_t) nrows * ncols);
        for (int64_t r = 0; r < nrows; ++r) {
            tr->to_float(qout.data() + (size_t) r * rbytes, dqout.data() + (size_t) r * ncols, ncols);
        }
    };

    auto apply_act_ref = [](double g, double u, int act, float p0, float p1) -> double {
        if (act == 0) {
            return (g / (1.0 + std::exp(-g))) * u;
        }
        if (act == 1) {
            const double gc = std::min(g, (double) p1);
            const double uc = std::max(-(double) p1, std::min(u, (double) p1));
            return (gc / (1.0 + std::exp(-gc * (double) p0))) * (1.0 + uc);
        }
        const double gc = std::min(g, (double) p1);
        const double uc = std::max(-(double) p1, std::min(u, (double) p1));
        return (gc / (1.0 + std::exp(-gc))) * uc;
    };

    int failures = 0;
    int passed   = 0;

    auto check_dense_gu = [&](const char * label, ggml_type t, int64_t k, int64_t n_ff, int act) {
        std::vector<uint8_t> qg, qu;
        std::vector<float>   dqg, dqu;
        make_quant_and_ref(t, n_ff, k, (uint32_t) (809 + (int) t * 13 + n_ff + act * 7), qg, dqg);
        make_quant_and_ref(t, n_ff, k, (uint32_t) (907 + (int) t * 17 + n_ff + act * 11), qu, dqu);

        uint32_t st = (uint32_t) (613 + k + n_ff + act);
        std::vector<float> xf((size_t) k);
        for (float & v : xf) {
            v = (((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f) * 0.5f;
        }
        const float p0 = act == 1 ? 1.702f : 0.0f;
        const float p1 = act == 1 ? 7.0f : (act == 2 ? 5.0f : 0.0f);

        ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * wg  = ggml_new_tensor_2d(ctx, t, k, n_ff);
        ggml_tensor * wu  = ggml_new_tensor_2d(ctx, t, k, n_ff);
        ggml_tensor * x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor * sc  = t == GGML_TYPE_NVFP4 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
        ggml_tensor * mu  = sc ? ggml_mul_mat_ext(ctx, wu, x, sc, nullptr) : ggml_mul_mat(ctx, wu, x);
        ggml_tensor * mg  = sc ? ggml_mul_mat_ext(ctx, wg, x, sc, nullptr) : ggml_mul_mat(ctx, wg, x);
        ggml_tensor * out = act == 0 ? ggml_swiglu_split(ctx, mg, mu)
                          : (act == 1 ? ggml_swiglu_oai(ctx, mg, mu, p0, p1)
                                      : ggml_swiglu_clamp(ctx, mg, mu, p1));

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_backend_tensor_set(wg, qg.data(), 0, qg.size());
        ggml_backend_tensor_set(wu, qu.data(), 0, qu.size());
        ggml_backend_tensor_set(x,  xf.data(), 0, ggml_nbytes(x));
        const float sc1 = 0.75f;
        if (sc) {
            ggml_backend_tensor_set(sc, &sc1, 0, sizeof(sc1));
        }

        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, out);
        const ggml_metal_fusion * f = fusion_at_mode(gf, mg, GGML_METAL_FUSION_FULL);
        const bool fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_DENSE_GATE_UP_ACT;
        ggml_backend_graph_compute(gpu, gf);

        std::vector<float> got((size_t) n_ff);
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        double sse = 0.0, ssq = 0.0;
        bool finite = true;
        for (int64_t r = 0; r < n_ff && finite; ++r) {
            const float * wgp = dqg.data() + (size_t) r * k;
            const float * wup = dqu.data() + (size_t) r * k;
            double sg = 0.0, su = 0.0;
            for (int64_t kk = 0; kk < k; ++kk) {
                sg += (double) wgp[kk] * (double) xf[kk];
                su += (double) wup[kk] * (double) xf[kk];
            }
            const double dsc = sc ? (double) sc1 : 1.0;
            const double ref = apply_act_ref(sg * dsc, su * dsc, act, p0, p1);
            if (!std::isfinite(got[(size_t) r])) {
                finite = false;
                break;
            }
            const double d = (double) got[(size_t) r] - ref;
            sse += d * d;
            ssq += ref * ref;
        }
        const double nmse = ssq > 0.0 ? sse / ssq : sse;
        const bool ok = fused_ok && finite && nmse <= 1e-6;
        if (!ok) {
            std::printf("DENSE_GU_ACT %-30s: fused=%d fin=%d nmse=%.3e: FAIL\n",
                label, (int) fused_ok, (int) finite, nmse);
            failures++;
        } else {
            passed++;
        }
    };

    for (ggml_type t : { GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_IQ4_NL, GGML_TYPE_NVFP4 }) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "sw16 %s swiglu", ggml_type_name(t));
        check_dense_gu(lbl, t, 256, 133, 0);
        std::snprintf(lbl, sizeof(lbl), "fw64r1 %s swiglu_oai", ggml_type_name(t));
        check_dense_gu(lbl, t, 1024, 517, 1);
        std::snprintf(lbl, sizeof(lbl), "fw64r2 %s swiglu_clamp", ggml_type_name(t));
        check_dense_gu(lbl, t, 1024, 1029, 2);
    }

    // F16/BF16/F32 gate+up+GLU is not supported by DENSE_GATE_UP_ACT, so 2-way MUL_MAT_MULTI must remain available.
    for (ggml_type wt : { GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * wg  = ggml_new_tensor_2d(ctx, wt, 256, 256);
        ggml_tensor * wu  = ggml_new_tensor_2d(ctx, wt, 256, 256);
        ggml_tensor * x   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
        ggml_tensor * mg  = ggml_mul_mat(ctx, wg, x);
        ggml_tensor * mu  = ggml_mul_mat(ctx, wu, x);
        ggml_tensor * out = ggml_swiglu_split(ctx, mg, mu);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, mg);
        ggml_build_forward_expand(gf, mu);
        ggml_build_forward_expand(gf, out);
        const ggml_metal_fusion * f = fusion_at_mode(gf, mg, GGML_METAL_FUSION_FULL);
        const bool ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_MUL_MAT_MULTI;
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (!ok) {
            std::printf("DENSE_GU_ACT %s fallback to MUL_MAT_MULTI: FAIL\n", ggml_type_name(wt));
            failures++;
        } else {
            passed++;
        }
    }

    std::printf("DENSE_GU_ACT cases                 : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(gpu);
    return failures;
}

static int run_norm_rope_gate_cases() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev_gpu || !dev_cpu) {
        std::printf("NORM_ROPE_GATE cases               : SKIP (no GPU/CPU)\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(dev_cpu, nullptr);
    if (!gpu || !cpu) {
        if (gpu) { ggml_backend_free(gpu); }
        if (cpu) { ggml_backend_free(cpu); }
        std::printf("NORM_ROPE_GATE cases               : FAIL (backend init)\n");
        return 1;
    }
    int failures = 0;
    int passed = 0;

    auto xorshift = [](uint32_t & s) -> uint32_t {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return s;
    };

    // 1. Fused RMS_NORM + MUL + ROPE vs CPU reference
    struct nr_case {
        const char * label;
        int64_t      d;
        int64_t      nh;
        int64_t      nt;
        int          n_dims;
        int          mode;
        bool         strided_qgate;
        bool         has_ff;
        bool         yarn;
        bool         inplace;
        int          sections[4];
    };
    const nr_case nr_cases[] = {
        { "norm D64 full",           64, 8, 2,  64, 0,                    false, false, false, false, {0,0,0,0} },
        { "norm D128 part",         128, 8, 3,  64, 0,                    false, false, false, false, {0,0,0,0} },
        { "norm D256 ff+yarn",      256, 4, 2,  64, 0,                    false, true,  true,  false, {0,0,0,0} },
        { "neox D128 part",         128, 16, 1, 64, GGML_ROPE_TYPE_NEOX,  false, true,  false, false, {0,0,0,0} },
        { "neox D256 strided",      256, 4, 2,  64, GGML_ROPE_TYPE_NEOX,  true,  false, false, false, {0,0,0,0} },
        { "neox D128 inplace",      128, 8, 2, 128, GGML_ROPE_TYPE_NEOX,  false, false, false, true,  {0,0,0,0} },
        { "mrope D128",             128, 4, 2, 128, GGML_ROPE_TYPE_MROPE, false, false, false, false, {16,24,24,0} },
        { "imrope D256 qwen4",      256, 4, 2,  64, GGML_ROPE_TYPE_IMROPE,true,  false, false, false, {11,11,10,0} },
    };

    uint32_t st = 0x51a7beefu;
    for (const auto & tc : nr_cases) {
        const bool is_multi = (tc.mode == GGML_ROPE_TYPE_MROPE || tc.mode == GGML_ROPE_TYPE_IMROPE);
        const int64_t x_cols = tc.strided_qgate ? tc.d * 2 * tc.nh : tc.d * tc.nh;
        std::vector<float> x_data((size_t) (x_cols * tc.nt));
        std::vector<float> w_data((size_t) tc.d);
        std::vector<float> ff_data((size_t) (tc.n_dims / 2));
        std::vector<int32_t> pos_data((size_t) (tc.nt * (is_multi ? 4 : 1)));
        for (float & v : x_data) {
            v = (((float) (xorshift(st) & 2047u) / 1024.0f) - 1.0f) * 1.5f;
        }
        for (float & v : w_data) {
            v = 0.5f + ((float) (xorshift(st) & 1023u) / 1024.0f);
        }
        for (float & v : ff_data) {
            v = 0.75f + ((float) (xorshift(st) & 511u) / 1024.0f);
        }
        for (size_t i = 0; i < pos_data.size(); ++i) {
            pos_data[i] = (int32_t) (7 + (i * 13) % 97);
        }

        auto eval_nr = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * x_raw = tc.strided_qgate
                ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.d * 2 * tc.nh, tc.nt)
                : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.d, tc.nh, tc.nt);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.d);
            ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) pos_data.size());
            ggml_tensor * ff = tc.has_ff ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.n_dims / 2) : nullptr;

            ggml_tensor * x_in = tc.strided_qgate
                ? ggml_view_3d(ctx, x_raw, tc.d, tc.nh, tc.nt,
                    sizeof(float) * tc.d * 2, sizeof(float) * tc.d * 2 * tc.nh, 0)
                : x_raw;
            ggml_tensor * rn = ggml_rms_norm(ctx, x_in, 1e-6f);
            ggml_tensor * mw = ggml_mul(ctx, rn, w);
            ggml_tensor * out = nullptr;
            const float ext_f = tc.yarn ? 1.0f : 0.0f;
            const float fscale = tc.yarn ? 0.5f : 1.0f;
            if (is_multi) {
                int secs[4] = { tc.sections[0], tc.sections[1], tc.sections[2], tc.sections[3] };
                out = ggml_rope_multi(ctx, mw, pos, ff, tc.n_dims, secs, tc.mode,
                    4096, 1000000.0f, fscale, ext_f, 1.0f, 32.0f, 1.0f);
            } else if (tc.inplace) {
                out = ggml_rope_ext_inplace(ctx, mw, pos, ff, tc.n_dims, tc.mode,
                    4096, 1000000.0f, fscale, ext_f, 1.0f, 32.0f, 1.0f);
            } else {
                out = ggml_rope_ext(ctx, mw, pos, ff, tc.n_dims, tc.mode,
                    4096, 1000000.0f, fscale, ext_f, 1.0f, 32.0f, 1.0f);
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(x_raw, x_data.data(), 0, ggml_nbytes(x_raw));
            ggml_backend_tensor_set(w, w_data.data(), 0, ggml_nbytes(w));
            ggml_backend_tensor_set(pos, pos_data.data(), 0, ggml_nbytes(pos));
            if (ff) {
                ggml_backend_tensor_set(ff, ff_data.data(), 0, ggml_nbytes(ff));
            }

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            if (check_fuse) {
                const ggml_metal_fusion * f = fusion_at_mode(gf, rn, GGML_METAL_FUSION_FULL);
                fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_RMS_NORM_MUL_ROPE;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        bool fused_ok = false, dummy = false;
        const auto got = eval_nr(gpu, true, fused_ok);
        const auto ref = eval_nr(cpu, false, dummy);
        double max_abs = 0.0;
        bool finite = true;
        for (size_t i = 0; i < got.size(); ++i) {
            if (!std::isfinite(got[i])) { finite = false; break; }
            max_abs = std::max(max_abs, (double) std::fabs(got[i] - ref[i]));
        }
        const bool ok = fused_ok && finite && max_abs <= 1e-4;
        if (!ok) {
            std::printf("RMS_NORM_MUL_ROPE %-20s: fused=%d fin=%d max_abs=%.3e: FAIL\n",
                tc.label, (int) fused_ok, (int) finite, max_abs);
            failures++;
        } else {
            passed++;
        }
    }

    // 1b. Non-zero n_offs (norm & neox) + negative guard for undersized MROPE/IMROPE pos tensor
    for (int rmode : { 0, (int) GGML_ROPE_TYPE_NEOX }) {
        const int64_t d = 128, nh = 4, nt = 2;
        const int n_dims = 64, n_offs = 16;
        std::vector<float> x_d((size_t) (d * nh * nt)), w_d((size_t) d);
        std::vector<int32_t> pos_d = { 13, 41 };
        for (float & v : x_d) { v = (((float) (xorshift(st) & 2047u) / 1024.0f) - 1.0f) * 1.5f; }
        for (float & v : w_d) { v = 0.5f + ((float) (xorshift(st) & 1023u) / 1024.0f); }

        auto eval_offs = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, nh, nt);
            ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
            ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, nt);
            ggml_tensor * rn  = ggml_rms_norm(ctx, x, 1e-6f);
            ggml_tensor * mw  = ggml_mul(ctx, rn, w);
            ggml_tensor * out = ggml_rope_ext(ctx, mw, pos, nullptr, n_dims, rmode,
                4096, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
            ggml_set_op_params_i32(out, 15, n_offs);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(x,   x_d.data(),   0, ggml_nbytes(x));
            ggml_backend_tensor_set(w,   w_d.data(),   0, ggml_nbytes(w));
            ggml_backend_tensor_set(pos, pos_d.data(), 0, ggml_nbytes(pos));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            if (check_fuse) {
                const ggml_metal_fusion * f = fusion_at_mode(gf, rn, GGML_METAL_FUSION_FULL);
                fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_RMS_NORM_MUL_ROPE;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        bool fused_ok = false, dummy = false;
        const auto got = eval_offs(gpu, true, fused_ok);
        const auto ref = eval_offs(cpu, false, dummy);
        double max_abs = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            max_abs = std::max(max_abs, (double) std::fabs(got[i] - ref[i]));
        }
        if (!fused_ok || !std::isfinite(max_abs) || max_abs > 1e-4) {
            std::printf("RMS_NORM_MUL_ROPE n_offs mode=%d: fused=%d max_abs=%.3e: FAIL\n",
                rmode, (int) fused_ok, max_abs);
            failures++;
        } else {
            passed++;
        }
    }
    for (int rmode : { (int) GGML_ROPE_TYPE_MROPE, (int) GGML_ROPE_TYPE_IMROPE }) {
        ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 4, 2);
        ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
        ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 8);
        ggml_tensor * rn  = ggml_rms_norm(ctx, x, 1e-6f);
        ggml_tensor * mw  = ggml_mul(ctx, rn, w);
        int secs[4] = { 16, 24, 24, 0 };
        ggml_tensor * out = ggml_rope_multi(ctx, mw, pos, nullptr, 128, secs, rmode,
            4096, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, out);
        // Simulate undersized pos (ne[0]=2 < 4*ne02=8) to verify the fusion guard rejects OOB pos reads.
        pos->ne[0] = 2;
        const ggml_metal_fusion * f = fusion_at_mode(gf, rn, GGML_METAL_FUSION_FULL);
        const bool rejected = f == nullptr || ggml_metal_fusion_get_id(f) != GGML_METAL_FUSION_RMS_NORM_MUL_ROPE;
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (!rejected) {
            std::printf("RMS_NORM_MUL_ROPE undersized pos mode=%d: FAIL (should reject)\n", rmode);
            failures++;
        } else {
            passed++;
        }
    }

    // 2. Broadcast UNARY_MUL (Step-3.7 head-wise gate) + 3D CONT+SIGMOID+MUL (Qwen4)
    {
        struct um_case { const char * label; int64_t d; int64_t nh; int64_t nt; bool is_silu; bool bcast0; bool strided_cont; };
        const um_case um_cases[] = {
            { "bcast0 sigmoid T1",   128, 16, 1, false, true,  false },
            { "bcast0 sigmoid T4",   128, 16, 4, false, true,  false },
            { "bcast0 silu T2",       64,  8, 2, true,  true,  false },
            { "qwen4 3d cont sig",   256,  4, 2, false, false, true  },
        };
        for (const auto & uc : um_cases) {
            std::vector<float> x_data((size_t) (uc.d * uc.nh * uc.nt));
            std::vector<float> g_data((size_t) ((uc.bcast0 ? 1 : (uc.strided_cont ? uc.d * 2 : uc.d)) * uc.nh * uc.nt));
            for (float & v : x_data) { v = (((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f); }
            for (float & v : g_data) { v = (((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f) * 2.0f; }

            auto eval_um = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, uc.d, uc.nh, uc.nt);
                ggml_tensor * g_raw = uc.strided_cont
                    ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, uc.d * 2 * uc.nh, uc.nt)
                    : ggml_new_tensor_3d(ctx, GGML_TYPE_F32, uc.bcast0 ? 1 : uc.d, uc.nh, uc.nt);
                ggml_tensor * g_in = g_raw;
                if (uc.strided_cont) {
                    ggml_tensor * gv = ggml_view_3d(ctx, g_raw, uc.d, uc.nh, uc.nt,
                        sizeof(float) * uc.d * 2, sizeof(float) * uc.d * 2 * uc.nh, sizeof(float) * uc.d);
                    g_in = ggml_cont(ctx, gv);
                }
                ggml_tensor * u = uc.is_silu ? ggml_silu(ctx, g_in) : ggml_sigmoid(ctx, g_in);
                ggml_tensor * out = ggml_mul(ctx, x, u);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(x, x_data.data(), 0, ggml_nbytes(x));
                ggml_backend_tensor_set(g_raw, g_data.data(), 0, ggml_nbytes(g_raw));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                if (check_fuse) {
                    const ggml_tensor * start = uc.strided_cont ? g_in : u;
                    const ggml_metal_fusion * f = fusion_at_mode(gf, start, GGML_METAL_FUSION_FULL);
                    fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_UNARY_MUL;
                }
                ggml_backend_graph_compute(be, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };

            bool fused_ok = false, dummy = false;
            const auto got = eval_um(gpu, true, fused_ok);
            const auto ref = eval_um(cpu, false, dummy);
            double max_abs = 0.0;
            bool finite = true;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) { finite = false; break; }
                max_abs = std::max(max_abs, (double) std::fabs(got[i] - ref[i]));
            }
            const bool ok = fused_ok && finite && max_abs <= 1e-5;
            if (!ok) {
                std::printf("UNARY_MUL %-20s: fused=%d fin=%d max_abs=%.3e: FAIL\n",
                    uc.label, (int) fused_ok, (int) finite, max_abs);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 3. 1-sg and multi-sg RMS_NORM (+MUL, +MUL+ADD, +SCALE) vs CPU
    for (int64_t d : { (int64_t) 64, (int64_t) 128, (int64_t) 256, (int64_t) 512, (int64_t) 2048 }) {
        for (int variant = 0; variant < 4; ++variant) {
            const int64_t nrows = 8;
            std::vector<float> x_data((size_t) (d * nrows));
            std::vector<float> w_data((size_t) d);
            std::vector<float> b_data((size_t) d);
            for (float & v : x_data) { v = (((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f) * 2.0f; }
            for (float & v : w_data) { v = 0.5f + ((float) (xorshift(st) & 511u) / 512.0f); }
            for (float & v : b_data) { v = (((float) (xorshift(st) & 511u) / 256.0f) - 1.0f) * 0.25f; }

            auto eval_rn = [&](ggml_backend_t be) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, nrows);
                ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
                ggml_tensor * out = ggml_rms_norm(ctx, x, 1e-6f);
                if (variant == 1) { out = ggml_mul(ctx, out, w); }
                else if (variant == 2) { out = ggml_add(ctx, ggml_mul(ctx, out, w), b); }
                else if (variant == 3) { out = ggml_scale(ctx, out, 1.35f); }

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(x, x_data.data(), 0, ggml_nbytes(x));
                ggml_backend_tensor_set(w, w_data.data(), 0, ggml_nbytes(w));
                ggml_backend_tensor_set(b, b_data.data(), 0, ggml_nbytes(b));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                ggml_backend_graph_compute(be, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };

            const auto got = eval_rn(gpu);
            const auto ref = eval_rn(cpu);
            double max_abs = 0.0;
            bool finite = true;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) { finite = false; break; }
                max_abs = std::max(max_abs, (double) std::fabs(got[i] - ref[i]));
            }
            const bool ok = finite && max_abs <= 1e-5;
            if (!ok) {
                std::printf("RMS_NORM D=%lld v=%d: fin=%d max_abs=%.3e: FAIL\n",
                    (long long) d, variant, (int) finite, max_abs);
                failures++;
            } else {
                passed++;
            }
        }
    }

    std::printf("NORM_ROPE_GATE cases               : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return failures;
}

static int run_commit3_glue_cases() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev_gpu || !dev_cpu) {
        std::printf("COMMIT3_GLUE cases                 : SKIP (no GPU/CPU)\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(dev_cpu, nullptr);
    if (!gpu || !cpu) {
        if (gpu) { ggml_backend_free(gpu); }
        if (cpu) { ggml_backend_free(cpu); }
        return 1;
    }

    int failures = 0;
    int passed = 0;
    uint32_t st = 0x71c3a901u;
    auto xorshift = [](uint32_t & s) -> uint32_t {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return s;
    };
    auto randf = [&]() -> float {
        return (((float) (xorshift(st) & 2047u) / 1024.0f) - 1.0f) * 1.25f;
    };

    // 1. Hy4-Flash ggml_dsv4_hc_mix_ihc (mode == 2): Metal vs CPU vs reference
    for (int64_t nt : { (int64_t) 1, (int64_t) 4, (int64_t) 17 }) {
        const int64_t hc = 4;
        std::vector<float> mix_d((size_t) (2 * hc * nt)), sc_d(2), base_d((size_t) (2 * hc));
        for (float & v : mix_d) { v = randf(); }
        sc_d[0] = 0.73f; sc_d[1] = 1.15f;
        for (float & v : base_d) { v = randf() * 0.5f; }
        const float pre_eps = 1e-4f, post_scale = 2.0f, post_eps = 1e-4f;

        auto eval_ihc = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * hc, nt);
            ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
            ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2 * hc);
            ggml_tensor * out = ggml_dsv4_hc_mix_ihc(ctx, m, s, b, pre_eps, post_scale, post_eps);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(m, mix_d.data(),  0, ggml_nbytes(m));
            ggml_backend_tensor_set(s, sc_d.data(),   0, ggml_nbytes(s));
            ggml_backend_tensor_set(b, base_d.data(), 0, ggml_nbytes(b));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        const auto g = eval_ihc(gpu);
        const auto c = eval_ihc(cpu);
        double max_d = 0.0;
        for (size_t i = 0; i < g.size(); ++i) {
            max_d = std::max(max_d, (double) std::fabs(g[i] - c[i]));
        }
        if (!std::isfinite(max_d) || max_d > 1e-5) {
            std::printf("DSV4_HC_MIX_IHC nt=%lld: max_d=%.3e: FAIL\n", (long long) nt, max_d);
            failures++;
        } else {
            passed++;
        }
    }

    // 2. Qwen4 HC_POST_NORM_MUL (both 6-op with pre-scale and 5-op without, checking both outputs)
    for (int with_pre : { 0, 1 }) {
        for (int64_t n_embd : { (int64_t) 2048, (int64_t) 3072 }) {
            const int64_t nt = with_pre ? 4 : 1;
            const int64_t hc = 4;
            std::vector<float> x_d((size_t) (n_embd * nt)), r_d((size_t) (n_embd * hc * nt));
            std::vector<float> p_d((size_t) (hc * nt)), w_d((size_t) (n_embd * hc));
            for (float & v : x_d) { v = randf(); }
            for (float & v : r_d) { v = randf(); }
            for (float & v : p_d) { v = randf(); }
            for (float & v : w_d) { v = 0.5f + std::fabs(randf()); }

            auto eval_hpn = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok,
                                std::vector<float> & out_hc, std::vector<float> & out_xn) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
                ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
                ggml_tensor * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, nt);
                ggml_tensor * wn  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hc);
                ggml_tensor * pw  = with_pre ? ggml_scale(ctx, raw, 0.25f) : raw;
                ggml_tensor * sig = ggml_sigmoid(ctx, pw);
                ggml_tensor * psc = ggml_scale(ctx, sig, 2.0f);
                ggml_tensor * hco = ggml_dsv4_hc_post(ctx, x, res, psc, nullptr);
                ggml_tensor * rn  = ggml_rms_norm(ctx, hco, 1e-6f);
                ggml_tensor * xn  = ggml_mul(ctx, rn, wn);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(x,   x_d.data(), 0, ggml_nbytes(x));
                ggml_backend_tensor_set(res, r_d.data(), 0, ggml_nbytes(res));
                ggml_backend_tensor_set(raw, p_d.data(), 0, ggml_nbytes(raw));
                ggml_backend_tensor_set(wn,  w_d.data(), 0, ggml_nbytes(wn));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, xn);
                ggml_build_forward_expand(gf, hco);
                if (check_fuse) {
                    const ggml_tensor * anchor = with_pre ? pw : sig;
                    const ggml_metal_fusion * f = fusion_at_mode(gf, anchor, GGML_METAL_FUSION_FULL);
                    fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_HC_POST_NORM_MUL;
                }
                ggml_backend_graph_compute(be, gf);

                out_hc.resize((size_t) ggml_nelements(hco));
                out_xn.resize((size_t) ggml_nelements(xn));
                ggml_backend_tensor_get(hco, out_hc.data(), 0, ggml_nbytes(hco));
                ggml_backend_tensor_get(xn,  out_xn.data(), 0, ggml_nbytes(xn));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
            };

            bool fused_ok = false, dummy = false;
            std::vector<float> ghc, gxn, chc, cxn;
            eval_hpn(gpu, true, fused_ok, ghc, gxn);
            eval_hpn(cpu, false, dummy, chc, cxn);
            double md_hc = 0.0, md_xn = 0.0;
            for (size_t i = 0; i < ghc.size(); ++i) {
                md_hc = std::max(md_hc, (double) std::fabs(ghc[i] - chc[i]));
                md_xn = std::max(md_xn, (double) std::fabs(gxn[i] - cxn[i]));
            }
            const bool ok = fused_ok && md_hc <= 1e-5 && md_xn <= 1e-4;
            if (!ok) {
                std::printf("HC_POST_NORM_MUL pre=%d d=%lld: fused=%d md_hc=%.3e md_xn=%.3e: FAIL\n",
                    with_pre, (long long) n_embd, (int) fused_ok, md_hc, md_xn);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 3. Qwen4 HC_UP_PRE_GATED (Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, F32; nt=1 and nt=4)
    for (ggml_type wt : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        const int64_t lr = 256;
        const int64_t n_embd = 256;
        const int64_t hc = 4;
        const int64_t nt = (wt == GGML_TYPE_Q4_K) ? 4 : 1;
        std::vector<float> wf((size_t) (lr * hc * n_embd));
        for (float & v : wf) { v = randf() * 0.25f; }
        std::vector<uint8_t> wq;
        if (wt == GGML_TYPE_F32) {
            wq.resize(wf.size() * sizeof(float));
            std::memcpy(wq.data(), wf.data(), wq.size());
        } else {
            const size_t nblk = (size_t) (lr * hc * n_embd) / ggml_blck_size(wt);
            wq.resize(nblk * ggml_type_size(wt));
            const auto * traits = ggml_get_type_traits(wt);
            traits->from_float_ref(wf.data(), wq.data(), lr * hc * n_embd);
        }
        std::vector<float> lo_d((size_t) (lr * nt)), xn_d((size_t) (n_embd * hc * nt));
        for (float & v : lo_d) { v = randf(); }
        for (float & v : xn_d) { v = randf(); }

        auto eval_hup = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * w  = ggml_new_tensor_2d(ctx, wt, lr, hc * n_embd);
            ggml_tensor * lo = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, lr, nt);
            ggml_tensor * xn = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
            ggml_tensor * sc = ggml_scale(ctx, lo, 0.25f);
            ggml_tensor * u  = ggml_silu(ctx, sc);
            ggml_tensor * mm = ggml_mul_mat(ctx, w, u);
            ggml_tensor * gr = ggml_reshape_3d(ctx, mm, n_embd, hc, nt);
            ggml_tensor * out = ggml_dsv4_hc_pre_gated(ctx, xn, gr, 0.25f);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(w,  wq.data(),   0, wq.size());
            ggml_backend_tensor_set(lo, lo_d.data(), 0, ggml_nbytes(lo));
            ggml_backend_tensor_set(xn, xn_d.data(), 0, ggml_nbytes(xn));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            if (check_fuse) {
                const ggml_metal_fusion * f = fusion_at_mode(gf, sc, GGML_METAL_FUSION_FULL);
                fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_HC_UP_PRE_GATED;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        bool fused_ok = false, dummy = false;
        const auto got = eval_hup(gpu, true, fused_ok);
        const auto ref = eval_hup(cpu, false, dummy);
        double sse = 0.0, ssq = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = (double) got[i] - (double) ref[i];
            sse += d * d;
            ssq += (double) ref[i] * (double) ref[i];
        }
        const double nmse = ssq > 0.0 ? sse / ssq : sse;
        const bool ok = fused_ok && std::isfinite(nmse) && nmse <= 1e-6;
        if (!ok) {
            std::printf("HC_UP_PRE_GATED %-6s nt=%lld: fused=%d nmse=%.3e: FAIL\n",
                ggml_type_name(wt), (long long) nt, (int) fused_ok, nmse);
            failures++;
        } else {
            passed++;
        }
    }

    // 4. Inkling-2 ATTN_RES_MIX_NORM (1Q and 3Q, M=1 and M=4, T=1 and T=4)
    for (int Q : { 1, 3 }) {
        for (int64_t M : { (int64_t) 1, (int64_t) 4 }) {
            const int64_t D = 512;
            const int64_t T = (M == 4) ? 4 : 1;
            std::vector<float> prev_d((size_t) (D * M * T)), cur_d((size_t) (D * T)), qry_d((size_t) (D * Q));
            std::vector<float> w_d[3];
            for (float & v : prev_d) { v = randf(); }
            for (float & v : cur_d)  { v = randf(); }
            for (float & v : qry_d)  { v = randf(); }
            for (int q = 0; q < Q; ++q) {
                w_d[q].resize((size_t) D);
                for (float & v : w_d[q]) { v = 0.5f + std::fabs(randf()); }
            }

            auto eval_armn = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
                ggml_context * ctx = ggml_init({ 64 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * prev = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, M, T);
                ggml_tensor * cur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 1, T);
                ggml_tensor * qry  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, Q);
                ggml_tensor * wt[3] = { nullptr, nullptr, nullptr };
                for (int q = 0; q < Q; ++q) { wt[q] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D); }

                ggml_tensor * rn_c = ggml_rms_norm(ctx, cur, 1e-6f);
                ggml_tensor * st_t = ggml_concat(ctx, prev, rn_c, 1);
                ggml_tensor * qq   = T == 1 ? qry : ggml_repeat(ctx, qry, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Q, T));
                ggml_tensor * sc   = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, st_t, qq), nullptr, 1.0f / std::sqrt((float) D), 0.0f);
                ggml_tensor * mix  = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, st_t)), sc);

                ggml_tensor * outs[3] = { nullptr, nullptr, nullptr };
                if (Q == 1) {
                    ggml_tensor * m2 = ggml_reshape_2d(ctx, mix, D, T);
                    outs[0] = ggml_mul(ctx, ggml_rms_norm(ctx, m2, 1e-6f), wt[0]);
                } else {
                    for (int q = 0; q < 3; ++q) {
                        ggml_tensor * v = ggml_view_2d(ctx, mix, D, T, mix->nb[2], (size_t) q * mix->nb[1]);
                        outs[q] = ggml_mul(ctx, ggml_rms_norm(ctx, v, 1e-6f), wt[q]);
                    }
                }

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(prev, prev_d.data(), 0, ggml_nbytes(prev));
                ggml_backend_tensor_set(cur,  cur_d.data(),  0, ggml_nbytes(cur));
                ggml_backend_tensor_set(qry,  qry_d.data(),  0, ggml_nbytes(qry));
                for (int q = 0; q < Q; ++q) { ggml_backend_tensor_set(wt[q], w_d[q].data(), 0, ggml_nbytes(wt[q])); }

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, sc);
                ggml_build_forward_expand(gf, mix);
                for (int q = 0; q < Q; ++q) { ggml_build_forward_expand(gf, outs[q]); }
                if (check_fuse) {
                    const ggml_metal_fusion * f = fusion_at_mode(gf, rn_c, GGML_METAL_FUSION_FULL);
                    fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_ATTN_RES_MIX_NORM;
                }
                ggml_backend_graph_compute(be, gf);

                std::vector<float> all;
                for (int q = 0; q < Q; ++q) {
                    const size_t off = all.size();
                    all.resize(off + (size_t) ggml_nelements(outs[q]));
                    ggml_backend_tensor_get(outs[q], all.data() + off, 0, ggml_nbytes(outs[q]));
                }
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return all;
            };

            bool fused_ok = false, dummy = false;
            const auto got = eval_armn(gpu, true, fused_ok);
            const auto ref = eval_armn(cpu, false, dummy);
            double md = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                md = std::max(md, (double) std::fabs(got[i] - ref[i]));
            }
            const bool ok = fused_ok && std::isfinite(md) && md <= 1e-4;
            if (!ok) {
                std::printf("ATTN_RES_MIX_NORM Q=%d M=%lld T=%lld: fused=%d md=%.3e: FAIL\n",
                    Q, (long long) M, (long long) T, (int) fused_ok, md);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 5. Inkling-2 L2_NORM_SCALE + MUL(tau)
    for (int has_mul : { 0, 1 }) {
        const int64_t D = 128, H = 8, T = 4;
        std::vector<float> x_d((size_t) (D * H * T)), w_d((size_t) (D * H)), tau_d((size_t) T);
        for (float & v : x_d)   { v = randf() * 3.0f; }
        for (float & v : w_d)   { v = 0.5f + std::fabs(randf()); }
        for (float & v : tau_d) { v = 1.0f + std::fabs(randf()); }

        auto eval_l2t = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, H);
            ggml_tensor * tau = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, T);
            ggml_tensor * cur = has_mul ? ggml_mul(ctx, x, w) : x;
            ggml_tensor * l2  = ggml_l2_norm(ctx, cur, 20.0f);
            ggml_tensor * sc  = ggml_scale(ctx, l2, 20.0f);
            ggml_tensor * out = ggml_mul(ctx, sc, tau);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(x,   x_d.data(),   0, ggml_nbytes(x));
            ggml_backend_tensor_set(w,   w_d.data(),   0, ggml_nbytes(w));
            ggml_backend_tensor_set(tau, tau_d.data(), 0, ggml_nbytes(tau));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            if (check_fuse) {
                const ggml_tensor * anchor = has_mul ? cur : l2;
                const ggml_metal_fusion * f = fusion_at_mode(gf, anchor, GGML_METAL_FUSION_FULL);
                fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_L2_NORM_SCALE;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        bool fused_ok = false, dummy = false;
        const auto got = eval_l2t(gpu, true, fused_ok);
        const auto ref = eval_l2t(cpu, false, dummy);
        double md = 0.0;
        for (size_t i = 0; i < got.size(); ++i) { md = std::max(md, (double) std::fabs(got[i] - ref[i])); }
        const bool ok = fused_ok && std::isfinite(md) && md <= 1e-4;
        if (!ok) {
            std::printf("L2_NORM_SCALE+TAU mul=%d: fused=%d md=%.3e: FAIL\n", has_mul, (int) fused_ok, md);
            failures++;
        } else {
            passed++;
        }
    }

    // 6. Inkling-2 KV_NORM_STORE (L2+SCALE+SET_ROWS & RMS+SET_ROWS for F16, F32, Q8_0)
    for (int is_l2 : { 0, 1 }) {
        for (ggml_type kt : { GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0 }) {
            const int64_t D = 128, H = 4, T = 4, N_ROWS = 16;
            std::vector<float> x_d((size_t) (D * H * T));
            for (float & v : x_d) { v = randf() * 4.0f; }
            const int64_t idx_d[4] = { 2, 7, 11, 14 };

            auto eval_kvs = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
                ggml_tensor * dst = ggml_new_tensor_2d(ctx, kt, D * H, N_ROWS);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
                ggml_tensor * nrm = is_l2 ? ggml_l2_norm(ctx, x, 20.0f) : ggml_rms_norm(ctx, x, 1e-6f);
                ggml_tensor * cur = is_l2 ? ggml_scale(ctx, nrm, 20.0f) : nrm;
                ggml_tensor * v2  = ggml_view_2d(ctx, cur, D * H, T, cur->nb[2], 0);
                ggml_tensor * sr  = ggml_set_rows(ctx, dst, v2, ids);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                std::vector<uint8_t> zeros(ggml_nbytes(dst), 0);
                ggml_backend_tensor_set(dst, zeros.data(), 0, zeros.size());
                ggml_backend_tensor_set(x,   x_d.data(),   0, ggml_nbytes(x));
                ggml_backend_tensor_set(ids, idx_d,        0, ggml_nbytes(ids));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, sr);
                if (check_fuse) {
                    const ggml_metal_fusion * f = fusion_at_mode(gf, nrm, GGML_METAL_FUSION_FULL);
                    fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_KV_NORM_STORE;
                }
                ggml_backend_graph_compute(be, gf);

                std::vector<uint8_t> raw(ggml_nbytes(sr));
                ggml_backend_tensor_get(sr, raw.data(), 0, raw.size());
                std::vector<float> res((size_t) (D * H * N_ROWS));
                if (kt == GGML_TYPE_F32) {
                    std::memcpy(res.data(), raw.data(), raw.size());
                } else {
                    const auto * traits = ggml_get_type_traits(kt);
                    traits->to_float(raw.data(), res.data(), D * H * N_ROWS);
                }
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };

            bool fused_ok = false, dummy = false;
            const auto got = eval_kvs(gpu, true, fused_ok);
            const auto ref = eval_kvs(cpu, false, dummy);
            double md = 0.0;
            for (size_t i = 0; i < got.size(); ++i) { md = std::max(md, (double) std::fabs(got[i] - ref[i])); }
            const double tol = kt == GGML_TYPE_Q8_0 ? 0.05 : (kt == GGML_TYPE_F16 ? 1e-2 : 1e-4);
            const bool ok = fused_ok && std::isfinite(md) && md <= tol;
            if (!ok) {
                std::printf("KV_NORM_STORE l2=%d %-4s: fused=%d md=%.3e (tol=%.3e): FAIL\n",
                    is_l2, ggml_type_name(kt), (int) fused_ok, md, tol);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 6b. KV_NORM_STORE with I32 indices + negative guard rejecting unaligned dst offset
    {
        const int64_t D = 64, H = 2, T = 3, N_ROWS = 12;
        std::vector<float> x_d((size_t) (D * H * T));
        for (float & v : x_d) { v = randf() * 3.0f; }
        const int32_t idx32_d[3] = { 1, 5, 9 };

        auto eval_i32 = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
            ggml_tensor * dst = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, D * H, N_ROWS);
            ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
            ggml_tensor * nrm = ggml_l2_norm(ctx, x, 1e-6f);
            ggml_tensor * cur = ggml_scale(ctx, nrm, 8.0f);
            ggml_tensor * v2  = ggml_view_2d(ctx, cur, D * H, T, cur->nb[2], 0);
            ggml_tensor * sr  = ggml_set_rows(ctx, dst, v2, ids);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            std::vector<uint8_t> zeros(ggml_nbytes(dst), 0);
            ggml_backend_tensor_set(dst, zeros.data(), 0, zeros.size());
            ggml_backend_tensor_set(x,   x_d.data(),   0, ggml_nbytes(x));
            ggml_backend_tensor_set(ids, idx32_d,      0, ggml_nbytes(ids));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, sr);
            if (check_fuse) {
                const ggml_metal_fusion * f = fusion_at_mode(gf, nrm, GGML_METAL_FUSION_FULL);
                fused_ok = f != nullptr && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_KV_NORM_STORE;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<uint8_t> raw(ggml_nbytes(sr));
            ggml_backend_tensor_get(sr, raw.data(), 0, raw.size());
            std::vector<float> res((size_t) (D * H * N_ROWS));
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(raw.data(), res.data(), D * H * N_ROWS);
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        bool fused_ok = false, dummy = false;
        const auto got = eval_i32(gpu, true, fused_ok);
        const auto ref = eval_i32(cpu, false, dummy);
        double md = 0.0;
        for (size_t i = 0; i < got.size(); ++i) { md = std::max(md, (double) std::fabs(got[i] - ref[i])); }
        if (!fused_ok || !std::isfinite(md) || md > 0.05) {
            std::printf("KV_NORM_STORE i32 q8_0: fused=%d md=%.3e: FAIL\n", (int) fused_ok, md);
            failures++;
        } else {
            passed++;
        }

        // Unaligned destination views (+4 bytes for F32, +2 bytes for F16) must be rejected by FULL check.
        for (ggml_type kt : { GGML_TYPE_F32, GGML_TYPE_F16 }) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
            ggml_tensor * raw = ggml_new_tensor_2d(ctx, kt, D * H + 1, N_ROWS);
            ggml_tensor * dst = ggml_view_2d(ctx, raw, D * H, N_ROWS, raw->nb[1], ggml_type_size(kt));
            ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
            ggml_tensor * nrm = ggml_rms_norm(ctx, x, 1e-6f);
            ggml_tensor * v2  = ggml_view_2d(ctx, nrm, D * H, T, nrm->nb[2], 0);
            ggml_tensor * sr  = ggml_set_rows(ctx, dst, v2, ids);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, sr);
            const ggml_metal_fusion * f = fusion_at_mode(gf, nrm, GGML_METAL_FUSION_FULL);
            const bool rejected = f == nullptr || ggml_metal_fusion_get_id(f) != GGML_METAL_FUSION_KV_NORM_STORE;
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            if (!rejected) {
                std::printf("KV_NORM_STORE unaligned %s: FAIL (should reject)\n", ggml_type_name(kt));
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 7. Inkling-2 strided CONTROL (non-contiguous view_2d cur & msg, T=4)
    {
        const int64_t D = 256, R = 32, T = 4;
        std::vector<float> wf_d((size_t) (R * D)), wg_d((size_t) (R * D)), g_d((size_t) (R * T));
        std::vector<float> c_buf((size_t) (D * 3 * T)), m_buf((size_t) (D * 4 * T));
        for (float & v : wf_d)  { v = randf() * 0.25f; }
        for (float & v : wg_d)  { v = randf() * 0.25f; }
        for (float & v : g_d)   { v = randf(); }
        for (float & v : c_buf) { v = randf(); }
        for (float & v : m_buf) { v = randf(); }

        auto eval_ctrl = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * wf   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, D);
            ggml_tensor * wg   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, D);
            ggml_tensor * gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, T);
            ggml_tensor * cb   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 3, T);
            ggml_tensor * mb   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, 4, T);
            ggml_tensor * cur  = ggml_view_2d(ctx, cb, D, T, cb->nb[2], cb->nb[1]);
            ggml_tensor * msg  = ggml_view_2d(ctx, mb, D, T, mb->nb[2], 2 * mb->nb[1]);
            ggml_tensor * mf   = ggml_mul_mat(ctx, wf, gate);
            ggml_tensor * f    = ggml_tanh(ctx, mf);
            ggml_tensor * g    = ggml_tanh(ctx, ggml_mul_mat(ctx, wg, gate));
            ggml_tensor * out  = ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, f, cur)), ggml_mul(ctx, g, msg));

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(wf,   wf_d.data(),  0, ggml_nbytes(wf));
            ggml_backend_tensor_set(wg,   wg_d.data(),  0, ggml_nbytes(wg));
            ggml_backend_tensor_set(gate, g_d.data(),   0, ggml_nbytes(gate));
            ggml_backend_tensor_set(cb,   c_buf.data(), 0, ggml_nbytes(cb));
            ggml_backend_tensor_set(mb,   m_buf.data(), 0, ggml_nbytes(mb));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            if (check_fuse) {
                const ggml_metal_fusion * fus = fusion_at_mode(gf, mf, GGML_METAL_FUSION_FULL);
                fused_ok = fus != nullptr && ggml_metal_fusion_get_id(fus) == GGML_METAL_FUSION_CONTROL;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        bool fused_ok = false, dummy = false;
        const auto got = eval_ctrl(gpu, true, fused_ok);
        const auto ref = eval_ctrl(cpu, false, dummy);
        double md = 0.0;
        for (size_t i = 0; i < got.size(); ++i) { md = std::max(md, (double) std::fabs(got[i] - ref[i])); }
        const bool ok = fused_ok && std::isfinite(md) && md <= 1e-4;
        if (!ok) {
            std::printf("STRIDED_CONTROL T=4: fused=%d md=%.3e: FAIL\n", (int) fused_ok, md);
            failures++;
        } else {
            passed++;
        }
    }

    std::printf("COMMIT3_GLUE cases                 : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return failures;
}

static int run_msa_block_score_cases() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev_gpu || !dev_cpu) {
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(dev_cpu, nullptr);
    if (!gpu || !cpu) {
        if (gpu) ggml_backend_free(gpu);
        if (cpu) ggml_backend_free(cpu);
        return 0;
    }

    int failures = 0;
    int passed   = 0;

    struct msa_bs_case {
        ggml_type kt;
        int64_t   D;
        int64_t   n_kv;
        int64_t   blk;
        int64_t   nblk;
        int64_t   T;
        int64_t   Hd;
        bool      strided_ik;
        bool      bcast_pm_bias;
        const char * label;
    };
    const msa_bs_case cases[] = {
        { GGML_TYPE_Q8_0,  32,  40,   7,  5,  1, 2, false, false, "Q8_0 D32 blk7 T1 H2" },
        { GGML_TYPE_Q8_0,  64,  64,   4,  8,  1, 4, false, false, "Q8_0 D64 blk4 T1 H4" },
        { GGML_TYPE_Q8_0, 128, 300, 128,  4,  1, 1, false, false, "Q8_0 D128 blk128 T1 H1" },
        { GGML_TYPE_Q8_0, 128, 300, 128,  4,  4, 2, true,  false, "Q8_0 D128 blk128 T4 H2 strided" },
        { GGML_TYPE_Q8_0, 128, 128,  16,  8,  8, 2, false, false, "Q8_0 D128 blk16 T8 H2" },
        { GGML_TYPE_Q8_0, 128,  50,  17,  5, 16, 2, false, false, "Q8_0 D128 blk17 T16 n_ps>n_kv" },
        { GGML_TYPE_Q8_0, 128,  80,  16,  5,  4, 2, false, true,  "Q8_0 D128 blk16 T4 bcast" },
        { GGML_TYPE_F16,   64,  64,   4,  8,  1, 4, false, false, "F16  D64 blk4 T1 H4" },
        { GGML_TYPE_F16,  128, 300, 128,  4,  1, 1, true,  false, "F16  D128 blk128 T1 H1 strided" },
        { GGML_TYPE_F16,  128, 128,  16,  8,  4, 2, false, false, "F16  D128 blk16 T4 H2" },
        { GGML_TYPE_F32,   64,  64,   4,  8,  1, 4, false, false, "F32  D64 blk4 T1 H4" },
        { GGML_TYPE_F32,  128, 300, 128,  4,  4, 2, true,  false, "F32  D128 blk128 T4 H2 strided" },
    };

    for (const auto & tc : cases) {
        const int64_t n_ps = tc.nblk * tc.blk;
        const int64_t kv_rows = tc.strided_ik ? tc.n_kv * 2 : tc.n_kv;
        std::vector<float> ik_f((size_t) (tc.D * kv_rows));
        for (size_t i = 0; i < ik_f.size(); ++i) {
            ik_f[i] = 0.25f * std::sin(0.031f * (float) (i + 1) + 0.17f);
        }
        std::vector<uint8_t> ik_raw;
        if (tc.kt == GGML_TYPE_F32) {
            ik_raw.resize(ik_f.size() * sizeof(float));
            std::memcpy(ik_raw.data(), ik_f.data(), ik_raw.size());
        } else {
            const auto * traits = ggml_get_type_traits(tc.kt);
            const size_t row_bytes = ggml_row_size(tc.kt, tc.D);
            ik_raw.resize(row_bytes * (size_t) kv_rows);
            for (int64_t r = 0; r < kv_rows; ++r) {
                traits->from_float_ref(ik_f.data() + (size_t) (r * tc.D), ik_raw.data() + (size_t) r * row_bytes, tc.D);
            }
        }

        std::vector<int32_t> psl_d((size_t) n_ps);
        for (int64_t p = 0; p < n_ps; ++p) {
            psl_d[(size_t) p] = (int32_t) ((p * 7 + 3) % tc.n_kv);
        }

        std::vector<float> iq_d((size_t) (tc.D * tc.T * tc.Hd));
        for (size_t i = 0; i < iq_d.size(); ++i) {
            iq_d[i] = 0.3f * std::cos(0.053f * (float) (i + 1));
        }

        const int64_t pm_rows = tc.bcast_pm_bias ? 1 : tc.T;
        std::vector<float> pm_d((size_t) (n_ps * pm_rows), -INFINITY);
        for (int64_t t = 0; t < pm_rows; ++t) {
            // Leave the last block completely masked (-INFINITY) and sprinkle holes in earlier blocks
            const int64_t vis_end = (tc.nblk - 1) * tc.blk - (t % 3);
            for (int64_t p = 0; p < vis_end; ++p) {
                if ((p % 11) != 5) {
                    pm_d[(size_t) (t * n_ps + p)] = 0.0f;
                }
            }
        }

        std::vector<float> bias_d((size_t) (tc.nblk * pm_rows), 0.0f);
        for (int64_t t = 0; t < pm_rows; ++t) {
            // Local-force bias on block 0 (a live block)
            bias_d[(size_t) (t * tc.nblk + 0)] = 1e30f;
        }

        auto eval_case = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * ik_full = ggml_new_tensor_2d(ctx, tc.kt, tc.D, kv_rows);
            ggml_tensor * ik_s    = tc.strided_ik
                ? ggml_view_2d(ctx, ik_full, tc.D, tc.n_kv, ik_full->nb[1] * 2, ik_full->nb[1])
                : ik_full;
            ggml_tensor * psl_s   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_ps);
            ggml_tensor * iq_p    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.D, tc.T, tc.Hd);
            ggml_tensor * pm_s    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_ps, pm_rows);
            ggml_tensor * bias_s  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.nblk, pm_rows);

            ggml_tensor * ikp = ggml_get_rows(ctx, ik_s, psl_s);
            ggml_tensor * sc  = ggml_mul_mat(ctx, ikp, iq_p);
            ggml_prec_set_acc(sc, GGML_PREC_F32);
            ggml_tensor * sc2 = ggml_add(ctx, sc, pm_s);
            ggml_tensor * bs  = ggml_pool_2d(ctx, sc2, GGML_OP_POOL_MAX, (int) tc.blk, 1, (int) tc.blk, 1, 0, 0);
            ggml_tensor * bsf = ggml_add(ctx, bs, bias_s);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(ik_full, ik_raw.data(), 0, ggml_nbytes(ik_full));
            ggml_backend_tensor_set(psl_s,   psl_d.data(),  0, ggml_nbytes(psl_s));
            ggml_backend_tensor_set(iq_p,    iq_d.data(),   0, ggml_nbytes(iq_p));
            ggml_backend_tensor_set(pm_s,    pm_d.data(),   0, ggml_nbytes(pm_s));
            ggml_backend_tensor_set(bias_s,  bias_d.data(), 0, ggml_nbytes(bias_s));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, iq_p);
            ggml_build_forward_expand(gf, bsf);
            if (check_fuse) {
                const ggml_metal_fusion * fus = fusion_at_mode(gf, ikp, GGML_METAL_FUSION_FULL);
                fused_ok = fus != nullptr && ggml_metal_fusion_get_id(fus) == GGML_METAL_FUSION_MSA_BLOCK_SCORE;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<float> out((size_t) ggml_nelements(bsf));
            ggml_backend_tensor_get(bsf, out.data(), 0, ggml_nbytes(bsf));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        bool fused_ok = false, unfused_ok = true, dummy = false;
        const auto got = eval_case(gpu, true, fused_ok);
        setenv("TOSH_MSA_BLOCK_SCORE_DISABLE", "1", 1);
        const auto got_unfused = eval_case(gpu, true, unfused_ok);
        unsetenv("TOSH_MSA_BLOCK_SCORE_DISABLE");
        const auto ref = eval_case(cpu, false, dummy);

        bool ok = fused_ok && !unfused_ok;
        double max_rel = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            // Check exact match against unfused Metal (both return -INFINITY on all-masked blocks).
            if (std::isinf(got_unfused[i])) {
                if (!(std::isinf(got[i]) && std::signbit(got[i]) == std::signbit(got_unfused[i]))) {
                    ok = false;
                }
            } else {
                const double denom = std::max(1.0, (double) std::fabs(got_unfused[i]));
                const double rel   = (double) std::fabs(got[i] - got_unfused[i]) / denom;
                if (std::isnan(rel) || rel > 1e-4) {
                    ok = false;
                }
                max_rel = std::max(max_rel, rel);
            }
            // Also cross-check against CPU (CPU pool_2d initializes to -FLT_MAX instead of -INFINITY).
            if (ref[i] == -std::numeric_limits<float>::max()) {
                if (!(std::isinf(got[i]) && std::signbit(got[i]))) {
                    ok = false;
                }
            } else {
                const double denom = std::max(1.0, (double) std::fabs(ref[i]));
                const double rel   = (double) std::fabs(got[i] - ref[i]) / denom;
                if (std::isnan(rel) || rel > 1e-4) {
                    ok = false;
                }
                max_rel = std::max(max_rel, rel);
            }
        }
        if (!ok) {
            std::printf("MSA_BLOCK_SCORE %-30s: fused=%d unfused_rej=%d max_rel=%.3e: FAIL\n",
                    tc.label, (int) fused_ok, (int) !unfused_ok, max_rel);
            failures++;
        } else {
            passed++;
        }
    }

    // Negative boundary check: T=17 (> default max_t=16) must be rejected.
    {
        ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * ik_s   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 128, 64);
        ggml_tensor * psl_s  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64);
        ggml_tensor * iq_p   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 17, 2);
        ggml_tensor * pm_s   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 17);
        ggml_tensor * bias_s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 17);
        ggml_tensor * ikp    = ggml_get_rows(ctx, ik_s, psl_s);
        ggml_tensor * sc     = ggml_mul_mat(ctx, ikp, iq_p);
        ggml_tensor * sc2    = ggml_add(ctx, sc, pm_s);
        ggml_tensor * bs     = ggml_pool_2d(ctx, sc2, GGML_OP_POOL_MAX, 16, 1, 16, 1, 0, 0);
        ggml_tensor * bsf    = ggml_add(ctx, bs, bias_s);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, iq_p);
        ggml_build_forward_expand(gf, bsf);
        const ggml_metal_fusion * fus = fusion_at_mode(gf, ikp, GGML_METAL_FUSION_FULL);
        const bool rejected = fus == nullptr || ggml_metal_fusion_get_id(fus) != GGML_METAL_FUSION_MSA_BLOCK_SCORE;
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (!rejected) {
            std::printf("MSA_BLOCK_SCORE T=17 guard: FAIL (should reject)\n");
            failures++;
        } else {
            passed++;
        }
    }

    std::printf("MSA_BLOCK_SCORE cases              : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return failures;
}

static int run_c5_ssm_kda_gdn_cases() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev_gpu || !dev_cpu) {
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(dev_cpu, nullptr);
    if (!gpu || !cpu) {
        if (gpu) ggml_backend_free(gpu);
        if (cpu) ggml_backend_free(cpu);
        return 1;
    }

    int failures = 0;
    int passed   = 0;

    auto max_abs_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
        double md = 0.0;
        if (a.size() != b.size()) {
            return std::numeric_limits<double>::infinity();
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                return std::numeric_limits<double>::infinity();
            }
            md = std::max(md, (double) std::fabs(a[i] - b[i]));
        }
        return md;
    };

    // 1. Mamba2 CONVOLVE_SILU_DEC with bias (plain CPY & leading GET_ROWS + rollback K=4) + disable guard
    {
        struct conv_bias_cfg {
            const char * name;
            int64_t nc, C, T, S, K, Kw, head;
            bool use_gr;
            bool use_rb;
        };
        const conv_bias_cfg cfgs[] = {
            { "CONVOLVE_SILU_DEC bias T1",       4, 128, 1, 1, 1, 1, 0, false, false },
            { "CONVOLVE_SILU_DEC bias T4 S2",    4, 128, 4, 2, 1, 1, 1, false, false },
            { "CONVOLVE_SILU_DEC bias gr rb K4", 4, 128, 4, 1, 4, 4, 1, true,  true  },
            { "CONVOLVE_SILU_DEC bias gr rb K2", 4, 128, 2, 1, 4, 2, 0, true,  true  },
        };
        for (const auto & cfg : cfgs) {
            const int64_t n_cols  = cfg.nc - 1;
            const int64_t n_cells = cfg.head + cfg.S + 1;
            std::vector<float> st_d((size_t) (n_cols * cfg.C * n_cells * cfg.K));
            std::vector<float> x_d ((size_t) (cfg.C * cfg.T * cfg.S));
            std::vector<float> w_d ((size_t) (cfg.nc * cfg.C));
            std::vector<float> b_d ((size_t) cfg.C);
            std::vector<int32_t> id_d((size_t) cfg.S);
            for (size_t i = 0; i < st_d.size(); ++i) { st_d[i] = 0.25f * std::sin(0.031f * (float) (i + 1)); }
            for (size_t i = 0; i < x_d.size();  ++i) { x_d[i]  = 0.30f * std::cos(0.043f * (float) (i + 1)); }
            for (size_t i = 0; i < w_d.size();  ++i) { w_d[i]  = 0.20f * std::sin(0.067f * (float) (i + 1)); }
            for (size_t i = 0; i < b_d.size();  ++i) { b_d[i]  = 0.15f * std::cos(0.089f * (float) (i + 1)); }
            for (int64_t s = 0; s < cfg.S; ++s) { id_d[(size_t) s] = (int32_t) (cfg.head + s); }

            auto eval_case = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
                ggml_context * ctx = ggml_init({ 64 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols * cfg.C, n_cells * cfg.K);
                ggml_tensor * ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, cfg.S);
                ggml_tensor * x_in  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cfg.C, cfg.T, cfg.S);
                ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.nc, cfg.C);
                ggml_tensor * bias  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, cfg.C);

                ggml_tensor * conv_s = cfg.use_gr
                    ? ggml_get_rows(ctx, state, ids)
                    : ggml_view_2d(ctx, state, n_cols * cfg.C, cfg.S, state->nb[1], (size_t) cfg.head * state->nb[1]);
                ggml_tensor * conv_3d = ggml_reshape_3d(ctx, conv_s, n_cols, cfg.C, cfg.S);
                ggml_tensor * cat     = ggml_concat(ctx, conv_3d, ggml_transpose(ctx, x_in), 0);

                ggml_tensor * store_op = nullptr;
                if (cfg.use_rb) {
                    ggml_tensor * rev = ggml_arange(ctx, 0.0f, (float) cfg.K, 1.0f);
                    rev = ggml_scale_bias(ctx, rev, -1.0f, (float) (cfg.K - 1));
                    rev = ggml_cast(ctx, rev, GGML_TYPE_I32);
                    ggml_tensor * slot_order = ggml_view_1d(ctx, rev, cfg.Kw, ggml_row_size(GGML_TYPE_I32, cfg.K - cfg.Kw));
                    ggml_tensor * windows = ggml_view_4d(ctx, cat,
                            n_cols, cfg.Kw, cfg.C, cfg.S,
                            sizeof(float), cat->nb[1], cat->nb[2],
                            (size_t) (cfg.T - (cfg.Kw - 1)) * sizeof(float));
                    ggml_tensor * slots = ggml_view_4d(ctx, state,
                            n_cols, cfg.K, cfg.C, cfg.S,
                            (size_t) n_cells * state->nb[1], (size_t) n_cols * sizeof(float), state->nb[1],
                            (size_t) cfg.head * state->nb[1]);
                    store_op = ggml_set_rows(ctx, slots, windows, slot_order);
                } else {
                    ggml_tensor * tail = ggml_view_3d(ctx, cat, n_cols, cfg.C, cfg.S, cat->nb[1], cat->nb[2],
                            (size_t) cfg.T * sizeof(float));
                    ggml_tensor * dst_st = ggml_view_2d(ctx, state, n_cols * cfg.C, cfg.S,
                            state->nb[1], (size_t) cfg.head * state->nb[1]);
                    store_op = ggml_cpy(ctx, tail, dst_st);
                }
                ggml_tensor * conv = ggml_ssm_conv(ctx, cat, w);
                ggml_tensor * add  = ggml_add(ctx, conv, bias);
                ggml_tensor * out  = ggml_silu(ctx, add);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(state, st_d.data(), 0, ggml_nbytes(state));
                ggml_backend_tensor_set(ids,   id_d.data(), 0, ggml_nbytes(ids));
                ggml_backend_tensor_set(x_in,  x_d.data(),  0, ggml_nbytes(x_in));
                ggml_backend_tensor_set(w,     w_d.data(),  0, ggml_nbytes(w));
                ggml_backend_tensor_set(bias,  b_d.data(),  0, ggml_nbytes(bias));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, store_op);
                ggml_build_forward_expand(gf, out);
                if (check_fuse) {
                    ggml_tensor * fstart = cfg.use_gr ? conv_s : cat;
                    const ggml_metal_fusion * fus = fusion_at_mode(gf, fstart, GGML_METAL_FUSION_FULL);
                    fused_ok = fus != nullptr && ggml_metal_fusion_get_id(fus) == GGML_METAL_FUSION_CONVOLVE_SILU_DEC;
                }
                ggml_backend_graph_compute(be, gf);

                std::vector<float> res_out((size_t) ggml_nelements(out));
                std::vector<float> res_st ((size_t) ggml_nelements(state));
                ggml_backend_tensor_get(out,   res_out.data(), 0, ggml_nbytes(out));
                ggml_backend_tensor_get(state, res_st.data(),  0, ggml_nbytes(state));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return std::make_pair(res_out, res_st);
            };

            bool fused_ok = false, dis_fused = true, dummy = false;
            const auto got = eval_case(gpu, true, fused_ok);
            setenv("TOSH_SSM_CONV_BIAS_SILU_DISABLE", "1", 1);
            const auto got_dis = eval_case(gpu, true, dis_fused);
            unsetenv("TOSH_SSM_CONV_BIAS_SILU_DISABLE");
            const auto ref = eval_case(cpu, false, dummy);

            const double md_out = max_abs_diff(got.first,  ref.first);
            const double md_st  = max_abs_diff(got.second, ref.second);
            const double md_dis = max_abs_diff(got.first,  got_dis.first);
            const bool ok = fused_ok && !dis_fused && md_out <= 1e-4 && md_st <= 1e-4 && md_dis <= 1e-4;
            if (!ok) {
                std::printf("C5 %-34s: fused=%d dis_rej=%d md_out=%.3e md_st=%.3e: FAIL\n",
                        cfg.name, (int) fused_ok, (int) !dis_fused, md_out, md_st);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 2. Mamba2 prefill SSM_CONV_BIAS_SILU (T=128) + disable guard
    {
        const int64_t nc = 4, C = 256, T = 128, S = 1;
        std::vector<float> sx_d((size_t) ((nc - 1 + T) * C * S));
        std::vector<float> w_d ((size_t) (nc * C));
        std::vector<float> b_d ((size_t) C);
        for (size_t i = 0; i < sx_d.size(); ++i) { sx_d[i] = 0.25f * std::sin(0.019f * (float) (i + 1)); }
        for (size_t i = 0; i < w_d.size();  ++i) { w_d[i]  = 0.20f * std::cos(0.037f * (float) (i + 1)); }
        for (size_t i = 0; i < b_d.size();  ++i) { b_d[i]  = 0.15f * std::sin(0.053f * (float) (i + 1)); }

        auto eval_case = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * sx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nc - 1 + T, C, S);
            ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
            ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
            ggml_tensor * conv = ggml_ssm_conv(ctx, sx, w);
            ggml_tensor * add  = ggml_add(ctx, conv, bias);
            ggml_tensor * out  = ggml_silu(ctx, add);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(sx,   sx_d.data(), 0, ggml_nbytes(sx));
            ggml_backend_tensor_set(w,    w_d.data(),  0, ggml_nbytes(w));
            ggml_backend_tensor_set(bias, b_d.data(),  0, ggml_nbytes(bias));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            if (check_fuse) {
                const ggml_metal_fusion * fus = fusion_at_mode(gf, conv, GGML_METAL_FUSION_FULL);
                fused_ok = fus != nullptr && ggml_metal_fusion_get_id(fus) == GGML_METAL_FUSION_SSM_CONV_BIAS_SILU;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        bool fused_ok = false, dis_fused = true, dummy = false;
        const auto got = eval_case(gpu, true, fused_ok);
        setenv("TOSH_SSM_CONV_BIAS_SILU_DISABLE", "1", 1);
        const auto got_dis = eval_case(gpu, true, dis_fused);
        unsetenv("TOSH_SSM_CONV_BIAS_SILU_DISABLE");
        const auto ref = eval_case(cpu, false, dummy);

        const double md_ref = max_abs_diff(got, ref);
        const double md_dis = max_abs_diff(got, got_dis);
        const bool ok = fused_ok && !dis_fused && md_ref <= 1e-4 && md_dis <= 1e-4;
        if (!ok) {
            std::printf("C5 SSM_CONV_BIAS_SILU T128         : fused=%d dis_rej=%d md=%.3e: FAIL\n",
                    (int) fused_ok, (int) !dis_fused, md_ref);
            failures++;
        } else {
            passed++;
        }
    }

    // 3. Mamba2 SSM_SCAN full fusion (dt_fuse + fold_dst + y+x*D+swiglu_split) on decode & SSD prefill + rollback
    {
        struct ssm_fuse_cfg {
            const char * name;
            int64_t T, K;
            double  tol;
        };
        const ssm_fuse_cfg cfgs[] = {
            { "SSM_SCAN full fuse T1 K1",    1,   1, 1e-4 },
            { "SSM_SCAN full fuse T4 K4",    4,   4, 1e-4 },
            { "SSM_SCAN full fuse T128 K1",  128, 1, 2e-3 },
            { "SSM_SCAN full fuse T132 K4",  132, 4, 2e-3 },
        };
        const int64_t d_state = 128, head_dim = 64, n_head = 8, n_group = 2, n_seqs = 1;
        const int64_t d_inner = head_dim * n_head;
        const int64_t D       = d_state * d_inner;
        const int64_t d_in    = 2 * d_inner + 2 * n_group * d_state + n_head;

        for (const auto & cfg : cfgs) {
            const int64_t mem_size = 2;
            const int64_t kv_head  = 1;
            const int64_t slots    = mem_size * cfg.K;
            std::vector<float> s_d   ((size_t) (D * slots));
            std::vector<float> zx_d  ((size_t) (d_in * cfg.T * n_seqs));
            std::vector<float> xbc_d ((size_t) ((d_inner + 2 * n_group * d_state) * cfg.T * n_seqs));
            std::vector<float> dtb_d ((size_t) n_head);
            std::vector<float> A_d   ((size_t) n_head);
            std::vector<float> D_d   ((size_t) n_head);
            const int32_t ids_d[1] = { (int32_t) kv_head };
            for (size_t i = 0; i < s_d.size();   ++i) { s_d[i]   = 0.05f * std::sin(0.011f * (float) (i + 1)); }
            for (size_t i = 0; i < zx_d.size();  ++i) { zx_d[i]  = 0.25f * std::cos(0.023f * (float) (i + 1)); }
            for (size_t i = 0; i < xbc_d.size(); ++i) { xbc_d[i] = 0.20f * std::sin(0.029f * (float) (i + 1)); }
            for (int64_t h = 0; h < n_head; ++h) {
                dtb_d[(size_t) h] = -1.5f + 0.2f * (float) h;
                A_d[(size_t) h]   = -0.5f - 0.1f * (float) h;
                D_d[(size_t) h]   =  0.7f + 0.05f * (float) h;
            }

            auto eval_case = [&](ggml_backend_t be, bool check_plan, bool & plan_ok) {
                ggml_context * ctx = ggml_init({ 96 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * s_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, slots);
                ggml_tensor * zx    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, cfg.T, n_seqs);
                ggml_tensor * xBC   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_inner + 2 * n_group * d_state, cfg.T, n_seqs);
                ggml_tensor * dt_b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
                ggml_tensor * A     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
                ggml_tensor * ssm_d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
                ggml_tensor * ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);

                ggml_tensor * z  = ggml_view_4d(ctx, zx, head_dim, n_head, cfg.T, n_seqs, head_dim * zx->nb[0], zx->nb[1], zx->nb[2], 0);
                ggml_tensor * dt = ggml_view_3d(ctx, zx, n_head, cfg.T, n_seqs, zx->nb[1], zx->nb[2],
                        (size_t) (2 * d_inner + 2 * n_group * d_state) * sizeof(float));
                ggml_tensor * x  = ggml_view_4d(ctx, xBC, head_dim, n_head, cfg.T, n_seqs, head_dim * xBC->nb[0], xBC->nb[1], xBC->nb[2], 0);
                ggml_tensor * B  = ggml_view_4d(ctx, xBC, d_state, n_group, cfg.T, n_seqs, d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2],
                        (size_t) d_inner * sizeof(float));
                ggml_tensor * C  = ggml_view_4d(ctx, xBC, d_state, n_group, cfg.T, n_seqs, d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2],
                        (size_t) (d_inner + n_group * d_state) * sizeof(float));

                dt = ggml_add(ctx, ggml_cont(ctx, dt), dt_b);
                ggml_tensor * ssm   = ggml_reshape_4d(ctx, s_all, d_state, head_dim, n_head, slots);
                ggml_tensor * y_ssm = ggml_ssm_scan(ctx, ssm, x, dt, A, B, C, ids, cfg.K);

                const int64_t n_written    = std::min<int64_t>(cfg.T, cfg.K);
                const size_t  row_size     = (size_t) D * sizeof(float);
                const size_t  state_offset = (size_t) ggml_nelements(x) * sizeof(float);
                ggml_tensor * st_cpy = ggml_cpy(ctx,
                        ggml_view_3d(ctx, y_ssm, D, n_seqs, n_written, row_size, row_size * (size_t) n_seqs, state_offset),
                        ggml_view_3d(ctx, s_all, D, n_seqs, n_written, s_all->nb[1], (size_t) mem_size * row_size, (size_t) kv_head * row_size));

                ggml_tensor * y = ggml_view_4d(ctx, y_ssm, head_dim, n_head, cfg.T, n_seqs, x->nb[1],
                        (size_t) n_head * x->nb[1], (size_t) (cfg.T * n_head) * x->nb[1], 0);
                y = ggml_add(ctx, y, ggml_mul(ctx, x, ssm_d));
                ggml_tensor * out = ggml_swiglu_split(ctx, ggml_cont(ctx, z), y);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(s_all, s_d.data(),   0, ggml_nbytes(s_all));
                ggml_backend_tensor_set(zx,    zx_d.data(),  0, ggml_nbytes(zx));
                ggml_backend_tensor_set(xBC,   xbc_d.data(), 0, ggml_nbytes(xBC));
                ggml_backend_tensor_set(dt_b,  dtb_d.data(), 0, ggml_nbytes(dt_b));
                ggml_backend_tensor_set(A,     A_d.data(),   0, ggml_nbytes(A));
                ggml_backend_tensor_set(ssm_d, D_d.data(),   0, ggml_nbytes(ssm_d));
                ggml_backend_tensor_set(ids,   ids_d,        0, ggml_nbytes(ids));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, st_cpy);
                ggml_build_forward_expand(gf, out);
                if (check_plan) {
                    const ggml_metal_ssm_scan_plan plan = ggml_metal_ssm_scan_analyze(gf, node_index(gf, y_ssm), true);
                    plan_ok = plan.use_dt_fuse && plan.fold_dst != nullptr && plan.use_post_fuse;
                }
                ggml_backend_graph_compute(be, gf);

                std::vector<float> res_out((size_t) ggml_nelements(out));
                std::vector<float> res_st ((size_t) ggml_nelements(s_all));
                ggml_backend_tensor_get(out,   res_out.data(), 0, ggml_nbytes(out));
                ggml_backend_tensor_get(s_all, res_st.data(),  0, ggml_nbytes(s_all));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return std::make_pair(res_out, res_st);
            };

            bool plan_on = false, plan_off = true, dummy = false;
            const auto got = eval_case(gpu, true, plan_on);
            setenv("TOSH_SSM_FUSION_DISABLE", "1", 1);
            const auto got_off = eval_case(gpu, true, plan_off);
            unsetenv("TOSH_SSM_FUSION_DISABLE");
            const auto ref = eval_case(cpu, false, dummy);

            const double md_out = max_abs_diff(got.first,  ref.first);
            const double md_st  = max_abs_diff(got.second, ref.second);
            const double md_off = max_abs_diff(got.first,  got_off.first);
            const bool ok = plan_on && !plan_off && md_out <= cfg.tol && md_st <= cfg.tol && md_off <= cfg.tol;
            if (!ok) {
                std::printf("C5 %-34s: on=%d off_rej=%d md_out=%.3e md_st=%.3e md_off=%.3e: FAIL\n",
                        cfg.name, (int) plan_on, (int) !plan_off, md_out, md_st, md_off);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 4. GLM-5.3 KDA raw gate fusion (mode 1 lower_bound & mode 0 softplus, decode T=1, rs_replay+store_pend T=4, T=20 guard)
    {
        struct kda_cfg {
            const char * name;
            int64_t T;
            int     mode; // 0: softplus, 1: lower_bound
            bool    replay;
            bool    expect_raw;
        };
        const kda_cfg cfgs[] = {
            { "KDA raw mode1 decode T1",       1,  1, false, true  },
            { "KDA raw mode1 replay+pend T4",  4,  1, true,  true  },
            { "KDA raw mode0 decode T1",       1,  0, false, true  },
            { "KDA raw mode1 T20 (>16) guard", 20, 1, false, false },
        };
        const int64_t S = 128, H = 4, B = 1, n_pend = 4, n_cells = 2;
        const int64_t n_embd_s = S * S * H;
        const float   raw_lb   = -5.0f;

        for (const auto & cfg : cfgs) {
            std::vector<float> q_d    ((size_t) (S * H * cfg.T * B));
            std::vector<float> k_d    ((size_t) (S * H * cfg.T * B));
            std::vector<float> v_d    ((size_t) (S * H * cfg.T * B));
            std::vector<float> alpha_d((size_t) (S * H * cfg.T * B));
            std::vector<float> dt_d   ((size_t) (S * H));
            std::vector<float> a_d    ((size_t) H);
            std::vector<float> beta_d ((size_t) (H * cfg.T * B));
            std::vector<float> st_d   ((size_t) (n_embd_s * n_cells));
            std::vector<float> spk_d  ((size_t) (S * H * n_pend * n_cells));
            std::vector<float> spv_d  ((size_t) (S * H * n_pend * n_cells));
            std::vector<float> spgb_d ((size_t) (S * H * 2 * n_pend * n_cells));
            const int32_t s_idx_d[1] = { 1 };
            const int32_t rep_n_d[1] = { 2 };
            for (size_t i = 0; i < q_d.size();     ++i) { q_d[i]     = 0.20f * std::sin(0.017f * (float) (i + 1)); }
            for (size_t i = 0; i < k_d.size();     ++i) { k_d[i]     = 0.20f * std::cos(0.021f * (float) (i + 1)); }
            for (size_t i = 0; i < v_d.size();     ++i) { v_d[i]     = 0.25f * std::sin(0.029f * (float) (i + 1)); }
            for (size_t i = 0; i < alpha_d.size(); ++i) { alpha_d[i] = 0.40f * std::cos(0.037f * (float) (i + 1)); }
            for (size_t i = 0; i < dt_d.size();    ++i) { dt_d[i]    = -0.5f + 0.01f * (float) (i % 64); }
            for (int64_t h = 0; h < H; ++h)             { a_d[(size_t) h] = -0.6f - 0.1f * (float) h; }
            for (size_t i = 0; i < beta_d.size();  ++i) { beta_d[i]  = 0.30f * std::sin(0.047f * (float) (i + 1)); }
            for (size_t i = 0; i < st_d.size();    ++i) { st_d[i]    = 0.04f * std::cos(0.013f * (float) (i + 1)); }
            for (size_t i = 0; i < spk_d.size();   ++i) { spk_d[i]   = 0.08f * std::sin(0.031f * (float) (i + 1)); }
            for (size_t i = 0; i < spv_d.size();   ++i) { spv_d[i]   = 0.10f * std::cos(0.033f * (float) (i + 1)); }
            for (size_t i = 0; i < spgb_d.size();  ++i) { spgb_d[i]  = -0.4f - 0.05f * std::fabs(std::sin(0.019f * (float) (i + 1))); }
            // populate beta half of pending spgb with positive values in (0, 1)
            for (int64_t c = 0; c < n_cells; ++c) {
                for (int64_t t = 0; t < n_pend; ++t) {
                    for (int64_t h = 0; h < H; ++h) {
                        const size_t off = (size_t) (((c * 2 * n_pend + (n_pend + t)) * H + h) * S);
                        spgb_d[off] = 0.25f + 0.1f * (float) ((t + h) % 4);
                    }
                }
            }

            struct kda_res {
                std::vector<float> out, st, spk, spv, spgb;
                bool use_raw = false, has_sp = false;
                int  raw_mode = -1;
            };

            auto eval_case = [&](ggml_backend_t be, bool check_plan) {
                ggml_context * ctx = ggml_init({ 128 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * s_cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_s, n_cells);
                ggml_tensor * spk_buf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * H * n_pend, n_cells);
                ggml_tensor * spv_buf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * H * n_pend, n_cells);
                ggml_tensor * spgb_buf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * H * 2 * n_pend, n_cells);
                ggml_tensor * s_idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
                ggml_tensor * rep_n   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);

                ggml_tensor * q_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, cfg.T, B);
                ggml_tensor * k_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, cfg.T, B);
                ggml_tensor * v_in  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, cfg.T, B);
                ggml_tensor * alpha = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * H, cfg.T * B);
                ggml_tensor * dt    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S * H);
                ggml_tensor * a     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
                ggml_tensor * b_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, cfg.T * B);

                const float fn = (float) S;
                ggml_tensor * q_n = ggml_scale(ctx, ggml_rms_norm(ctx, q_raw, 1e-6f / fn), 1.0f / std::sqrt(fn));
                ggml_tensor * k_n = ggml_scale(ctx, ggml_rms_norm(ctx, k_raw, 1e-6f / fn), 1.0f / std::sqrt(fn));

                ggml_tensor * g1 = ggml_add(ctx, alpha, dt);
                ggml_tensor * A3 = ggml_reshape_3d(ctx, a, 1, H, 1);
                if (cfg.mode == 1) {
                    g1 = ggml_reshape_3d(ctx, g1, S, H, cfg.T * B);
                    g1 = ggml_mul(ctx, g1, A3);
                    g1 = ggml_sigmoid(ctx, ggml_scale(ctx, g1, -1.0f));
                    g1 = ggml_scale(ctx, g1, raw_lb);
                } else {
                    g1 = ggml_softplus(ctx, g1);
                    g1 = ggml_reshape_3d(ctx, g1, S, H, cfg.T * B);
                    g1 = ggml_mul(ctx, g1, A3);
                }
                g1 = ggml_reshape_4d(ctx, g1, S, H, cfg.T, B);
                ggml_tensor * beta = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, b_raw, 1, H, cfg.T, B));

                ggml_tensor * st  = ggml_reshape_4d(ctx, ggml_get_rows(ctx, s_cache, s_idx), S, S, H, B);
                ggml_tensor * pk  = cfg.replay ? ggml_reshape_4d(ctx, ggml_get_rows(ctx, spk_buf,  s_idx), S, H, n_pend,     B) : nullptr;
                ggml_tensor * pv  = cfg.replay ? ggml_reshape_4d(ctx, ggml_get_rows(ctx, spv_buf,  s_idx), S, H, n_pend,     B) : nullptr;
                ggml_tensor * pgb = cfg.replay ? ggml_reshape_4d(ctx, ggml_get_rows(ctx, spgb_buf, s_idx), S, H, 2 * n_pend, B) : nullptr;

                ggml_tensor * res = ggml_gated_delta_net_ext(ctx, q_n, k_n, v_in, g1, beta, st,
                        pk, pv, pgb, cfg.replay ? rep_n : nullptr, cfg.replay);
                ggml_tensor * out = ggml_view_4d(ctx, res, S, H, cfg.T, B,
                        (size_t) S * sizeof(float), (size_t) (S * H) * sizeof(float), (size_t) (S * H * cfg.T) * sizeof(float), 0);
                ggml_tensor * new_st = ggml_view_2d(ctx, res, n_embd_s, B, (size_t) n_embd_s * sizeof(float),
                        (size_t) (S * H * cfg.T * B) * sizeof(float));
                ggml_tensor * st_dst = ggml_view_2d(ctx, s_cache, n_embd_s, B, s_cache->nb[1], (size_t) s_idx_d[0] * s_cache->nb[1]);
                ggml_tensor * cpy_st = ggml_cpy(ctx, new_st, st_dst);

                ggml_tensor * ck = nullptr, * cv = nullptr, * cg = nullptr, * cb = nullptr;
                if (cfg.replay) {
                    const int64_t n_st = std::min<int64_t>(cfg.T, n_pend);
                    ggml_tensor * ck4  = ggml_reshape_4d(ctx, spk_buf,  S, H, n_pend,     n_cells);
                    ggml_tensor * cv4  = ggml_reshape_4d(ctx, spv_buf,  S, H, n_pend,     n_cells);
                    ggml_tensor * cgb4 = ggml_reshape_4d(ctx, spgb_buf, S, H, 2 * n_pend, n_cells);
                    auto mk_st = [&](ggml_tensor * src, ggml_tensor * c4, int64_t t0) {
                        ggml_tensor * xs = ggml_view_4d(ctx, src, src->ne[0], src->ne[1], n_st, B, src->nb[1], src->nb[2], src->nb[3], 0);
                        ggml_tensor * ds = ggml_view_4d(ctx, c4,  src->ne[0], src->ne[1], n_st, B, c4->nb[1], c4->nb[2], c4->nb[3],
                                (size_t) s_idx_d[0] * c4->nb[3] + (size_t) t0 * c4->nb[2]);
                        return ggml_cpy(ctx, xs, ds);
                    };
                    ck = mk_st(k_n,  ck4,  0);
                    cv = mk_st(v_in, cv4,  0);
                    cg = mk_st(g1,   cgb4, 0);
                    cb = mk_st(beta, cgb4, n_pend);
                }

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(s_cache,  st_d.data(),    0, ggml_nbytes(s_cache));
                ggml_backend_tensor_set(spk_buf,  spk_d.data(),   0, ggml_nbytes(spk_buf));
                ggml_backend_tensor_set(spv_buf,  spv_d.data(),   0, ggml_nbytes(spv_buf));
                ggml_backend_tensor_set(spgb_buf, spgb_d.data(),  0, ggml_nbytes(spgb_buf));
                ggml_backend_tensor_set(s_idx,    s_idx_d,        0, ggml_nbytes(s_idx));
                ggml_backend_tensor_set(rep_n,    rep_n_d,        0, ggml_nbytes(rep_n));
                ggml_backend_tensor_set(q_raw,    q_d.data(),     0, ggml_nbytes(q_raw));
                ggml_backend_tensor_set(k_raw,    k_d.data(),     0, ggml_nbytes(k_raw));
                ggml_backend_tensor_set(v_in,     v_d.data(),     0, ggml_nbytes(v_in));
                ggml_backend_tensor_set(alpha,    alpha_d.data(), 0, ggml_nbytes(alpha));
                ggml_backend_tensor_set(dt,       dt_d.data(),    0, ggml_nbytes(dt));
                ggml_backend_tensor_set(a,        a_d.data(),     0, ggml_nbytes(a));
                ggml_backend_tensor_set(b_raw,    beta_d.data(),  0, ggml_nbytes(b_raw));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, res);
                ggml_build_forward_expand(gf, cpy_st);
                if (cfg.replay) {
                    ggml_build_forward_expand(gf, ck);
                    ggml_build_forward_expand(gf, cv);
                    ggml_build_forward_expand(gf, cg);
                    ggml_build_forward_expand(gf, cb);
                }

                kda_res r;
                if (check_plan) {
                    const ggml_metal_gdn_plan plan = ggml_metal_gdn_analyze(gf, node_index(gf, res), true);
                    r.use_raw  = plan.use_raw_fuse;
                    r.has_sp   = plan.has_store_pend;
                    r.raw_mode = plan.raw_mode;
                }
                ggml_backend_graph_compute(be, gf);

                r.out.resize((size_t) ggml_nelements(out));
                r.st.resize ((size_t) ggml_nelements(s_cache));
                ggml_backend_tensor_get(out,     r.out.data(), 0, ggml_nbytes(out));
                ggml_backend_tensor_get(s_cache, r.st.data(),  0, ggml_nbytes(s_cache));
                if (cfg.replay) {
                    r.spk.resize ((size_t) ggml_nelements(spk_buf));
                    r.spv.resize ((size_t) ggml_nelements(spv_buf));
                    r.spgb.resize((size_t) ggml_nelements(spgb_buf));
                    ggml_backend_tensor_get(spk_buf,  r.spk.data(),  0, ggml_nbytes(spk_buf));
                    ggml_backend_tensor_get(spv_buf,  r.spv.data(),  0, ggml_nbytes(spv_buf));
                    ggml_backend_tensor_get(spgb_buf, r.spgb.data(), 0, ggml_nbytes(spgb_buf));
                }

                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return r;
            };

            const kda_res got = eval_case(gpu, true);
            setenv("TOSH_KDA_RAW_GATE_DISABLE", "1", 1);
            const kda_res got_off = eval_case(gpu, true);
            unsetenv("TOSH_KDA_RAW_GATE_DISABLE");
            const kda_res ref = eval_case(cpu, false);

            const double md_out  = max_abs_diff(got.out, ref.out);
            const double md_st   = max_abs_diff(got.st,  ref.st);
            const double md_spk  = cfg.replay ? max_abs_diff(got.spk,  ref.spk)  : 0.0;
            const double md_spv  = cfg.replay ? max_abs_diff(got.spv,  ref.spv)  : 0.0;
            const double md_spgb = cfg.replay ? max_abs_diff(got.spgb, ref.spgb) : 0.0;
            const double md_off  = max_abs_diff(got.out, got_off.out);
            const bool plan_ok = (got.use_raw == cfg.expect_raw) &&
                                 (!cfg.expect_raw || got.raw_mode == cfg.mode) &&
                                 (!cfg.replay || got.has_sp) &&
                                 !got_off.use_raw;
            const bool ok = plan_ok && md_out <= 1e-4 && md_st <= 1e-4 &&
                            md_spk <= 1e-4 && md_spv <= 1e-4 && md_spgb <= 1e-4 && md_off <= 1e-4;
            if (!ok) {
                std::printf("C5 %-34s: raw=%d mode=%d sp=%d off=%d md=%.3e/%.3e/%.3e: FAIL\n",
                        cfg.name, (int) got.use_raw, got.raw_mode, (int) got.has_sp, (int) got_off.use_raw,
                        md_out, md_st, md_spgb);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 5. Qwen3.8 NORM_MUL_GATED 3-op RMS_NORM + MUL + GLU(SWIGLU) (contiguous & strided view_3d z) + disable guard
    {
        for (bool strided_z : { false, true }) {
            const int64_t D = 128, H = 8, T = 4;
            const int64_t Z_stride = strided_z ? (2 * D) : D;
            std::vector<float> x_d((size_t) (D * H * T));
            std::vector<float> w_d((size_t) D);
            std::vector<float> z_d((size_t) (Z_stride * H * T));
            for (size_t i = 0; i < x_d.size(); ++i) { x_d[i] = 0.40f * std::sin(0.023f * (float) (i + 1)); }
            for (size_t i = 0; i < w_d.size(); ++i) { w_d[i] = 0.80f + 0.20f * std::cos(0.041f * (float) (i + 1)); }
            for (size_t i = 0; i < z_d.size(); ++i) { z_d[i] = 0.35f * std::cos(0.031f * (float) (i + 1)); }

            auto eval_case = [&](ggml_backend_t be, bool check_fuse, bool & fused_ok) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
                ggml_tensor * w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                ggml_tensor * zraw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, Z_stride, H, T);
                ggml_tensor * z    = strided_z
                    ? ggml_view_3d(ctx, zraw, D, H, T, zraw->nb[1], zraw->nb[2], (size_t) D * sizeof(float))
                    : zraw;
                ggml_tensor * nrm  = ggml_rms_norm(ctx, x, 1e-6f);
                ggml_tensor * mul  = ggml_mul(ctx, nrm, w);
                ggml_tensor * out  = ggml_swiglu_split(ctx, z, mul);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(x,    x_d.data(), 0, ggml_nbytes(x));
                ggml_backend_tensor_set(w,    w_d.data(), 0, ggml_nbytes(w));
                ggml_backend_tensor_set(zraw, z_d.data(), 0, ggml_nbytes(zraw));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                if (check_fuse) {
                    const ggml_metal_fusion * fus = fusion_at_mode(gf, nrm, GGML_METAL_FUSION_FULL);
                    fused_ok = fus != nullptr && ggml_metal_fusion_get_id(fus) == GGML_METAL_FUSION_NORM_MUL_GATED;
                }
                ggml_backend_graph_compute(be, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };

            bool fused_ok = false, dis_fused = true, dummy = false;
            const auto got = eval_case(gpu, true, fused_ok);
            setenv("TOSH_NORM_MUL_SWIGLU_DISABLE", "1", 1);
            const auto got_dis = eval_case(gpu, true, dis_fused);
            unsetenv("TOSH_NORM_MUL_SWIGLU_DISABLE");
            const auto ref = eval_case(cpu, false, dummy);

            const double md_ref = max_abs_diff(got, ref);
            const double md_dis = max_abs_diff(got, got_dis);
            const bool ok = fused_ok && !dis_fused && md_ref <= 1e-4 && md_dis <= 1e-4;
            if (!ok) {
                std::printf("C5 NORM_MUL_SWIGLU strided=%d      : fused=%d dis_rej=%d md=%.3e: FAIL\n",
                        (int) strided_z, (int) fused_ok, (int) !dis_fused, md_ref);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 6. GDN 3-kernel chunk-64 BV=8 + split_h (H=4, Hq=2, S=128, T=512) Metal vs CPU
    {
        const int64_t S = 128, Hq = 2, Hv = 4, T = 512, B = 1;
        std::vector<float> q_d((size_t) (S * Hq * T * B));
        std::vector<float> k_d((size_t) (S * Hq * T * B));
        std::vector<float> v_d((size_t) (S * Hv * T * B));
        std::vector<float> g_d((size_t) (Hv * T * B));
        std::vector<float> b_d((size_t) (Hv * T * B));
        std::vector<float> s_d((size_t) (S * S * Hv * B));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t h = 0; h < Hq; ++h) {
                float nq = 0.0f, nk = 0.0f;
                const size_t base = (size_t) ((t * Hq + h) * S);
                for (int64_t d = 0; d < S; ++d) {
                    const float qv = std::sin(0.017f * (float) (base + d + 1));
                    const float kv = std::cos(0.023f * (float) (base + d + 1));
                    q_d[base + d] = qv;
                    k_d[base + d] = kv;
                    nq += qv * qv;
                    nk += kv * kv;
                }
                const float iq = 1.0f / std::sqrt(nq + 1e-6f);
                const float ik = 1.0f / std::sqrt(nk + 1e-6f);
                for (int64_t d = 0; d < S; ++d) {
                    q_d[base + d] *= iq;
                    k_d[base + d] *= ik;
                }
            }
        }
        for (size_t i = 0; i < v_d.size(); ++i) { v_d[i] = 0.25f * std::sin(0.031f * (float) (i + 1)); }
        for (size_t i = 0; i < g_d.size(); ++i) { g_d[i] = -0.05f - 0.10f * std::fabs(std::cos(0.019f * (float) (i + 1))); }
        for (size_t i = 0; i < b_d.size(); ++i) { b_d[i] =  0.10f + 0.30f * std::fabs(std::sin(0.029f * (float) (i + 1))); }
        for (size_t i = 0; i < s_d.size(); ++i) { s_d[i] =  0.02f * std::sin(0.013f * (float) (i + 1)); }

        auto eval_case = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hq, T, B);
            ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hq, T, B);
            ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, Hv, T, B);
            ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, T, B);
            ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, Hv, T, B);
            ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, Hv, B);
            ggml_tensor * r = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(q, q_d.data(), 0, ggml_nbytes(q));
            ggml_backend_tensor_set(k, k_d.data(), 0, ggml_nbytes(k));
            ggml_backend_tensor_set(v, v_d.data(), 0, ggml_nbytes(v));
            ggml_backend_tensor_set(g, g_d.data(), 0, ggml_nbytes(g));
            ggml_backend_tensor_set(b, b_d.data(), 0, ggml_nbytes(b));
            ggml_backend_tensor_set(s, s_d.data(), 0, ggml_nbytes(s));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, r);
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(r));
            ggml_backend_tensor_get(r, res.data(), 0, ggml_nbytes(r));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        const auto got = eval_case(gpu);
        const auto ref = eval_case(cpu);
        const double md = max_abs_diff(got, ref);
        if (!std::isfinite(md) || md > 2e-3) {
            std::printf("C5 GDN chunk-64 BV=8 H4 T512       : md=%.3e: FAIL\n", md);
            failures++;
        } else {
            passed++;
        }
    }

    std::printf("C5_SSM_KDA_GDN cases               : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return failures;
}

static int run_c5_adversarial_cases() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev_gpu || !dev_cpu) {
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(dev_cpu, nullptr);
    if (!gpu || !cpu) {
        if (gpu) ggml_backend_free(gpu);
        if (cpu) ggml_backend_free(cpu);
        return 1;
    }

    int failures = 0;
    int passed   = 0;

    auto max_abs_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
        double md = 0.0;
        if (a.size() != b.size()) {
            return std::numeric_limits<double>::infinity();
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                return std::numeric_limits<double>::infinity();
            }
            md = std::max(md, (double) std::fabs(a[i] - b[i]));
        }
        return md;
    };

    // A1. SSM_SCAN post-op distance > 32 from scan via intermediate view nodes (skip vs analyze window mismatch)
    {
        const int64_t d_state = 128, head_dim = 64, n_head = 4, n_group = 2, n_seqs = 1, T = 4, K = 1;
        const int64_t d_inner = head_dim * n_head;
        const int64_t D       = d_state * d_inner;
        const int64_t d_in    = 2 * d_inner + 2 * n_group * d_state + n_head;

        std::vector<float> s_d((size_t) D), zx_d((size_t) (d_in * T)), xbc_d((size_t) ((d_inner + 2 * n_group * d_state) * T));
        std::vector<float> dtb_d((size_t) n_head), A_d((size_t) n_head), D_d((size_t) n_head);
        const int32_t ids_d[1] = { 0 };
        for (size_t i = 0; i < s_d.size();   ++i) { s_d[i]   = 0.05f * std::sin(0.011f * (float) (i + 1)); }
        for (size_t i = 0; i < zx_d.size();  ++i) { zx_d[i]  = 0.25f * std::cos(0.023f * (float) (i + 1)); }
        for (size_t i = 0; i < xbc_d.size(); ++i) { xbc_d[i] = 0.20f * std::sin(0.029f * (float) (i + 1)); }
        for (int64_t h = 0; h < n_head; ++h) {
            dtb_d[(size_t) h] = -1.2f + 0.2f * (float) h;
            A_d[(size_t) h]   = -0.5f - 0.1f * (float) h;
            D_d[(size_t) h]   =  0.7f + 0.05f * (float) h;
        }

        auto eval_case = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 192 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * s_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
            ggml_tensor * zx    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, T, n_seqs);
            ggml_tensor * xBC   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_inner + 2 * n_group * d_state, T, n_seqs);
            ggml_tensor * dt_b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
            ggml_tensor * A     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
            ggml_tensor * ssm_d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
            ggml_tensor * ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);

            ggml_tensor * z  = ggml_view_4d(ctx, zx, head_dim, n_head, T, n_seqs, head_dim * zx->nb[0], zx->nb[1], zx->nb[2], 0);
            ggml_tensor * dt = ggml_view_3d(ctx, zx, n_head, T, n_seqs, zx->nb[1], zx->nb[2],
                    (size_t) (2 * d_inner + 2 * n_group * d_state) * sizeof(float));
            ggml_tensor * x  = ggml_view_4d(ctx, xBC, head_dim, n_head, T, n_seqs, head_dim * xBC->nb[0], xBC->nb[1], xBC->nb[2], 0);
            ggml_tensor * B  = ggml_view_4d(ctx, xBC, d_state, n_group, T, n_seqs, d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2],
                    (size_t) d_inner * sizeof(float));
            ggml_tensor * C  = ggml_view_4d(ctx, xBC, d_state, n_group, T, n_seqs, d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2],
                    (size_t) (d_inner + n_group * d_state) * sizeof(float));

            dt = ggml_add(ctx, ggml_cont(ctx, dt), dt_b);
            ggml_tensor * ssm   = ggml_reshape_4d(ctx, s_all, d_state, head_dim, n_head, 1);
            ggml_tensor * y_ssm = ggml_ssm_scan(ctx, ssm, x, dt, A, B, C, ids, K);

            // insert 20 empty reshape/view nodes between scan and fold_cpy, and 18 more before post_glu
            // so fold_cpy is within +32 of scan and post_glu is within +32 of fold_cpy, yet post_glu - scan > 32
            std::vector<ggml_tensor *> pad1, pad2;
            for (int k = 0; k < 20; ++k) { pad1.push_back(ggml_reshape_1d(ctx, A, n_head)); }
            for (int k = 0; k < 18; ++k) { pad2.push_back(ggml_reshape_1d(ctx, ssm_d, n_head)); }

            const size_t row_size     = (size_t) D * sizeof(float);
            const size_t state_offset = (size_t) ggml_nelements(x) * sizeof(float);
            ggml_tensor * st_cpy = ggml_cpy(ctx,
                    ggml_view_3d(ctx, y_ssm, D, n_seqs, 1, row_size, row_size, state_offset),
                    ggml_view_3d(ctx, s_all, D, n_seqs, 1, s_all->nb[1], row_size, 0));

            ggml_tensor * y = ggml_view_4d(ctx, y_ssm, head_dim, n_head, T, n_seqs, x->nb[1],
                    (size_t) n_head * x->nb[1], (size_t) (T * n_head) * x->nb[1], 0);
            ggml_tensor * mul_xd = ggml_mul(ctx, x, ssm_d);
            ggml_tensor * add_yd = ggml_add(ctx, y, mul_xd);
            ggml_tensor * z_cont = ggml_cont(ctx, z);
            ggml_tensor * out    = ggml_swiglu_split(ctx, z_cont, add_yd);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(s_all, s_d.data(),   0, ggml_nbytes(s_all));
            ggml_backend_tensor_set(zx,    zx_d.data(),  0, ggml_nbytes(zx));
            ggml_backend_tensor_set(xBC,   xbc_d.data(), 0, ggml_nbytes(xBC));
            ggml_backend_tensor_set(dt_b,  dtb_d.data(), 0, ggml_nbytes(dt_b));
            ggml_backend_tensor_set(A,     A_d.data(),   0, ggml_nbytes(A));
            ggml_backend_tensor_set(ssm_d, D_d.data(),   0, ggml_nbytes(ssm_d));
            ggml_backend_tensor_set(ids,   ids_d,        0, ggml_nbytes(ids));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, y_ssm);
            for (auto * t : pad1) { ggml_build_forward_expand(gf, t); }
            ggml_build_forward_expand(gf, st_cpy);
            for (auto * t : pad2) { ggml_build_forward_expand(gf, t); }
            ggml_build_forward_expand(gf, out);

            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        const auto got = eval_case(gpu);
        const auto ref = eval_case(cpu);
        const double md = max_abs_diff(got, ref);
        if (!std::isfinite(md) || md > 1e-4) {
            std::printf("C5 ADV A1 SSM_SCAN post dist>32    : md=%.3e: FAIL\n", md);
            failures++;
        } else {
            std::printf("C5 ADV A1 SSM_SCAN post dist>32    : md=%.3e: OK\n", md);
            passed++;
        }
        std::fflush(stdout);
    }

    // A2. Two SSM_SCANs where dt_add (in-place on dt_raw) sits before scan1 and feeds scan2 (skip break bug)
    {
        const int64_t d_state = 128, head_dim = 64, n_head = 4, n_group = 2, n_seqs = 1, T = 2, K = 1;
        const int64_t d_inner = head_dim * n_head;
        const int64_t D       = d_state * d_inner;

        std::vector<float> s_d((size_t) D), x_d((size_t) (d_inner * T)), dt1_d((size_t) (n_head * T)), dt2_d((size_t) (n_head * T));
        std::vector<float> dtb_d((size_t) n_head), A_d((size_t) n_head), B_d((size_t) (d_state * n_group * T)), C_d((size_t) (d_state * n_group * T));
        const int32_t ids_d[1] = { 0 };
        for (size_t i = 0; i < s_d.size();   ++i) { s_d[i]   = 0.05f * std::sin(0.011f * (float) (i + 1)); }
        for (size_t i = 0; i < x_d.size();   ++i) { x_d[i]   = 0.20f * std::sin(0.017f * (float) (i + 1)); }
        for (size_t i = 0; i < dt1_d.size(); ++i) { dt1_d[i] = 0.30f * std::cos(0.023f * (float) (i + 1)); }
        for (size_t i = 0; i < dt2_d.size(); ++i) { dt2_d[i] = 0.40f * std::sin(0.031f * (float) (i + 1)); }
        for (size_t i = 0; i < B_d.size();   ++i) { B_d[i]   = 0.15f * std::cos(0.019f * (float) (i + 1)); }
        for (size_t i = 0; i < C_d.size();   ++i) { C_d[i]   = 0.15f * std::sin(0.029f * (float) (i + 1)); }
        for (int64_t h = 0; h < n_head; ++h) {
            dtb_d[(size_t) h] = -1.5f + 0.3f * (float) h;
            A_d[(size_t) h]   = -0.5f - 0.1f * (float) h;
        }

        auto eval_case = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 64 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * s1   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, 1);
            ggml_tensor * s2   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, head_dim, n_head, 1);
            ggml_tensor * x    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, T, n_seqs);
            ggml_tensor * dt1  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, T, n_seqs);
            ggml_tensor * dt2  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, T, n_seqs);
            ggml_tensor * dt_b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
            ggml_tensor * A    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
            ggml_tensor * B    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, T, n_seqs);
            ggml_tensor * C    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, T, n_seqs);
            ggml_tensor * ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);

            ggml_tensor * dt2_add = ggml_add_inplace(ctx, dt2, dt_b);
            ggml_tensor * y1      = ggml_ssm_scan(ctx, s1, x, dt1,     A, B, C, ids, K);
            ggml_tensor * y2      = ggml_ssm_scan(ctx, s2, x, dt2_add, A, B, C, ids, K);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(s1,   s_d.data(),   0, ggml_nbytes(s1));
            ggml_backend_tensor_set(s2,   s_d.data(),   0, ggml_nbytes(s2));
            ggml_backend_tensor_set(x,    x_d.data(),   0, ggml_nbytes(x));
            ggml_backend_tensor_set(dt1,  dt1_d.data(), 0, ggml_nbytes(dt1));
            ggml_backend_tensor_set(dt2,  dt2_d.data(), 0, ggml_nbytes(dt2));
            ggml_backend_tensor_set(dt_b, dtb_d.data(), 0, ggml_nbytes(dt_b));
            ggml_backend_tensor_set(A,    A_d.data(),   0, ggml_nbytes(A));
            ggml_backend_tensor_set(B,    B_d.data(),   0, ggml_nbytes(B));
            ggml_backend_tensor_set(C,    C_d.data(),   0, ggml_nbytes(C));
            ggml_backend_tensor_set(ids,  ids_d,        0, ggml_nbytes(ids));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            // order: dt2_add -> y1 -> y2 (dt2_add sits before y1, feeds y2)
            ggml_build_forward_expand(gf, dt2_add);
            ggml_build_forward_expand(gf, y1);
            ggml_build_forward_expand(gf, y2);
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(y2));
            ggml_backend_tensor_get(y2, res.data(), 0, ggml_nbytes(y2));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        const auto got = eval_case(gpu);
        const auto ref = eval_case(cpu);
        const double md = max_abs_diff(got, ref);
        if (!std::isfinite(md) || md > 1e-4) {
            std::printf("C5 ADV A2 2xSSM_SCAN dt_add break  : md=%.3e: FAIL\n", md);
            failures++;
        } else {
            std::printf("C5 ADV A2 2xSSM_SCAN dt_add break  : md=%.3e: OK\n", md);
            passed++;
        }
        std::fflush(stdout);
    }

    // A3. KDA raw_fuse wrong broadcast shape for a: [H, 1, 1, 1] on [S_v, H, T, B] (must NOT fuse!)
    {
        const int64_t S = 128, H = 4, T = 1, B = 1;
        std::vector<float> q_d((size_t) (S * H)), k_d((size_t) (S * H)), v_d((size_t) (S * H));
        std::vector<float> alpha_d((size_t) (S * H)), dt_d((size_t) (S * H)), a_d((size_t) H), beta_d((size_t) H);
        std::vector<float> st_d((size_t) (S * S * H));
        for (size_t i = 0; i < q_d.size();  ++i) { q_d[i] = 0.2f * std::sin(0.017f * (float) (i + 1)); }
        for (size_t i = 0; i < k_d.size();  ++i) { k_d[i] = 0.2f * std::cos(0.021f * (float) (i + 1)); }
        for (size_t i = 0; i < v_d.size();  ++i) { v_d[i] = 0.25f * std::sin(0.029f * (float) (i + 1)); }
        for (size_t i = 0; i < alpha_d.size(); ++i) { alpha_d[i] = 0.6f * std::cos(0.037f * (float) (i + 1)); }
        for (size_t i = 0; i < dt_d.size(); ++i) { dt_d[i] = -0.3f; }
        for (int64_t h = 0; h < H; ++h) { a_d[(size_t) h] = -0.2f - 1.5f * (float) h; beta_d[(size_t) h] = 0.4f; }
        for (size_t i = 0; i < st_d.size(); ++i) { st_d[i] = 0.1f * std::cos(0.013f * (float) (i + 1)); }

        auto eval_case = [&](ggml_backend_t be, bool & use_raw) {
            ggml_context * ctx = ggml_init({ 64 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * alpha = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * H, T * B);
            ggml_tensor * dt    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S * H);
            ggml_tensor * a1d   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H); // broadcasts along dim0 (S_v), NOT head!
            ggml_tensor * b_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T * B);
            ggml_tensor * st    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, B);

            ggml_tensor * g1 = ggml_softplus(ctx, ggml_add(ctx, alpha, dt));
            g1 = ggml_reshape_3d(ctx, g1, S, H, T * B);
            g1 = ggml_mul(ctx, g1, a1d);
            g1 = ggml_reshape_4d(ctx, g1, S, H, T, B);
            ggml_tensor * beta = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, b_raw, 1, H, T, B));
            ggml_tensor * res  = ggml_gated_delta_net_ext(ctx, q, k, v, g1, beta, st, nullptr, nullptr, nullptr, nullptr, false);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(q,     q_d.data(),     0, ggml_nbytes(q));
            ggml_backend_tensor_set(k,     k_d.data(),     0, ggml_nbytes(k));
            ggml_backend_tensor_set(v,     v_d.data(),     0, ggml_nbytes(v));
            ggml_backend_tensor_set(alpha, alpha_d.data(), 0, ggml_nbytes(alpha));
            ggml_backend_tensor_set(dt,    dt_d.data(),    0, ggml_nbytes(dt));
            ggml_backend_tensor_set(a1d,   a_d.data(),     0, ggml_nbytes(a1d));
            ggml_backend_tensor_set(b_raw, beta_d.data(),  0, ggml_nbytes(b_raw));
            ggml_backend_tensor_set(st,    st_d.data(),    0, ggml_nbytes(st));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, res);
            if (be == gpu) {
                use_raw = ggml_metal_gdn_analyze(gf, node_index(gf, res), true).use_raw_fuse;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<float> out((size_t) ggml_nelements(res));
            ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        bool use_raw = true, dummy = false;
        const auto got = eval_case(gpu, use_raw);
        const auto ref = eval_case(cpu, dummy);
        const double md = max_abs_diff(got, ref);
        if (use_raw || !std::isfinite(md) || md > 1e-4) {
            std::printf("C5 ADV A3 KDA wrong a[H,1] bcast   : use_raw=%d md=%.3e: FAIL\n", (int) use_raw, md);
            failures++;
        } else {
            std::printf("C5 ADV A3 KDA wrong a[H,1] bcast   : use_raw=%d md=%.3e: OK\n", (int) use_raw, md);
            passed++;
        }
        std::fflush(stdout);
    }

    // A4. KDA raw_fuse wrong broadcast shape for dt: alpha[S_v*H, T*B] + dt[S_v, H] (must NOT fuse!)
    {
        const int64_t S = 128, H = 4, T = 4, B = 1;
        std::vector<float> q_d((size_t) (S * H * T)), k_d((size_t) (S * H * T)), v_d((size_t) (S * H * T));
        std::vector<float> alpha_d((size_t) (S * H * T)), dt_d((size_t) (S * H)), a_d((size_t) H), beta_d((size_t) (H * T));
        std::vector<float> st_d((size_t) (S * S * H));
        for (size_t i = 0; i < q_d.size();  ++i) { q_d[i] = 0.2f * std::sin(0.017f * (float) (i + 1)); }
        for (size_t i = 0; i < k_d.size();  ++i) { k_d[i] = 0.2f * std::cos(0.021f * (float) (i + 1)); }
        for (size_t i = 0; i < v_d.size();  ++i) { v_d[i] = 0.25f * std::sin(0.029f * (float) (i + 1)); }
        for (size_t i = 0; i < alpha_d.size(); ++i) { alpha_d[i] = 0.5f * std::cos(0.037f * (float) (i + 1)); }
        for (int64_t h = 0; h < H; ++h) {
            a_d[(size_t) h] = -0.7f - 0.1f * (float) h;
            for (int64_t d = 0; d < S; ++d) { dt_d[(size_t) (h * S + d)] = -2.0f + 1.5f * (float) h; }
        }
        for (size_t i = 0; i < beta_d.size(); ++i) { beta_d[i] = 0.4f; }
        for (size_t i = 0; i < st_d.size();   ++i) { st_d[i] = 0.1f * std::cos(0.013f * (float) (i + 1)); }

        auto eval_case = [&](ggml_backend_t be, bool & use_raw) {
            ggml_context * ctx = ggml_init({ 64 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * alpha = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S * H, T * B);
            ggml_tensor * dt2d  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, H); // broadcasts along token dim1, NOT head!
            ggml_tensor * a1d   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor * b_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T * B);
            ggml_tensor * st    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, B);

            ggml_tensor * g1 = ggml_softplus(ctx, ggml_add(ctx, alpha, dt2d));
            g1 = ggml_reshape_3d(ctx, g1, S, H, T * B);
            g1 = ggml_mul(ctx, g1, ggml_reshape_3d(ctx, a1d, 1, H, 1));
            g1 = ggml_reshape_4d(ctx, g1, S, H, T, B);
            ggml_tensor * beta = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, b_raw, 1, H, T, B));
            ggml_tensor * res  = ggml_gated_delta_net_ext(ctx, q, k, v, g1, beta, st, nullptr, nullptr, nullptr, nullptr, false);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(q,     q_d.data(),     0, ggml_nbytes(q));
            ggml_backend_tensor_set(k,     k_d.data(),     0, ggml_nbytes(k));
            ggml_backend_tensor_set(v,     v_d.data(),     0, ggml_nbytes(v));
            ggml_backend_tensor_set(alpha, alpha_d.data(), 0, ggml_nbytes(alpha));
            ggml_backend_tensor_set(dt2d,  dt_d.data(),    0, ggml_nbytes(dt2d));
            ggml_backend_tensor_set(a1d,   a_d.data(),     0, ggml_nbytes(a1d));
            ggml_backend_tensor_set(b_raw, beta_d.data(),  0, ggml_nbytes(b_raw));
            ggml_backend_tensor_set(st,    st_d.data(),    0, ggml_nbytes(st));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, res);
            if (be == gpu) {
                use_raw = ggml_metal_gdn_analyze(gf, node_index(gf, res), true).use_raw_fuse;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<float> out((size_t) ggml_nelements(res));
            ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        bool use_raw = true, dummy = false;
        const auto got = eval_case(gpu, use_raw);
        const auto ref = eval_case(cpu, dummy);
        const double md = max_abs_diff(got, ref);
        if (use_raw || !std::isfinite(md) || md > 1e-4) {
            std::printf("C5 ADV A4 KDA wrong dt[S,H] bcast  : use_raw=%d md=%.3e: FAIL\n", (int) use_raw, md);
            failures++;
        } else {
            std::printf("C5 ADV A4 KDA wrong dt[S,H] bcast  : use_raw=%d md=%.3e: OK\n", (int) use_raw, md);
            passed++;
        }
        std::fflush(stdout);
    }

    // A5. KDA raw_fuse S_v=64 with alpha[64, H, T, B] + dt[64, H] in-place (skip hardcoded ne[0]==128 bug!)
    {
        const int64_t S = 64, H = 4, T = 2, B = 1;
        std::vector<float> q_d((size_t) (S * H * T)), k_d((size_t) (S * H * T)), v_d((size_t) (S * H * T));
        std::vector<float> alpha_d((size_t) (S * H * T)), dt_d((size_t) (S * H)), a_d((size_t) H), beta_d((size_t) (H * T));
        std::vector<float> st_d((size_t) (S * S * H));
        for (size_t i = 0; i < q_d.size();  ++i) { q_d[i] = 0.2f * std::sin(0.017f * (float) (i + 1)); }
        for (size_t i = 0; i < k_d.size();  ++i) { k_d[i] = 0.2f * std::cos(0.021f * (float) (i + 1)); }
        for (size_t i = 0; i < v_d.size();  ++i) { v_d[i] = 0.25f * std::sin(0.029f * (float) (i + 1)); }
        for (size_t i = 0; i < alpha_d.size(); ++i) { alpha_d[i] = 0.5f * std::cos(0.037f * (float) (i + 1)); }
        for (size_t i = 0; i < dt_d.size(); ++i) { dt_d[i] = -1.2f + 0.02f * (float) (i % 32); }
        for (int64_t h = 0; h < H; ++h) { a_d[(size_t) h] = -0.6f - 0.1f * (float) h; }
        for (size_t i = 0; i < beta_d.size(); ++i) { beta_d[i] = 0.4f; }
        for (size_t i = 0; i < st_d.size();   ++i) { st_d[i] = 0.1f * std::cos(0.013f * (float) (i + 1)); }

        auto eval_case = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 64 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * alpha = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * dt2d  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, H);
            ggml_tensor * a1d   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
            ggml_tensor * b_raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T * B);
            ggml_tensor * st    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, B);

            ggml_tensor * g1 = ggml_softplus(ctx, ggml_add_inplace(ctx, alpha, dt2d));
            g1 = ggml_mul(ctx, g1, ggml_reshape_3d(ctx, a1d, 1, H, 1));
            ggml_tensor * beta = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, b_raw, 1, H, T, B));
            ggml_tensor * res  = ggml_gated_delta_net_ext(ctx, q, k, v, g1, beta, st, nullptr, nullptr, nullptr, nullptr, false);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(q,     q_d.data(),     0, ggml_nbytes(q));
            ggml_backend_tensor_set(k,     k_d.data(),     0, ggml_nbytes(k));
            ggml_backend_tensor_set(v,     v_d.data(),     0, ggml_nbytes(v));
            ggml_backend_tensor_set(alpha, alpha_d.data(), 0, ggml_nbytes(alpha));
            ggml_backend_tensor_set(dt2d,  dt_d.data(),    0, ggml_nbytes(dt2d));
            ggml_backend_tensor_set(a1d,   a_d.data(),     0, ggml_nbytes(a1d));
            ggml_backend_tensor_set(b_raw, beta_d.data(),  0, ggml_nbytes(b_raw));
            ggml_backend_tensor_set(st,    st_d.data(),    0, ggml_nbytes(st));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, res);
            ggml_backend_graph_compute(be, gf);

            std::vector<float> out((size_t) ggml_nelements(res));
            ggml_backend_tensor_get(res, out.data(), 0, ggml_nbytes(res));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        const auto got = eval_case(gpu);
        const auto ref = eval_case(cpu);
        const double md = max_abs_diff(got, ref);
        if (!std::isfinite(md) || md > 1e-4) {
            std::printf("C5 ADV A5 KDA S_v=64 inplace add   : md=%.3e: FAIL\n", md);
            failures++;
        } else {
            std::printf("C5 ADV A5 KDA S_v=64 inplace add   : md=%.3e: OK\n", md);
            passed++;
        }
        std::fflush(stdout);
    }

    // A6. SSM_SCAN full fusion under real ggml_backend_sched (graph_optimize + add_alloc_deps + gallocr):
    //     B=1 (T=2 K=4, T=64 K=4, T=68 K=4, T=130 K=4), B=2 K=4 T=132 (aliased & separate dst), n_head=6 (unaligned z), anti-clobber
    {
        struct sched_ssm_cfg {
            const char * name;
            int64_t T, K, B, n_head, n_group;
            bool separate_dst;
            bool clobber_dt;
            bool expect_full;
            double tol;
        };
        const sched_ssm_cfg cfgs[] = {
            { "sched SSM B1 T2 K4 (T<K)",       2,   4, 1, 8, 2, false, false, true,  1e-4 },
            { "sched SSM B1 T64 K4",            64,  4, 1, 8, 2, false, false, true,  2e-3 },
            { "sched SSM B1 T68 K4 (SSD+rb)",   68,  4, 1, 8, 2, false, false, true,  2e-3 },
            { "sched SSM B1 T130 K4 (SSD+66)",  130, 4, 1, 8, 2, false, false, true,  2e-3 },
            { "sched SSM B2 T132 K4 alias",     132, 4, 2, 8, 2, false, false, false, 2e-3 },
            { "sched SSM B2 T132 K4 sep_dst",   132, 4, 2, 8, 2, true,  false, true,  2e-3 },
            { "sched SSM B1 T128 nh6 unaln_z",  128, 1, 1, 6, 2, false, false, true,  2e-3 },
            { "sched SSM B1 T4 clobber_dt",     4,   1, 1, 8, 2, false, true,  false, 1e-4 },
        };
        const int64_t d_state = 128, head_dim = 64;

        for (const auto & cfg : cfgs) {
            const int64_t d_inner  = head_dim * cfg.n_head;
            const int64_t D        = d_state * d_inner;
            const int64_t d_in     = 2 * d_inner + 2 * cfg.n_group * d_state + cfg.n_head;
            const int64_t mem_size = cfg.B + 2;
            const int64_t kv_head  = 1;
            const int64_t slots    = mem_size * cfg.K;
            // test non-contiguous padded row stride on separate_dst (+64 bytes)
            const int64_t dst_row_pad = cfg.separate_dst ? 16 : 0;

            std::vector<float> s_d   ((size_t) (D * slots));
            std::vector<float> sd_d  ((size_t) ((D + dst_row_pad) * slots), 0.0f);
            std::vector<float> zx_d  ((size_t) (d_in * cfg.T * cfg.B));
            std::vector<float> xbc_d ((size_t) ((d_inner + 2 * cfg.n_group * d_state) * cfg.T * cfg.B));
            std::vector<float> dtb_d ((size_t) cfg.n_head);
            std::vector<float> A_d   ((size_t) cfg.n_head);
            std::vector<float> D_d   ((size_t) cfg.n_head);
            std::vector<int32_t> ids_d((size_t) cfg.B);
            for (size_t i = 0; i < s_d.size();   ++i) { s_d[i]   = 0.04f * std::sin(0.011f * (float) (i + 1)); }
            for (size_t i = 0; i < zx_d.size();  ++i) { zx_d[i]  = 0.22f * std::cos(0.023f * (float) (i + 1)); }
            for (size_t i = 0; i < xbc_d.size(); ++i) { xbc_d[i] = 0.18f * std::sin(0.029f * (float) (i + 1)); }
            for (int64_t h = 0; h < cfg.n_head; ++h) {
                dtb_d[(size_t) h] = -1.4f + 0.18f * (float) h;
                A_d[(size_t) h]   = -0.5f - 0.08f * (float) h;
                D_d[(size_t) h]   =  0.65f + 0.05f * (float) h;
            }
            for (int64_t b = 0; b < cfg.B; ++b) {
                // cross-order ids when B > 1 to catch any cross-seq alias race
                ids_d[(size_t) b] = (int32_t) (kv_head + (cfg.B - 1 - b));
            }

            auto eval_case = [&](ggml_backend_t be, bool check_plan, bool & full_ok, bool & dt_ok) {
                ggml_context * ctx_in = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * s_all  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D, slots);
                ggml_tensor * s_dst  = cfg.separate_dst
                    ? ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, D + dst_row_pad, slots)
                    : s_all;
                ggml_tensor * zx     = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, d_in, cfg.T, cfg.B);
                ggml_tensor * xBC    = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, d_inner + 2 * cfg.n_group * d_state, cfg.T, cfg.B);
                ggml_tensor * dt_b   = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, cfg.n_head);
                ggml_tensor * A      = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, cfg.n_head);
                ggml_tensor * ssm_d  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 1, cfg.n_head);
                ggml_tensor * ids    = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, cfg.B);

                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, be);
                ggml_backend_tensor_set(s_all, s_d.data(),   0, ggml_nbytes(s_all));
                if (cfg.separate_dst) {
                    ggml_backend_tensor_set(s_dst, sd_d.data(), 0, ggml_nbytes(s_dst));
                }
                ggml_backend_tensor_set(zx,    zx_d.data(),  0, ggml_nbytes(zx));
                ggml_backend_tensor_set(xBC,   xbc_d.data(), 0, ggml_nbytes(xBC));
                ggml_backend_tensor_set(dt_b,  dtb_d.data(), 0, ggml_nbytes(dt_b));
                ggml_backend_tensor_set(A,     A_d.data(),   0, ggml_nbytes(A));
                ggml_backend_tensor_set(ssm_d, D_d.data(),   0, ggml_nbytes(ssm_d));
                ggml_backend_tensor_set(ids,   ids_d.data(), 0, ggml_nbytes(ids));

                ggml_context * ctx = ggml_init({ 96 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * z  = ggml_view_4d(ctx, zx, head_dim, cfg.n_head, cfg.T, cfg.B, head_dim * zx->nb[0], zx->nb[1], zx->nb[2], 0);
                ggml_tensor * dt = ggml_view_3d(ctx, zx, cfg.n_head, cfg.T, cfg.B, zx->nb[1], zx->nb[2],
                        (size_t) (2 * d_inner + 2 * cfg.n_group * d_state) * sizeof(float));
                ggml_tensor * x  = ggml_view_4d(ctx, xBC, head_dim, cfg.n_head, cfg.T, cfg.B, head_dim * xBC->nb[0], xBC->nb[1], xBC->nb[2], 0);
                ggml_tensor * B  = ggml_view_4d(ctx, xBC, d_state, cfg.n_group, cfg.T, cfg.B, d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2],
                        (size_t) d_inner * sizeof(float));
                ggml_tensor * C  = ggml_view_4d(ctx, xBC, d_state, cfg.n_group, cfg.T, cfg.B, d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2],
                        (size_t) (d_inner + cfg.n_group * d_state) * sizeof(float));

                ggml_tensor * dt_c = ggml_cont(ctx, dt);
                ggml_tensor * dt_a = ggml_add(ctx, dt_c, dt_b);
                ggml_tensor * clob = cfg.clobber_dt ? ggml_scale_inplace(ctx, zx, 2.0f) : nullptr;

                ggml_tensor * ssm   = ggml_reshape_4d(ctx, s_all, d_state, head_dim, cfg.n_head, slots);
                ggml_tensor * y_ssm = ggml_ssm_scan(ctx, ssm, x, dt_a, A, B, C, ids, cfg.K);

                const int64_t n_written    = std::min<int64_t>(cfg.T, cfg.K);
                const size_t  row_size     = (size_t) D * sizeof(float);
                const size_t  dst_row_sz   = s_dst->nb[1];
                const size_t  state_offset = (size_t) ggml_nelements(x) * sizeof(float);
                ggml_tensor * st_cpy = ggml_cpy(ctx,
                        ggml_view_3d(ctx, y_ssm, D, cfg.B, n_written, row_size, row_size * (size_t) cfg.B, state_offset),
                        ggml_view_3d(ctx, s_dst, D, cfg.B, n_written, dst_row_sz, (size_t) mem_size * dst_row_sz, (size_t) kv_head * dst_row_sz));

                ggml_tensor * y = ggml_view_4d(ctx, y_ssm, head_dim, cfg.n_head, cfg.T, cfg.B, x->nb[1],
                        (size_t) cfg.n_head * x->nb[1], (size_t) (cfg.T * cfg.n_head) * x->nb[1], 0);
                y = ggml_add(ctx, y, ggml_mul(ctx, x, ssm_d));
                ggml_tensor * out = ggml_swiglu_split(ctx, ggml_cont(ctx, z), y);
                ggml_set_output(out);

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, dt_a);
                if (clob) {
                    ggml_build_forward_expand(gf, clob);
                }
                ggml_build_forward_expand(gf, st_cpy);
                ggml_build_forward_expand(gf, out);

                ggml_backend_t bes[2] = { be, cpu };
                const int n_bes = (be == cpu) ? 1 : 2;
                ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, n_bes, GGML_DEFAULT_GRAPH_SIZE, false, true);
                ggml_backend_sched_alloc_graph(sched, gf);
                if (check_plan) {
                    const ggml_metal_ssm_scan_plan plan = ggml_metal_ssm_scan_analyze(gf, node_index(gf, y_ssm), true);
                    full_ok = plan.use_dt_fuse && plan.fold_dst != nullptr && plan.use_post_fuse;
                    dt_ok   = plan.use_dt_fuse;
                }
                ggml_backend_sched_graph_compute(sched, gf);

                std::vector<float> res_out((size_t) ggml_nelements(out));
                std::vector<float> res_st ((size_t) ggml_nelements(s_dst));
                ggml_backend_tensor_get(out,   res_out.data(), 0, ggml_nbytes(out));
                ggml_backend_tensor_get(s_dst, res_st.data(),  0, ggml_nbytes(s_dst));

                ggml_backend_sched_free(sched);
                ggml_free(ctx_gf);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return std::make_pair(res_out, res_st);
            };

            bool full_ok = false, dt_ok = false, d1 = false, d2 = false;
            const auto got = eval_case(gpu, true, full_ok, dt_ok);
            const auto ref = eval_case(cpu, false, d1, d2);

            const double md_out = max_abs_diff(got.first,  ref.first);
            const double md_st  = max_abs_diff(got.second, ref.second);
            const bool plan_ok = (full_ok == cfg.expect_full) && (!cfg.clobber_dt || !dt_ok);
            const bool ok = plan_ok && md_out <= cfg.tol && md_st <= cfg.tol;
            if (!ok) {
                std::printf("C5 ADV A6 %-26s: full=%d(exp=%d) dt=%d md_out=%.3e md_st=%.3e: FAIL\n",
                        cfg.name, (int) full_ok, (int) cfg.expect_full, (int) dt_ok, md_out, md_st);
                failures++;
            } else {
                std::printf("C5 ADV A6 %-26s: full=%d dt=%d md_out=%.3e md_st=%.3e: OK\n",
                        cfg.name, (int) full_ok, (int) dt_ok, md_out, md_st);
                passed++;
            }
            std::fflush(stdout);
        }
    }

    // A7. KDA rs_replay + store_pending under real ggml_backend_sched with B=2 and T=6 > n_pend=4 (truncation)
    {
        const int64_t S = 128, H = 4, T = 6, B = 2, n_pend = 4, n_cells = 4;
        const int64_t n_embd_s = S * S * H;
        const float   raw_lb   = -5.0f;

        std::vector<float> q_d    ((size_t) (S * H * T * B));
        std::vector<float> k_d    ((size_t) (S * H * T * B));
        std::vector<float> v_d    ((size_t) (S * H * T * B));
        std::vector<float> alpha_d((size_t) (S * H * T * B));
        std::vector<float> dt_d   ((size_t) (S * H));
        std::vector<float> a_d    ((size_t) H);
        std::vector<float> beta_d ((size_t) (H * T * B));
        std::vector<float> st_d   ((size_t) (n_embd_s * n_cells));
        std::vector<float> spk_d  ((size_t) (S * H * n_pend * n_cells));
        std::vector<float> spv_d  ((size_t) (S * H * n_pend * n_cells));
        std::vector<float> spgb_d ((size_t) (S * H * 2 * n_pend * n_cells));
        const int32_t s_idx_d[2] = { 2, 1 };
        const int32_t rep_n_d[2] = { 3, 1 };
        const int64_t kv_head    = 1;
        for (size_t i = 0; i < q_d.size();     ++i) { q_d[i]     = 0.20f * std::sin(0.017f * (float) (i + 1)); }
        for (size_t i = 0; i < k_d.size();     ++i) { k_d[i]     = 0.20f * std::cos(0.021f * (float) (i + 1)); }
        for (size_t i = 0; i < v_d.size();     ++i) { v_d[i]     = 0.25f * std::sin(0.029f * (float) (i + 1)); }
        for (size_t i = 0; i < alpha_d.size(); ++i) { alpha_d[i] = 0.40f * std::cos(0.037f * (float) (i + 1)); }
        for (size_t i = 0; i < dt_d.size();    ++i) { dt_d[i]    = -0.5f + 0.01f * (float) (i % 64); }
        for (int64_t h = 0; h < H; ++h)             { a_d[(size_t) h] = -0.6f - 0.1f * (float) h; }
        for (size_t i = 0; i < beta_d.size();  ++i) { beta_d[i]  = 0.30f * std::sin(0.047f * (float) (i + 1)); }
        for (size_t i = 0; i < st_d.size();    ++i) { st_d[i]    = 0.04f * std::cos(0.013f * (float) (i + 1)); }
        for (size_t i = 0; i < spk_d.size();   ++i) { spk_d[i]   = 0.08f * std::sin(0.031f * (float) (i + 1)); }
        for (size_t i = 0; i < spv_d.size();   ++i) { spv_d[i]   = 0.10f * std::cos(0.033f * (float) (i + 1)); }
        for (size_t i = 0; i < spgb_d.size();  ++i) { spgb_d[i]  = -0.4f - 0.05f * std::fabs(std::sin(0.019f * (float) (i + 1))); }
        for (int64_t c = 0; c < n_cells; ++c) {
            for (int64_t t = 0; t < n_pend; ++t) {
                for (int64_t h = 0; h < H; ++h) {
                    const size_t off = (size_t) (((c * 2 * n_pend + (n_pend + t)) * H + h) * S);
                    spgb_d[off] = 0.25f + 0.1f * (float) ((t + h) % 4);
                }
            }
        }

        struct kda_b2_res {
            std::vector<float> out, st, spk, spv, spgb;
            bool use_raw = false, has_sp = false;
        };
        auto eval_case = [&](ggml_backend_t be, bool check_plan) {
            ggml_context * ctx_in = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * s_cache  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, n_embd_s, n_cells);
            ggml_tensor * spk_buf  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, S * H * n_pend, n_cells);
            ggml_tensor * spv_buf  = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, S * H * n_pend, n_cells);
            ggml_tensor * spgb_buf = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, S * H * 2 * n_pend, n_cells);
            ggml_tensor * s_idx    = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, B);
            ggml_tensor * rep_n    = ggml_new_tensor_1d(ctx_in, GGML_TYPE_I32, B);
            ggml_tensor * q_raw    = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * k_raw    = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * v_in     = ggml_new_tensor_4d(ctx_in, GGML_TYPE_F32, S, H, T, B);
            ggml_tensor * alpha    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, S * H, T * B);
            ggml_tensor * dt       = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, S * H);
            ggml_tensor * a        = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, H);
            ggml_tensor * b_raw    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, H, T * B);

            ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, be);
            ggml_backend_tensor_set(s_cache,  st_d.data(),    0, ggml_nbytes(s_cache));
            ggml_backend_tensor_set(spk_buf,  spk_d.data(),   0, ggml_nbytes(spk_buf));
            ggml_backend_tensor_set(spv_buf,  spv_d.data(),   0, ggml_nbytes(spv_buf));
            ggml_backend_tensor_set(spgb_buf, spgb_d.data(),  0, ggml_nbytes(spgb_buf));
            ggml_backend_tensor_set(s_idx,    s_idx_d,        0, ggml_nbytes(s_idx));
            ggml_backend_tensor_set(rep_n,    rep_n_d,        0, ggml_nbytes(rep_n));
            ggml_backend_tensor_set(q_raw,    q_d.data(),     0, ggml_nbytes(q_raw));
            ggml_backend_tensor_set(k_raw,    k_d.data(),     0, ggml_nbytes(k_raw));
            ggml_backend_tensor_set(v_in,     v_d.data(),     0, ggml_nbytes(v_in));
            ggml_backend_tensor_set(alpha,    alpha_d.data(), 0, ggml_nbytes(alpha));
            ggml_backend_tensor_set(dt,       dt_d.data(),    0, ggml_nbytes(dt));
            ggml_backend_tensor_set(a,        a_d.data(),     0, ggml_nbytes(a));
            ggml_backend_tensor_set(b_raw,    beta_d.data(),  0, ggml_nbytes(b_raw));

            ggml_context * ctx = ggml_init({ 128 * ggml_tensor_overhead(), nullptr, true });
            const float fn = (float) S;
            ggml_tensor * q_n = ggml_scale(ctx, ggml_rms_norm(ctx, q_raw, 1e-6f / fn), 1.0f / std::sqrt(fn));
            ggml_tensor * k_n = ggml_scale(ctx, ggml_rms_norm(ctx, k_raw, 1e-6f / fn), 1.0f / std::sqrt(fn));

            ggml_tensor * g1 = ggml_add(ctx, alpha, dt);
            g1 = ggml_reshape_3d(ctx, g1, S, H, T * B);
            g1 = ggml_mul(ctx, g1, ggml_reshape_3d(ctx, a, 1, H, 1));
            g1 = ggml_sigmoid(ctx, ggml_scale(ctx, g1, -1.0f));
            g1 = ggml_scale(ctx, g1, raw_lb);
            g1 = ggml_reshape_4d(ctx, g1, S, H, T, B);
            ggml_tensor * beta = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, b_raw, 1, H, T, B));

            ggml_tensor * st  = ggml_reshape_4d(ctx, ggml_get_rows(ctx, s_cache, s_idx), S, S, H, B);
            ggml_tensor * pk  = ggml_reshape_4d(ctx, ggml_get_rows(ctx, spk_buf,  s_idx), S, H, n_pend,     B);
            ggml_tensor * pv  = ggml_reshape_4d(ctx, ggml_get_rows(ctx, spv_buf,  s_idx), S, H, n_pend,     B);
            ggml_tensor * pgb = ggml_reshape_4d(ctx, ggml_get_rows(ctx, spgb_buf, s_idx), S, H, 2 * n_pend, B);

            ggml_tensor * res = ggml_gated_delta_net_ext(ctx, q_n, k_n, v_in, g1, beta, st, pk, pv, pgb, rep_n, false);
            ggml_tensor * out = ggml_cont(ctx, ggml_view_4d(ctx, res, S, H, T, B,
                    (size_t) S * sizeof(float), (size_t) (S * H) * sizeof(float), (size_t) (S * H * T) * sizeof(float), 0));
            ggml_set_output(out);
            ggml_tensor * new_st = ggml_view_2d(ctx, res, n_embd_s, B, (size_t) n_embd_s * sizeof(float),
                    (size_t) (S * H * T * B) * sizeof(float));
            ggml_tensor * st_dst = ggml_view_2d(ctx, s_cache, n_embd_s, B, s_cache->nb[1], (size_t) kv_head * s_cache->nb[1]);
            ggml_tensor * cpy_st = ggml_cpy(ctx, new_st, st_dst);

            const int64_t n_st = std::min<int64_t>(T, n_pend);
            ggml_tensor * ck4  = ggml_reshape_4d(ctx, spk_buf,  S, H, n_pend,     n_cells);
            ggml_tensor * cv4  = ggml_reshape_4d(ctx, spv_buf,  S, H, n_pend,     n_cells);
            ggml_tensor * cgb4 = ggml_reshape_4d(ctx, spgb_buf, S, H, 2 * n_pend, n_cells);
            auto mk_st = [&](ggml_tensor * src, ggml_tensor * c4, int64_t t0) {
                ggml_tensor * xs = ggml_view_4d(ctx, src, src->ne[0], src->ne[1], n_st, B, src->nb[1], src->nb[2], src->nb[3], 0);
                ggml_tensor * ds = ggml_view_4d(ctx, c4,  src->ne[0], src->ne[1], n_st, B, c4->nb[1], c4->nb[2], c4->nb[3],
                        (size_t) kv_head * c4->nb[3] + (size_t) t0 * c4->nb[2]);
                return ggml_cpy(ctx, xs, ds);
            };
            ggml_tensor * ck = mk_st(k_n,  ck4,  0);
            ggml_tensor * cv = mk_st(v_in, cv4,  0);
            ggml_tensor * cg = mk_st(g1,   cgb4, 0);
            ggml_tensor * cb = mk_st(beta, cgb4, n_pend);

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, res);
            ggml_build_forward_expand(gf, cpy_st);
            ggml_build_forward_expand(gf, ck);
            ggml_build_forward_expand(gf, cv);
            ggml_build_forward_expand(gf, cg);
            ggml_build_forward_expand(gf, cb);
            ggml_build_forward_expand(gf, out);

            ggml_backend_t bes[2] = { be, cpu };
            const int n_bes = (be == cpu) ? 1 : 2;
            ggml_backend_sched_t sched = ggml_backend_sched_new(bes, nullptr, n_bes, GGML_DEFAULT_GRAPH_SIZE, false, true);
            ggml_backend_sched_alloc_graph(sched, gf);

            kda_b2_res r;
            if (check_plan) {
                const ggml_metal_gdn_plan plan = ggml_metal_gdn_analyze(gf, node_index(gf, res), true);
                r.use_raw = plan.use_raw_fuse;
                r.has_sp  = plan.has_store_pend;
            }
            ggml_backend_sched_graph_compute(sched, gf);

            r.out.resize((size_t) ggml_nelements(out));
            r.st.resize ((size_t) ggml_nelements(s_cache));
            r.spk.resize((size_t) ggml_nelements(spk_buf));
            r.spv.resize((size_t) ggml_nelements(spv_buf));
            r.spgb.resize((size_t) ggml_nelements(spgb_buf));
            ggml_backend_tensor_get(out,      r.out.data(),  0, ggml_nbytes(out));
            ggml_backend_tensor_get(s_cache,  r.st.data(),   0, ggml_nbytes(s_cache));
            ggml_backend_tensor_get(spk_buf,  r.spk.data(),  0, ggml_nbytes(spk_buf));
            ggml_backend_tensor_get(spv_buf,  r.spv.data(),  0, ggml_nbytes(spv_buf));
            ggml_backend_tensor_get(spgb_buf, r.spgb.data(), 0, ggml_nbytes(spgb_buf));

            ggml_backend_sched_free(sched);
            ggml_free(ctx_gf);
            ggml_free(ctx);
            ggml_backend_buffer_free(buf_in);
            ggml_free(ctx_in);
            return r;
        };

        const auto got = eval_case(gpu, true);
        const auto ref = eval_case(cpu, false);
        const double md_out  = max_abs_diff(got.out,  ref.out);
        const double md_st   = max_abs_diff(got.st,   ref.st);
        const double md_spk  = max_abs_diff(got.spk,  ref.spk);
        const double md_spv  = max_abs_diff(got.spv,  ref.spv);
        const double md_spgb = max_abs_diff(got.spgb, ref.spgb);
        if (!got.use_raw || !got.has_sp || md_out > 1e-4 || md_st > 1e-4 || md_spk > 1e-4 || md_spv > 1e-4 || md_spgb > 1e-4) {
            std::printf("C5 ADV A7 KDA B2 T6>np4 sched      : raw=%d sp=%d md=%.3e/%.3e/%.3e: FAIL\n",
                    (int) got.use_raw, (int) got.has_sp, md_out, md_st, md_spgb);
            failures++;
        } else {
            std::printf("C5 ADV A7 KDA B2 T6>np4 sched      : raw=%d sp=%d md=%.3e/%.3e/%.3e: OK\n",
                    (int) got.use_raw, (int) got.has_sp, md_out, md_st, md_spgb);
            passed++;
        }
        std::fflush(stdout);
    }

    // A8. CONVOLVE_SILU_DEC non-nc4 (nc=3, nc=6) rollback + SSM_CONV_BIAS_SILU batched(nc=12)/decode(T=1) + NORM_MUL_SWIGLU swapped & multi-sg
    {
        for (int64_t nc : { (int64_t) 3, (int64_t) 6 }) {
            const int64_t C = 96, T = 4, S = 1, K = 4, Kw = 2, head = 1;
            const int64_t n_cols = nc - 1, n_cells = head + S + 1;
            std::vector<float> st_d((size_t) (n_cols * C * n_cells * K));
            std::vector<float> x_d ((size_t) (C * T * S));
            std::vector<float> w_d ((size_t) (nc * C));
            std::vector<float> b_d ((size_t) C);
            const int32_t id_d[1] = { (int32_t) head };
            for (size_t i = 0; i < st_d.size(); ++i) { st_d[i] = 0.25f * std::sin(0.031f * (float) (i + 1)); }
            for (size_t i = 0; i < x_d.size();  ++i) { x_d[i]  = 0.30f * std::cos(0.043f * (float) (i + 1)); }
            for (size_t i = 0; i < w_d.size();  ++i) { w_d[i]  = 0.20f * std::sin(0.067f * (float) (i + 1)); }
            for (size_t i = 0; i < b_d.size();  ++i) { b_d[i]  = 0.15f * std::cos(0.089f * (float) (i + 1)); }

            auto eval_case = [&](ggml_backend_t be, bool & fused_ok) {
                ggml_context * ctx = ggml_init({ 64 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols * C, n_cells * K);
                ggml_tensor * ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
                ggml_tensor * x_in  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T, S);
                ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
                ggml_tensor * bias  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);

                ggml_tensor * conv_s  = ggml_get_rows(ctx, state, ids);
                ggml_tensor * conv_3d = ggml_reshape_3d(ctx, conv_s, n_cols, C, S);
                ggml_tensor * cat     = ggml_concat(ctx, conv_3d, ggml_transpose(ctx, x_in), 0);

                ggml_tensor * rev = ggml_cast(ctx, ggml_scale_bias(ctx, ggml_arange(ctx, 0.0f, (float) K, 1.0f), -1.0f, (float) (K - 1)), GGML_TYPE_I32);
                ggml_tensor * slot_order = ggml_view_1d(ctx, rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));
                ggml_tensor * windows = ggml_view_4d(ctx, cat, n_cols, Kw, C, S, sizeof(float), cat->nb[1], cat->nb[2],
                        (size_t) (T - (Kw - 1)) * sizeof(float));
                ggml_tensor * slots = ggml_view_4d(ctx, state, n_cols, K, C, S,
                        (size_t) n_cells * state->nb[1], (size_t) n_cols * sizeof(float), state->nb[1],
                        (size_t) head * state->nb[1]);
                ggml_tensor * store_op = ggml_set_rows(ctx, slots, windows, slot_order);
                ggml_tensor * conv = ggml_ssm_conv(ctx, cat, w);
                ggml_tensor * out  = ggml_silu(ctx, ggml_add(ctx, conv, bias));

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(state, st_d.data(), 0, ggml_nbytes(state));
                ggml_backend_tensor_set(ids,   id_d,        0, ggml_nbytes(ids));
                ggml_backend_tensor_set(x_in,  x_d.data(),  0, ggml_nbytes(x_in));
                ggml_backend_tensor_set(w,     w_d.data(),  0, ggml_nbytes(w));
                ggml_backend_tensor_set(bias,  b_d.data(),  0, ggml_nbytes(bias));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, store_op);
                ggml_build_forward_expand(gf, out);
                if (be == gpu) {
                    const ggml_metal_fusion * fus = fusion_at_mode(gf, conv_s, GGML_METAL_FUSION_FULL);
                    fused_ok = fus != nullptr && ggml_metal_fusion_get_id(fus) == GGML_METAL_FUSION_CONVOLVE_SILU_DEC;
                }
                ggml_backend_graph_compute(be, gf);

                std::vector<float> r_out((size_t) ggml_nelements(out)), r_st((size_t) ggml_nelements(state));
                ggml_backend_tensor_get(out,   r_out.data(), 0, ggml_nbytes(out));
                ggml_backend_tensor_get(state, r_st.data(),  0, ggml_nbytes(state));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return std::make_pair(r_out, r_st);
            };

            bool fused_ok = false, dummy = false;
            const auto got = eval_case(gpu, fused_ok);
            const auto ref = eval_case(cpu, dummy);
            const double md_o = max_abs_diff(got.first, ref.first);
            const double md_s = max_abs_diff(got.second, ref.second);
            if (!fused_ok || md_o > 1e-4 || md_s > 1e-4) {
                std::printf("C5 ADV A8 CONVOLVE_SILU nc=%lld rb : fused=%d md=%.3e/%.3e: FAIL\n", (long long) nc, (int) fused_ok, md_o, md_s);
                failures++;
            } else {
                passed++;
            }
        }

        // NORM_MUL_SWIGLU swapped=1, multi-sg d=512, unaligned z offset
        {
            const int64_t D = 512, H = 4, T = 3;
            std::vector<float> x_d((size_t) (D * H * T)), w_d((size_t) D), z_d((size_t) ((D + 1) * H * T));
            for (size_t i = 0; i < x_d.size(); ++i) { x_d[i] = 0.35f * std::sin(0.023f * (float) (i + 1)); }
            for (size_t i = 0; i < w_d.size(); ++i) { w_d[i] = 0.80f + 0.20f * std::cos(0.041f * (float) (i + 1)); }
            for (size_t i = 0; i < z_d.size(); ++i) { z_d[i] = 0.40f * std::cos(0.031f * (float) (i + 1)); }

            auto eval_case = [&](ggml_backend_t be, bool & fused_ok) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
                ggml_tensor * w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                ggml_tensor * zraw = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D + 1, H, T);
                ggml_tensor * z    = ggml_view_3d(ctx, zraw, D, H, T, zraw->nb[1], zraw->nb[2], sizeof(float));
                ggml_tensor * nrm  = ggml_rms_norm(ctx, x, 1e-6f);
                ggml_tensor * mul  = ggml_mul(ctx, nrm, w);
                ggml_tensor * out  = ggml_swiglu_split(ctx, z, mul);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(x,    x_d.data(), 0, ggml_nbytes(x));
                ggml_backend_tensor_set(w,    w_d.data(), 0, ggml_nbytes(w));
                ggml_backend_tensor_set(zraw, z_d.data(), 0, ggml_nbytes(zraw));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                if (be == gpu) {
                    const ggml_metal_fusion * fus = fusion_at_mode(gf, nrm, GGML_METAL_FUSION_FULL);
                    fused_ok = fus != nullptr && ggml_metal_fusion_get_id(fus) == GGML_METAL_FUSION_NORM_MUL_GATED;
                }
                ggml_backend_graph_compute(be, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };

            bool fused_ok = false, dummy = false;
            const auto got = eval_case(gpu, fused_ok);
            const auto ref = eval_case(cpu, dummy);
            const double md = max_abs_diff(got, ref);
            if (!fused_ok || md > 1e-4) {
                std::printf("C5 ADV A8 NORM_MUL_SWIGLU swap d512: fused=%d md=%.3e: FAIL\n", (int) fused_ok, md);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // A9. Runtime toggle of TOSH_SSM_SCAN_W64_DISABLE & TOSH_SSM_SCAN_SSD_W64_DISABLE (must not assert or mismatch)
    {
        const int64_t d_state = 128, head_dim = 64, n_head = 4, n_group = 2, n_seqs = 1, T = 64, K = 1;
        const int64_t d_inner = head_dim * n_head;
        const int64_t D       = d_state * d_inner;
        const int64_t d_in    = 2 * d_inner + 2 * n_group * d_state + n_head;
        std::vector<float> s_d((size_t) D), zx_d((size_t) (d_in * T)), xbc_d((size_t) ((d_inner + 2 * n_group * d_state) * T));
        std::vector<float> dtb_d((size_t) n_head), A_d((size_t) n_head), D_d((size_t) n_head);
        const int32_t ids_d[1] = { 0 };
        for (size_t i = 0; i < s_d.size();   ++i) { s_d[i]   = 0.04f * std::sin(0.011f * (float) (i + 1)); }
        for (size_t i = 0; i < zx_d.size();  ++i) { zx_d[i]  = 0.22f * std::cos(0.023f * (float) (i + 1)); }
        for (size_t i = 0; i < xbc_d.size(); ++i) { xbc_d[i] = 0.18f * std::sin(0.029f * (float) (i + 1)); }
        for (int64_t h = 0; h < n_head; ++h) { dtb_d[(size_t) h] = -1.2f; A_d[(size_t) h] = -0.5f; D_d[(size_t) h] = 0.7f; }

        auto eval_case = [&](ggml_backend_t be) {
            ggml_context * ctx = ggml_init({ 64 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * s_all = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
            ggml_tensor * zx    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_in, T, n_seqs);
            ggml_tensor * xBC   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_inner + 2 * n_group * d_state, T, n_seqs);
            ggml_tensor * dt_b  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
            ggml_tensor * A     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
            ggml_tensor * ssm_d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
            ggml_tensor * ids   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);

            ggml_tensor * z  = ggml_view_4d(ctx, zx, head_dim, n_head, T, n_seqs, head_dim * zx->nb[0], zx->nb[1], zx->nb[2], 0);
            ggml_tensor * dt = ggml_view_3d(ctx, zx, n_head, T, n_seqs, zx->nb[1], zx->nb[2],
                    (size_t) (2 * d_inner + 2 * n_group * d_state) * sizeof(float));
            ggml_tensor * x  = ggml_view_4d(ctx, xBC, head_dim, n_head, T, n_seqs, head_dim * xBC->nb[0], xBC->nb[1], xBC->nb[2], 0);
            ggml_tensor * B  = ggml_view_4d(ctx, xBC, d_state, n_group, T, n_seqs, d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2],
                    (size_t) d_inner * sizeof(float));
            ggml_tensor * C  = ggml_view_4d(ctx, xBC, d_state, n_group, T, n_seqs, d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2],
                    (size_t) (d_inner + n_group * d_state) * sizeof(float));

            dt = ggml_add(ctx, ggml_cont(ctx, dt), dt_b);
            ggml_tensor * y_ssm = ggml_ssm_scan(ctx, ggml_reshape_4d(ctx, s_all, d_state, head_dim, n_head, 1), x, dt, A, B, C, ids, K);
            ggml_tensor * y = ggml_view_4d(ctx, y_ssm, head_dim, n_head, T, n_seqs, x->nb[1],
                    (size_t) n_head * x->nb[1], (size_t) (T * n_head) * x->nb[1], 0);
            ggml_tensor * out = ggml_swiglu_split(ctx, ggml_cont(ctx, z), ggml_add(ctx, y, ggml_mul(ctx, x, ssm_d)));

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(s_all, s_d.data(),   0, ggml_nbytes(s_all));
            ggml_backend_tensor_set(zx,    zx_d.data(),  0, ggml_nbytes(zx));
            ggml_backend_tensor_set(xBC,   xbc_d.data(), 0, ggml_nbytes(xBC));
            ggml_backend_tensor_set(dt_b,  dtb_d.data(), 0, ggml_nbytes(dt_b));
            ggml_backend_tensor_set(A,     A_d.data(),   0, ggml_nbytes(A));
            ggml_backend_tensor_set(ssm_d, D_d.data(),   0, ggml_nbytes(ssm_d));
            ggml_backend_tensor_set(ids,   ids_d,        0, ggml_nbytes(ids));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        setenv("TOSH_SSM_SCAN_W64_DISABLE", "1", 1);
        const auto got_now64 = eval_case(gpu);
        unsetenv("TOSH_SSM_SCAN_W64_DISABLE");
        setenv("TOSH_SSM_SCAN_SSD_W64_DISABLE", "1", 1);
        const auto got_nossd = eval_case(gpu);
        unsetenv("TOSH_SSM_SCAN_SSD_W64_DISABLE");
        const auto got_ssd = eval_case(gpu);
        const auto ref     = eval_case(cpu);
        const double md1 = max_abs_diff(got_now64, ref);
        const double md2 = max_abs_diff(got_nossd, ref);
        const double md3 = max_abs_diff(got_ssd,   ref);
        if (md1 > 1e-4 || md2 > 1e-4 || md3 > 1e-3) {
            std::printf("C5 ADV A9 SSM env toggle w64/ssd   : md=%.3e/%.3e/%.3e: FAIL\n", md1, md2, md3);
            failures++;
        } else {
            std::printf("C5 ADV A9 SSM env toggle w64/ssd   : md=%.3e/%.3e/%.3e: OK\n", md1, md2, md3);
            passed++;
        }
        std::fflush(stdout);
    }

    // A10. NORM_MUL_SWIGLU must reject swapped=1 on split GLU (CPU & Metal ignore swapped when src1 != nullptr)
    {
        const int64_t D = 128, H = 4, T = 2;
        std::vector<float> x_d((size_t) (D * H * T)), w_d((size_t) D), z_d((size_t) (D * H * T));
        for (size_t i = 0; i < x_d.size(); ++i) { x_d[i] = 0.45f * std::sin(0.023f * (float) (i + 1)); }
        for (size_t i = 0; i < w_d.size(); ++i) { w_d[i] = 0.70f + 0.30f * std::cos(0.041f * (float) (i + 1)); }
        for (size_t i = 0; i < z_d.size(); ++i) { z_d[i] = -0.80f + 0.50f * std::cos(0.031f * (float) (i + 1)); }

        auto eval_case = [&](ggml_backend_t be, bool & fused_ok) {
            ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
            ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            ggml_tensor * z   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, H, T);
            ggml_tensor * nrm = ggml_rms_norm(ctx, x, 1e-6f);
            ggml_tensor * mul = ggml_mul(ctx, nrm, w);
            ggml_tensor * out = ggml_swiglu_split(ctx, mul, z);
            ggml_set_op_params_i32(out, 1, 1);

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(x, x_d.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(w, w_d.data(), 0, ggml_nbytes(w));
            ggml_backend_tensor_set(z, z_d.data(), 0, ggml_nbytes(z));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, out);
            if (be == gpu) {
                const ggml_metal_fusion * fus = fusion_at_mode(gf, nrm, GGML_METAL_FUSION_FULL);
                fused_ok = fus != nullptr && ggml_metal_fusion_get_id(fus) == GGML_METAL_FUSION_NORM_MUL_GATED;
            }
            ggml_backend_graph_compute(be, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        bool fused_ok = true, dummy = false;
        const auto got = eval_case(gpu, fused_ok);
        const auto ref = eval_case(cpu, dummy);
        const double md = max_abs_diff(got, ref);
        if (fused_ok || md > 1e-4) {
            std::printf("C5 ADV A10 NORM_MUL_SWIGLU swp=1   : fused=%d md=%.3e: FAIL\n", (int) fused_ok, md);
            failures++;
        } else {
            std::printf("C5 ADV A10 NORM_MUL_SWIGLU swp=1   : fused=%d md=%.3e: OK\n", (int) fused_ok, md);
            passed++;
        }
        std::fflush(stdout);
    }

    // A11. SSM_CONV_BIAS_SILU batched (nc=12, T=16) and decode (nc=4, T=1)
    {
        for (auto cfg : { std::pair<int64_t, int64_t>{ 12, 16 }, std::pair<int64_t, int64_t>{ 4, 1 } }) {
            const int64_t nc = cfg.first, T = cfg.second, C = 128, S = 2;
            std::vector<float> sx_d((size_t) ((nc - 1 + T) * C * S)), w_d((size_t) (nc * C)), b_d((size_t) C);
            for (size_t i = 0; i < sx_d.size(); ++i) { sx_d[i] = 0.25f * std::sin(0.019f * (float) (i + 1)); }
            for (size_t i = 0; i < w_d.size();  ++i) { w_d[i]  = 0.20f * std::cos(0.037f * (float) (i + 1)); }
            for (size_t i = 0; i < b_d.size();  ++i) { b_d[i]  = 0.15f * std::sin(0.053f * (float) (i + 1)); }

            auto eval_case = [&](ggml_backend_t be, bool & fused_ok) {
                ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * sx   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, nc - 1 + T, C, S);
                ggml_tensor * w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
                ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, C);
                ggml_tensor * conv = ggml_ssm_conv(ctx, sx, w);
                ggml_tensor * add  = ggml_add(ctx, conv, bias);
                ggml_tensor * out  = ggml_silu(ctx, add);

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
                ggml_backend_tensor_set(sx,   sx_d.data(), 0, ggml_nbytes(sx));
                ggml_backend_tensor_set(w,    w_d.data(),  0, ggml_nbytes(w));
                ggml_backend_tensor_set(bias, b_d.data(),  0, ggml_nbytes(bias));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                if (be == gpu) {
                    const ggml_metal_fusion * fus = fusion_at_mode(gf, conv, GGML_METAL_FUSION_FULL);
                    fused_ok = fus != nullptr && ggml_metal_fusion_get_id(fus) == GGML_METAL_FUSION_SSM_CONV_BIAS_SILU;
                }
                ggml_backend_graph_compute(be, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return res;
            };

            bool fused_ok = false, dummy = false;
            const auto got = eval_case(gpu, fused_ok);
            const auto ref = eval_case(cpu, dummy);
            const double md = max_abs_diff(got, ref);
            if (!fused_ok || md > 1e-4) {
                std::printf("C5 ADV A11 SSM_CONV_BIAS nc=%lld T=%lld: fused=%d md=%.3e: FAIL\n",
                        (long long) nc, (long long) T, (int) fused_ok, md);
                failures++;
            } else {
                std::printf("C5 ADV A11 SSM_CONV_BIAS nc=%lld T=%lld: fused=%d md=%.3e: OK\n",
                        (long long) nc, (long long) T, (int) fused_ok, md);
                passed++;
            }
            std::fflush(stdout);
        }
    }

    std::printf("C5_ADVERSARIAL cases               : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return failures;
}

static int run_c9_q2k_mxfp4_w64_cases() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t dev_cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev_gpu || !dev_cpu) {
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(dev_cpu, nullptr);
    if (!gpu || !cpu) {
        if (gpu) { ggml_backend_free(gpu); }
        if (cpu) { ggml_backend_free(cpu); }
        return 1;
    }

    auto xorshift = [](uint32_t & s) -> uint32_t {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    };

    auto make_quant_and_ref = [&](ggml_type type, int64_t nrows, int64_t ncols, uint32_t seed,
            std::vector<uint8_t> & qout, std::vector<float> & dqout) {
        const size_t tsz   = ggml_type_size(type);
        const int64_t nblk = (nrows * ncols) / ggml_blck_size(type);
        qout.resize((size_t) nblk * tsz);
        uint32_t st = seed ? seed : 1u;
        for (int64_t b = 0; b < nblk; ++b) {
            uint8_t * p = qout.data() + (size_t) b * tsz;
            for (size_t j = 0; j < tsz; ++j) {
                p[j] = (uint8_t) (xorshift(st) & 0xFFu);
            }
            if (type == GGML_TYPE_Q2_K) {
                const float d0 = ((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f;
                const float d1 = ((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f;
                const ggml_fp16_t h0 = ggml_fp32_to_fp16(d0);
                const ggml_fp16_t h1 = ggml_fp32_to_fp16(d1);
                std::memcpy(p + 80, &h0, sizeof(h0));
                std::memcpy(p + 82, &h1, sizeof(h1));
            } else if (type == GGML_TYPE_MXFP4) {
                p[0] = (uint8_t) (122u + (xorshift(st) % 11u));
            }
        }
        const ggml_type_traits * tr = ggml_get_type_traits(type);
        const size_t rbytes = ggml_row_size(type, ncols);
        dqout.resize((size_t) nrows * ncols);
        for (int64_t r = 0; r < nrows; ++r) {
            tr->to_float(qout.data() + (size_t) r * rbytes, dqout.data() + (size_t) r * ncols, ncols);
        }
    };

    int failures = 0;
    int passed   = 0;

    // 1. Dense MUL_MAT (T0 v2 + mul_mm_w64 dequantize_words)
    auto check_mm = [&](const char * name, ggml_type t, int64_t k, int64_t m, int64_t n, double tol) {
        std::vector<uint8_t> aq;
        std::vector<float> adq;
        make_quant_and_ref(t, m, k, (uint32_t) (211 + k + m * 7 + n * 19 + (int) t), aq, adq);

        uint32_t st = (uint32_t) (613 + k + m + n * 13);
        std::vector<float> bf((size_t) (k * n));
        for (float & v : bf) {
            v = ((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f;
        }

        ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * a   = ggml_new_tensor_2d(ctx, t, k, m);
        ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        ggml_tensor * out = ggml_mul_mat(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_backend_tensor_set(a, aq.data(), 0, aq.size());
        ggml_backend_tensor_set(b, bf.data(), 0, ggml_nbytes(b));

        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, out);
        ggml_backend_graph_compute(gpu, gf);

        std::vector<float> got((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        double sse = 0.0, ssq = 0.0;
        bool finite = true;
        for (int64_t c = 0; c < n && finite; ++c) {
            const float * bp = bf.data() + (size_t) c * k;
            for (int64_t r = 0; r < m; ++r) {
                const float * ap = adq.data() + (size_t) r * k;
                double ref = 0.0;
                for (int64_t kk = 0; kk < k; ++kk) {
                    ref += (double) ap[kk] * (double) bp[kk];
                }
                const float gv = got[(size_t) (c * m + r)];
                if (!std::isfinite(gv)) {
                    finite = false;
                    break;
                }
                const double d = (double) gv - ref;
                sse += d * d;
                ssq += ref * ref;
            }
        }
        const double nmse = ssq > 0.0 ? sse / ssq : sse;
        const bool ok = finite && nmse <= tol;
        if (!ok) {
            std::printf("C9 w64 MM  %-30s: finite=%d nmse=%.3e (tol=%.1e): FAIL\n", name, (int) finite, nmse, tol);
            failures++;
        } else {
            passed++;
        }
    };

    // 2. MUL_MAT_ID (T0 v2, T1 FM=4 uniform/skewed/masked, T2 TM16/TM32)
    // dmoe_mode: 0 = normal, 1 = narrow DMoE publish (op_params[1]=0), 2 = wide DMoE publish (op_params[1]=1)
    auto check_id = [&](const char * name, ggml_type t, int64_t k, int64_t m, int64_t n_tok,
            int n_exp, int n_used, bool bcast, int skip_mode, bool skewed, int dmoe_mode, double tol) {
        std::vector<uint8_t> aq;
        std::vector<float> adq;
        make_quant_and_ref(t, m * n_exp, k, (uint32_t) (509 + k + m * 3 + n_tok * 11 + (int) t), aq, adq);

        const int64_t b_ne11 = bcast ? 1 : n_used;
        uint32_t st = (uint32_t) (919 + k + m + n_tok * 7 + skip_mode * 37 + (skewed ? 131 : 0));
        std::vector<float> bf((size_t) (k * b_ne11 * n_tok));
        for (float & v : bf) {
            v = ((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f;
        }
        std::vector<int32_t> idv((size_t) (n_used * n_tok));
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            for (int u = 0; u < n_used; ++u) {
                int32_t eid;
                if (skewed) {
                    // concentrate ~80% of slots onto experts 0..2 so FM=4 hits multiple nr=4 blocks plus nr=1..3 tails
                    eid = ((tok * 5 + u) % 5 != 0) ? (int32_t) (u % std::min(n_exp, 3))
                                                   : (int32_t) ((3 + tok + u * 7) % n_exp);
                } else {
                    eid = (int32_t) ((tok * 3 + u * 5) % n_exp);
                }
                if (skip_mode == 2 || (skip_mode == 1 && ((tok + u) % 5 == 0))) {
                    eid = -1;
                }
                idv[(size_t) (tok * n_used + u)] = eid;
            }
        }

        ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * as  = ggml_new_tensor_3d(ctx, t, k, m, n_exp);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, b_ne11, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);

        ggml_backend_tensor_set(as,  aq.data(),  0, aq.size());
        ggml_backend_tensor_set(b,   bf.data(),  0, ggml_nbytes(b));
        ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));
        const bool dmoe_skip = dmoe_mode != 0;
        const float sentinel = dmoe_skip ? 42.25f : std::numeric_limits<float>::quiet_NaN();
        std::vector<float> init_dst((size_t) ggml_nelements(out), sentinel);
        ggml_backend_tensor_set(out, init_dst.data(), 0, ggml_nbytes(out));

        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, out);
        if (dmoe_skip) {
            ids->op = GGML_OP_TOSH_DMOE_PUBLISH;
            std::memset(ids->op_params, 0, sizeof(ids->op_params));
            if (dmoe_mode == 2) {
                ggml_set_op_params_i32(ids, 1, 1);
            }
        }
        ggml_backend_graph_compute(gpu, gf);

        std::vector<float> got((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        double sse = 0.0, ssq = 0.0;
        int bad_skip = 0;
        bool finite  = true;
        for (int64_t tok = 0; tok < n_tok && finite; ++tok) {
            for (int u = 0; u < n_used && finite; ++u) {
                const int32_t eid = idv[(size_t) (tok * n_used + u)];
                const size_t off  = (size_t) ((tok * n_used + u) * m);
                if (eid < 0) {
                    const float exp_v = dmoe_skip ? 42.25f : 0.0f;
                    for (int64_t r = 0; r < m; ++r) {
                        const float gv = got[off + (size_t) r];
                        if (std::isnan(gv) || gv != exp_v) {
                            bad_skip++;
                        }
                    }
                } else {
                    const float * bp = bf.data() + (size_t) (tok * b_ne11 + (bcast ? 0 : u)) * k;
                    for (int64_t r = 0; r < m; ++r) {
                        const float * ap = adq.data() + (size_t) ((int64_t) eid * m + r) * k;
                        double ref = 0.0;
                        for (int64_t kk = 0; kk < k; ++kk) {
                            ref += (double) ap[kk] * (double) bp[kk];
                        }
                        const float gv = got[off + (size_t) r];
                        if (!std::isfinite(gv)) {
                            finite = false;
                            break;
                        }
                        const double d = (double) gv - ref;
                        sse += d * d;
                        ssq += ref * ref;
                    }
                }
            }
        }
        const double nmse = ssq > 0.0 ? sse / ssq : sse;
        const bool ok = finite && bad_skip == 0 && nmse <= tol;
        if (!ok) {
            std::printf("C9 w64 ID  %-30s: finite=%d bad_skip=%d nmse=%.3e: FAIL\n", name, (int) finite, bad_skip, nmse);
            failures++;
        } else {
            passed++;
        }
    };

    // Dense MUL_MAT cases (all 6 T0 v2 sw variants + mul_mm_w64 dequantize_words)
    check_mm("q2k_k256_m17_n1",     GGML_TYPE_Q2_K,  256,  17,   1, 1e-7);
    check_mm("q2k_k1024_m2049_n1",  GGML_TYPE_Q2_K,  1024, 2049, 1, 1e-7); // v2_sw32r4
    check_mm("q2k_k256_m2051_n8",   GGML_TYPE_Q2_K,  256,  2051, 8, 1e-7); // v2_sw16r8 (eff_rows >= 16384)
    check_mm("q2k_k512_m129_n32",   GGML_TYPE_Q2_K,  512,  129, 32, 5e-4);
    check_mm("mxfp4_k32_m17_n1",    GGML_TYPE_MXFP4, 32,   17,   1, 1e-7); // v2_sw8r4
    check_mm("mxfp4_k96_m129_n1",   GGML_TYPE_MXFP4, 96,   129,  1, 1e-7); // v2_sw8r4
    check_mm("mxfp4_k768_m577_n1",  GGML_TYPE_MXFP4, 768,  577,  1, 1e-7); // v2_sw16r4
    check_mm("mxfp4_k1280_m1025_n1",GGML_TYPE_MXFP4, 1280, 1025, 1, 1e-7); // v2_sw32r8
    check_mm("mxfp4_k512_m129_n32", GGML_TYPE_MXFP4, 512,  129, 32, 5e-4);

    // T0 v2 (n=1 and sparse T <= ne02, ne21 <= 32, covering all 6 id v2 sw variants) with masked -1, all -1, and dmoe_skip
    check_id("q2k_t0_m17_skip1",      GGML_TYPE_Q2_K,  512,  17,   1, 8,  4, true,  1, false, 0, 1e-7); // sw16r4
    check_id("q2k_t0_m129_skip2",     GGML_TYPE_Q2_K,  512,  129,  1, 8,  4, false, 2, false, 0, 1e-7);
    check_id("q2k_t0_m513_dmoe",      GGML_TYPE_Q2_K,  1024, 513,  1, 8,  4, false, 1, false, 1, 1e-7); // sw32r4
    check_id("q2k_t0_m513_sw16r8",    GGML_TYPE_Q2_K,  512,  513,  8, 32, 4, true,  1, false, 0, 1e-7); // sw16r8 (eff_rows=16416)
    check_id("q2k_t0_sparse_t16",     GGML_TYPE_Q2_K,  512,  75,   4, 32, 4, true,  1, false, 0, 1e-7);
    check_id("mxfp4_t0_k32_m17",      GGML_TYPE_MXFP4, 32,   17,   1, 8,  4, true,  1, false, 0, 1e-7); // sw8r4
    check_id("mxfp4_t0_k512_m17",     GGML_TYPE_MXFP4, 512,  17,   1, 8,  4, true,  1, false, 0, 1e-7); // sw16r4
    check_id("mxfp4_t0_k96_m129",     GGML_TYPE_MXFP4, 96,   129,  1, 8,  4, false, 2, false, 0, 1e-7);
    check_id("mxfp4_t0_k768_dmoe",    GGML_TYPE_MXFP4, 768,  513,  1, 8,  4, false, 1, false, 1, 1e-7); // sw32r8
    check_id("mxfp4_t0_sparse_t16",   GGML_TYPE_MXFP4, 768,  75,   4, 32, 4, true,  1, false, 0, 1e-7);

    // T1 FM=4 streaming (1.0 < avg <= 2.0 on ne02 <= 64): tiny M=1/3/5, non-divisible M, bcast/per-slot, masked -1, all -1, wide DMoE, skewed, short K
    check_id("q2k_t1_m1_skewed",      GGML_TYPE_Q2_K,  256,  1,    12, 32, 4, true,  1, true,  0, 1e-7);
    check_id("q2k_t1_m5_skewed",      GGML_TYPE_Q2_K,  256,  5,    12, 32, 4, true,  1, true,  0, 1e-7);
    check_id("q2k_t1_m17_bcast",      GGML_TYPE_Q2_K,  256,  17,   12, 32, 4, true,  0, false, 0, 1e-7);
    check_id("q2k_t1_m75_perslot",    GGML_TYPE_Q2_K,  512,  75,   12, 32, 4, false, 1, false, 0, 1e-7);
    check_id("q2k_t1_m129_skewed",    GGML_TYPE_Q2_K,  512,  129,  16, 32, 4, true,  1, true,  0, 1e-7);
    check_id("q2k_t1_m75_alldrop",    GGML_TYPE_Q2_K,  256,  75,   12, 32, 4, true,  2, false, 0, 1e-7);
    check_id("q2k_t1_wide_dmoe",      GGML_TYPE_Q2_K,  256,  33,   12, 32, 4, true,  1, true,  2, 1e-7);
    check_id("mxfp4_t1_k32_m1",       GGML_TYPE_MXFP4, 32,   1,    12, 32, 4, true,  1, true,  0, 1e-7);
    check_id("mxfp4_t1_k64_m5",       GGML_TYPE_MXFP4, 64,   5,    12, 32, 4, true,  1, true,  0, 1e-7);
    check_id("mxfp4_t1_k32_m17",      GGML_TYPE_MXFP4, 32,   17,   12, 32, 4, true,  0, false, 0, 1e-7);
    check_id("mxfp4_t1_k96_m75",      GGML_TYPE_MXFP4, 96,   75,   12, 32, 4, false, 1, false, 0, 1e-7);
    check_id("mxfp4_t1_k512_skewed",  GGML_TYPE_MXFP4, 512,  129,  16, 32, 4, true,  1, true,  0, 1e-7);
    check_id("mxfp4_t1_k768_alldrop", GGML_TYPE_MXFP4, 768,  75,   12, 32, 4, true,  2, false, 0, 1e-7);
    check_id("mxfp4_t1_wide_dmoe",    GGML_TYPE_MXFP4, 96,   33,   12, 32, 4, true,  1, true,  2, 1e-7);
    check_id("mxfp4_t1_widek_n32",    GGML_TYPE_MXFP4, 768,  75,   32, 128, 4, true, 1, true,  0, 1e-7); // ne02>=128, k>=768, 0.25<avg<=1 -> T1 FM=4

    // T2 TM16 (avg=8, 10, plus ne21 > 32 with avg <= 1) and T2 TM32 (avg=16) with non-divisible M, -1 masks, and wide DMoE
    check_id("q2k_tm16_avg8",         GGML_TYPE_Q2_K,  512,  75,   32, 16, 4, true,  1, false, 0, 5e-4);
    check_id("q2k_tm16_wide_dmoe",    GGML_TYPE_Q2_K,  256,  75,   32, 16, 4, true,  1, false, 2, 5e-4);
    check_id("q2k_tm32_avg16",        GGML_TYPE_Q2_K,  512,  75,   64, 16, 4, true,  1, false, 0, 5e-4);
    check_id("mxfp4_tm16_n40_sparse", GGML_TYPE_MXFP4, 256,  75,   40, 128, 1, true, 1, true,  0, 5e-4); // ne21=40 > 32, T=40 <= 128, k<768 -> TM16
    check_id("mxfp4_tm16_avg8",       GGML_TYPE_MXFP4, 512,  75,   32, 16, 4, true,  1, false, 0, 5e-4);
    check_id("mxfp4_tm16_avg10",      GGML_TYPE_MXFP4, 768,  75,   40, 16, 4, false, 1, false, 0, 5e-4);
    check_id("mxfp4_tm32_avg16",      GGML_TYPE_MXFP4, 512,  75,   64, 16, 4, true,  1, false, 0, 5e-4);

    // Unaligned src1 view (data % 16 == 4) must safely bypass v2/T1 float4 loads and fall back cleanly
    for (ggml_type t : { GGML_TYPE_Q2_K, GGML_TYPE_MXFP4 }) {
        const int64_t K = 256, M = 33, n_exp = 16, n_used = 4, n_tok = 12;
        std::vector<uint8_t> aq;
        std::vector<float> adq;
        make_quant_and_ref(t, M * n_exp, K, (uint32_t) (4001 + (int) t), aq, adq);

        uint32_t st = (uint32_t) (4111 + (int) t);
        std::vector<float> bf_raw((size_t) (K * n_tok + 1), 0.0f);
        for (size_t i = 1; i < bf_raw.size(); ++i) {
            bf_raw[i] = ((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f;
        }
        std::vector<int32_t> idv((size_t) (n_used * n_tok));
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            for (int u = 0; u < n_used; ++u) {
                idv[(size_t) (tok * n_used + u)] = (int32_t) ((tok * 3 + u * 5) % n_exp);
            }
        }
        ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
        ggml_tensor * as   = ggml_new_tensor_3d(ctx, t, K, M, n_exp);
        ggml_tensor * braw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, K * n_tok + 1);
        ggml_tensor * b    = ggml_view_3d(ctx, braw, K, 1, n_tok, (size_t) K * sizeof(float), (size_t) K * sizeof(float), sizeof(float));
        ggml_tensor * ids  = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * out  = ggml_mul_mat_id(ctx, as, b, ids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        ggml_backend_tensor_set(as,   aq.data(),     0, aq.size());
        ggml_backend_tensor_set(braw, bf_raw.data(), 0, ggml_nbytes(braw));
        ggml_backend_tensor_set(ids,  idv.data(),    0, ggml_nbytes(ids));

        ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
        ggml_cgraph * gf = ggml_new_graph(ctx_gf);
        ggml_build_forward_expand(gf, out);
        ggml_backend_graph_compute(gpu, gf);

        std::vector<float> got((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
        ggml_free(ctx_gf);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);

        double sse = 0.0, ssq = 0.0;
        bool finite = true;
        for (int64_t tok = 0; tok < n_tok && finite; ++tok) {
            const float * bp = bf_raw.data() + 1 + (size_t) tok * K;
            for (int u = 0; u < n_used && finite; ++u) {
                const int32_t eid = idv[(size_t) (tok * n_used + u)];
                const size_t off  = (size_t) ((tok * n_used + u) * M);
                for (int64_t r = 0; r < M; ++r) {
                    const float * ap = adq.data() + (size_t) ((int64_t) eid * M + r) * K;
                    double ref = 0.0;
                    for (int64_t kk = 0; kk < K; ++kk) {
                        ref += (double) ap[kk] * (double) bp[kk];
                    }
                    const float gv = got[off + (size_t) r];
                    if (!std::isfinite(gv)) { finite = false; break; }
                    const double d = (double) gv - ref;
                    sse += d * d;
                    ssq += ref * ref;
                }
            }
        }
        const double nmse = ssq > 0.0 ? sse / ssq : sse;
        if (!finite || nmse > 5e-4) {
            std::printf("C9 unaligned src1 %-14s   : finite=%d nmse=%.3e: FAIL\n", ggml_type_name(t), (int) finite, nmse);
            failures++;
        } else {
            passed++;
        }
    }

    // 3. Extreme MXFP4 E8M0 exponents (e = 0 subnormal, e = 1, 127, 240 boundary, e = 241, 244 overflow guard)
    // Tests T0 v2 (n_tok=1), T1 FM=4 (n_tok=8, avg=2.0), and T2 TM16 (n_tok=32, avg=8.0)
    {
        const uint8_t exps[6] = { 0u, 1u, 127u, 240u, 241u, 244u };
        const int64_t K = 64, M = 19, n_exp = 16, n_used = 4;
        const size_t tsz = ggml_type_size(GGML_TYPE_MXFP4);
        const int64_t nb = K / 32;
        const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_MXFP4);

        for (uint8_t ev : exps) {
            std::vector<uint8_t> aq((size_t) (M * n_exp * nb) * tsz);
            uint32_t st = 1337u + (uint32_t) ev * 17u;
            for (int64_t b = 0; b < M * n_exp * nb; ++b) {
                uint8_t * p = aq.data() + (size_t) b * tsz;
                p[0] = ev;
                for (size_t j = 1; j < tsz; ++j) {
                    p[j] = (uint8_t) (xorshift(st) & 0xFFu);
                }
            }
            std::vector<float> adq((size_t) (M * n_exp * K));
            const size_t rbytes = ggml_row_size(GGML_TYPE_MXFP4, K);
            for (int64_t r = 0; r < M * n_exp; ++r) {
                tr->to_float(aq.data() + (size_t) r * rbytes, adq.data() + (size_t) r * K, K);
            }
            // Keep y * e2m1_pk2 (scaled by 2^-14) and final outputs well inside normal FP32 range
            const float y_scale = (ev == 0u) ? std::ldexp(1.0f, 120)
                                             : (ev > 200u ? std::ldexp(1.0f, 147 - (int) ev)
                                                          : std::ldexp(1.0f, 127 - (int) ev));
            // Note: T2 TM16 converts dequantized weights to fp16 in shared memory, so skip TM16 for exponents outside fp16 range
            const int64_t tok_counts[3] = { 1, 8, 32 };
            const int n_modes = (ev >= 120u && ev <= 135u) ? 3 : 2;
            for (int mi = 0; mi < n_modes; ++mi) {
                const int64_t n_tok = tok_counts[mi];
                std::vector<float> bf((size_t) (K * n_tok));
                for (float & v : bf) {
                    v = ((((float) (xorshift(st) & 1023u) / 512.0f) - 1.0f)) * y_scale;
                }
                std::vector<int32_t> idv((size_t) (n_used * n_tok));
                for (int64_t tok = 0; tok < n_tok; ++tok) {
                    for (int u = 0; u < n_used; ++u) {
                        idv[(size_t) (tok * n_used + u)] = (int32_t) ((tok * 3 + u * 5) % n_exp);
                    }
                }
                ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead(), nullptr, true });
                ggml_tensor * as  = ggml_new_tensor_3d(ctx, GGML_TYPE_MXFP4, K, M, n_exp);
                ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
                ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
                ggml_backend_tensor_set(as,  aq.data(),  0, aq.size());
                ggml_backend_tensor_set(b,   bf.data(),  0, ggml_nbytes(b));
                ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

                ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
                ggml_cgraph * gf = ggml_new_graph(ctx_gf);
                ggml_build_forward_expand(gf, out);
                ggml_backend_graph_compute(gpu, gf);

                std::vector<float> got((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
                ggml_free(ctx_gf);
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);

                double sse = 0.0, ssq = 0.0;
                bool finite = true;
                for (int64_t tok = 0; tok < n_tok && finite; ++tok) {
                    const float * bp = bf.data() + (size_t) tok * K;
                    for (int u = 0; u < n_used && finite; ++u) {
                        const int32_t eid = idv[(size_t) (tok * n_used + u)];
                        const size_t off  = (size_t) ((tok * n_used + u) * M);
                        for (int64_t r = 0; r < M; ++r) {
                            const float * ap = adq.data() + (size_t) ((int64_t) eid * M + r) * K;
                            double ref = 0.0;
                            for (int64_t kk = 0; kk < K; ++kk) {
                                ref += (double) ap[kk] * (double) bp[kk];
                            }
                            const float gv = got[off + (size_t) r];
                            if (!std::isfinite(gv)) {
                                finite = false;
                                break;
                            }
                            const double d = (double) gv - ref;
                            sse += d * d;
                            ssq += ref * ref;
                        }
                    }
                }
                const double nmse = ssq > 0.0 ? sse / ssq : sse;
                const double tol  = (mi == 2) ? 5e-4 : 1e-6;
                const bool ok = finite && nmse <= tol;
                if (!ok) {
                    std::printf("C9 MXFP4 exp=%u ntok=%lld           : finite=%d nmse=%.3e: FAIL\n",
                        (unsigned) ev, (long long) n_tok, (int) finite, nmse);
                    failures++;
                } else {
                    passed++;
                }
            }
        }
    }

    // 4. Multi-projection moe_cache reuse (MiMo gate(Q2_K)+up(Q2_K)+down(MXFP4) and NemoChonk up(MXFP4)+down(MXFP4))
    {
        struct ffn_case {
            ggml_type w_gu;
            ggml_type w_dn;
            bool      has_gate;
            int64_t   n_exp;
            int64_t   n_used;
            int64_t   n_tok;
            const char * label;
        };
        const ffn_case cases[] = {
            { GGML_TYPE_Q2_K,  GGML_TYPE_MXFP4, true,  32, 4, 16, "MiMo FFN cache T1 FM=4"    },
            { GGML_TYPE_Q2_K,  GGML_TYPE_MXFP4, true,  16, 4, 32, "MiMo FFN cache T2 TM16"    },
            { GGML_TYPE_Q2_K,  GGML_TYPE_MXFP4, true,  16, 4, 64, "MiMo FFN cache T2 TM32"    },
            { GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, false, 32, 4,  4, "NemoChonk FFN T0 sparse"   },
            { GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, false, 32, 4, 16, "NemoChonk FFN cache T1"    },
            { GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, false, 16, 4, 40, "NemoChonk FFN cache TM16"  },
        };
        for (const auto & fc : cases) {
            const int64_t D = 256, H = 256;
            std::vector<int32_t> idv((size_t) (fc.n_used * fc.n_tok));
            for (int64_t t = 0; t < fc.n_tok; ++t) {
                for (int64_t u = 0; u < fc.n_used; ++u) {
                    idv[(size_t) (t * fc.n_used + u)] = (t + u) % 9 == 0 ? -1 : (int32_t) ((t * 5 + u * 3) % fc.n_exp);
                }
            }
            auto eval_ffn = [&](ggml_backend_t backend) {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * x   = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, D, 1, fc.n_tok);
                ggml_tensor * wg  = fc.has_gate ? ggml_new_tensor_3d(ctx_in, fc.w_gu, D, H, fc.n_exp) : nullptr;
                ggml_tensor * wu  = ggml_new_tensor_3d(ctx_in, fc.w_gu, D, H, fc.n_exp);
                ggml_tensor * wd  = ggml_new_tensor_3d(ctx_in, fc.w_dn, H, D, fc.n_exp);
                ggml_tensor * ids = ggml_new_tensor_2d(ctx_in, GGML_TYPE_I32, fc.n_used, fc.n_tok);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_tensor_det(x,  17);
                if (wg) { fill_tensor_det(wg, 29); }
                fill_tensor_det(wu, 31);
                fill_tensor_det(wd, 41);
                ggml_backend_tensor_set(ids, idv.data(), 0, ggml_nbytes(ids));

                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * u   = ggml_mul_mat_id(ctx, wu, x, ids);
                ggml_tensor * act = nullptr;
                if (fc.has_gate) {
                    ggml_tensor * g = ggml_mul_mat_id(ctx, wg, x, ids);
                    act = ggml_swiglu_split(ctx, g, u);
                } else {
                    act = ggml_sqr(ctx, ggml_relu(ctx, u));
                }
                ggml_tensor * out = ggml_mul_mat_id(ctx, wd, act, ids);
                ggml_cgraph * gf  = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                ggml_backend_graph_compute(backend, gf);

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };
            const auto got = eval_ffn(gpu);
            const auto ref = eval_ffn(cpu);
            double sse = 0.0, ssq = 0.0;
            bool finite = true;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) { finite = false; break; }
                const double d = (double) got[i] - (double) ref[i];
                sse += d * d;
                ssq += (double) ref[i] * (double) ref[i];
            }
            const double nmse = ssq > 0.0 ? sse / ssq : sse;
            const bool ok = finite && nmse <= 1e-3;
            if (!ok) {
                std::printf("C9 FFN %-34s: finite=%d nmse=%.3e: FAIL\n", fc.label, (int) finite, nmse);
                failures++;
            } else {
                passed++;
            }
        }
    }

    std::printf("C9 Q2_K/MXFP4 w64 cases            : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return failures;
}

static int run_nemochonk_fusion_cases() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        std::printf("NemoChonk HC3/RELU_CLAMP_SQR cases : SKIP (no GPU)\n");
        return 0;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!gpu || !cpu) {
        if (gpu) { ggml_backend_free(gpu); }
        if (cpu) { ggml_backend_free(cpu); }
        std::printf("NemoChonk HC3/RELU_CLAMP_SQR cases : SKIP (backend init failed)\n");
        return 0;
    }

    auto * reg = ggml_backend_dev_backend_reg(dev);
    using fusion_get_t         = void * (*)(ggml_backend_dev_t);
    using fusion_stats_init_t  = void (*)(void *);
    using fusion_stats_reset_t = void (*)(void *);
    using fusion_stats_get_t   = int (*)(void *, const char **, uint64_t *, int);
    auto api_get         = (fusion_get_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_get");
    auto api_stats_init  = (fusion_stats_init_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_init");
    auto api_stats_reset = (fusion_stats_reset_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_reset");
    auto api_stats_get   = (fusion_stats_get_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_get");
    void * finfo = api_get ? api_get(dev) : nullptr;
    if (finfo && api_stats_init) {
        api_stats_init(finfo);
    }

    auto reset_stats = [&]() {
        if (finfo && api_stats_reset) {
            api_stats_reset(finfo);
        }
    };
    auto get_stat = [&](const char * label) -> uint64_t {
        if (!finfo || !api_stats_get) {
            return 0;
        }
        const int nf = api_stats_get(finfo, nullptr, nullptr, 0);
        std::vector<const char *> labels((size_t) nf, nullptr);
        std::vector<uint64_t> counts((size_t) nf, 0);
        api_stats_get(finfo, labels.data(), counts.data(), nf);
        uint64_t sum = 0;
        for (int k = 0; k < nf; ++k) {
            if (labels[(size_t) k] && std::strcmp(labels[(size_t) k], label) == 0) {
                sum += counts[(size_t) k];
            }
        }
        return sum;
    };

    auto fill_det = [](ggml_tensor * t, uint32_t seed, float scale = 1.0f) {
        std::vector<float> buf((size_t) ggml_nelements(t));
        uint32_t s = seed;
        for (size_t i = 0; i < buf.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            buf[i] = (((float) (s >> 8) / 8388608.0f) - 1.0f) * scale;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
    };

    auto max_diff = [](const std::vector<float> & a, const std::vector<float> & b) -> float {
        if (a.size() != b.size()) {
            return 1e9f;
        }
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                return 1e9f;
            }
            md = std::max(md, std::fabs(a[i] - b[i]));
        }
        return md;
    };

    int passed = 0;
    int failures = 0;

    // 1. HC3_WRITE: both operand orders, scalar/c4/non-mult4/N=1, toggle disable, adversarial guards
    {
        struct hc3_write_case {
            int64_t N;
            bool    u_first;
            bool    use_extra_m;
            bool    non_contig_u;
            bool    hc4_streams;
            bool    disable_env;
            bool    expect_fused;
            const char * label;
        };
        const hc3_write_case cases[] = {
            { 3072,     true,  false, false, false, false, true,  "HC3_WRITE decode N=3072 u-first"        },
            { 3072,     false, false, false, false, false, true,  "HC3_WRITE decode N=3072 mix-first"      },
            { 3072 * 8, true,  false, false, false, false, true,  "HC3_WRITE prefill c4 N=24576 u-first"   },
            { 3072 * 8, false, false, false, false, false, true,  "HC3_WRITE prefill c4 N=24576 mix-first" },
            { 77,       true,  false, false, false, false, true,  "HC3_WRITE non-mult4 N=77"               },
            { 1,        true,  false, false, false, false, true,  "HC3_WRITE N=1 boundary"                 },
            { 3072,     true,  false, false, false, true,  false, "HC3_WRITE TOSH_HC3_FUSE_DISABLE=1"      },
            { 256,      true,  true,  false, false, false, false, "HC3_WRITE guard: extra use of m_u"      },
            { 256,      true,  false, true,  false, false, false, "HC3_WRITE guard: non-contig u view"     },
            { 256,      true,  false, false, true,  false, false, "HC3_WRITE guard: HC=4 streams"          },
        };
        for (const auto & tc : cases) {
            const int64_t S = tc.hc4_streams ? 4 : 3;
            auto eval_case = [&](ggml_backend_t backend, uint64_t * hits_out) {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * mix     = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, S, S);
                ggml_tensor * streams = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, S, tc.N);
                ggml_tensor * weights = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, S);
                ggml_tensor * upd_raw = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.non_contig_u ? 2 : 1, tc.N);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_det(mix,     101, 0.7f);
                fill_det(streams, 202, 1.5f);
                fill_det(weights, 303, 0.8f);
                fill_det(upd_raw, 404, 1.2f);

                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * w = ggml_reshape_2d(ctx, weights, 1, S);
                ggml_tensor * u = tc.non_contig_u
                    ? ggml_view_2d(ctx, upd_raw, 1, tc.N, upd_raw->nb[1], 0)
                    : ggml_reshape_2d(ctx, upd_raw, 1, tc.N);
                ggml_tensor * m_u   = ggml_mul_mat(ctx, w, u);
                ggml_tensor * m_mix = ggml_mul_mat(ctx, mix, streams);
                ggml_tensor * add   = tc.u_first ? ggml_add(ctx, m_u, m_mix) : ggml_add(ctx, m_mix, m_u);
                ggml_tensor * out   = tc.use_extra_m ? ggml_add(ctx, add, m_u) : add;

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                if (hits_out) { reset_stats(); }
                ggml_backend_graph_compute(backend, gf);
                if (hits_out) { *hits_out = get_stat("MUL_MAT+MUL_MAT+ADD"); }

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };

            if (tc.disable_env) { setenv("TOSH_HC3_FUSE_DISABLE", "1", 1); }
            uint64_t hits = 0;
            const auto got = eval_case(gpu, &hits);
            if (tc.disable_env) { unsetenv("TOSH_HC3_FUSE_DISABLE"); }
            const auto ref = eval_case(cpu, nullptr);
            const float md = max_diff(got, ref);
            const bool hits_ok = tc.expect_fused ? (hits >= 1) : (hits == 0);
            const bool ok = hits_ok && md <= 1e-5f;
            if (!ok) {
                std::printf("NemoChonk %-42s: hits=%llu (exp=%d) max_diff=%.3e: FAIL\n",
                        tc.label, (unsigned long long) hits, (int) tc.expect_fused, md);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 2. HC3_READ_NORM: decode/prefill/cache-overflow/non-mult4/small/per-row norm/toggle/guards
    {
        struct hc3_read_case {
            int64_t ne0;
            int64_t ne1;
            bool    per_row_norm;
            bool    use_extra_rms;
            bool    self_mul;
            bool    hc4_streams;
            bool    disable_env;
            bool    expect_fused;
            const char * label;
        };
        const hc3_read_case cases[] = {
            { 3072, 1, false, false, false, false, false, true,  "HC3_READ_NORM decode ne0=3072 T=1"       },
            { 3072, 8, false, false, false, false, false, true,  "HC3_READ_NORM prefill ne0=3072 T=8"      },
            { 5120, 3, false, false, false, false, false, true,  "HC3_READ_NORM uncached ne0=5120 T=3"     },
            { 77,   4, false, false, false, false, false, true,  "HC3_READ_NORM non-mult4 ne0=77 T=4"      },
            { 16,   2, false, false, false, false, false, true,  "HC3_READ_NORM small 1sg ne0=16 T=2"      },
            { 256,  4, true,  false, false, false, false, true,  "HC3_READ_NORM per-row norm ne1=T"        },
            { 3072, 2, false, false, false, false, true,  false, "HC3_READ_NORM TOSH_HC3_FUSE_DISABLE=1"   },
            { 256,  2, false, true,  false, false, false, false, "HC3_READ_NORM guard: extra use of rms"   },
            { 256,  2, false, false, true,  false, false, false, "HC3_READ_NORM guard: mul(rms, rms)"      },
            { 256,  2, false, false, false, true,  false, false, "HC3_READ_NORM guard: HC=4 streams"       },
        };
        for (const auto & tc : cases) {
            const int64_t S = tc.hc4_streams ? 4 : 3;
            auto eval_case = [&](ggml_backend_t backend, uint64_t * hits_out) {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * weights = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, S);
                ggml_tensor * streams = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, S, tc.ne0 * tc.ne1);
                ggml_tensor * norm    = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.ne0, tc.per_row_norm ? tc.ne1 : 1);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_det(weights, 501, 0.9f);
                fill_det(streams, 602, 1.7f);
                fill_det(norm,    703, 1.1f);

                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * sum = ggml_mul_mat(ctx, weights, streams);
                ggml_tensor * rms = ggml_rms_norm(ctx, ggml_reshape_2d(ctx, sum, tc.ne0, tc.ne1), 1e-5f);
                ggml_tensor * mul = tc.self_mul ? ggml_mul(ctx, rms, rms) : ggml_mul(ctx, rms, norm);
                ggml_tensor * out = tc.use_extra_rms ? ggml_add(ctx, mul, rms) : mul;

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                if (hits_out) { reset_stats(); }
                ggml_backend_graph_compute(backend, gf);
                if (hits_out) { *hits_out = get_stat("MUL_MAT+RMS_NORM+MUL"); }

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };

            if (tc.disable_env) { setenv("TOSH_HC3_FUSE_DISABLE", "1", 1); }
            uint64_t hits = 0;
            const auto got = eval_case(gpu, &hits);
            if (tc.disable_env) { unsetenv("TOSH_HC3_FUSE_DISABLE"); }
            const auto ref = eval_case(cpu, nullptr);
            const float md = max_diff(got, ref);
            const bool hits_ok = tc.expect_fused ? (hits >= 1) : (hits == 0);
            const bool ok = hits_ok && md <= 1e-5f;
            if (!ok) {
                std::printf("NemoChonk %-42s: hits=%llu (exp=%d) max_diff=%.3e: FAIL\n",
                        tc.label, (unsigned long long) hits, (int) tc.expect_fused, md);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 3. RELU_CLAMP_SQR: decode/prefill/non-mult4/toggle/guards
    {
        struct rcs_case {
            int64_t ne0;
            int64_t ne1;
            int64_t ne2;
            float   limit;
            float   bias;
            bool    use_extra_relu;
            bool    wrong_unary;
            bool    disable_env;
            bool    expect_fused;
            const char * label;
        };
        const rcs_case cases[] = {
            { 1024, 10, 1, 16.0f, 0.0f, false, false, false, true,  "RELU_CLAMP_SQR MoE decode [1024,10,1]"   },
            { 1024, 10, 8, 16.0f, 0.0f, false, false, false, true,  "RELU_CLAMP_SQR MoE prefill [1024,10,8]"  },
            { 77,   5,  1, 7.5f,  0.0f, false, false, false, true,  "RELU_CLAMP_SQR non-mult4 [77,5,1]"       },
            { 1024, 4,  1, 16.0f, 0.0f, false, false, true,  false, "RELU_CLAMP_SQR DISABLE toggle"           },
            { 256,  4,  1, 16.0f, 0.5f, false, false, false, false, "RELU_CLAMP_SQR guard: non-zero bias"     },
            { 256,  4,  1, 16.0f, 0.0f, true,  false, false, false, "RELU_CLAMP_SQR guard: extra use of relu" },
            { 256,  4,  1, 16.0f, 0.0f, false, true,  false, false, "RELU_CLAMP_SQR guard: sigmoid not tanh"  },
        };
        for (const auto & tc : cases) {
            auto eval_case = [&](ggml_backend_t backend, uint64_t * hits_out) {
                ggml_context * ctx_in = graph_ctx(8);
                ggml_tensor * x = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, tc.ne0, tc.ne1, tc.ne2);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_det(x, 808, 25.0f);

                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * s1  = tc.bias != 0.0f ? ggml_scale_bias(ctx, x, 1.0f / tc.limit, tc.bias)
                                                    : ggml_scale(ctx, x, 1.0f / tc.limit);
                ggml_tensor * u1  = tc.wrong_unary ? ggml_sigmoid(ctx, s1) : ggml_tanh(ctx, s1);
                ggml_tensor * s2  = ggml_scale(ctx, u1, tc.limit);
                ggml_tensor * rl  = ggml_relu(ctx, s2);
                ggml_tensor * sq  = ggml_sqr(ctx, rl);
                ggml_tensor * out = tc.use_extra_relu ? ggml_add(ctx, sq, rl) : sq;

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                if (hits_out) { reset_stats(); }
                ggml_backend_graph_compute(backend, gf);
                if (hits_out) { *hits_out = get_stat("SCALE+UNARY+SCALE+UNARY+SQR"); }

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };

            if (tc.disable_env) { setenv("TOSH_RELU_CLAMP_SQR_DISABLE", "1", 1); }
            uint64_t hits = 0;
            const auto got = eval_case(gpu, &hits);
            if (tc.disable_env) { unsetenv("TOSH_RELU_CLAMP_SQR_DISABLE"); }
            const auto ref = eval_case(cpu, nullptr);
            const float md = max_diff(got, ref);
            const bool hits_ok = tc.expect_fused ? (hits >= 1) : (hits == 0);
            const bool ok = hits_ok && md <= 1e-4f;
            if (!ok) {
                std::printf("NemoChonk %-42s: hits=%llu (exp=%d) max_diff=%.3e: FAIL\n",
                        tc.label, (unsigned long long) hits, (int) tc.expect_fused, md);
                failures++;
            } else {
                passed++;
            }
        }
    }

    // 4. End-to-end chained HC=3 block: HC3_READ_NORM -> RELU_CLAMP_SQR -> HC3_WRITE
    {
        const int64_t ne0 = 3072, ne1 = 6;
        auto eval_chain = [&](ggml_backend_t backend, uint64_t * h_r, uint64_t * h_a, uint64_t * h_w) {
            ggml_context * ctx_in = graph_ctx(16);
            ggml_tensor * streams = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 3, ne0 * ne1);
            ggml_tensor * w_read  = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 3);
            ggml_tensor * norm    = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, ne0);
            ggml_tensor * mix     = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 3, 3);
            ggml_tensor * w_write = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 3);
            ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
            fill_det(streams, 901, 1.5f);
            fill_det(w_read,  902, 0.8f);
            fill_det(norm,    903, 1.0f);
            fill_det(mix,     904, 0.6f);
            fill_det(w_write, 905, 0.7f);

            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * sum = ggml_mul_mat(ctx, w_read, streams);
            ggml_tensor * x   = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_2d(ctx, sum, ne0, ne1), 1e-5f), norm);
            ggml_tensor * act = ggml_sqr(ctx, ggml_relu(ctx, ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f / 16.0f)), 16.0f)));
            ggml_tensor * out = ggml_add(ctx,
                    ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w_write, 1, 3), ggml_reshape_2d(ctx, act, 1, ne0 * ne1)),
                    ggml_mul_mat(ctx, mix, streams));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            ggml_gallocr_alloc_graph(galloc, gf);
            if (h_r) { reset_stats(); }
            ggml_backend_graph_compute(backend, gf);
            if (h_r) { *h_r = get_stat("MUL_MAT+RMS_NORM+MUL"); }
            if (h_a) { *h_a = get_stat("SCALE+UNARY+SCALE+UNARY+SQR"); }
            if (h_w) { *h_w = get_stat("MUL_MAT+MUL_MAT+ADD"); }

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
            ggml_backend_buffer_free(buf_in);
            ggml_free(ctx_in);
            return res;
        };

        uint64_t hr = 0, ha = 0, hw = 0;
        const auto got = eval_chain(gpu, &hr, &ha, &hw);
        const auto ref = eval_chain(cpu, nullptr, nullptr, nullptr);
        const float md = max_diff(got, ref);
        const bool ok = hr == 1 && ha == 1 && hw == 1 && md <= 1e-4f;
        if (!ok) {
            std::printf("NemoChonk chained HC3 block              : hits=(%llu,%llu,%llu) max_diff=%.3e: FAIL\n",
                    (unsigned long long) hr, (unsigned long long) ha, (unsigned long long) hw, md);
            failures++;
        } else {
            passed++;
        }
    }

    // 5. Adversarial edge cases: elided-operand aliasing, operand swap, no-reshape, unaligned views, overlap
    {
        // 5a. HC3_READ_NORM guard: mul(rms, sum_v) and mul(rms, mm) must NOT fuse (elided operand)
        for (int variant = 0; variant < 2; ++variant) {
            const int64_t ne0 = variant == 0 ? 64 : 1;
            const int64_t ne1 = variant == 0 ? 4  : 64;
            const char * label = variant == 0 ? "HC3_READ_NORM guard: mul(rms, sum_v)"
                                              : "HC3_READ_NORM guard: mul(rms, mm)";
            auto eval_elided = [&](ggml_backend_t backend, uint64_t * hits_out) {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * weights = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 3);
                ggml_tensor * streams = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 3, ne0 * ne1);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_det(weights, 1101 + variant, 0.9f);
                fill_det(streams, 1201 + variant, 1.5f);

                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * sum   = ggml_mul_mat(ctx, weights, streams);
                ggml_tensor * sum_v = variant == 0 ? ggml_reshape_2d(ctx, sum, ne0, ne1) : sum;
                ggml_tensor * rms   = ggml_rms_norm(ctx, sum_v, 1e-5f);
                ggml_tensor * mul   = ggml_mul(ctx, rms, sum_v);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, mul);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                if (hits_out) { reset_stats(); }
                ggml_backend_graph_compute(backend, gf);
                if (hits_out) { *hits_out = get_stat("MUL_MAT+RMS_NORM+MUL"); }

                std::vector<float> res((size_t) ggml_nelements(mul));
                ggml_backend_tensor_get(mul, res.data(), 0, ggml_nbytes(mul));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };
            uint64_t hits = 0;
            const auto got = eval_elided(gpu, &hits);
            const auto ref = eval_elided(cpu, nullptr);
            const float md = max_diff(got, ref);
            const bool ok = hits == 0 && md <= 1e-5f;
            if (!ok) {
                std::printf("NemoChonk %-42s: hits=%llu (exp=0) max_diff=%.3e: FAIL\n",
                        label, (unsigned long long) hits, md);
                failures++;
            } else {
                passed++;
            }
        }

        // 5b. HC3_READ_NORM: swapped mul(norm, rms), no-reshape ne0=1, unaligned views + strided norm, mul_inplace overlap guard
        struct hc3_read_adv {
            int64_t ne0;
            int64_t ne1;
            bool    swap_mul;
            bool    no_reshape;
            bool    unaligned;
            bool    inplace_norm;
            bool    expect_fused;
            const char * label;
        };
        const hc3_read_adv r_adv[] = {
            { 256, 4, true,  false, false, false, true,  "HC3_READ_NORM swapped mul(norm, rms)"     },
            { 1,  64, false, true,  false, false, true,  "HC3_READ_NORM no-reshape ne0=1"           },
            { 256, 4, false, false, true,  false, true,  "HC3_READ_NORM unaligned views + strided"  },
            { 256, 4, false, false, false, true,  false, "HC3_READ_NORM guard: mul_inplace(norm)"   },
        };
        for (const auto & tc : r_adv) {
            auto eval_adv = [&](ggml_backend_t backend, uint64_t * hits_out) {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * weights = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 3);
                ggml_tensor * s_raw   = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 3 * tc.ne0 * tc.ne1 + 4);
                ggml_tensor * n_raw   = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, tc.ne0 + (tc.unaligned ? 1 : 0), tc.ne1);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_det(weights, 1301, 0.9f);
                fill_det(s_raw,   1302, 1.5f);
                fill_det(n_raw,   1303, 1.1f);

                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * streams = tc.unaligned
                    ? ggml_view_2d(ctx, s_raw, 3, tc.ne0 * tc.ne1, 3 * sizeof(float), sizeof(float))
                    : ggml_view_2d(ctx, s_raw, 3, tc.ne0 * tc.ne1, 3 * sizeof(float), 0);
                ggml_tensor * norm = tc.unaligned
                    ? ggml_view_2d(ctx, n_raw, tc.ne0, tc.ne1, n_raw->nb[1], sizeof(float))
                    : ggml_view_2d(ctx, n_raw, tc.ne0, tc.ne1, n_raw->nb[1], 0);
                ggml_tensor * sum   = ggml_mul_mat(ctx, weights, streams);
                ggml_tensor * sum_v = tc.no_reshape ? sum : ggml_reshape_2d(ctx, sum, tc.ne0, tc.ne1);
                ggml_tensor * rms   = ggml_rms_norm(ctx, sum_v, 1e-5f);
                ggml_tensor * mul   = tc.inplace_norm
                    ? ggml_mul_inplace(ctx, norm, rms)
                    : (tc.swap_mul ? ggml_mul(ctx, norm, rms) : ggml_mul(ctx, rms, norm));

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, mul);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                if (hits_out) { reset_stats(); }
                ggml_backend_graph_compute(backend, gf);
                if (hits_out) { *hits_out = get_stat("MUL_MAT+RMS_NORM+MUL"); }

                std::vector<float> res((size_t) ggml_nelements(mul));
                ggml_backend_tensor_get(mul, res.data(), 0, ggml_nbytes(mul));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };
            uint64_t hits = 0;
            const auto got = eval_adv(gpu, &hits);
            const auto ref = eval_adv(cpu, nullptr);
            const float md = max_diff(got, ref);
            const bool hits_ok = tc.expect_fused ? (hits >= 1) : (hits == 0);
            const bool ok = hits_ok && md <= 1e-5f;
            if (!ok) {
                std::printf("NemoChonk %-42s: hits=%llu (exp=%d) max_diff=%.3e: FAIL\n",
                        tc.label, (unsigned long long) hits, (int) tc.expect_fused, md);
                failures++;
            } else {
                passed++;
            }
        }

        // 5c. HC3_WRITE: unaligned views with N=16384 (c4 scalar fallback), exact in-place over streams, shifted-overlap reject
        {
            const int64_t N = 16384;
            auto eval_unaligned_w = [&](ggml_backend_t backend, uint64_t * hits_out) {
                ggml_context * ctx_in = graph_ctx(16);
                ggml_tensor * mix     = ggml_new_tensor_2d(ctx_in, GGML_TYPE_F32, 3, 3);
                ggml_tensor * s_raw   = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 3 * N + 4);
                ggml_tensor * weights = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, 3);
                ggml_tensor * u_raw   = ggml_new_tensor_1d(ctx_in, GGML_TYPE_F32, N + 4);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_det(mix,     1401, 0.7f);
                fill_det(s_raw,   1402, 1.5f);
                fill_det(weights, 1403, 0.8f);
                fill_det(u_raw,   1404, 1.2f);

                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * streams = ggml_view_2d(ctx, s_raw, 3, N, 3 * sizeof(float), sizeof(float));
                ggml_tensor * w       = ggml_reshape_2d(ctx, weights, 1, 3);
                ggml_tensor * u       = ggml_view_2d(ctx, u_raw, 1, N, sizeof(float), sizeof(float));
                ggml_tensor * add     = ggml_add(ctx, ggml_mul_mat(ctx, w, u), ggml_mul_mat(ctx, mix, streams));

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, add);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                if (hits_out) { reset_stats(); }
                ggml_backend_graph_compute(backend, gf);
                if (hits_out) { *hits_out = get_stat("MUL_MAT+MUL_MAT+ADD"); }

                std::vector<float> res((size_t) ggml_nelements(add));
                ggml_backend_tensor_get(add, res.data(), 0, ggml_nbytes(add));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };
            uint64_t hits = 0;
            const auto got = eval_unaligned_w(gpu, &hits);
            const auto ref = eval_unaligned_w(cpu, nullptr);
            const float md = max_diff(got, ref);
            const bool ok = hits == 1 && md <= 1e-5f;
            if (!ok) {
                std::printf("NemoChonk %-42s: hits=%llu (exp=1) max_diff=%.3e: FAIL\n",
                        "HC3_WRITE unaligned c4 fallback N=16384", (unsigned long long) hits, md);
                failures++;
            } else {
                passed++;
            }

            // Exact in-place add->data == streams->data (must fuse + match CPU) vs shifted overlap (must reject)
            const int64_t N_ov = 1024;
            ggml_context * ctx = graph_ctx(32);
            ggml_tensor * mix     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 3);
            ggml_tensor * s_pad   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3 * N_ov + 12);
            ggml_tensor * weights = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
            ggml_tensor * u_in    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, N_ov);
            ggml_tensor * streams = ggml_view_2d(ctx, s_pad, 3, N_ov, 3 * sizeof(float), 0);
            ggml_tensor * m_u     = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, weights, 1, 3), u_in);
            ggml_tensor * m_mix   = ggml_mul_mat(ctx, mix, streams);
            ggml_tensor * add     = ggml_add(ctx, m_u, m_mix);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            fill_det(mix,     1451, 0.7f);
            fill_det(s_pad,   1452, 1.5f);
            fill_det(weights, 1453, 0.8f);
            fill_det(u_in,    1454, 1.2f);
            std::vector<float> h_mix(9), h_s((size_t) (3 * N_ov)), h_w(3), h_u((size_t) N_ov);
            ggml_backend_tensor_get(mix,     h_mix.data(), 0, ggml_nbytes(mix));
            ggml_backend_tensor_get(streams, h_s.data(),   0, ggml_nbytes(streams));
            ggml_backend_tensor_get(weights, h_w.data(),   0, ggml_nbytes(weights));
            ggml_backend_tensor_get(u_in,    h_u.data(),   0, ggml_nbytes(u_in));

            ggml_context * ctx_gf = ggml_init({ ggml_graph_overhead(), nullptr, true });
            ggml_cgraph * gf = ggml_new_graph(ctx_gf);
            ggml_build_forward_expand(gf, add);

            void * saved_data = add->data;
            // Shifted overlap: must NOT fuse
            add->data = (char *) streams->data + 12;
            const ggml_metal_fusion * f_shift = fusion_at_mode(gf, m_u, GGML_METAL_FUSION_FULL);
            const bool ok_shift = f_shift == nullptr || ggml_metal_fusion_get_id(f_shift) != GGML_METAL_FUSION_HC3_WRITE;
            // Exact in-place over streams: must fuse AND produce exact values
            add->data = streams->data;
            reset_stats();
            ggml_backend_graph_compute(gpu, gf);
            const uint64_t h_inp = get_stat("MUL_MAT+MUL_MAT+ADD");
            std::vector<float> got_inp((size_t) (3 * N_ov));
            ggml_backend_tensor_get(add, got_inp.data(), 0, ggml_nbytes(add));
            add->data = saved_data;

            std::vector<float> ref_inp((size_t) (3 * N_ov));
            for (int64_t i = 0; i < N_ov; ++i) {
                const float s0 = h_s[(size_t) (3 * i + 0)];
                const float s1 = h_s[(size_t) (3 * i + 1)];
                const float s2 = h_s[(size_t) (3 * i + 2)];
                const float ui = h_u[(size_t) i];
                for (int r = 0; r < 3; ++r) {
                    ref_inp[(size_t) (3 * i + r)] = h_mix[(size_t) (3 * r + 0)] * s0 +
                                                    h_mix[(size_t) (3 * r + 1)] * s1 +
                                                    h_mix[(size_t) (3 * r + 2)] * s2 +
                                                    h_w[(size_t) r] * ui;
                }
            }
            const float md_inp = max_diff(got_inp, ref_inp);
            const bool ok_ov = ok_shift && h_inp == 1 && md_inp <= 1e-5f;
            if (!ok_ov) {
                std::printf("NemoChonk %-42s: shift_rej=%d inp_hits=%llu max_diff=%.3e: FAIL\n",
                        "HC3_WRITE exact-inplace + shift-reject", (int) ok_shift, (unsigned long long) h_inp, md_inp);
                failures++;
            } else {
                passed++;
            }
            ggml_free(ctx_gf);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }

        // 5d. RELU_CLAMP_SQR: non-contiguous strided src0 (aligned & unaligned) and large >= 32768 (is_cnt == false)
        struct rcs_adv {
            int64_t ne0;
            int64_t ne1;
            int64_t ne2;
            int64_t pad0;
            int64_t offs_f;
            const char * label;
        };
        const rcs_adv rcs_adv_cases[] = {
            { 128, 8,  2, 4, 0, "RELU_CLAMP_SQR strided aligned c4"     },
            { 128, 8,  2, 3, 1, "RELU_CLAMP_SQR strided unaligned"      },
            { 1024, 10, 4, 0, 0, "RELU_CLAMP_SQR large >=32768 3D path" },
        };
        for (const auto & tc : rcs_adv_cases) {
            auto eval_rcs_adv = [&](ggml_backend_t backend, uint64_t * hits_out) {
                ggml_context * ctx_in = graph_ctx(8);
                ggml_tensor * raw = ggml_new_tensor_3d(ctx_in, GGML_TYPE_F32, tc.ne0 + tc.pad0 + tc.offs_f, tc.ne1, tc.ne2);
                ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, backend);
                fill_det(raw, 1501, 25.0f);

                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * x = (tc.pad0 > 0 || tc.offs_f > 0)
                    ? ggml_view_3d(ctx, raw, tc.ne0, tc.ne1, tc.ne2, raw->nb[1], raw->nb[2], (size_t) tc.offs_f * sizeof(float))
                    : raw;
                ggml_tensor * out = ggml_sqr(ctx, ggml_relu(ctx, ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f / 16.0f)), 16.0f)));

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(galloc, gf);
                if (hits_out) { reset_stats(); }
                ggml_backend_graph_compute(backend, gf);
                if (hits_out) { *hits_out = get_stat("SCALE+UNARY+SCALE+UNARY+SQR"); }

                std::vector<float> res((size_t) ggml_nelements(out));
                ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                ggml_backend_buffer_free(buf_in);
                ggml_free(ctx_in);
                return res;
            };
            uint64_t hits = 0;
            const auto got = eval_rcs_adv(gpu, &hits);
            const auto ref = eval_rcs_adv(cpu, nullptr);
            const float md = max_diff(got, ref);
            const bool ok = hits == 1 && md <= 1e-4f;
            if (!ok) {
                std::printf("NemoChonk %-42s: hits=%llu (exp=1) max_diff=%.3e: FAIL\n",
                        tc.label, (unsigned long long) hits, md);
                failures++;
            } else {
                passed++;
            }
        }
    }

    std::printf("NemoChonk HC3/RELU_CLAMP_SQR cases : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return failures;
}

static int run_p1_1_add_rms_mul_cases() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev || !cpu_dev) {
        std::printf("P1-1 ADD+RMS_NORM+MUL: no GPU/CPU device, skipped\n");
        return 0;
    }

    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    GGML_ASSERT(gpu && cpu);

    ggml_metal_device_t mdev = (ggml_metal_device_t) dev->context;
    auto * reg = ggml_backend_dev_backend_reg(dev);
    using fusion_get_t         = void * (*)(ggml_backend_dev_t);
    using fusion_stats_init_t  = void (*)(void *);
    using fusion_stats_reset_t = void (*)(void *);
    using fusion_stats_get_t   = int (*)(void *, const char **, uint64_t *, int);
    using fusion_set_en_t      = void (*)(void *, bool);
    auto api_get         = (fusion_get_t)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_get");
    auto api_stats_init  = (fusion_stats_init_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_init");
    auto api_stats_reset = (fusion_stats_reset_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_reset");
    auto api_stats_get   = (fusion_stats_get_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_get");
    auto api_set_en      = (fusion_set_en_t)      ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_set_enabled");
    void * finfo = api_get ? api_get(dev) : nullptr;
    if (finfo && api_stats_init) {
        api_stats_init(finfo);
    }

    const char * old_dis = std::getenv("TOSH_ADD_RMS_MUL_DISABLE");
    const char * old_max = std::getenv("TOSH_ADD_RMS_MUL_MAX_ROWS");
    const std::string saved_dis = old_dis ? old_dis : "";
    const std::string saved_max = old_max ? old_max : "";
    unsetenv("TOSH_ADD_RMS_MUL_DISABLE");
    unsetenv("TOSH_ADD_RMS_MUL_MAX_ROWS");

    auto restore_env = [&]() {
        if (old_dis) { setenv("TOSH_ADD_RMS_MUL_DISABLE", saved_dis.c_str(), 1); } else { unsetenv("TOSH_ADD_RMS_MUL_DISABLE"); }
        if (old_max) { setenv("TOSH_ADD_RMS_MUL_MAX_ROWS", saved_max.c_str(), 1); } else { unsetenv("TOSH_ADD_RMS_MUL_MAX_ROWS"); }
    };

    auto reset_hits = [&]() {
        if (finfo && api_stats_reset) {
            api_stats_reset(finfo);
        }
    };
    auto get_hits = [&]() -> uint64_t {
        if (!finfo || !api_stats_get) {
            return 0;
        }
        const int n = api_stats_get(finfo, nullptr, nullptr, 0);
        std::vector<const char *> labels((size_t) n, nullptr);
        std::vector<uint64_t> counts((size_t) n, 0);
        api_stats_get(finfo, labels.data(), counts.data(), n);
        for (int i = 0; i < n; ++i) {
            if (labels[i] && std::strcmp(labels[i], "ADD+RMS_NORM+MUL") == 0) {
                return counts[i];
            }
        }
        return 0;
    };

    auto max_diff = [](const std::vector<float> & a, const std::vector<float> & b) -> float {
        if (a.size() != b.size()) { return 1e30f; }
        float md = 0.0f;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { return 1e30f; }
            md = std::max(md, std::fabs(a[i] - b[i]));
        }
        return md;
    };

    auto make_vec = [](size_t n, uint32_t seed, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t x = (uint32_t) (i * 2654435761u + seed * 1013904223u);
            v[i] = (((float) (x & 0xffffu) / 32768.0f) - 1.0f) * scale;
        }
        return v;
    };

    int passed = 0;
    int failures = 0;

    // 1. Pipeline lookup & occupancy check (n_peers == 0 valid, out-of-range rejected)
    {
        auto p0_f32 = ggml_metal_device_pipeline_add_rms_mul(mdev, 0, false);
        auto p0_f16 = ggml_metal_device_pipeline_add_rms_mul(mdev, 0, true);
        auto pm1    = ggml_metal_device_pipeline_add_rms_mul(mdev, -1, false);
        auto p4     = ggml_metal_device_pipeline_add_rms_mul(mdev, 4, false);
        const int th_max = p0_f32.pipeline ? ggml_metal_pipeline_max_theads_per_threadgroup(p0_f32) : 0;
        const bool ok = p0_f32.pipeline != nullptr && p0_f16.pipeline == p0_f32.pipeline &&
                        pm1.pipeline == nullptr && p4.pipeline == nullptr && th_max >= 512;
        if (!ok) {
            std::printf("P1-1 pipeline check: p0=%p p0_f16=%p pm1=%p p4=%p th_max=%d: FAIL\n",
                    (void *) p0_f32.pipeline, (void *) p0_f16.pipeline, (void *) pm1.pipeline, (void *) p4.pipeline, th_max);
            failures++;
        } else {
            passed++;
        }
    }

    // 2. Positive shape / branch / dimension / swapped-mul / multi-use-add / same-src tests vs CPU
    struct shape_case {
        int64_t ne0, ne1, ne2, ne3;
        bool    swap_mul;
        bool    same_src;
        bool    add_is_output;
        bool    add_extra_reader;
        uint64_t exp_hits;
        const char * label;
    };
    const shape_case shape_cases[] = {
        {     4,   1, 1, 1, false, false, false, true,  1, "D=4 nr=1 (1sg min)" },
        {   128,   1, 1, 1, false, false, false, true,  1, "D=128 nr=1 (1sg partial)" },
        {   256,   4, 1, 1, false, false, true,  false, 1, "D=256 nr=4 (1sg full, add output)" },
        {   260,   3, 1, 1, false, false, false, true,  1, "D=260 nr=3 (2sg boundary)" },
        {  2048,   1, 1, 1, false, false, false, true,  1, "D=2048 nr=1 (branch1 decode)" },
        {  3072,  16, 1, 1, false, false, false, true,  1, "D=3072 nr=16 (non-pow2 nth)" },
        {  3072,   1, 1, 1, true,  false, false, true,  1, "D=3072 nr=1 (swapped mul(w,rms))" },
        {  4096,  64, 1, 1, false, false, false, true,  1, "D=4096 nr=64 (branch1 exact ntg)" },
        {  5120,   1, 1, 1, false, false, false, true,  1, "D=5120 nr=1 (branch2 2xfloat4 decode)" },
        {  5120, 128, 1, 1, false, false, false, true,  1, "D=5120 nr=128 (branch2 prefill >64)" },
        {  8192, 128, 1, 1, false, false, false, true,  1, "D=8192 nr=128 (branch2 upper bound)" },
        {  8196,  16, 1, 1, false, false, false, true,  1, "D=8196 nr=16 (branch3 2-pass <=64)" },
        { 12288,  64, 1, 1, false, false, false, true,  1, "D=12288 nr=64 (branch3 exact 64)" },
        { 12288,  65, 1, 1, false, false, false, true,  0, "D=12288 nr=65 (reject >8192 & >64)" },
        {   256,   4, 3, 1, false, false, false, true,  1, "3D [256,4,3]" },
        {   512,   2, 3, 2, false, false, false, true,  1, "4D [512,2,3,2]" },
        {  1024,   8, 1, 1, false, true,  false, true,  1, "D=1024 nr=8 add(a,a)" },
        {   258,   4, 1, 1, false, false, false, true,  0, "D=258 nr=4 (reject ne0%4!=0)" },
    };

    for (const auto & tc : shape_cases) {
        const size_t n_el = (size_t) (tc.ne0 * tc.ne1 * tc.ne2 * tc.ne3);
        const auto h_a = make_vec(n_el, 11, 2.0f);
        const auto h_b = make_vec(n_el, 23, 2.0f);
        const auto h_w = make_vec((size_t) tc.ne0, 37, 1.5f);

        auto eval_shape = [&](ggml_backend_t bk, uint64_t * hits_out) {
            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.ne0, tc.ne1, tc.ne2, tc.ne3);
            ggml_tensor * b = tc.same_src ? a : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tc.ne0, tc.ne1, tc.ne2, tc.ne3);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.ne0);
            ggml_tensor * add = ggml_add(ctx, a, b);
            if (tc.add_is_output) {
                ggml_set_output(add);
            }
            ggml_tensor * rms = ggml_rms_norm(ctx, add, 1e-6f);
            ggml_tensor * mul = tc.swap_mul ? ggml_mul(ctx, w, rms) : ggml_mul(ctx, rms, w);
            ggml_tensor * extra = tc.add_extra_reader ? ggml_scale(ctx, add, 0.5f) : nullptr;

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
            ggml_backend_tensor_set(a, h_a.data(), 0, n_el * sizeof(float));
            if (!tc.same_src) {
                ggml_backend_tensor_set(b, h_b.data(), 0, n_el * sizeof(float));
            }
            ggml_backend_tensor_set(w, h_w.data(), 0, (size_t) tc.ne0 * sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mul);
            if (extra) {
                ggml_build_forward_expand(gf, extra);
            }
            if (hits_out) {
                reset_hits();
            }
            ggml_backend_graph_compute(bk, gf);
            if (hits_out) {
                *hits_out = get_hits();
            }

            std::vector<float> out_add(n_el), out_mul(n_el), out_ext(extra ? n_el : 0);
            ggml_backend_tensor_get(add, out_add.data(), 0, n_el * sizeof(float));
            ggml_backend_tensor_get(mul, out_mul.data(), 0, n_el * sizeof(float));
            if (extra) {
                ggml_backend_tensor_get(extra, out_ext.data(), 0, n_el * sizeof(float));
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return std::tuple<std::vector<float>, std::vector<float>, std::vector<float>>{ out_add, out_mul, out_ext };
        };

        uint64_t hits = 0;
        const auto [ga, gm, ge] = eval_shape(gpu, &hits);
        const auto [ra, rm, re] = eval_shape(cpu, nullptr);
        const float da = max_diff(ga, ra);
        const float dm = max_diff(gm, rm);
        const float de = max_diff(ge, re);
        const bool ok = hits == tc.exp_hits && da <= 1e-5f && dm <= 1e-4f && de <= 1e-5f;
        if (!ok) {
            std::printf("P1-1 %-40s: hits=%llu(exp %llu) da=%.3e dm=%.3e de=%.3e: FAIL\n",
                    tc.label, (unsigned long long) hits, (unsigned long long) tc.exp_hits, da, dm, de);
            failures++;
        } else {
            passed++;
        }
    }

    // 3. Exact in-place & aliasing tests (allowed exact in-place vs forbidden shifted/output alias)
    {
        // 3a. ggml_add_inplace(a, b) -> rms -> mul
        const int64_t D = 5120, nr = 8;
        const size_t n_el = (size_t) (D * nr);
        const auto h_a = make_vec(n_el, 101, 2.0f);
        const auto h_b = make_vec(n_el, 103, 2.0f);
        const auto h_w = make_vec((size_t) D, 107, 1.5f);
        auto eval_add_inp = [&](ggml_backend_t bk, uint64_t * hits_out) {
            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
            ggml_tensor * w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            ggml_tensor * add = ggml_add_inplace(ctx, a, b);
            ggml_tensor * rms = ggml_rms_norm(ctx, add, 1e-6f);
            ggml_tensor * mul = ggml_mul(ctx, rms, w);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
            ggml_backend_tensor_set(a, h_a.data(), 0, n_el * sizeof(float));
            ggml_backend_tensor_set(b, h_b.data(), 0, n_el * sizeof(float));
            ggml_backend_tensor_set(w, h_w.data(), 0, (size_t) D * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mul);
            if (hits_out) { reset_hits(); }
            ggml_backend_graph_compute(bk, gf);
            if (hits_out) { *hits_out = get_hits(); }
            std::vector<float> oa(n_el), om(n_el);
            ggml_backend_tensor_get(a,   oa.data(), 0, n_el * sizeof(float));
            ggml_backend_tensor_get(mul, om.data(), 0, n_el * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return std::pair<std::vector<float>, std::vector<float>>{ oa, om };
        };
        uint64_t hits = 0;
        const auto [ga, gm] = eval_add_inp(gpu, &hits);
        const auto [ra, rm] = eval_add_inp(cpu, nullptr);
        const bool ok = hits == 1 && max_diff(ga, ra) <= 1e-5f && max_diff(gm, rm) <= 1e-4f;
        if (!ok) {
            std::printf("P1-1 add_inplace: hits=%llu da=%.3e dm=%.3e: FAIL\n",
                    (unsigned long long) hits, max_diff(ga, ra), max_diff(gm, rm));
            failures++;
        } else {
            passed++;
        }

        // 3b. Exact mul==src0 (1sg D=256, branch2 D=5120, branch3 D=8196) & mul==src1;
        //     Shifted overlap mul=src0+64B, mul=src1+64B, add=src0+64B; and mul==add
        struct alias_case {
            int64_t D;
            int64_t nr;
            int     mode; // 0: mul==src0, 1: mul==src1, 2: mul=src0+64B, 3: mul=src1+64B, 4: add=src0+64B, 5: mul==add
            uint64_t exp_hits;
            const char * label;
        };
        const alias_case alias_cases[] = {
            {  256, 16, 0, 1, "exact mul==src0 (1sg D=256)" },
            { 5120, 16, 0, 1, "exact mul==src0 (branch2 D=5120)" },
            { 8196, 16, 0, 1, "exact mul==src0 (branch3 D=8196)" },
            { 2048, 16, 1, 1, "exact mul==src1 (branch1 D=2048)" },
            {  256, 16, 2, 0, "shifted mul=src0+64B (reject)" },
            {  256, 16, 3, 0, "shifted mul=src1+64B (reject)" },
            {  256, 16, 4, 0, "shifted add=src0+64B (reject)" },
            {  256, 16, 5, 0, "mul==add alias (reject)" },
        };
        for (const auto & ac : alias_cases) {
            const size_t nel = (size_t) (ac.D * ac.nr);
            const auto va = make_vec(nel, 211, 2.0f);
            const auto vb = make_vec(nel, 223, 2.0f);
            const auto vw = make_vec((size_t) ac.D, 227, 1.5f);

            // CPU ground truth on clean non-overlapping tensors
            std::vector<float> ref_add(nel), ref_mul(nel);
            for (int64_t r = 0; r < ac.nr; ++r) {
                double ss = 0.0;
                for (int64_t j = 0; j < ac.D; ++j) {
                    const size_t k = (size_t) (r * ac.D + j);
                    ref_add[k] = va[k] + vb[k];
                    ss += (double) ref_add[k] * ref_add[k];
                }
                const double sc = 1.0 / std::sqrt(ss / (double) ac.D + 1e-6);
                for (int64_t j = 0; j < ac.D; ++j) {
                    const size_t k = (size_t) (r * ac.D + j);
                    ref_mul[k] = (float) ((double) ref_add[k] * sc * (double) vw[(size_t) j]);
                }
            }

            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * abig = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) nel + 16);
            ggml_tensor * bbig = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) nel + 16);
            ggml_tensor * a    = ggml_view_2d(ctx, abig, ac.D, ac.nr, (size_t) ac.D * sizeof(float), 0);
            ggml_tensor * b    = ggml_view_2d(ctx, bbig, ac.D, ac.nr, (size_t) ac.D * sizeof(float), 0);
            ggml_tensor * w    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ac.D);
            ggml_tensor * add  = ggml_add(ctx, a, b);
            ggml_tensor * rms  = ggml_rms_norm(ctx, add, 1e-6f);
            ggml_tensor * mul  = ggml_mul(ctx, rms, w);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);

            if (ac.mode == 0) { mul->data = abig->data; }
            if (ac.mode == 1) { mul->data = bbig->data; }
            if (ac.mode == 2) { mul->data = (char *) abig->data + 16 * sizeof(float); }
            if (ac.mode == 3) { mul->data = (char *) bbig->data + 16 * sizeof(float); }
            if (ac.mode == 4) { add->data = (char *) abig->data + 16 * sizeof(float); }
            if (ac.mode == 5) { mul->data = add->data; }

            ggml_backend_tensor_set(a, va.data(), 0, nel * sizeof(float));
            ggml_backend_tensor_set(b, vb.data(), 0, nel * sizeof(float));
            ggml_backend_tensor_set(w, vw.data(), 0, (size_t) ac.D * sizeof(float));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mul);
            reset_hits();
            ggml_backend_graph_compute(gpu, gf);
            const uint64_t h = get_hits();

            std::vector<float> got_add(nel), got_mul(nel);
            ggml_backend_tensor_get(add, got_add.data(), 0, nel * sizeof(float));
            ggml_backend_tensor_get(mul, got_mul.data(), 0, nel * sizeof(float));

            bool vals_ok = true;
            if (ac.mode == 0 || ac.mode == 1 || ac.mode == 2 || ac.mode == 3) {
                vals_ok = max_diff(got_add, ref_add) <= 1e-5f && max_diff(got_mul, ref_mul) <= 1e-4f;
            } else if (ac.mode == 5) {
                // unfused writes mul into add's buffer, so mul matches ref_mul
                vals_ok = max_diff(got_mul, ref_mul) <= 1e-4f;
            }
            const bool ok = h == ac.exp_hits && vals_ok;
            if (!ok) {
                std::printf("P1-1 %-40s: hits=%llu(exp %llu) vals_ok=%d: FAIL\n",
                        ac.label, (unsigned long long) h, (unsigned long long) ac.exp_hits, (int) vals_ok);
                failures++;
            } else {
                passed++;
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }

    // 4. Negative guard cases (broadcast, strided, unaligned 4B, 2D weight, rms multi-use,
    //    mul(rms,rms), rms OUTPUT, rms_norm_inplace, mul_inplace on w, F16 src)
    {
        const int64_t D = 256, nr = 4;
        const size_t nel = (size_t) (D * nr);
        const auto va = make_vec(nel, 311, 2.0f);
        const auto vb = make_vec(nel, 313, 2.0f);
        const auto vw = make_vec(nel, 317, 1.5f);

        auto run_guard = [&](const char * label, int kind) {
            auto eval_one = [&](ggml_backend_t bk, uint64_t * hits_out) {
                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * a = nullptr;
                ggml_tensor * b = nullptr;
                ggml_tensor * w = nullptr;
                ggml_tensor * raw = nullptr;
                if (kind == 0) { // broadcast src1 [D, 1]
                    a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
                    w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                } else if (kind == 1) { // strided non-contiguous src0
                    raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D + 4, nr);
                    a = ggml_view_2d(ctx, raw, D, nr, raw->nb[1], 0);
                    b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                } else if (kind == 2) { // unaligned src0 (+4B)
                    raw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) nel + 4);
                    a = ggml_view_2d(ctx, raw, D, nr, (size_t) D * sizeof(float), sizeof(float));
                    b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                } else if (kind == 3) { // unaligned w (+4B)
                    raw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D + 4);
                    a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    w = ggml_view_1d(ctx, raw, D, sizeof(float));
                } else if (kind == 4) { // 2D weight [D, nr]
                    a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                } else {
                    a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    w = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                }
                ggml_tensor * add = ggml_add(ctx, a, b);
                ggml_tensor * rms = (kind == 8) ? ggml_rms_norm_inplace(ctx, add, 1e-6f)
                                                : ggml_rms_norm(ctx, add, 1e-6f);
                if (kind == 7) {
                    ggml_set_output(rms);
                }
                ggml_tensor * mul = (kind == 6) ? ggml_mul(ctx, rms, rms)
                                  : (kind == 9) ? ggml_mul_inplace(ctx, w, rms)
                                                : ggml_mul(ctx, rms, w);
                ggml_tensor * extra = (kind == 5) ? ggml_scale(ctx, rms, 2.0f) : nullptr;

                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                if (raw) {
                    const auto vr = make_vec((size_t) ggml_nelements(raw), 331, 1.5f);
                    ggml_backend_tensor_set(raw, vr.data(), 0, ggml_nbytes(raw));
                } else {
                    ggml_backend_tensor_set(a, va.data(), 0, ggml_nbytes(a));
                }
                ggml_backend_tensor_set(b, vb.data(), 0, ggml_nbytes(b));
                if (kind != 3) {
                    ggml_backend_tensor_set(w, vw.data(), 0, ggml_nbytes(w));
                }

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, mul);
                if (extra) {
                    ggml_build_forward_expand(gf, extra);
                }
                if (hits_out) { reset_hits(); }
                ggml_backend_graph_compute(bk, gf);
                if (hits_out) { *hits_out = get_hits(); }

                std::vector<float> om((size_t) ggml_nelements(mul));
                std::vector<float> oa((size_t) ggml_nelements(add));
                ggml_backend_tensor_get(mul, om.data(), 0, ggml_nbytes(mul));
                ggml_backend_tensor_get(add, oa.data(), 0, ggml_nbytes(add));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return std::pair<std::vector<float>, std::vector<float>>{ oa, om };
            };

            uint64_t h = 0;
            const auto [ga, gm] = eval_one(gpu, &h);
            const auto [ra, rm] = eval_one(cpu, nullptr);
            const bool ok = h == 0 && max_diff(ga, ra) <= 1e-4f && max_diff(gm, rm) <= 1e-4f;
            if (!ok) {
                std::printf("P1-1 guard %-34s: hits=%llu(exp 0) da=%.3e dm=%.3e: FAIL\n",
                        label, (unsigned long long) h, max_diff(ga, ra), max_diff(gm, rm));
                failures++;
            } else {
                passed++;
            }
        };

        run_guard("broadcast src1 [D,1]",      0);
        run_guard("strided src0",              1);
        run_guard("unaligned src0 (+4B)",      2);
        run_guard("unaligned w (+4B)",         3);
        run_guard("2D weight [D,nr]",          4);
        run_guard("rms multi-use",             5);
        run_guard("mul(rms, rms)",             6);
        run_guard("rms OUTPUT flag",           7);
        run_guard("rms_norm_inplace",          8);
        // mul_inplace(w, rms) requires same shape as w so test with nr=1 on a 1D/2D matching shape
        {
            ggml_context * ctx = graph_ctx(64);
            ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
            ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
            ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 1);
            ggml_tensor * add = ggml_add(ctx, a, b);
            ggml_tensor * rms = ggml_rms_norm(ctx, add, 1e-6f);
            ggml_tensor * mul = ggml_mul_inplace(ctx, w, rms);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            ggml_backend_tensor_set(a, va.data(), 0, (size_t) D * sizeof(float));
            ggml_backend_tensor_set(b, vb.data(), 0, (size_t) D * sizeof(float));
            ggml_backend_tensor_set(w, vw.data(), 0, (size_t) D * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mul);
            reset_hits();
            ggml_backend_graph_compute(gpu, gf);
            const uint64_t h = get_hits();
            const bool ok = h == 0;
            if (!ok) {
                std::printf("P1-1 guard mul_inplace(w,rms): hits=%llu(exp 0): FAIL\n", (unsigned long long) h);
                failures++;
            } else {
                passed++;
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        // F16 src0 structural rejection
        {
            ggml_context * ctx = graph_ctx(32);
            ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, D, nr);
            ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
            ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            ggml_tensor * add = ggml_add(ctx, a, b);
            ggml_tensor * rms = ggml_rms_norm(ctx, add, 1e-6f);
            ggml_tensor * mul = ggml_mul(ctx, rms, w);
            ggml_cgraph * gf  = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mul);
            const ggml_metal_fusion * f = structural_fusion_at(gf, add);
            const bool ok = f == nullptr || ggml_metal_fusion_get_id(f) != GGML_METAL_FUSION_ADD_RMS_NORM_MUL;
            if (!ok) {
                std::printf("P1-1 guard F16 src0: matched unexpectedly: FAIL\n");
                failures++;
            } else {
                passed++;
            }
            ggml_free(ctx);
        }
    }

    // 5. Env toggles (TOSH_ADD_RMS_MUL_DISABLE=1/0, TOSH_ADD_RMS_MUL_MAX_ROWS=8) & use_fusion(false)
    {
        auto run_toggle = [&](int64_t D, int64_t nr, bool fusion_on) -> uint64_t {
            ggml_context * ctx = graph_ctx(32);
            ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
            ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
            ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
            ggml_tensor * add = ggml_add(ctx, a, b);
            ggml_tensor * rms = ggml_rms_norm(ctx, add, 1e-6f);
            ggml_tensor * mul = ggml_mul(ctx, rms, w);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            const auto va = make_vec((size_t) (D * nr), 401, 1.0f);
            const auto vb = make_vec((size_t) (D * nr), 409, 1.0f);
            const auto vw = make_vec((size_t) D, 419, 1.0f);
            ggml_backend_tensor_set(a, va.data(), 0, ggml_nbytes(a));
            ggml_backend_tensor_set(b, vb.data(), 0, ggml_nbytes(b));
            ggml_backend_tensor_set(w, vw.data(), 0, ggml_nbytes(w));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mul);
            if (finfo && api_set_en) { api_set_en(finfo, fusion_on); }
            reset_hits();
            ggml_backend_graph_compute(gpu, gf);
            const uint64_t h = get_hits();
            if (finfo && api_set_en) { api_set_en(finfo, true); }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return h;
        };

        setenv("TOSH_ADD_RMS_MUL_DISABLE", "1", 1);
        const uint64_t h_dis1 = run_toggle(2048, 4, true);
        setenv("TOSH_ADD_RMS_MUL_DISABLE", "0", 1);
        const uint64_t h_dis0 = run_toggle(2048, 4, true);
        unsetenv("TOSH_ADD_RMS_MUL_DISABLE");

        setenv("TOSH_ADD_RMS_MUL_MAX_ROWS", "8", 1);
        const uint64_t h_mr8 = run_toggle(2048, 8, true);
        const uint64_t h_mr9 = run_toggle(2048, 9, true);
        unsetenv("TOSH_ADD_RMS_MUL_MAX_ROWS");

        const uint64_t h_f0 = run_toggle(2048, 4, false);

        const bool ok = h_dis1 == 0 && h_dis0 == 1 && h_mr8 == 1 && h_mr9 == 0 && h_f0 == 0;
        if (!ok) {
            std::printf("P1-1 toggles: dis1=%llu dis0=%llu mr8=%llu mr9=%llu f0=%llu: FAIL\n",
                    (unsigned long long) h_dis1, (unsigned long long) h_dis0,
                    (unsigned long long) h_mr8, (unsigned long long) h_mr9, (unsigned long long) h_f0);
            failures++;
        } else {
            passed++;
        }
    }

    // 6. Real ggml_backend_sched (graph_optimize + add_alloc_deps + gallocr) with MUL_MAT(Q4_K)+ADD+RMS_NORM+MUL
    {
        const int64_t D = 512, K = 512, nr = 16;
        const auto h_wmm_f32 = make_vec((size_t) (K * D), 503, 0.25f);
        const auto h_x       = make_vec((size_t) (K * nr), 509, 1.0f);
        const auto h_res     = make_vec((size_t) (D * nr), 521, 1.0f);
        const auto h_wn      = make_vec((size_t) D, 523, 1.25f);
        std::vector<uint8_t> h_wmm_q4k(ggml_row_size(GGML_TYPE_Q4_K, K) * (size_t) D);
        ggml_quantize_chunk(GGML_TYPE_Q4_K, h_wmm_f32.data(), h_wmm_q4k.data(), 0, D, K, nullptr);

        auto eval_sched = [&](ggml_backend_t bk, uint64_t * hits_out) {
            ggml_context * ctx_w = graph_ctx(16);
            ggml_tensor * wmm = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, K, D);
            ggml_tensor * x   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, nr);
            ggml_tensor * res = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, nr);
            ggml_tensor * wn  = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, D);
            ggml_backend_buffer_t bufw = ggml_backend_alloc_ctx_tensors(ctx_w, bk);
            ggml_backend_tensor_set(wmm, h_wmm_q4k.data(), 0, h_wmm_q4k.size());
            ggml_backend_tensor_set(x,   h_x.data(),       0, ggml_nbytes(x));
            ggml_backend_tensor_set(res, h_res.data(),     0, ggml_nbytes(res));
            ggml_backend_tensor_set(wn,  h_wn.data(),      0, ggml_nbytes(wn));

            ggml_backend_t bks[2] = { bk, cpu };
            const int n_bks = (bk == cpu) ? 1 : 2;
            ggml_backend_sched_t sched = ggml_backend_sched_new(bks, nullptr, n_bks, 256, false, true);
            ggml_context * ctx_g = graph_ctx(64);
            ggml_tensor * mm  = ggml_mul_mat(ctx_g, wmm, x);
            ggml_tensor * add = ggml_add(ctx_g, mm, res);
            ggml_tensor * rms = ggml_rms_norm(ctx_g, add, 1e-6f);
            ggml_tensor * mul = ggml_mul(ctx_g, rms, wn);
            ggml_tensor * r2  = ggml_scale(ctx_g, add, 0.25f);
            ggml_set_output(mul);
            ggml_set_output(r2);

            ggml_cgraph * gf = ggml_new_graph(ctx_g);
            ggml_build_forward_expand(gf, mul);
            ggml_build_forward_expand(gf, r2);
            ggml_backend_sched_alloc_graph(sched, gf);
            if (hits_out) { reset_hits(); }
            ggml_backend_sched_graph_compute(sched, gf);
            if (hits_out) { *hits_out = get_hits(); }

            std::vector<float> om((size_t) (D * nr)), or2((size_t) (D * nr));
            ggml_backend_tensor_get(mul, om.data(),  0, ggml_nbytes(mul));
            ggml_backend_tensor_get(r2,  or2.data(), 0, ggml_nbytes(r2));

            ggml_backend_sched_free(sched);
            ggml_free(ctx_g);
            ggml_backend_buffer_free(bufw);
            ggml_free(ctx_w);
            return std::pair<std::vector<float>, std::vector<float>>{ om, or2 };
        };

        uint64_t hits_on = 0, hits_off = 0;
        const auto [gm, gr2]     = eval_sched(gpu, &hits_on);
        setenv("TOSH_ADD_RMS_MUL_DISABLE", "1", 1);
        const auto [um, ur2]     = eval_sched(gpu, &hits_off);
        unsetenv("TOSH_ADD_RMS_MUL_DISABLE");
        const auto [rm, rr2]     = eval_sched(cpu, nullptr);
        const float dm_gpu = max_diff(gm, um);
        const float dr_gpu = max_diff(gr2, ur2);
        const float dm_cpu = max_diff(gm, rm);
        const float dr_cpu = max_diff(gr2, rr2);
        const bool ok = hits_on == 1 && hits_off == 0 &&
                        dm_gpu <= 1e-5f && dr_gpu <= 1e-5f &&
                        dm_cpu <= 1e-2f && dr_cpu <= 1e-2f;
        if (!ok) {
            std::printf("P1-1 sched MUL_MAT(Q4_K)+ADD+RMS+MUL: h_on=%llu h_off=%llu gpu=(%.3e,%.3e) cpu=(%.3e,%.3e): FAIL\n",
                    (unsigned long long) hits_on, (unsigned long long) hits_off, dm_gpu, dr_gpu, dm_cpu, dr_cpu);
            failures++;
        } else {
            passed++;
        }
    }

    // 7. Adversarial edge cases: mul_inplace(rms, w), interposed VIEW, same-buffer disjoint/shifted
    //    add_inplace, w==add overlap, zero-sum cancellation, reversed ADD(res, mm), multi-layer D=5120,
    //    and D=12288 sched boundary (nr=64 vs nr=65)
    {
        // 7a. ggml_mul_inplace(rms, w) feeding downstream op (hits=1, direct & sched)
        //     vs ggml_set_output(mul_inplace) propagating OUTPUT to rms (hits=0)
        {
            const int64_t D = 2048, nr = 8;
            const size_t nel = (size_t) (D * nr);
            const auto va = make_vec(nel, 601, 2.0f);
            const auto vb = make_vec(nel, 607, 2.0f);
            const auto vw = make_vec((size_t) D, 613, 1.5f);
            auto eval_mi = [&](ggml_backend_t bk, bool use_sched, bool mark_mul_output, uint64_t * hits_out) {
                ggml_context * ctx_w = graph_ctx(16);
                ggml_tensor * a = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, nr);
                ggml_tensor * b = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, nr);
                ggml_tensor * w = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, D);
                ggml_backend_buffer_t bufw = ggml_backend_alloc_ctx_tensors(ctx_w, bk);
                ggml_backend_tensor_set(a, va.data(), 0, ggml_nbytes(a));
                ggml_backend_tensor_set(b, vb.data(), 0, ggml_nbytes(b));
                ggml_backend_tensor_set(w, vw.data(), 0, ggml_nbytes(w));

                ggml_context * ctx_g = graph_ctx(64);
                ggml_tensor * add = ggml_add(ctx_g, a, b);
                ggml_tensor * rms = ggml_rms_norm(ctx_g, add, 1e-6f);
                ggml_tensor * mul = ggml_mul_inplace(ctx_g, rms, w);
                ggml_tensor * out = mark_mul_output ? mul : ggml_scale(ctx_g, mul, 1.0f);
                ggml_tensor * r2  = ggml_scale(ctx_g, add, 0.5f);
                ggml_set_output(out);
                ggml_set_output(r2);
                ggml_cgraph * gf = ggml_new_graph(ctx_g);
                ggml_build_forward_expand(gf, out);
                ggml_build_forward_expand(gf, r2);

                ggml_backend_buffer_t bufg = nullptr;
                ggml_backend_sched_t sched = nullptr;
                if (use_sched) {
                    ggml_backend_t bks[2] = { bk, cpu };
                    sched = ggml_backend_sched_new(bks, nullptr, bk == cpu ? 1 : 2, 256, false, true);
                    ggml_backend_sched_alloc_graph(sched, gf);
                    if (hits_out) { reset_hits(); }
                    ggml_backend_sched_graph_compute(sched, gf);
                } else {
                    bufg = ggml_backend_alloc_ctx_tensors(ctx_g, bk);
                    if (hits_out) { reset_hits(); }
                    ggml_backend_graph_compute(bk, gf);
                }
                if (hits_out) { *hits_out = get_hits(); }

                std::vector<float> om(nel), or2(nel);
                ggml_backend_tensor_get(out, om.data(),  0, ggml_nbytes(out));
                ggml_backend_tensor_get(r2,  or2.data(), 0, ggml_nbytes(r2));
                if (sched) { ggml_backend_sched_free(sched); }
                if (bufg)  { ggml_backend_buffer_free(bufg); }
                ggml_free(ctx_g);
                ggml_backend_buffer_free(bufw);
                ggml_free(ctx_w);
                return std::pair<std::vector<float>, std::vector<float>>{ om, or2 };
            };
            for (const auto & cfg : std::vector<std::tuple<bool, bool, uint64_t>>{
                    { false, false, 1 }, { true, false, 1 }, { true, true, 0 } }) {
                const bool use_sched       = std::get<0>(cfg);
                const bool mark_mul_output = std::get<1>(cfg);
                const uint64_t exp_h       = std::get<2>(cfg);
                uint64_t h = 0;
                const auto [gm, gr] = eval_mi(gpu, use_sched, mark_mul_output, &h);
                const auto [rm, rr] = eval_mi(cpu, use_sched, mark_mul_output, nullptr);
                const bool ok = h == exp_h && max_diff(gm, rm) <= 1e-4f && max_diff(gr, rr) <= 1e-5f;
                if (!ok) {
                    std::printf("P1-1 mul_inplace(rms,w) sched=%d out=%d: hits=%llu(exp %llu) dm=%.3e dr=%.3e: FAIL\n",
                            (int) use_sched, (int) mark_mul_output, (unsigned long long) h, (unsigned long long) exp_h,
                            max_diff(gm, rm), max_diff(gr, rr));
                    failures++;
                } else {
                    passed++;
                }
            }
        }

        // 7b. Interposed empty VIEW(add) between ADD and RMS_NORM
        {
            const int64_t D = 512, nr = 4;
            const size_t nel = (size_t) (D * nr);
            const auto va = make_vec(nel, 617, 2.0f);
            const auto vb = make_vec(nel, 619, 2.0f);
            const auto vw = make_vec((size_t) D, 631, 1.5f);
            auto eval_view = [&](ggml_backend_t bk, uint64_t * hits_out) {
                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                ggml_tensor * add = ggml_add(ctx, a, b);
                ggml_tensor * v   = ggml_view_2d(ctx, add, D, nr, add->nb[1], 0);
                ggml_tensor * rms = ggml_rms_norm(ctx, add, 1e-6f);
                ggml_tensor * mul = ggml_mul(ctx, rms, w);
                ggml_tensor * r2  = ggml_scale(ctx, v, 0.5f);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                ggml_backend_tensor_set(a, va.data(), 0, ggml_nbytes(a));
                ggml_backend_tensor_set(b, vb.data(), 0, ggml_nbytes(b));
                ggml_backend_tensor_set(w, vw.data(), 0, ggml_nbytes(w));
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, v);
                ggml_build_forward_expand(gf, mul);
                ggml_build_forward_expand(gf, r2);
                if (hits_out) { reset_hits(); }
                ggml_backend_graph_compute(bk, gf);
                if (hits_out) { *hits_out = get_hits(); }
                std::vector<float> om(nel), or2(nel);
                ggml_backend_tensor_get(mul, om.data(),  0, ggml_nbytes(mul));
                ggml_backend_tensor_get(r2,  or2.data(), 0, ggml_nbytes(r2));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return std::pair<std::vector<float>, std::vector<float>>{ om, or2 };
            };
            uint64_t h = 0;
            const auto [gm, gr] = eval_view(gpu, &h);
            const auto [rm, rr] = eval_view(cpu, nullptr);
            const bool ok = h == 1 && max_diff(gm, rm) <= 1e-4f && max_diff(gr, rr) <= 1e-5f;
            if (!ok) {
                std::printf("P1-1 interposed VIEW(add): hits=%llu dm=%.3e dr=%.3e: FAIL\n",
                        (unsigned long long) h, max_diff(gm, rm), max_diff(gr, rr));
                failures++;
            } else {
                passed++;
            }
        }

        // 7c. add_inplace on disjoint vs shifted-overlap views in one backing buffer
        for (bool shifted : { false, true }) {
            const int64_t D = 256, nr = 4;
            const size_t nel = (size_t) (D * nr);
            const size_t big_n = nel * 2 + 16;
            const auto vbig = make_vec(big_n, 641, 2.0f);
            const auto vw   = make_vec((size_t) D, 643, 1.5f);
            const size_t b_off = shifted ? 4 * sizeof(float) : nel * sizeof(float);
            auto eval_sb = [&](ggml_backend_t bk, uint64_t * hits_out) {
                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * big = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) big_n);
                ggml_tensor * a   = ggml_view_2d(ctx, big, D, nr, (size_t) D * sizeof(float), 0);
                ggml_tensor * b   = ggml_view_2d(ctx, big, D, nr, (size_t) D * sizeof(float), b_off);
                ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                ggml_tensor * add = ggml_add_inplace(ctx, a, b);
                ggml_tensor * rms = ggml_rms_norm(ctx, add, 1e-6f);
                ggml_tensor * mul = ggml_mul(ctx, rms, w);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                ggml_backend_tensor_set(big, vbig.data(), 0, ggml_nbytes(big));
                ggml_backend_tensor_set(w,   vw.data(),   0, ggml_nbytes(w));
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, mul);
                if (hits_out) { reset_hits(); }
                ggml_backend_graph_compute(bk, gf);
                if (hits_out) { *hits_out = get_hits(); }
                std::vector<float> oa(nel), om(nel);
                ggml_backend_tensor_get(add, oa.data(), 0, ggml_nbytes(add));
                ggml_backend_tensor_get(mul, om.data(), 0, ggml_nbytes(mul));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return std::pair<std::vector<float>, std::vector<float>>{ oa, om };
            };
            uint64_t h = 0;
            const auto [ga, gm] = eval_sb(gpu, &h);
            const auto [ra, rm] = eval_sb(cpu, nullptr);
            const uint64_t exp_h = shifted ? 0 : 1;
            const bool vals_ok = shifted ? true : (max_diff(ga, ra) <= 1e-5f && max_diff(gm, rm) <= 1e-4f);
            const bool ok = h == exp_h && vals_ok;
            if (!ok) {
                std::printf("P1-1 same-buf add_inplace shifted=%d: hits=%llu(exp %llu): FAIL\n",
                        (int) shifted, (unsigned long long) h, (unsigned long long) exp_h);
                failures++;
            } else {
                passed++;
            }
        }

        // 7d. w == add overlap rejection (nr=1, mul = rms * add)
        {
            const int64_t D = 256;
            const auto va = make_vec((size_t) D, 647, 2.0f);
            const auto vb = make_vec((size_t) D, 653, 2.0f);
            auto eval_wa = [&](ggml_backend_t bk, uint64_t * hits_out) {
                ggml_context * ctx = graph_ctx(64);
                ggml_tensor * a   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                ggml_tensor * b   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                ggml_tensor * add = ggml_add(ctx, a, b);
                ggml_tensor * rms = ggml_rms_norm(ctx, add, 1e-6f);
                ggml_tensor * mul = ggml_mul(ctx, rms, add);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                ggml_backend_tensor_set(a, va.data(), 0, ggml_nbytes(a));
                ggml_backend_tensor_set(b, vb.data(), 0, ggml_nbytes(b));
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, mul);
                if (hits_out) { reset_hits(); }
                ggml_backend_graph_compute(bk, gf);
                if (hits_out) { *hits_out = get_hits(); }
                std::vector<float> om((size_t) D);
                ggml_backend_tensor_get(mul, om.data(), 0, ggml_nbytes(mul));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return om;
            };
            uint64_t h = 0;
            const auto gm = eval_wa(gpu, &h);
            const auto rm = eval_wa(cpu, nullptr);
            const bool ok = h == 0 && max_diff(gm, rm) <= 1e-4f;
            if (!ok) {
                std::printf("P1-1 guard w==add: hits=%llu(exp 0) dm=%.3e: FAIL\n",
                        (unsigned long long) h, max_diff(gm, rm));
                failures++;
            } else {
                passed++;
            }
        }

        // 7e. Exact zero-sum cancellation (b == -a) with small and large eps
        {
            const int64_t D = 5120, nr = 4;
            const size_t nel = (size_t) (D * nr);
            const auto va = make_vec(nel, 659, 2.0f);
            std::vector<float> vb(nel);
            for (size_t i = 0; i < nel; ++i) { vb[i] = -va[i]; }
            const auto vw = make_vec((size_t) D, 661, 1.5f);
            for (float eps : { 1e-6f, 1e-1f }) {
                auto eval_zero = [&](ggml_backend_t bk, uint64_t * hits_out) {
                    ggml_context * ctx = graph_ctx(64);
                    ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    ggml_tensor * b   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, nr);
                    ggml_tensor * w   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
                    ggml_tensor * add = ggml_add(ctx, a, b);
                    ggml_tensor * rms = ggml_rms_norm(ctx, add, eps);
                    ggml_tensor * mul = ggml_mul(ctx, rms, w);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
                    ggml_backend_tensor_set(a, va.data(), 0, ggml_nbytes(a));
                    ggml_backend_tensor_set(b, vb.data(), 0, ggml_nbytes(b));
                    ggml_backend_tensor_set(w, vw.data(), 0, ggml_nbytes(w));
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, mul);
                    if (hits_out) { reset_hits(); }
                    ggml_backend_graph_compute(bk, gf);
                    if (hits_out) { *hits_out = get_hits(); }
                    std::vector<float> oa(nel), om(nel);
                    ggml_backend_tensor_get(add, oa.data(), 0, ggml_nbytes(add));
                    ggml_backend_tensor_get(mul, om.data(), 0, ggml_nbytes(mul));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                    return std::pair<std::vector<float>, std::vector<float>>{ oa, om };
                };
                uint64_t h = 0;
                const auto [ga, gm] = eval_zero(gpu, &h);
                const auto [ra, rm] = eval_zero(cpu, nullptr);
                const bool ok = h == 1 && max_diff(ga, ra) <= 1e-6f && max_diff(gm, rm) <= 1e-6f;
                if (!ok) {
                    std::printf("P1-1 zero-sum eps=%.1e: hits=%llu da=%.3e dm=%.3e: FAIL\n",
                            eps, (unsigned long long) h, max_diff(ga, ra), max_diff(gm, rm));
                    failures++;
                } else {
                    passed++;
                }
            }
        }

        // 7f. Reversed-operand sched MUL_MAT(Q4_K) + ADD(res, mm) + RMS_NORM + MUL
        {
            const int64_t D = 512, K = 512, nr = 16;
            const auto h_wmm_f32 = make_vec((size_t) (K * D), 673, 0.25f);
            const auto h_x       = make_vec((size_t) (K * nr), 677, 1.0f);
            const auto h_res     = make_vec((size_t) (D * nr), 683, 1.0f);
            const auto h_wn      = make_vec((size_t) D, 691, 1.25f);
            std::vector<uint8_t> h_wmm_q4k(ggml_row_size(GGML_TYPE_Q4_K, K) * (size_t) D);
            ggml_quantize_chunk(GGML_TYPE_Q4_K, h_wmm_f32.data(), h_wmm_q4k.data(), 0, D, K, nullptr);

            auto eval_rev = [&](uint64_t * hits_out) {
                ggml_context * ctx_w = graph_ctx(16);
                ggml_tensor * wmm = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, K, D);
                ggml_tensor * x   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, K, nr);
                ggml_tensor * res = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, D, nr);
                ggml_tensor * wn  = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, D);
                ggml_backend_buffer_t bufw = ggml_backend_alloc_ctx_tensors(ctx_w, gpu);
                ggml_backend_tensor_set(wmm, h_wmm_q4k.data(), 0, h_wmm_q4k.size());
                ggml_backend_tensor_set(x,   h_x.data(),       0, ggml_nbytes(x));
                ggml_backend_tensor_set(res, h_res.data(),     0, ggml_nbytes(res));
                ggml_backend_tensor_set(wn,  h_wn.data(),      0, ggml_nbytes(wn));

                ggml_backend_t bks[2] = { gpu, cpu };
                ggml_backend_sched_t sched = ggml_backend_sched_new(bks, nullptr, 2, 256, false, true);
                ggml_context * ctx_g = graph_ctx(64);
                ggml_tensor * mm  = ggml_mul_mat(ctx_g, wmm, x);
                ggml_tensor * add = ggml_add(ctx_g, res, mm);
                ggml_tensor * rms = ggml_rms_norm(ctx_g, add, 1e-6f);
                ggml_tensor * mul = ggml_mul(ctx_g, rms, wn);
                ggml_tensor * r2  = ggml_scale(ctx_g, add, 0.25f);
                ggml_set_output(mul);
                ggml_set_output(r2);
                ggml_cgraph * gf = ggml_new_graph(ctx_g);
                ggml_build_forward_expand(gf, mul);
                ggml_build_forward_expand(gf, r2);
                ggml_backend_sched_alloc_graph(sched, gf);
                reset_hits();
                ggml_backend_sched_graph_compute(sched, gf);
                *hits_out = get_hits();

                std::vector<float> om((size_t) (D * nr)), or2((size_t) (D * nr));
                ggml_backend_tensor_get(mul, om.data(),  0, ggml_nbytes(mul));
                ggml_backend_tensor_get(r2,  or2.data(), 0, ggml_nbytes(r2));
                ggml_backend_sched_free(sched);
                ggml_free(ctx_g);
                ggml_backend_buffer_free(bufw);
                ggml_free(ctx_w);
                return std::pair<std::vector<float>, std::vector<float>>{ om, or2 };
            };
            uint64_t h_on = 0, h_off = 0;
            const auto [gm, gr] = eval_rev(&h_on);
            setenv("TOSH_ADD_RMS_MUL_DISABLE", "1", 1);
            const auto [um, ur] = eval_rev(&h_off);
            unsetenv("TOSH_ADD_RMS_MUL_DISABLE");
            const bool ok = h_on == 1 && h_off == 0 && max_diff(gm, um) <= 1e-5f && max_diff(gr, ur) <= 1e-5f;
            if (!ok) {
                std::printf("P1-1 sched reversed ADD(res,mm): h_on=%llu h_off=%llu dm=%.3e dr=%.3e: FAIL\n",
                        (unsigned long long) h_on, (unsigned long long) h_off, max_diff(gm, um), max_diff(gr, ur));
                failures++;
            } else {
                passed++;
            }
        }

        // 7g. Multi-layer (4L) sched residual chain at D=5120 (nr=1 decode & nr=128 prefill)
        //     and D=12288 sched boundary (nr=64 hits=1 vs nr=65 hits=0)
        struct sched_chain_case {
            int64_t  D;
            int64_t  nr;
            int      n_layers;
            uint64_t exp_hits;
            const char * label;
        };
        const sched_chain_case chain_cases[] = {
            {  5120,   1, 4, 4, "sched 4L chain D=5120 nr=1"   },
            {  5120, 128, 4, 4, "sched 4L chain D=5120 nr=128" },
            { 12288,  64, 1, 1, "sched D=12288 nr=64 (2-pass)" },
            { 12288,  65, 1, 0, "sched D=12288 nr=65 (reject)" },
        };
        for (const auto & cc : chain_cases) {
            const size_t nel = (size_t) (cc.D * cc.nr);
            const auto h_x0 = make_vec(nel, 701, 1.0f);
            std::vector<std::vector<float>> h_d((size_t) cc.n_layers);
            std::vector<std::vector<float>> h_w((size_t) cc.n_layers);
            for (int l = 0; l < cc.n_layers; ++l) {
                h_d[(size_t) l] = make_vec(nel, 709u + (uint32_t) l * 13u, 0.5f);
                h_w[(size_t) l] = make_vec((size_t) cc.D, 719u + (uint32_t) l * 17u, 1.25f);
            }
            auto eval_chain = [&](uint64_t * hits_out) {
                ggml_context * ctx_w = graph_ctx(32);
                ggml_tensor * x0 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, cc.D, cc.nr);
                std::vector<ggml_tensor *> ds((size_t) cc.n_layers), ws((size_t) cc.n_layers);
                for (int l = 0; l < cc.n_layers; ++l) {
                    ds[(size_t) l] = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, cc.D, cc.nr);
                    ws[(size_t) l] = ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, cc.D);
                }
                ggml_backend_buffer_t bufw = ggml_backend_alloc_ctx_tensors(ctx_w, gpu);
                ggml_backend_tensor_set(x0, h_x0.data(), 0, ggml_nbytes(x0));
                for (int l = 0; l < cc.n_layers; ++l) {
                    ggml_backend_tensor_set(ds[(size_t) l], h_d[(size_t) l].data(), 0, ggml_nbytes(ds[(size_t) l]));
                    ggml_backend_tensor_set(ws[(size_t) l], h_w[(size_t) l].data(), 0, ggml_nbytes(ws[(size_t) l]));
                }
                ggml_backend_t bks[2] = { gpu, cpu };
                ggml_backend_sched_t sched = ggml_backend_sched_new(bks, nullptr, 2, 512, false, true);
                ggml_context * ctx_g = graph_ctx(128);
                ggml_tensor * cur = x0;
                ggml_tensor * norm_out = nullptr;
                for (int l = 0; l < cc.n_layers; ++l) {
                    ggml_tensor * delta = (l == 0) ? ds[0] : ggml_add(ctx_g, norm_out, ds[(size_t) l]);
                    ggml_tensor * add   = ggml_add(ctx_g, cur, delta);
                    ggml_tensor * rms   = ggml_rms_norm(ctx_g, add, 1e-6f);
                    norm_out            = ggml_mul(ctx_g, rms, ws[(size_t) l]);
                    cur                 = add;
                }
                ggml_set_output(cur);
                ggml_set_output(norm_out);
                ggml_cgraph * gf = ggml_new_graph(ctx_g);
                ggml_build_forward_expand(gf, norm_out);
                ggml_build_forward_expand(gf, cur);
                ggml_backend_sched_alloc_graph(sched, gf);
                reset_hits();
                ggml_backend_sched_graph_compute(sched, gf);
                *hits_out = get_hits();

                std::vector<float> oc(nel), on(nel);
                ggml_backend_tensor_get(cur,      oc.data(), 0, ggml_nbytes(cur));
                ggml_backend_tensor_get(norm_out, on.data(), 0, ggml_nbytes(norm_out));
                ggml_backend_sched_free(sched);
                ggml_free(ctx_g);
                ggml_backend_buffer_free(bufw);
                ggml_free(ctx_w);
                return std::pair<std::vector<float>, std::vector<float>>{ oc, on };
            };
            uint64_t h_on = 0, h_off = 0;
            const auto [gc, gn] = eval_chain(&h_on);
            setenv("TOSH_ADD_RMS_MUL_DISABLE", "1", 1);
            const auto [uc, un] = eval_chain(&h_off);
            unsetenv("TOSH_ADD_RMS_MUL_DISABLE");
            const bool ok = h_on == cc.exp_hits && h_off == 0 &&
                            max_diff(gc, uc) <= 1e-4f && max_diff(gn, un) <= 1e-4f;
            if (!ok) {
                std::printf("P1-1 %-32s: h_on=%llu(exp %llu) h_off=%llu dc=%.3e dn=%.3e: FAIL\n",
                        cc.label, (unsigned long long) h_on, (unsigned long long) cc.exp_hits,
                        (unsigned long long) h_off, max_diff(gc, uc), max_diff(gn, un));
                failures++;
            } else {
                passed++;
            }
        }
    }

    restore_env();
    std::printf("P1-1 ADD+RMS_NORM+MUL cases        : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
    return failures;
}

static int run_c7_bk64_w64_cases() {
    ggml_backend_dev_t metal_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    ggml_backend_dev_t cpu_dev   = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!metal_dev || !cpu_dev) {
        std::printf("C7 BK=64 wave64 cases: missing GPU or CPU device, skipping\n");
        return 0;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(metal_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev,   nullptr);
    if (!gpu || !cpu) {
        if (gpu) { ggml_backend_free(gpu); }
        if (cpu) { ggml_backend_free(cpu); }
        return 1;
    }

    auto make_vec = [](size_t n, uint32_t seed, float scale) {
        std::vector<float> v(n);
        uint32_t s = seed;
        for (size_t i = 0; i < n; ++i) {
            s = s * 1664525u + 1013904223u;
            const float u = (float) ((int32_t) (s >> 8) - (1 << 23)) / (float) (1 << 23);
            v[i] = u * scale;
        }
        return v;
    };
    auto rel_nmse = [](const std::vector<float> & a, const std::vector<float> & b) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                return 1e9;
            }
            const double d = (double) a[i] - (double) b[i];
            num += d * d;
            den += (double) b[i] * (double) b[i];
        }
        return den > 0.0 ? num / den : num;
    };

    const char * env_names[] = {
        "TOSH_C7_DISABLE", "TOSH_C7_MODE", "TOSH_C7_XOR", "TOSH_C7_FLUSH",
        "TOSH_C7_SWIZZLE", "TOSH_C7_LUT_DISABLE", "TOSH_C7_BPRE", "TOSH_C7_128_MIN_TG",
    };
    std::vector<std::pair<std::string, std::string>> saved_env;
    for (const char * k : env_names) {
        const char * v = std::getenv(k);
        saved_env.emplace_back(k, v ? std::string(v) : std::string("\x01"));
    }
    auto clear_c7_env = [&]() {
        for (const char * k : env_names) { unsetenv(k); }
    };
    auto restore_env = [&]() {
        for (const auto & kv : saved_env) {
            if (kv.second == "\x01") { unsetenv(kv.first.c_str()); }
            else { setenv(kv.first.c_str(), kv.second.c_str(), 1); }
        }
    };

    int passed = 0;
    int failures = 0;

    auto run_mm_case = [&](const char * label, ggml_type t0, ggml_type t1,
                           int64_t m, int64_t n, int64_t k,
                           int64_t ne02, int64_t ne03, int64_t r2, int64_t r3,
                           bool non_contig_s0, bool unalign_s1,
                           double max_nmse,
                           std::function<void()> setup_env) {
        const int64_t ne12 = ne02 * r2;
        const int64_t ne13 = ne03 * r3;
        const int64_t m_pad = non_contig_s0 ? (m + 3) : m;
        const int64_t n_pad = unalign_s1 ? (n + 1) : n;

        const auto h_w_f32 = make_vec((size_t) (k * m_pad * ne02 * ne03), 101u + (uint32_t) t0 * 7u, 0.25f);
        const auto h_x_f32 = make_vec((size_t) (k * n_pad * ne12 * ne13), 307u + (uint32_t) m,      0.25f);

        std::vector<float> imat((size_t) k, 1.0f);
        std::vector<uint8_t> h_w_q(ggml_row_size(t0, k) * (size_t) (m_pad * ne02 * ne03));
        if (t0 == GGML_TYPE_F32) {
            std::memcpy(h_w_q.data(), h_w_f32.data(), h_w_q.size());
        } else {
            ggml_quantize_chunk(t0, h_w_f32.data(), h_w_q.data(), 0, m_pad * ne02 * ne03, k, imat.data());
        }

        std::vector<uint8_t> h_x_buf(ggml_row_size(t1, k) * (size_t) (n_pad * ne12 * ne13));
        if (t1 == GGML_TYPE_F32) {
            std::memcpy(h_x_buf.data(), h_x_f32.data(), h_x_buf.size());
        } else {
            ggml_quantize_chunk(t1, h_x_f32.data(), h_x_buf.data(), 0, n_pad * ne12 * ne13, k, nullptr);
        }

        const bool needs_sc = ggml_needs_scale(t0);
        auto eval = [&](ggml_backend_t be) {
            ggml_context * ctx = graph_ctx(32);
            ggml_tensor * w0 = ggml_new_tensor_4d(ctx, t0, k, m_pad, ne02, ne03);
            ggml_tensor * x0 = ggml_new_tensor_4d(ctx, t1, k, n_pad, ne12, ne13);
            ggml_tensor * sc = needs_sc ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1) : nullptr;
            ggml_tensor * w  = non_contig_s0
                ? ggml_view_4d(ctx, w0, k, m, ne02, ne03, w0->nb[1], w0->nb[2], w0->nb[3], w0->nb[1])
                : w0;
            ggml_tensor * x  = unalign_s1
                ? ggml_view_4d(ctx, x0, k, n, ne12, ne13, x0->nb[1], x0->nb[2], x0->nb[3], sizeof(float))
                : x0;
            ggml_tensor * y  = needs_sc ? ggml_mul_mat_ext(ctx, w, x, sc, nullptr) : ggml_mul_mat(ctx, w, x);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            ggml_backend_tensor_set(w0, h_w_q.data(),   0, ggml_nbytes(w0));
            ggml_backend_tensor_set(x0, h_x_buf.data(), 0, ggml_nbytes(x0));
            if (sc) {
                const float one = 1.0f;
                ggml_backend_tensor_set(sc, &one, 0, sizeof(one));
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, y);
            ggml_backend_graph_compute(be, gf);
            std::vector<float> out((size_t) ggml_nelements(y));
            ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return out;
        };

        clear_c7_env();
        setup_env();
        const auto got = eval(gpu);
        clear_c7_env();
        setenv("TOSH_C7_DISABLE", "1", 1);
        const auto ref = eval(gpu);
        clear_c7_env();

        const double e = rel_nmse(got, ref);
        if (e > max_nmse) {
            std::printf("C7 %-42s: nmse=%.3e (lim %.1e): FAIL\n", label, e, max_nmse);
            failures++;
        } else {
            passed++;
        }
    };

    // 1. Multi-tile 128x64 + X-strip L2 swizzle (gx=11 > sw=4) + non-mul-128 m=1025 & non-mul-64 n=641
    const ggml_type big_types[] = {
        GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
        GGML_TYPE_Q4_0, GGML_TYPE_Q5_0, GGML_TYPE_Q8_0,
        GGML_TYPE_MXFP4, GGML_TYPE_NVFP4,
        GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
        GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0,
    };
    for (ggml_type t0 : big_types) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "128x64 swz4 %s m=1025 n=641 k=256", ggml_type_name(t0));
        run_mm_case(lbl, t0, GGML_TYPE_F32, 1025, 641, 256, 1, 1, 1, 1, false, false, 1e-4, [&]() {
            setenv("TOSH_C7_SWIZZLE", "4", 1);
            setenv("TOSH_C7_128_MIN_TG", "1", 1);
        });
    }
    // Also exercise default auto tg_128 >= 224 threshold (m=4097, n=513 -> 33*9 = 297 TGs >= 224, gx=9 > sw=4)
    run_mm_case("auto 128x64 swz4 q8_0 m=4097 n=513", GGML_TYPE_Q8_0, GGML_TYPE_F32, 4097, 513, 256, 1, 1, 1, 1, false, false, 1e-4, [&]() {});
    run_mm_case("auto 128x64 swz4 q4_K m=4097 n=513", GGML_TYPE_Q4_K, GGML_TYPE_F32, 4097, 513, 256, 1, 1, 1, 1, false, false, 1e-4, [&]() {});

    // 2. 64x64 + 64x32 narrow + XOR=1 + LUT_DISABLE=1 + BPRE=1/0 + F16 src1 + 4D broadcast + acc_f32 + unaligned fallback
    run_mm_case("64x64 q8_0 m=257 n=129 k=192",       GGML_TYPE_Q8_0,   GGML_TYPE_F32,  257, 129, 192, 1, 1, 1, 1, false, false, 1e-4, [&]() { setenv("TOSH_C7_MODE", "64x64", 1); });
    run_mm_case("64x32 narrow q4_K m=193 n=31 k=256", GGML_TYPE_Q4_K,   GGML_TYPE_F32,  193,  31, 256, 1, 1, 1, 1, false, false, 1e-4, [&]() {});
    run_mm_case("128x64 XOR=1 q8_0 m=1025 n=321",     GGML_TYPE_Q8_0,   GGML_TYPE_F32, 1025, 321, 256, 1, 1, 1, 1, false, false, 1e-4, [&]() { setenv("TOSH_C7_XOR", "1", 1); setenv("TOSH_C7_128_MIN_TG", "1", 1); });
    run_mm_case("128x64 XOR=1 mxfp4 m=1025 n=321",    GGML_TYPE_MXFP4,  GGML_TYPE_F32, 1025, 321, 256, 1, 1, 1, 1, false, false, 1e-4, [&]() { setenv("TOSH_C7_XOR", "1", 1); setenv("TOSH_C7_128_MIN_TG", "1", 1); });
    run_mm_case("128x64 LUT_DIS iq4_nl m=1025 n=129", GGML_TYPE_IQ4_NL, GGML_TYPE_F32, 1025, 129, 256, 1, 1, 1, 1, false, false, 1e-4, [&]() { setenv("TOSH_C7_LUT_DISABLE", "1", 1); setenv("TOSH_C7_128_MIN_TG", "1", 1); });
    run_mm_case("128x64 LUT_DIS iq4_xs m=1025 n=129", GGML_TYPE_IQ4_XS, GGML_TYPE_F32, 1025, 129, 256, 1, 1, 1, 1, false, false, 1e-4, [&]() { setenv("TOSH_C7_LUT_DISABLE", "1", 1); setenv("TOSH_C7_128_MIN_TG", "1", 1); });
    run_mm_case("128x64 F16 src1 q4_K m=1025 n=257",  GGML_TYPE_Q4_K,   GGML_TYPE_F16, 1025, 257, 256, 1, 1, 1, 1, false, false, 2e-4, [&]() { setenv("TOSH_C7_128_MIN_TG", "1", 1); });
    run_mm_case("128x64 F16 src1 iq4_nl m=1025 n=257",GGML_TYPE_IQ4_NL, GGML_TYPE_F16, 1025, 257, 256, 1, 1, 1, 1, false, false, 2e-4, [&]() { setenv("TOSH_C7_128_MIN_TG", "1", 1); });
    run_mm_case("4D bcast q8_0 bs=[3,2] nr=[2,2]",    GGML_TYPE_Q8_0,   GGML_TYPE_F32,  129,  65, 128, 3, 2, 2, 2, false, false, 1e-4, [&]() {});
    run_mm_case("non-contig src0 acc_f32 q4_K",       GGML_TYPE_Q4_K,   GGML_TYPE_F32,  257, 129, 256, 1, 1, 1, 1, true,  false, 1e-4, [&]() {});
    run_mm_case("unaligned src1 fallback q8_0",       GGML_TYPE_Q8_0,   GGML_TYPE_F32,  257, 129, 128, 1, 1, 1, 1, false, true,  1e-4, [&]() {});
    run_mm_case("nvfp4 f32 flush k=512 m=1025 n=257", GGML_TYPE_NVFP4,  GGML_TYPE_F32, 1025, 257, 512, 1, 1, 1, 1, false, false, 2e-4, [&]() { setenv("TOSH_C7_128_MIN_TG", "1", 1); });

    restore_env();
    std::printf("C7 BK=64 wave64 cases              : %d/%d passed: %s\n", passed, passed + failures, failures == 0 ? "OK" : "FAIL");
    ggml_backend_free(cpu);
    ggml_backend_free(gpu);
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
        (check_tier2b_fusion_guards() ? 0 : 1) +
        run_phase2_numerical_cases() +
        run_tier2a_numerical_cases() +
        run_tier2b_numerical_cases() +
        run_tier2b_tp2_cases() +
        run_pre4c_bugfix_cases() +
        run_pack4c1_moe_cases() +
        run_gdn_conv_replay_cases() +
        run_kpool_update_cases() +
        run_conv_dec_rollback_cases() +
        run_iq_q5k_w64_cases() +
        run_dsv4_hc_mix_cases() +
        run_dense_gu_act_cases() +
        run_norm_rope_gate_cases() +
        run_commit3_glue_cases() +
        run_msa_block_score_cases() +
        run_c5_ssm_kda_gdn_cases() +
        run_c5_adversarial_cases() +
        run_c9_q2k_mxfp4_w64_cases() +
        run_nemochonk_fusion_cases() +
        run_p1_1_add_rms_mul_cases() +
        run_c7_bk64_w64_cases();
    const bool fa_amd_env_ok = (std::getenv("TOSH_FA_AMD") != nullptr) == fa_amd_env_before;
    std::printf("TOSH_FA_AMD env untouched after Metal init: %s\n", fa_amd_env_ok ? "OK" : "FAIL");
    failures += fa_amd_env_ok ? 0 : 1;

    return failures == 0 ? 0 : 1;
}
