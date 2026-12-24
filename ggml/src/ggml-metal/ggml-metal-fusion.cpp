#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

static ggml_backend_buffer_t ggml_metal_fusion_root_buffer(const ggml_tensor * t) {
    if (!t) {
        return nullptr;
    }
    while (t->view_src) {
        t = t->view_src;
    }
    return t->buffer;
}

static ggml_metal_buffer_id ggml_metal_fusion_buffer_id(const ggml_tensor * t) {
    if (!t || !t->data) {
        return { nullptr, 0 };
    }
    ggml_backend_buffer_t buf = ggml_metal_fusion_root_buffer(t);
    if (!buf || !buf->context) {
        return { nullptr, 0 };
    }
    return ggml_metal_buffer_get_id((ggml_metal_buffer_t) buf->context, t);
}

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = ggml_metal_fusion_root_buffer(a);
    ggml_backend_buffer_t bb = ggml_metal_fusion_root_buffer(b);

    if (ba != bb) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    if (!ba || !ba->context || !a->data || !b->data) {
        return false;
    }

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

static size_t ggml_metal_fusion_tensor_bytes(const ggml_tensor * t) {
    size_t n = ggml_nbytes(t);
    if (t->view_src == nullptr && t->buffer != nullptr && t->buffer->buft != nullptr) {
        n = std::max(n, ggml_backend_buft_get_alloc_size(t->buffer->buft, const_cast<ggml_tensor *>(t)));
    }
    return n;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }

    ggml_backend_buffer_t ba = ggml_metal_fusion_root_buffer(a);
    ggml_backend_buffer_t bb = ggml_metal_fusion_root_buffer(b);
    if (!ba || !bb || ba != bb || !ba->context) {
        return false;
    }

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_metal_fusion_tensor_bytes(a)
        : bid_a.offs - bid_b.offs < ggml_metal_fusion_tensor_bytes(b);
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width, be contiguous rows, and the fused outputs must stay F32
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    GGML_ASSERT(fusion->ops.size() >= 2);

    // the fused kernel stores only the last node; each elided intermediate must be consumed
    // exactly once, else a second use (e.g. mul(a, a)) reads a buffer that is never written
    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < n_ops; j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        if (nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
// SCALE + SILU/SIGMOID [+ SCALE]: plain scales (no bias) around one activation, all F32 and contiguous
static bool ggml_metal_fusion_check_scale_unary(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const int n = (int) fusion->ops.size();
    for (int j = 0; j < n; j++) {
        const ggml_tensor * t = nodes[j];
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || (j > 0 && t->src[0] != nodes[j - 1])) {
            return false;
        }
        if (t->op == GGML_OP_SCALE && (t->src[1] || ggml_get_op_params_f32(t, 1) != 0.0f)) {
            return false;
        }
    }
    const ggml_tensor * src0 = nodes[0]->src[0];
    if (!src0 || src0->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(src0)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL && ggml_metal_fusion_overlap(nodes[n - 1], src0) &&
        (!ggml_is_contiguous(src0) || nodes[n - 1]->data != src0->data)) {
        return false;
    }
    const ggml_unary_op u = ggml_get_unary_op(nodes[1]);
    return u == GGML_UNARY_OP_SILU || u == GGML_UNARY_OP_SIGMOID;
}

static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || !ggml_is_contiguous(conv) ||
        un->type != GGML_TYPE_F32 || !ggml_is_contiguous(un) ||
        ggml_nelements(un) != ggml_nelements(conv)) {
        return false;
    }

    const ggml_tensor * conv_v = un->src[0];
    if (!conv_v || (conv_v != conv && !(conv_v->op == GGML_OP_RESHAPE && conv_v->view_src == conv &&
            conv_v->view_offs == 0 && ggml_nelements(conv_v) == ggml_nelements(conv)))) {
        return false;
    }

    int raw_idxs[3];
    ggml_op raw_ops[3];
    int n_raw = 0;
    raw_idxs[n_raw] = node_idxs[idx + 0]; raw_ops[n_raw++] = GGML_OP_SSM_CONV;
    if (conv_v != conv) {
        int r_idx = -1;
        for (int k = node_idxs[idx + 0] + 1; k < node_idxs[idx + 1]; ++k) {
            if (gf->nodes[k] == conv_v) { r_idx = k; break; }
        }
        if (r_idx < 0) {
            return false;
        }
        raw_idxs[n_raw] = r_idx; raw_ops[n_raw++] = GGML_OP_RESHAPE;
    }
    raw_idxs[n_raw] = node_idxs[idx + 1]; raw_ops[n_raw++] = GGML_OP_UNARY;

    const int out_idx = node_idxs[idx + 1];
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(un, conv->src[0]) || ggml_metal_fusion_overlap(un, conv->src[1])) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_ssm_conv_bias_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    const bool disabled = getenv("TOSH_SSM_CONV_BIAS_SILU_DISABLE") != nullptr;
    if (disabled) {
        return false;
    }

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * add  = nodes[1];
    const ggml_tensor * un   = nodes[2];

    if (conv->op != GGML_OP_SSM_CONV || add->op != GGML_OP_ADD || un->op != GGML_OP_UNARY || un->src[1] ||
        ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (!conv->src[0] || !conv->src[1] ||
        conv->type != GGML_TYPE_F32 || conv->src[0]->type != GGML_TYPE_F32 || conv->src[1]->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(conv->src[0]) || !ggml_is_contiguous(conv->src[1]) ||
        !ggml_is_contiguous(conv) || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
        un->type != GGML_TYPE_F32 || !ggml_is_contiguous(un) ||
        ggml_nelements(add) != ggml_nelements(conv) || ggml_nelements(un) != ggml_nelements(conv)) {
        return false;
    }

    auto is_same_view = [](const ggml_tensor * t, const ggml_tensor * base) {
        return t == base || (t && t->op == GGML_OP_RESHAPE && t->view_src == base && t->view_offs == 0 &&
                             ggml_nelements(t) == ggml_nelements(base));
    };

    const bool c0 = is_same_view(add->src[0], conv);
    const bool c1 = is_same_view(add->src[1], conv);
    if (c0 == c1) {
        return false;
    }

    const ggml_tensor * conv_v = c0 ? add->src[0] : add->src[1];
    const ggml_tensor * bias   = c0 ? add->src[1] : add->src[0];
    if (!bias || bias->type != GGML_TYPE_F32 || bias->nb[0] != sizeof(float) ||
        bias->ne[0] != conv->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1 ||
        add->ne[0] != conv->ne[0]) {
        return false;
    }

    const ggml_tensor * add_v = un->src[0];
    if (!is_same_view(add_v, add)) {
        return false;
    }

    int raw_idxs[5];
    ggml_op raw_ops[5];
    int n_raw = 0;
    raw_idxs[n_raw] = node_idxs[idx + 0]; raw_ops[n_raw++] = GGML_OP_SSM_CONV;
    if (conv_v != conv) {
        int r_idx = -1;
        for (int k = node_idxs[idx + 0] + 1; k < node_idxs[idx + 1]; ++k) {
            if (gf->nodes[k] == conv_v) { r_idx = k; break; }
        }
        if (r_idx < 0) {
            return false;
        }
        raw_idxs[n_raw] = r_idx; raw_ops[n_raw++] = GGML_OP_RESHAPE;
    }
    raw_idxs[n_raw] = node_idxs[idx + 1]; raw_ops[n_raw++] = GGML_OP_ADD;
    if (add_v != add) {
        int r_idx = -1;
        for (int k = node_idxs[idx + 1] + 1; k < node_idxs[idx + 2]; ++k) {
            if (gf->nodes[k] == add_v) { r_idx = k; break; }
        }
        if (r_idx < 0) {
            return false;
        }
        raw_idxs[n_raw] = r_idx; raw_ops[n_raw++] = GGML_OP_RESHAPE;
    }
    raw_idxs[n_raw] = node_idxs[idx + 2]; raw_ops[n_raw++] = GGML_OP_UNARY;

    const int out_idx = node_idxs[idx + 2];
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(un, conv->src[0]) || ggml_metal_fusion_overlap(un, conv->src[1]) ||
            ggml_metal_fusion_overlap(un, bias)) {
            return false;
        }
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 16

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// [MUL +] L2_NORM + SCALE (row norm clipping)
static bool ggml_metal_fusion_check_l2_norm_scale(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int  n_ops   = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }
    const bool has_mul = fusion->ops[0] == GGML_OP_MUL;
    const bool has_tau = fusion->ops[n_ops - 1] == GGML_OP_MUL;
    const ggml_tensor * l2  = nodes[has_mul ? 1 : 0];
    const ggml_tensor * sc  = nodes[has_mul ? 2 : 1];
    const ggml_tensor * tm  = has_tau ? nodes[n_ops - 1] : nullptr;
    const ggml_tensor * dst = has_tau ? tm : sc;

    if (sc->op != GGML_OP_SCALE || sc->src[0] != l2 || sc->src[1] != nullptr ||
        l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32) {
        return false;
    }

    // fused kernel applies pure scale without bias
    if (ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return false;
    }

    const ggml_tensor * src0 = has_mul ? nodes[0]->src[0] : l2->src[0];
    const ggml_tensor * src1 = has_mul ? nodes[0]->src[1] : nullptr;

    if (!src0 || src0->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(dst)) {
        return false;
    }

    const ggml_tensor * tau = nullptr;
    if (has_tau) {
        if (!tm || tm->type != GGML_TYPE_F32 || (tm->src[0] == sc) == (tm->src[1] == sc) || !ggml_are_same_shape(sc, tm)) {
            return false;
        }
        tau = tm->src[0] == sc ? tm->src[1] : tm->src[0];
        if (!tau || tau->type != GGML_TYPE_F32 || tau->ne[0] != 1 ||
            tau->ne[1] <= 0 || tau->ne[2] <= 0 || tau->ne[3] <= 0 ||
            sc->ne[1] % tau->ne[1] != 0 || sc->ne[2] % tau->ne[2] != 0 || sc->ne[3] % tau->ne[3] != 0) {
            return false;
        }
    }

    auto same_layout = [](const ggml_tensor * a, const ggml_tensor * b) {
        return a->data == b->data &&
               a->nb[1] == b->nb[1] && a->nb[2] == b->nb[2] && a->nb[3] == b->nb[3];
    };

    if (mode == GGML_METAL_FUSION_FULL && !same_layout(dst, src0) && ggml_metal_fusion_overlap(dst, src0)) {
        return false;
    }

    if (has_mul) {
        if (!src1 || l2->src[0] != nodes[0] || !ggml_are_same_shape(src0, nodes[0]) ||
            src1->type != GGML_TYPE_F32 || src1->ne[0] != src0->ne[0] || !ggml_is_contiguous_rows(src1)) {
            return false;
        }
        if (mode == GGML_METAL_FUSION_FULL &&
            !(ggml_are_same_shape(src1, dst) && same_layout(dst, src1)) &&
            ggml_metal_fusion_overlap(dst, src1)) {
            return false;
        }
    }

    if (has_tau && mode == GGML_METAL_FUSION_FULL && ggml_metal_fusion_overlap(dst, tau)) {
        return false;
    }

    return true;
}

// SSM_CONV + ADD + SCALE [+ ADD]
static bool ggml_metal_fusion_check_ssm_conv_res(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n_ops = (int) fusion->ops.size();
    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * add1 = nodes[1];
    const ggml_tensor * sc   = nodes[2];
    const ggml_tensor * add2 = n_ops == 4 ? nodes[3] : nullptr;

    if (!conv->src[0] || !conv->src[1] || !ggml_is_contiguous(conv) ||
        conv->type != GGML_TYPE_F32 || conv->src[0]->type != GGML_TYPE_F32 || conv->src[1]->type != GGML_TYPE_F32 ||
        conv->src[0]->nb[0] != sizeof(float) || conv->src[1]->nb[0] != sizeof(float) ||
        conv->src[1]->ne[1] != conv->ne[0] || conv->src[1]->ne[2] != 1 || conv->src[1]->ne[3] != 1 ||
        conv->ne[1] > 8 || conv->ne[3] != 1 || add1->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 ||
        (add2 && add2->type != GGML_TYPE_F32)) {
        return false;
    }

    // conv output may pass through a contiguous reshape before add1
    auto is_conv_out = [conv](const ggml_tensor * t) {
        return t == conv || (t->op == GGML_OP_RESHAPE && t->view_src == conv && t->view_offs == 0 &&
                             ggml_nelements(t) == ggml_nelements(conv));
    };

    const bool c0 = is_conv_out(add1->src[0]);
    const bool c1 = is_conv_out(add1->src[1]);
    if (c0 == c1) {
        return false;
    }

    const ggml_tensor * conv_v = c0 ? add1->src[0] : add1->src[1];
    const ggml_tensor * r1     = c0 ? add1->src[1] : add1->src[0];
    if (r1->type != GGML_TYPE_F32 || !ggml_is_contiguous(r1) || !ggml_are_same_shape(r1, add1) ||
        add1->ne[0] != conv->ne[0] || ggml_nelements(add1) != ggml_nelements(conv) || !ggml_is_contiguous(add1)) {
        return false;
    }

    if (sc->src[0] != add1 || sc->src[1] != nullptr || ggml_get_op_params_f32(sc, 1) != 0.0f || !ggml_is_contiguous(sc)) {
        return false;
    }

    const ggml_tensor * r2 = nullptr;
    if (add2) {
        if ((add2->src[0] == sc) == (add2->src[1] == sc)) {
            return false;
        }
        r2 = add2->src[0] == sc ? add2->src[1] : add2->src[0];
        if (!ggml_are_same_shape(sc, add2) || r2->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(r2) || !ggml_are_same_shape(r2, add2) || !ggml_is_contiguous(add2)) {
            return false;
        }
    }

    // build raw node list including optional intermediate reshape for elidable-use validation
    int raw_idxs[5];
    ggml_op raw_ops[5];
    int n_raw = 0;
    raw_idxs[n_raw] = node_idxs[idx];
    raw_ops[n_raw]  = GGML_OP_SSM_CONV;
    n_raw++;

    if (conv_v != conv) {
        int r_idx = -1;
        for (int k = node_idxs[idx] + 1; k < node_idxs[idx + 1]; ++k) {
            if (gf->nodes[k] == conv_v) {
                r_idx = k;
                break;
            }
        }
        if (r_idx < 0) {
            return false;
        }
        raw_idxs[n_raw] = r_idx;
        raw_ops[n_raw]  = GGML_OP_RESHAPE;
        n_raw++;
    }

    for (int j = 1; j < n_ops; ++j) {
        raw_idxs[n_raw] = node_idxs[idx + j];
        raw_ops[n_raw]  = fusion->ops[j];
        n_raw++;
    }

    const int out_idx = raw_idxs[n_raw - 1];
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * dst = add2 ? add2 : sc;
        if (ggml_metal_fusion_overlap(dst, conv->src[0]) || ggml_metal_fusion_overlap(dst, conv->src[1]) ||
            (dst->data != r1->data && ggml_metal_fusion_overlap(dst, r1)) ||
            (r2 && dst->data != r2->data && ggml_metal_fusion_overlap(dst, r2))) {
            return false;
        }
    }

    return true;
}

// gated mix: (cur - tanh(w_f * gate) * cur) + tanh(w_g * gate) * msg
static bool ggml_metal_fusion_check_control(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * m_f = nodes[0];
    const ggml_tensor * t_f = nodes[1];
    const ggml_tensor * p_f = nodes[2];
    const ggml_tensor * sub = nodes[3];
    const ggml_tensor * m_g = nodes[4];
    const ggml_tensor * t_g = nodes[5];
    const ggml_tensor * p_g = nodes[6];
    const ggml_tensor * add = nodes[7];

    if (ggml_get_unary_op(t_f) != GGML_UNARY_OP_TANH || ggml_get_unary_op(t_g) != GGML_UNARY_OP_TANH) {
        return false;
    }

    if (t_f->src[0] != m_f || t_g->src[0] != m_g || m_g->src[1] != m_f->src[1]) {
        return false;
    }

    if ((p_f->src[0] == t_f) == (p_f->src[1] == t_f)) {
        return false;
    }
    const ggml_tensor * cur = p_f->src[0] == t_f ? p_f->src[1] : p_f->src[0];
    if (sub->src[0] != cur || sub->src[1] != p_f) {
        return false;
    }

    if ((p_g->src[0] == t_g) == (p_g->src[1] == t_g)) {
        return false;
    }
    const ggml_tensor * msg = p_g->src[0] == t_g ? p_g->src[1] : p_g->src[0];
    if (!((add->src[0] == sub && add->src[1] == p_g) || (add->src[0] == p_g && add->src[1] == sub))) {
        return false;
    }

    const ggml_tensor * w_f  = m_f->src[0];
    const ggml_tensor * w_g  = m_g->src[0];
    const ggml_tensor * gate = m_f->src[1];

    if (!w_f || !w_g || !gate || !cur || !msg) {
        return false;
    }

    if (ggml_get_src_scale(m_f, 0) != nullptr || ggml_get_src_scale(m_f, 1) != nullptr ||
        ggml_get_src_scale(m_g, 0) != nullptr || ggml_get_src_scale(m_g, 1) != nullptr) {
        return false;
    }

    if (w_f->type != w_g->type ||
        (w_f->type != GGML_TYPE_F32 && w_f->type != GGML_TYPE_F16 && w_f->type != GGML_TYPE_BF16)) {
        return false;
    }

    if (!ggml_are_same_shape(w_f, w_g) || !ggml_is_contiguous(w_f) || !ggml_is_contiguous(w_g) ||
        w_f->ne[0] < 4 || w_f->ne[0] % 4 != 0 || w_f->ne[2] != 1 || w_f->ne[3] != 1) {
        return false;
    }

    if (gate->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate) ||
        gate->ne[0] != w_f->ne[0] || gate->ne[1] > 8 || gate->ne[2] != 1 || gate->ne[3] != 1) {
        return false;
    }

    if (cur->type != GGML_TYPE_F32 || msg->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous_rows(cur) || !ggml_is_contiguous_rows(msg) || !ggml_is_contiguous(add) ||
        !ggml_are_same_shape(cur, add) || !ggml_are_same_shape(msg, add) ||
        add->ne[0] != w_f->ne[1] || add->ne[1] != gate->ne[1] || add->ne[2] != 1 || add->ne[3] != 1) {
        return false;
    }

    const int out_idx = node_idxs[idx + 7];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 8, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const size_t w_align = 4 * ggml_type_size(w_f->type);
        const ggml_metal_buffer_id bid_wf = ggml_metal_fusion_buffer_id(w_f);
        const ggml_metal_buffer_id bid_wg = ggml_metal_fusion_buffer_id(w_g);
        const ggml_metal_buffer_id bid_g  = ggml_metal_fusion_buffer_id(gate);
        if (!bid_wf.metal || !bid_wg.metal || !bid_g.metal ||
            bid_wf.offs % w_align != 0 || bid_wg.offs % w_align != 0 || bid_g.offs % 16 != 0) {
            return false;
        }
        if (ggml_metal_fusion_overlap(add, gate) || ggml_metal_fusion_overlap(add, w_f) || ggml_metal_fusion_overlap(add, w_g) ||
            (add->data != cur->data && ggml_metal_fusion_overlap(add, cur)) ||
            (add->data != msg->data && ggml_metal_fusion_overlap(add, msg))) {
            return false;
        }
    }

    return true;
}

// CONT(TRANSPOSE(s)) + MUL_MAT(cont, y) for short contraction dimension K < 32
static bool ggml_metal_fusion_check_cont_mm_short(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * c  = nodes[0];
    const ggml_tensor * mm = nodes[1];

    if (c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c) ||
        c->src[0] == nullptr || c->src[0]->op != GGML_OP_TRANSPOSE || c->src[0]->src[0] == nullptr) {
        return false;
    }

    const ggml_tensor * t = c->src[0];
    const ggml_tensor * s = t->src[0];
    if (s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s) ||
        t->nb[0] != s->nb[1] || t->nb[1] != s->nb[0] || t->nb[2] != s->nb[2] ||
        s->ne[1] <= 0 || s->ne[1] >= 32 || s->ne[3] != 1 ||
        c->ne[0] != s->ne[1] || c->ne[1] != s->ne[0] || c->ne[2] != s->ne[2] || c->ne[3] != 1) {
        return false;
    }

    if (mm->src[0] != c || mm->src[1] == nullptr || mm->src[1] == c || mm->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(mm) || mm->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm->src[1]) ||
        ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr ||
        mm->src[1]->ne[0] != s->ne[1] || mm->src[1]->ne[2] != s->ne[2] || mm->src[1]->ne[3] != 1) {
        return false;
    }

    const int out_idx = node_idxs[idx + 1];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 2, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(mm, s) || ggml_metal_fusion_overlap(mm, mm->src[1])) {
            return false;
        }
    }

    return true;
}

struct ggml_metal_conv_store_info {
    int                 store_idx; // 1 for CPY, 4 for SET_ROWS rollback
    int64_t             n_slots;   // 1 for CPY, Kw for SET_ROWS
    const ggml_tensor * state_dst; // cell (CPY) or slots (SET_ROWS)
};

// validate state store after cat: CPY(last_view, cell) or rollback ARANGE+SCALE+CPY(I32)+SET_ROWS
static bool ggml_metal_fusion_check_conv_store(
        const ggml_tensor * const * nodes,
              int64_t               nc,
              int64_t               n_tok,
              int64_t               C,
              int64_t               S,
        std::vector<const ggml_tensor *> & internal,
        ggml_metal_conv_store_info       & out) {
    const ggml_tensor * cat = nodes[0];
    if (nodes[1]->op == GGML_OP_CPY) {
        const ggml_tensor * cpy  = nodes[1];
        const ggml_tensor * last = cpy->src[0];
        const ggml_tensor * cell = cpy->src[1];
        if (!last || !cell || last->op != GGML_OP_VIEW || last->view_src != cat ||
            last->view_offs != (size_t) n_tok * sizeof(float) ||
            last->type != GGML_TYPE_F32 || last->ne[0] != nc - 1 || last->ne[1] != C ||
            last->ne[2] != S || last->ne[3] != 1 ||
            last->nb[0] != sizeof(float) || last->nb[1] != cat->nb[1] || last->nb[2] != cat->nb[2]) {
            return false;
        }
        if (cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) ||
            cell->ne[0] != (nc - 1) * C || cell->ne[1] != S ||
            cell->ne[2] != 1 || cell->ne[3] != 1 ||
            (S > 1 && cell->nb[1] < (size_t) cell->ne[0] * sizeof(float))) {
            return false;
        }
        internal.push_back(last);
        internal.push_back(cpy);
        out = { 1, 1, cell };
        return true;
    }

    if (nodes[1]->op != GGML_OP_ARANGE) {
        return false;
    }
    const ggml_tensor * arange    = nodes[1];
    const ggml_tensor * sc_slot   = nodes[2];
    const ggml_tensor * cast_slot = nodes[3];
    const ggml_tensor * set_rows  = nodes[4];

    const int64_t K = arange->ne[0];
    if (K < 1 || K > 1024 || arange->type != GGML_TYPE_F32 ||
        arange->ne[1] != 1 || arange->ne[2] != 1 || arange->ne[3] != 1 ||
        ggml_get_op_params_f32(arange, 0) != 0.0f ||
        ggml_get_op_params_f32(arange, 1) != (float) K ||
        ggml_get_op_params_f32(arange, 2) != 1.0f) {
        return false;
    }
    if (sc_slot->src[0] != arange || sc_slot->src[1] != nullptr || sc_slot->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(sc_slot) ||
        ggml_get_op_params_f32(sc_slot, 0) != -1.0f ||
        ggml_get_op_params_f32(sc_slot, 1) != (float) (K - 1)) {
        return false;
    }
    if (cast_slot->src[0] != sc_slot || cast_slot->src[1] != cast_slot ||
        cast_slot->type != GGML_TYPE_I32 || !ggml_is_contiguous(cast_slot) ||
        cast_slot->ne[0] != K || cast_slot->ne[1] != 1 || cast_slot->ne[2] != 1 || cast_slot->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * windows    = set_rows->src[0];
    const ggml_tensor * slot_order = set_rows->src[1];
    const ggml_tensor * slots      = set_rows->src[2];
    if (!windows || !slot_order || !slots) {
        return false;
    }
    const ggml_tensor * slots_root = slots->view_src ? slots->view_src : slots;
    if (set_rows->view_src != slots_root || set_rows->view_offs != slots->view_offs ||
        set_rows->nb[0] != slots->nb[0] || set_rows->nb[1] != slots->nb[1] ||
        set_rows->nb[2] != slots->nb[2] || set_rows->nb[3] != slots->nb[3]) {
        return false;
    }

    const int64_t Kw = slot_order->ne[0];
    if (Kw < 1 || Kw > K || Kw > n_tok ||
        slot_order->type != GGML_TYPE_I32 || slot_order->nb[0] != sizeof(int32_t) ||
        slot_order->ne[1] != 1 || slot_order->ne[2] != 1 || slot_order->ne[3] != 1) {
        return false;
    }
    if (slot_order != cast_slot) {
        if (slot_order->op != GGML_OP_VIEW || slot_order->view_src != cast_slot ||
            slot_order->view_offs != (size_t) (K - Kw) * sizeof(int32_t)) {
            return false;
        }
    } else if (Kw != K) {
        return false;
    }

    if (windows->op != GGML_OP_VIEW || windows->view_src != cat ||
        windows->view_offs != (size_t) (n_tok - (Kw - 1)) * sizeof(float) ||
        windows->type != GGML_TYPE_F32 ||
        windows->ne[0] != nc - 1 || windows->ne[1] != Kw || windows->ne[2] != C || windows->ne[3] != S ||
        windows->nb[0] != sizeof(float) || (Kw > 1 && windows->nb[1] != sizeof(float)) ||
        windows->nb[2] != cat->nb[1] || windows->nb[3] != cat->nb[2]) {
        return false;
    }

    if (slots->type != GGML_TYPE_F32 || slots->nb[0] != sizeof(float) ||
        slots->ne[0] != nc - 1 || slots->ne[1] != K || slots->ne[2] != C || slots->ne[3] != S) {
        return false;
    }

    // verify written (slot, ch, seq) elements in slots are pairwise disjoint
    struct { int64_t n; size_t nb; } ds[3];
    int nd = 0;
    if (Kw > 1) { ds[nd++] = { Kw, slots->nb[1] }; }
    if (C  > 1) { ds[nd++] = { C,  slots->nb[2] }; }
    if (S  > 1) { ds[nd++] = { S,  slots->nb[3] }; }
    for (int a = 0; a < nd; ++a) {
        for (int b = a + 1; b < nd; ++b) {
            if (ds[b].nb < ds[a].nb) {
                std::swap(ds[a], ds[b]);
            }
        }
    }
    size_t span = (size_t) (nc - 1) * sizeof(float);
    for (int a = 0; a < nd; ++a) {
        if (ds[a].nb < span) {
            return false;
        }
        if (a + 1 < nd) {
            span = (size_t) ds[a].n * ds[a].nb;
        }
    }

    internal.push_back(windows);
    internal.push_back(arange);
    internal.push_back(sc_slot);
    internal.push_back(cast_slot);
    if (slot_order != cast_slot) {
        internal.push_back(slot_order);
    }
    internal.push_back(set_rows);
    out = { 4, Kw, slots };
    return true;
}

static bool ggml_metal_fusion_conv_safe_past_alias(
        const ggml_metal_conv_store_info & st,
        const ggml_tensor                * past,
              int64_t                      nc,
              int64_t                      C,
              int64_t                      S) {
    const ggml_tensor * dst_st = st.state_dst;
    if (dst_st->data != past->data) {
        return false;
    }
    if (st.store_idx == 1) {
        return past->nb[1] == (size_t) (nc - 1) * sizeof(float) &&
               (S == 1 || (past->nb[2] == dst_st->nb[1] && dst_st->nb[1] >= (size_t) dst_st->ne[0] * sizeof(float)));
    }
    const size_t min_slot_stride = S == 1
        ? (size_t) C * dst_st->nb[2]
        : (size_t) S * dst_st->nb[3];
    return dst_st->nb[2] == past->nb[1] &&
           dst_st->nb[2] >= (size_t) (nc - 1) * sizeof(float) &&
           (S == 1 || (dst_st->nb[3] == past->nb[2] && dst_st->nb[3] >= (size_t) C * dst_st->nb[2])) &&
           (st.n_slots == 1 || dst_st->nb[1] >= min_slot_stride);
}

// CONCAT(past, cur_t, dim=0) + state_store(CPY or rollback SET_ROWS) + SSM_CONV + ADD + SCALE [+ ADD] for small T (1..8)
static bool ggml_metal_fusion_check_convolve_dec(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n_ops     = (int) fusion->ops.size();
    const int store_idx = nodes[1]->op == GGML_OP_ARANGE ? 4 : 1;
    const ggml_tensor * cat  = nodes[0];
    const ggml_tensor * conv = nodes[store_idx + 1];
    const ggml_tensor * add1 = nodes[store_idx + 2];
    const ggml_tensor * sc   = nodes[store_idx + 3];
    const ggml_tensor * add2 = n_ops == store_idx + 5 ? nodes[store_idx + 4] : nullptr;

    if (cat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cat, 0) != 0 || cat->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * past  = cat->src[0];
    const ggml_tensor * cur_v = cat->src[1];
    if (!past || !cur_v || !conv->src[1] || past->type != GGML_TYPE_F32 || cur_v->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t nc    = conv->src[1]->ne[0];
    const int64_t n_tok = cur_v->ne[0];
    const int64_t C     = cat->ne[1];
    const int64_t S     = cat->ne[2];
    if (nc < 2 || nc > 16 || n_tok < 1 || n_tok > 8 || nc - 1 + n_tok > 24 ||
        cat->ne[0] != nc - 1 + n_tok ||
        past->ne[0] != nc - 1 || past->nb[0] != sizeof(float) ||
        cur_v->ne[1] != C || cur_v->ne[2] != S) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + n_ops - 1];
    if (raw_end - raw_start + 1 > GGML_METAL_FUSION_MAX) {
        return false;
    }

    std::vector<const ggml_tensor *> internal;
    internal.reserve(20);
    internal.push_back(cat);

    ggml_metal_conv_store_info store = {};
    if (!ggml_metal_fusion_check_conv_store(nodes, nc, n_tok, C, S, internal, store) ||
        store.store_idx != store_idx) {
        return false;
    }

    if (conv->src[0] != cat || !ggml_is_contiguous(conv) ||
        conv->type != GGML_TYPE_F32 || conv->src[1]->type != GGML_TYPE_F32 ||
        conv->src[1]->ne[0] != nc || conv->src[1]->ne[1] != C ||
        conv->src[1]->ne[2] != 1 || conv->src[1]->ne[3] != 1 || conv->src[1]->nb[0] != sizeof(float) ||
        conv->ne[0] != C || conv->ne[1] != n_tok || conv->ne[2] != S || conv->ne[3] != 1) {
        return false;
    }

    auto is_conv_out = [conv](const ggml_tensor * t) {
        return t == conv || (t->op == GGML_OP_RESHAPE && t->view_src == conv && t->view_offs == 0 &&
                             ggml_nelements(t) == ggml_nelements(conv));
    };
    const bool c0 = is_conv_out(add1->src[0]);
    const bool c1 = is_conv_out(add1->src[1]);
    if (c0 == c1) {
        return false;
    }
    const ggml_tensor * conv_v = c0 ? add1->src[0] : add1->src[1];
    const ggml_tensor * r1     = c0 ? add1->src[1] : add1->src[0];
    if (r1->type != GGML_TYPE_F32 || !ggml_is_contiguous(r1) || !ggml_are_same_shape(r1, add1) ||
        add1->type != GGML_TYPE_F32 || add1->ne[0] != conv->ne[0] ||
        ggml_nelements(add1) != ggml_nelements(conv) || !ggml_is_contiguous(add1)) {
        return false;
    }

    if (sc->src[0] != add1 || sc->src[1] != nullptr || sc->type != GGML_TYPE_F32 ||
        ggml_get_op_params_f32(sc, 1) != 0.0f || !ggml_is_contiguous(sc)) {
        return false;
    }

    const ggml_tensor * r2 = nullptr;
    if (add2) {
        if ((add2->src[0] == sc) == (add2->src[1] == sc) || add2->type != GGML_TYPE_F32) {
            return false;
        }
        r2 = add2->src[0] == sc ? add2->src[1] : add2->src[0];
        if (!ggml_are_same_shape(sc, add2) || r2->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(r2) || !ggml_are_same_shape(r2, add2) || !ggml_is_contiguous(add2)) {
            return false;
        }
    }

    internal.push_back(conv);
    if (conv_v != conv) {
        internal.push_back(conv_v);
    }
    internal.push_back(add1);
    internal.push_back(sc);
    if (add2) {
        internal.push_back(add2);
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    ggml_op raw_ops[GGML_METAL_FUSION_MAX];
    int n_raw = 0;
    for (int k = raw_start; k <= raw_end; ++k) {
        const ggml_tensor * t = gf->nodes[k];
        bool match = false;
        for (const ggml_tensor * it : internal) {
            if (it == t) { match = true; break; }
        }
        if (match) {
            if (n_raw >= GGML_METAL_FUSION_MAX) {
                return false;
            }
            raw_idxs[n_raw] = k;
            raw_ops[n_raw]  = t->op;
            n_raw++;
        }
    }
    for (const ggml_tensor * it : internal) {
        bool found = false;
        for (int j = 0; j < n_raw; ++j) {
            if (gf->nodes[raw_idxs[j]] == it) { found = true; break; }
        }
        if (!found) {
            return false;
        }
    }

    const int outputs[2] = { node_idxs[idx + store.store_idx], raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * dst  = add2 ? add2 : sc;
        const ggml_tensor * cell = store.state_dst;
        const bool safe_past_alias = ggml_metal_fusion_conv_safe_past_alias(store, past, nc, C, S);
        const bool safe_cur_alias  =
            dst->data == cur_v->data &&
            cur_v->nb[1] == sizeof(float) &&
            (n_tok == 1 || cur_v->nb[0] == (size_t) C * sizeof(float)) &&
            (S == 1 || cur_v->nb[2] == (size_t) n_tok * C * sizeof(float));
        if (ggml_metal_fusion_overlap(dst, past) || ggml_metal_fusion_overlap(dst, conv->src[1]) ||
            ggml_metal_fusion_overlap(dst, cell) ||
            (!safe_cur_alias && ggml_metal_fusion_overlap(dst, cur_v)) ||
            (dst->data != r1->data && ggml_metal_fusion_overlap(dst, r1)) ||
            (r2 && dst->data != r2->data && ggml_metal_fusion_overlap(dst, r2)) ||
            (!safe_past_alias && ggml_metal_fusion_overlap(cell, past)) ||
            ggml_metal_fusion_overlap(cell, conv->src[1]) || ggml_metal_fusion_overlap(cell, r1) ||
            ggml_metal_fusion_overlap(cell, cur_v) || (r2 && ggml_metal_fusion_overlap(cell, r2))) {
            return false;
        }
    }

    return true;
}

// [GET_ROWS(past_tbl, s_copy) +] CONCAT(past, cur_t, dim=0) + state_store(CPY or rollback SET_ROWS) + SSM_CONV [+ ADD(bias)] + UNARY(SILU) for small T (1..16)
static bool ggml_metal_fusion_check_convolve_silu_dec(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int  n_ops   = (int) fusion->ops.size();
    const bool has_gr  = nodes[0]->op == GGML_OP_GET_ROWS;
    const int  cat_off = has_gr ? 1 : 0;
    const bool is_rb   = nodes[cat_off + 1]->op == GGML_OP_ARANGE;
    const int  st_off  = is_rb ? 4 : 1;
    const bool has_b   = nodes[cat_off + st_off + 2]->op == GGML_OP_ADD;

    const bool bias_disabled = getenv("TOSH_SSM_CONV_BIAS_SILU_DISABLE") != nullptr;
    if (has_b && bias_disabled) {
        return false;
    }
    if (n_ops != cat_off + st_off + (has_b ? 4 : 3)) {
        return false;
    }

    const ggml_tensor * gr   = has_gr ? nodes[0] : nullptr;
    const ggml_tensor * cat  = nodes[cat_off];
    const ggml_tensor * conv = nodes[cat_off + st_off + 1];
    const ggml_tensor * add  = has_b ? nodes[cat_off + st_off + 2] : nullptr;
    const ggml_tensor * silu = nodes[n_ops - 1];

    if (cat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cat, 0) != 0 || cat->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * past  = cat->src[0];
    const ggml_tensor * cur_v = cat->src[1];
    if (!past || !cur_v || !conv->src[1] || past->type != GGML_TYPE_F32 || cur_v->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t nc    = conv->src[1]->ne[0];
    const int64_t n_tok = cur_v->ne[0];
    const int64_t C     = cat->ne[1];
    const int64_t S     = cat->ne[2];
    if (nc < 2 || nc > 16 || n_tok < 1 || n_tok > 16 || nc - 1 + n_tok > 24 ||
        cat->ne[0] != nc - 1 + n_tok ||
        past->ne[0] != nc - 1 || past->nb[0] != sizeof(float) ||
        cur_v->ne[1] != C || cur_v->ne[2] != S) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + n_ops - 1];
    if (raw_end - raw_start + 1 > GGML_METAL_FUSION_MAX) {
        return false;
    }

    std::vector<const ggml_tensor *> internal;
    internal.reserve(24);

    const ggml_tensor * past_tbl  = nullptr;
    const ggml_tensor * past_rows = nullptr;
    if (has_gr) {
        // S == 1 guarantees disjoint per-channel reads/writes even when cell aliases past_tbl
        if (S != 1 || !gr->src[0] || !gr->src[1] ||
            gr->type != GGML_TYPE_F32 || gr->ne[0] != (nc - 1) * C || gr->ne[1] != 1 ||
            gr->ne[2] != 1 || gr->ne[3] != 1 || !ggml_is_contiguous(gr)) {
            return false;
        }
        past_tbl  = gr->src[0];
        past_rows = gr->src[1];
        if (past_tbl->type != GGML_TYPE_F32 || past_tbl->nb[0] != sizeof(float) ||
            past_tbl->ne[0] != (nc - 1) * C || past_tbl->ne[2] != 1 || past_tbl->ne[3] != 1 ||
            past_tbl->nb[1] < (size_t) (nc - 1) * C * sizeof(float) ||
            past_rows->type != GGML_TYPE_I32 || past_rows->nb[0] != sizeof(int32_t) ||
            past_rows->ne[0] != 1 || past_rows->ne[1] != 1 || past_rows->ne[2] != 1 || past_rows->ne[3] != 1) {
            return false;
        }
        if (past->nb[1] != (size_t) (nc - 1) * sizeof(float)) {
            return false;
        }
        internal.push_back(gr);
        const ggml_tensor * cur_p = past;
        int depth = 0;
        while (cur_p && cur_p != gr && depth < 4) {
            if ((cur_p->op != GGML_OP_RESHAPE && cur_p->op != GGML_OP_VIEW) ||
                cur_p->view_offs != 0 || ggml_nelements(cur_p) != ggml_nelements(gr)) {
                return false;
            }
            internal.push_back(cur_p);
            cur_p = cur_p->view_src;
            depth++;
        }
        if (cur_p != gr) {
            return false;
        }
    }

    internal.push_back(cat);

    ggml_metal_conv_store_info store = {};
    if (!ggml_metal_fusion_check_conv_store(nodes + cat_off, nc, n_tok, C, S, internal, store) ||
        store.store_idx != st_off) {
        return false;
    }

    if (conv->src[0] != cat || !ggml_is_contiguous(conv) ||
        conv->type != GGML_TYPE_F32 || conv->src[1]->type != GGML_TYPE_F32 ||
        conv->src[1]->ne[0] != nc || conv->src[1]->ne[1] != C ||
        conv->src[1]->ne[2] != 1 || conv->src[1]->ne[3] != 1 || conv->src[1]->nb[0] != sizeof(float) ||
        conv->ne[0] != C || conv->ne[1] != n_tok || conv->ne[2] != S || conv->ne[3] != 1) {
        return false;
    }
    internal.push_back(conv);

    auto is_same_view = [](const ggml_tensor * t, const ggml_tensor * base) {
        return t == base || (t && t->op == GGML_OP_RESHAPE && t->view_src == base && t->view_offs == 0 &&
                             ggml_nelements(t) == ggml_nelements(base));
    };

    const ggml_tensor * bias     = nullptr;
    const ggml_tensor * silu_src = conv;
    if (has_b) {
        const bool c0 = is_same_view(add->src[0], conv);
        const bool c1 = is_same_view(add->src[1], conv);
        if (c0 == c1) {
            return false;
        }
        const ggml_tensor * conv_v = c0 ? add->src[0] : add->src[1];
        bias = c0 ? add->src[1] : add->src[0];
        if (!bias || bias->type != GGML_TYPE_F32 || bias->nb[0] != sizeof(float) ||
            bias->ne[0] != C || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1 ||
            add->type != GGML_TYPE_F32 || add->ne[0] != C ||
            ggml_nelements(add) != ggml_nelements(conv) || !ggml_is_contiguous(add)) {
            return false;
        }
        if (conv_v != conv) {
            internal.push_back(conv_v);
        }
        internal.push_back(add);
        silu_src = add;
    }

    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[1] || silu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(silu) || ggml_nelements(silu) != ggml_nelements(conv)) {
        return false;
    }
    const ggml_tensor * pre_silu = silu->src[0];
    if (!is_same_view(pre_silu, silu_src)) {
        return false;
    }
    if (pre_silu != silu_src) {
        internal.push_back(pre_silu);
    }
    internal.push_back(silu);

    int raw_idxs[GGML_METAL_FUSION_MAX];
    ggml_op raw_ops[GGML_METAL_FUSION_MAX];
    int n_raw = 0;
    for (int k = raw_start; k <= raw_end; ++k) {
        const ggml_tensor * t = gf->nodes[k];
        bool match = false;
        for (const ggml_tensor * it : internal) {
            if (it == t) { match = true; break; }
        }
        if (match) {
            if (n_raw >= GGML_METAL_FUSION_MAX) {
                return false;
            }
            raw_idxs[n_raw] = k;
            raw_ops[n_raw]  = t->op;
            n_raw++;
        }
    }
    for (const ggml_tensor * it : internal) {
        bool found = false;
        for (int j = 0; j < n_raw; ++j) {
            if (gf->nodes[raw_idxs[j]] == it) { found = true; break; }
        }
        if (!found) {
            return false;
        }
    }

    const int outputs[2] = { node_idxs[idx + cat_off + store.store_idx], raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * cell = store.state_dst;
        bool safe_past_alias = false;
        if (has_gr) {
            const uintptr_t p_cell = (uintptr_t) cell->data;
            const uintptr_t p_tbl  = (uintptr_t) past_tbl->data;
            const bool off_ok = p_cell >= p_tbl && ((p_cell - p_tbl) % past_tbl->nb[1]) == 0;
            if (store.store_idx == 1) {
                safe_past_alias = off_ok;
            } else {
                safe_past_alias = off_ok &&
                    cell->nb[2] == (size_t) (nc - 1) * sizeof(float) &&
                    (store.n_slots == 1 || (cell->nb[1] % past_tbl->nb[1]) == 0);
            }
        } else {
            safe_past_alias = ggml_metal_fusion_conv_safe_past_alias(store, past, nc, C, S);
        }

        const bool safe_cur_alias =
            silu->data == cur_v->data &&
            cur_v->nb[1] == sizeof(float) &&
            (n_tok == 1 || cur_v->nb[0] == (size_t) C * sizeof(float)) &&
            (S == 1 || cur_v->nb[2] == (size_t) n_tok * C * sizeof(float));

        const ggml_tensor * past_mem = has_gr ? past_tbl : past;
        if (ggml_metal_fusion_overlap(silu, past_mem) ||
            (past_rows && ggml_metal_fusion_overlap(silu, past_rows)) ||
            ggml_metal_fusion_overlap(silu, conv->src[1]) ||
            (bias && ggml_metal_fusion_overlap(silu, bias)) ||
            ggml_metal_fusion_overlap(silu, cell) ||
            (!safe_cur_alias && ggml_metal_fusion_overlap(silu, cur_v)) ||
            (!safe_past_alias && ggml_metal_fusion_overlap(cell, past_mem)) ||
            (past_rows && ggml_metal_fusion_overlap(cell, past_rows)) ||
            ggml_metal_fusion_overlap(cell, conv->src[1]) ||
            (bias && ggml_metal_fusion_overlap(cell, bias)) ||
            ggml_metal_fusion_overlap(cell, cur_v)) {
            return false;
        }
    }

    return true;
}

// GET_ROWS(hist, win_cols) + CONCAT(dim=1, x) + CPY(tail, hist_dst) + CONT(TRANSPOSE) + SSM_CONV + SILU for small T (1..16)
static bool ggml_metal_fusion_check_convolve_silu_replay(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    const ggml_tensor * gr   = nodes[0];
    const ggml_tensor * cat  = nodes[1];
    const ggml_tensor * cpy  = nodes[2];
    const ggml_tensor * cont = nodes[3];
    const ggml_tensor * conv = nodes[4];
    const ggml_tensor * silu = nodes[5];

    const ggml_tensor * hist     = gr->src[0];
    const ggml_tensor * win_cols = gr->src[1];
    if (!hist || !win_cols || gr->type != GGML_TYPE_F32 ||
        hist->type != GGML_TYPE_F32 || hist->nb[0] != sizeof(float) || hist->ne[3] != 1 ||
        win_cols->type != GGML_TYPE_I32 || win_cols->nb[0] != sizeof(int32_t) ||
        win_cols->ne[2] != 1 || win_cols->ne[3] != 1) {
        return false;
    }

    const int64_t channels = hist->ne[0];
    const int64_t n_hist   = hist->ne[1];
    const int64_t n_seqs   = hist->ne[2];
    const int64_t n_conv   = win_cols->ne[0];
    if (channels <= 0 || n_hist <= 0 || n_seqs <= 0 || n_conv < 1 || n_conv > 15 ||
        (win_cols->ne[1] != n_seqs && win_cols->ne[1] != 1) ||
        gr->ne[0] != channels || gr->ne[1] != n_conv || gr->ne[2] != n_seqs || gr->ne[3] != 1) {
        return false;
    }

    if (cat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cat, 0) != 1 || cat->src[0] != gr) {
        return false;
    }
    const ggml_tensor * x = cat->src[1];
    if (!x || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
        x->ne[0] != channels || x->ne[2] != n_seqs || x->ne[3] != 1) {
        return false;
    }
    const int64_t n_tok = x->ne[1];
    if (n_tok < 1 ||
        (mode == GGML_METAL_FUSION_FULL && (n_tok > 16 || n_conv + n_tok > 24)) ||
        cat->ne[0] != channels || cat->ne[1] != n_conv + n_tok || cat->ne[2] != n_seqs || cat->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * tail     = cpy->src[0];
    const ggml_tensor * hist_dst = cpy->src[1];
    if (!tail || !hist_dst || tail->op != GGML_OP_VIEW || tail->view_src != cat ||
        tail->type != GGML_TYPE_F32 || tail->ne[0] != channels || tail->ne[2] != n_seqs || tail->ne[3] != 1 ||
        tail->nb[0] != sizeof(float) || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2]) {
        return false;
    }
    const int64_t n_dst = tail->ne[1];
    if (n_dst < 1 || n_dst > n_conv + n_tok ||
        tail->view_offs != (size_t) (n_conv + n_tok - n_dst) * cat->nb[1]) {
        return false;
    }
    if (hist_dst->type != GGML_TYPE_F32 || hist_dst->nb[0] != sizeof(float) ||
        hist_dst->ne[0] != channels || hist_dst->ne[1] != n_dst || hist_dst->ne[2] != n_seqs || hist_dst->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * tr = cont->src[0];
    if (!tr || tr->op != GGML_OP_TRANSPOSE || tr->view_src != cat || tr->view_offs != 0 ||
        tr->ne[0] != n_conv + n_tok || tr->ne[1] != channels || tr->ne[2] != n_seqs || tr->ne[3] != 1 ||
        tr->nb[0] != cat->nb[1] || tr->nb[1] != cat->nb[0] || tr->nb[2] != cat->nb[2] ||
        cont->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) || !ggml_are_same_shape(cont, tr)) {
        return false;
    }

    const ggml_tensor * w = conv->src[1];
    if (conv->src[0] != cont || !w || !ggml_is_contiguous(conv) ||
        conv->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
        w->ne[0] != n_conv + 1 || w->ne[1] != channels || w->ne[2] != 1 || w->ne[3] != 1 ||
        conv->ne[0] != channels || conv->ne[1] != n_tok || conv->ne[2] != n_seqs || conv->ne[3] != 1) {
        return false;
    }

    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[1] || silu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(silu) || ggml_nelements(silu) != ggml_nelements(conv)) {
        return false;
    }
    const ggml_tensor * conv_v = silu->src[0];
    if (!conv_v || (conv_v != conv && !(conv_v->op == GGML_OP_RESHAPE && conv_v->view_src == conv &&
            conv_v->view_offs == 0 && ggml_nelements(conv_v) == ggml_nelements(conv)))) {
        return false;
    }

    auto find_between = [&](int lo, int hi, const ggml_tensor * t) {
        for (int k = lo + 1; k < hi; ++k) {
            if (gf->nodes[k] == t) {
                return k;
            }
        }
        return -1;
    };

    const int tail_idx = find_between(node_idxs[idx + 1], node_idxs[idx + 2], tail);
    const int tr_idx   = find_between(node_idxs[idx + 2], node_idxs[idx + 3], tr);
    if (tail_idx < 0 || tr_idx < 0) {
        return false;
    }

    int raw_idxs[10];
    ggml_op raw_ops[10];
    int n_raw = 0;
    raw_idxs[n_raw] = node_idxs[idx + 0]; raw_ops[n_raw++] = GGML_OP_GET_ROWS;
    raw_idxs[n_raw] = node_idxs[idx + 1]; raw_ops[n_raw++] = GGML_OP_CONCAT;
    raw_idxs[n_raw] = tail_idx;           raw_ops[n_raw++] = GGML_OP_VIEW;
    raw_idxs[n_raw] = node_idxs[idx + 2]; raw_ops[n_raw++] = GGML_OP_CPY;
    raw_idxs[n_raw] = tr_idx;             raw_ops[n_raw++] = GGML_OP_TRANSPOSE;
    raw_idxs[n_raw] = node_idxs[idx + 3]; raw_ops[n_raw++] = GGML_OP_CONT;
    raw_idxs[n_raw] = node_idxs[idx + 4]; raw_ops[n_raw++] = GGML_OP_SSM_CONV;
    if (conv_v != conv) {
        const int r_idx = find_between(node_idxs[idx + 4], node_idxs[idx + 5], conv_v);
        if (r_idx < 0) {
            return false;
        }
        raw_idxs[n_raw] = r_idx; raw_ops[n_raw++] = GGML_OP_RESHAPE;
    }
    raw_idxs[n_raw] = node_idxs[idx + 5]; raw_ops[n_raw++] = GGML_OP_UNARY;

    const int outputs[2] = { node_idxs[idx + 2], node_idxs[idx + 5] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const bool safe_hist_alias =
            hist_dst->data == hist->data &&
            hist_dst->nb[1] == hist->nb[1] &&
            hist->nb[1] >= (size_t) channels * sizeof(float) &&
            (n_seqs == 1 || (hist_dst->nb[2] == hist->nb[2] &&
                hist->nb[2] >= (size_t) std::max(n_hist, n_dst) * hist->nb[1]));
        const bool safe_x_alias =
            silu->data == x->data &&
            (n_tok == 1 || x->nb[1] == (size_t) channels * sizeof(float)) &&
            (n_seqs == 1 || x->nb[2] == (size_t) n_tok * channels * sizeof(float));
        if (ggml_metal_fusion_overlap(silu, hist) || ggml_metal_fusion_overlap(silu, win_cols) ||
            ggml_metal_fusion_overlap(silu, w) || ggml_metal_fusion_overlap(silu, hist_dst) ||
            (!safe_x_alias && ggml_metal_fusion_overlap(silu, x)) ||
            (!safe_hist_alias && ggml_metal_fusion_overlap(hist_dst, hist)) ||
            ggml_metal_fusion_overlap(hist_dst, win_cols) || ggml_metal_fusion_overlap(hist_dst, x) ||
            ggml_metal_fusion_overlap(hist_dst, w)) {
            return false;
        }
    }

    return true;
}

// IM2COL(1D, IC=1, s0=1, p0=0) + RESHAPE + MUL_MAT(w) + PERMUTE(2,1,0,3) + CONT + [RESHAPE] + SILU
static bool ggml_metal_fusion_check_conv1d_dw_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    const ggml_tensor * im   = nodes[0];
    const ggml_tensor * mm   = nodes[1];
    const ggml_tensor * cont = nodes[2];
    const ggml_tensor * silu = nodes[3];

    if (im->type != GGML_TYPE_F32 || !im->src[0] || !im->src[1] ||
        im->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(im->src[1]) ||
        im->src[1]->ne[1] != 1 || im->src[1]->ne[3] != 1 || im->ne[3] != 1) {
        return false;
    }

    const int32_t s0    = ggml_get_op_params_i32(im, 0);
    const int32_t p0    = ggml_get_op_params_i32(im, 2);
    const int32_t d0    = ggml_get_op_params_i32(im, 4);
    const bool    is_2D = ggml_get_op_params_i32(im, 6) == 1;
    if (is_2D || s0 != 1 || p0 != 0 || d0 < 1) {
        return false;
    }

    const int64_t KW = im->src[0]->ne[0];
    const int64_t OW = im->ne[1];
    const int64_t N  = im->src[1]->ne[2];
    if (KW < 1 || KW > 16 || (KW - 1) * d0 > 64 || im->ne[0] != KW || im->ne[2] != N || OW < 1) {
        return false;
    }

    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    if (!w || !x || (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16) || !ggml_is_contiguous(w) ||
        w->ne[0] != KW || w->ne[1] != 1 || w->ne[3] != 1) {
        return false;
    }

    const int64_t C = w->ne[2];
    if (x->op != GGML_OP_RESHAPE || x->view_src != im || x->view_offs != 0 || x->type != GGML_TYPE_F32 ||
        x->ne[0] != KW || x->ne[1] != OW || x->ne[2] != C || C <= 0 || C * x->ne[3] != N) {
        return false;
    }

    const int64_t B = x->ne[3];
    if (mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
        mm->ne[0] != 1 || mm->ne[1] != OW || mm->ne[2] != C || mm->ne[3] != B) {
        return false;
    }

    const ggml_tensor * perm = cont->src[0];
    if (!perm || perm->op != GGML_OP_PERMUTE || perm->view_src != mm || perm->view_offs != 0 ||
        perm->ne[0] != C || perm->ne[1] != OW || perm->ne[2] != 1 || perm->ne[3] != B ||
        perm->nb[0] != mm->nb[2] || perm->nb[1] != mm->nb[1] || perm->nb[2] != mm->nb[0] || perm->nb[3] != mm->nb[3]) {
        return false;
    }
    if (cont->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) ||
        cont->ne[0] != C || cont->ne[1] != OW || cont->ne[2] != 1 || cont->ne[3] != B) {
        return false;
    }

    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[1] || silu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(silu) || ggml_nelements(silu) != C * OW * B) {
        return false;
    }
    const ggml_tensor * silu_in = silu->src[0];
    if (!silu_in || (silu_in != cont && !(silu_in->op == GGML_OP_RESHAPE && silu_in->view_src == cont &&
            silu_in->view_offs == 0 && ggml_nelements(silu_in) == ggml_nelements(cont)))) {
        return false;
    }

    auto find_between = [&](int lo, int hi, const ggml_tensor * t) {
        for (int k = lo + 1; k < hi; ++k) {
            if (gf->nodes[k] == t) {
                return k;
            }
        }
        return -1;
    };

    const int x_idx    = find_between(node_idxs[idx + 0], node_idxs[idx + 1], x);
    const int perm_idx = find_between(node_idxs[idx + 1], node_idxs[idx + 2], perm);
    if (x_idx < 0 || perm_idx < 0) {
        return false;
    }

    int raw_idxs[8];
    ggml_op raw_ops[8];
    int n_raw = 0;
    raw_idxs[n_raw] = node_idxs[idx + 0]; raw_ops[n_raw++] = GGML_OP_IM2COL;
    raw_idxs[n_raw] = x_idx;              raw_ops[n_raw++] = GGML_OP_RESHAPE;
    raw_idxs[n_raw] = node_idxs[idx + 1]; raw_ops[n_raw++] = GGML_OP_MUL_MAT;
    raw_idxs[n_raw] = perm_idx;           raw_ops[n_raw++] = GGML_OP_PERMUTE;
    raw_idxs[n_raw] = node_idxs[idx + 2]; raw_ops[n_raw++] = GGML_OP_CONT;
    if (silu_in != cont) {
        const int r_idx = find_between(node_idxs[idx + 2], node_idxs[idx + 3], silu_in);
        if (r_idx < 0) {
            return false;
        }
        raw_idxs[n_raw] = r_idx; raw_ops[n_raw++] = GGML_OP_RESHAPE;
    }
    raw_idxs[n_raw] = node_idxs[idx + 3]; raw_ops[n_raw++] = GGML_OP_UNARY;

    const int outputs[1] = { node_idxs[idx + 3] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(silu, im->src[1]) || ggml_metal_fusion_overlap(silu, w)) {
            return false;
        }
    }

    return true;
}

// QSA k-pool update: GET_ROWS(key_gate, idxs) + CONT + ADD*(kpool-1) + SCALE + RMS_NORM + MUL(w) + ROPE + SET_ROWS(pooled, rep)
static bool ggml_metal_fusion_check_kpool_update(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n_ops = (int) fusion->ops.size();
    const int kpool = n_ops - 6;
    if (kpool < 2 || kpool > 8) {
        return false;
    }

    const ggml_tensor * gr   = nodes[0];
    const ggml_tensor * cont = nodes[1];
    const ggml_tensor * sc   = nodes[kpool + 1];
    const ggml_tensor * rms  = nodes[kpool + 2];
    const ggml_tensor * mul  = nodes[kpool + 3];
    const ggml_tensor * rope = nodes[kpool + 4];
    const ggml_tensor * sr   = nodes[kpool + 5];

    const ggml_tensor * key_gate  = gr->src[0];
    const ggml_tensor * flat_idxs = gr->src[1];
    if (!key_gate || !flat_idxs || gr->type != GGML_TYPE_F32 || !ggml_is_contiguous(gr)) {
        return false;
    }

    const ggml_type ktype = key_gate->type;
    if (ktype != GGML_TYPE_F16 && ktype != GGML_TYPE_F32 && ktype != GGML_TYPE_BF16 &&
        ktype != GGML_TYPE_F8_E4M3 && ktype != GGML_TYPE_Q8_0 && ktype != GGML_TYPE_Q4_0) {
        return false;
    }
    if (key_gate->ne[2] != 1 || key_gate->ne[3] != 1 || key_gate->nb[0] != ggml_type_size(ktype)) {
        return false;
    }
    if (flat_idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(flat_idxs) ||
        flat_idxs->ne[1] != 1 || flat_idxs->ne[2] != 1 || flat_idxs->ne[3] != 1) {
        return false;
    }

    const int64_t idx_dim = key_gate->ne[0];
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % 4) != 0) {
        return false;
    }
    if ((ktype == GGML_TYPE_Q8_0 || ktype == GGML_TYPE_Q4_0) && (idx_dim % 32) != 0) {
        return false;
    }
    if (flat_idxs->ne[0] <= 0 || (flat_idxs->ne[0] % kpool) != 0) {
        return false;
    }
    const int64_t n_new = flat_idxs->ne[0] / kpool;
    if (gr->ne[0] != idx_dim || gr->ne[1] != kpool * n_new || gr->ne[2] != 1 || gr->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * slice0 = cont->src[0];
    if (!slice0 || slice0->op != GGML_OP_VIEW || slice0->type != GGML_TYPE_F32 || slice0->view_offs != 0 ||
        slice0->ne[0] != idx_dim || slice0->ne[1] != n_new || slice0->ne[2] != 1 || slice0->ne[3] != 1 ||
        slice0->nb[0] != sizeof(float) || slice0->nb[1] != (size_t) kpool * idx_dim * sizeof(float)) {
        return false;
    }
    const ggml_tensor * rows_3d = slice0->src[0];
    if (!rows_3d || rows_3d->op != GGML_OP_RESHAPE || rows_3d->src[0] != gr || rows_3d->view_src != gr ||
        rows_3d->view_offs != 0 || slice0->view_src != gr ||
        rows_3d->type != GGML_TYPE_F32 ||
        rows_3d->ne[0] != idx_dim || rows_3d->ne[1] != kpool || rows_3d->ne[2] != n_new || rows_3d->ne[3] != 1) {
        return false;
    }
    if (cont->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) ||
        cont->ne[0] != idx_dim || cont->ne[1] != n_new || cont->ne[2] != 1 || cont->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * slices[8];
    slices[0] = slice0;
    for (int k = 1; k < kpool; ++k) {
        const ggml_tensor * add = nodes[1 + k];
        if (add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
            add->ne[0] != idx_dim || add->ne[1] != n_new || add->ne[2] != 1 || add->ne[3] != 1) {
            return false;
        }
        const ggml_tensor * sk = nullptr;
        if (add->src[0] == nodes[k]) {
            sk = add->src[1];
        } else if (add->src[1] == nodes[k]) {
            sk = add->src[0];
        } else {
            return false;
        }
        if (!sk || sk->op != GGML_OP_VIEW || sk->src[0] != rows_3d || sk->view_src != gr || sk->type != GGML_TYPE_F32 ||
            sk->ne[0] != idx_dim || sk->ne[1] != n_new || sk->ne[2] != 1 || sk->ne[3] != 1 ||
            sk->nb[0] != sizeof(float) || sk->nb[1] != (size_t) kpool * idx_dim * sizeof(float) ||
            sk->view_offs != (size_t) k * idx_dim * sizeof(float)) {
            return false;
        }
        slices[k] = sk;
    }

    if (sc->src[0] != nodes[kpool] || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) ||
        sc->ne[0] != idx_dim || sc->ne[1] != n_new || sc->ne[2] != 1 || sc->ne[3] != 1 ||
        ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return false;
    }

    if (rms->src[0] != sc || rms->type != GGML_TYPE_F32 || !ggml_is_contiguous(rms) ||
        rms->ne[0] != idx_dim || rms->ne[1] != n_new || rms->ne[2] != 1 || rms->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * w_norm = nullptr;
    if (mul->src[0] == rms) {
        w_norm = mul->src[1];
    } else if (mul->src[1] == rms) {
        w_norm = mul->src[0];
    } else {
        return false;
    }
    if (!w_norm || w_norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_norm) ||
        w_norm->ne[0] != idx_dim || w_norm->ne[1] != 1 || w_norm->ne[2] != 1 || w_norm->ne[3] != 1 ||
        mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
        mul->ne[0] != idx_dim || mul->ne[1] != n_new || mul->ne[2] != 1 || mul->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * rope_in = rope->src[0];
    const ggml_tensor * pos     = rope->src[1];
    const ggml_tensor * ff      = rope->src[2];
    if (!rope_in || rope_in->op != GGML_OP_RESHAPE || rope_in->view_src != mul || rope_in->view_offs != 0 ||
        rope_in->type != GGML_TYPE_F32 ||
        rope_in->ne[0] != idx_dim || rope_in->ne[1] != 1 || rope_in->ne[2] != n_new || rope_in->ne[3] != 1) {
        return false;
    }
    if (!pos || pos->type != GGML_TYPE_I32 || !ggml_is_contiguous(pos) ||
        pos->ne[1] != 1 || pos->ne[2] != 1 || pos->ne[3] != 1) {
        return false;
    }
    const int32_t n_dims    = ggml_get_op_params_i32(rope, 1);
    const int32_t rmode     = ggml_get_op_params_i32(rope, 2);
    const int32_t sect_0    = ggml_get_op_params_i32(rope, 11);
    const int32_t sect_1    = ggml_get_op_params_i32(rope, 12);
    const int32_t sect_2    = ggml_get_op_params_i32(rope, 13);
    const int32_t sect_3    = ggml_get_op_params_i32(rope, 14);
    const int32_t n_offs    = ggml_get_op_params_i32(rope, 15);
    const bool    is_neox   = (rmode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool    is_mrope  = (rmode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool    is_imrope = rmode == GGML_ROPE_TYPE_IMROPE;
    const bool    is_vision = rmode == GGML_ROPE_TYPE_VISION;
    if (is_vision || n_dims <= 0 || (n_dims & 1) != 0 || n_offs < 0 || (n_offs & 1) != 0 || n_offs + n_dims > idx_dim) {
        return false;
    }
    if (!is_neox && (is_mrope || is_imrope)) {
        if (pos->ne[0] < 4 * n_new || sect_0 < 0 || sect_1 < 0 || sect_2 < 0 || sect_3 < 0 ||
            sect_0 + sect_1 + sect_2 + sect_3 <= 0) {
            return false;
        }
    } else if (pos->ne[0] < n_new) {
        return false;
    }
    if (ff && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff) || ff->ne[0] < n_dims / 2)) {
        return false;
    }
    if (rope->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope) ||
        rope->ne[0] != idx_dim || rope->ne[1] != 1 || rope->ne[2] != n_new || rope->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * rope_out = sr->src[0];
    const ggml_tensor * rep      = sr->src[1];
    if (!rope_out || rope_out->op != GGML_OP_RESHAPE || rope_out->view_src != rope || rope_out->view_offs != 0 ||
        rope_out->type != GGML_TYPE_F32 ||
        rope_out->ne[0] != idx_dim || rope_out->ne[1] != n_new || rope_out->ne[2] != 1 || rope_out->ne[3] != 1) {
        return false;
    }
    if (!rep || (rep->type != GGML_TYPE_I64 && rep->type != GGML_TYPE_I32) || !ggml_is_contiguous(rep) ||
        rep->ne[0] != n_new || rep->ne[1] != 1 || rep->ne[2] != 1 || rep->ne[3] != 1) {
        return false;
    }
    const size_t row_bytes = ggml_row_size(ktype, idx_dim);
    if (sr->type != ktype || sr->ne[0] != idx_dim || sr->ne[2] != 1 || sr->ne[3] != 1 ||
        sr->nb[0] != ggml_type_size(ktype) || sr->nb[1] < row_bytes) {
        return false;
    }

    auto find_between = [&](int lo, int hi, const ggml_tensor * t) {
        for (int k = lo + 1; k < hi; ++k) {
            if (gf->nodes[k] == t) {
                return k;
            }
        }
        return -1;
    };

    const int rows3d_idx   = find_between(node_idxs[idx + 0],         node_idxs[idx + 1],         rows_3d);
    const int rope_in_idx  = find_between(node_idxs[idx + kpool + 3], node_idxs[idx + kpool + 4], rope_in);
    const int rope_out_idx = find_between(node_idxs[idx + kpool + 4], node_idxs[idx + kpool + 5], rope_out);
    if (rows3d_idx < 0 || rope_in_idx < 0 || rope_out_idx < 0) {
        return false;
    }

    int slice_idxs[8];
    for (int k = 0; k < kpool; ++k) {
        slice_idxs[k] = find_between(node_idxs[idx + 0], node_idxs[idx + 1 + k], slices[k]);
        if (slice_idxs[k] < 0) {
            return false;
        }
    }

    int     raw_idxs[32];
    ggml_op raw_ops [32];
    int     n_raw = 0;
    raw_idxs[n_raw] = node_idxs[idx + 0];         raw_ops[n_raw++] = GGML_OP_GET_ROWS;
    raw_idxs[n_raw] = rows3d_idx;                 raw_ops[n_raw++] = GGML_OP_RESHAPE;
    raw_idxs[n_raw] = slice_idxs[0];              raw_ops[n_raw++] = GGML_OP_VIEW;
    raw_idxs[n_raw] = node_idxs[idx + 1];         raw_ops[n_raw++] = GGML_OP_CONT;
    for (int k = 1; k < kpool; ++k) {
        raw_idxs[n_raw] = slice_idxs[k];          raw_ops[n_raw++] = GGML_OP_VIEW;
        raw_idxs[n_raw] = node_idxs[idx + 1 + k]; raw_ops[n_raw++] = GGML_OP_ADD;
    }
    raw_idxs[n_raw] = node_idxs[idx + kpool + 1]; raw_ops[n_raw++] = GGML_OP_SCALE;
    raw_idxs[n_raw] = node_idxs[idx + kpool + 2]; raw_ops[n_raw++] = GGML_OP_RMS_NORM;
    raw_idxs[n_raw] = node_idxs[idx + kpool + 3]; raw_ops[n_raw++] = GGML_OP_MUL;
    raw_idxs[n_raw] = rope_in_idx;                raw_ops[n_raw++] = GGML_OP_RESHAPE;
    raw_idxs[n_raw] = node_idxs[idx + kpool + 4]; raw_ops[n_raw++] = GGML_OP_ROPE;
    raw_idxs[n_raw] = rope_out_idx;               raw_ops[n_raw++] = GGML_OP_RESHAPE;
    raw_idxs[n_raw] = node_idxs[idx + kpool + 5]; raw_ops[n_raw++] = GGML_OP_SET_ROWS;

    const int outputs[1] = { node_idxs[idx + kpool + 5] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(sr, flat_idxs) ||
            ggml_metal_fusion_overlap(sr, w_norm) ||
            ggml_metal_fusion_overlap(sr, pos) ||
            ggml_metal_fusion_overlap(sr, rep) ||
            (ff && ggml_metal_fusion_overlap(sr, ff))) {
            return false;
        }
        if (ggml_metal_fusion_overlap(sr, key_gate)) {
            const ggml_metal_buffer_id bid_k = ggml_metal_fusion_buffer_id(key_gate);
            const ggml_metal_buffer_id bid_p = ggml_metal_fusion_buffer_id(sr);
            const size_t delta = bid_k.offs <= bid_p.offs
                ? (size_t) (bid_p.offs - bid_k.offs)
                : (size_t) (bid_k.offs - bid_p.offs);
            const bool disjoint_cols =
                bid_k.metal != nullptr &&
                bid_k.metal == bid_p.metal &&
                sr->nb[1] == key_gate->nb[1] &&
                delta >= row_bytes &&
                delta + row_bytes <= key_gate->nb[1];
            if (!disjoint_cols) {
                return false;
            }
        }
    }

    return true;
}

// CONCAT + state_store(CPY or rollback SET_ROWS) + SSM_CONV + 4*(CONT + MUL + ADD) + ADD + SCALE for small T (1..8, nc == 4)
static bool ggml_metal_fusion_check_convolve_dyn_dec(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    constexpr int nc = 4;
    const int store_idx = nodes[1]->op == GGML_OP_ARANGE ? 4 : 1;
    const ggml_tensor * cat  = nodes[0];
    const ggml_tensor * conv = nodes[store_idx + 1];

    if (cat->type != GGML_TYPE_F32 || ggml_get_op_params_i32(cat, 0) != 0 || cat->ne[3] != 1) {
        return false;
    }

    const int64_t C = cat->ne[1];
    const int64_t S = cat->ne[2];
    const ggml_tensor * past  = cat->src[0];
    const ggml_tensor * cur_v = cat->src[1];
    if (!past || !cur_v || past->type != GGML_TYPE_F32 || cur_v->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_tok = cur_v->ne[0];
    if (n_tok < 1 || n_tok > 8 || cat->ne[0] != nc - 1 + n_tok ||
        past->ne[0] != nc - 1 || past->nb[0] != sizeof(float) ||
        cur_v->ne[1] != C || cur_v->ne[2] != S) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + store_idx + 15];
    if (raw_end - raw_start + 1 > GGML_METAL_FUSION_MAX) {
        return false;
    }

    std::vector<const ggml_tensor *> internal;
    internal.reserve(56);
    internal.push_back(cat);

    ggml_metal_conv_store_info store = {};
    if (!ggml_metal_fusion_check_conv_store(nodes, nc, n_tok, C, S, internal, store) ||
        store.store_idx != store_idx) {
        return false;
    }

    if (conv->src[0] != cat || !conv->src[1] || !ggml_is_contiguous(conv) ||
        conv->type != GGML_TYPE_F32 || conv->src[1]->type != GGML_TYPE_F32 ||
        conv->src[1]->ne[0] != nc || conv->src[1]->ne[1] != C ||
        conv->src[1]->ne[2] != 1 || conv->src[1]->ne[3] != 1 || conv->src[1]->nb[0] != sizeof(float) ||
        conv->ne[0] != C || conv->ne[1] != n_tok || conv->ne[2] != S || conv->ne[3] != 1) {
        return false;
    }

    internal.push_back(conv);

    const int64_t TS = n_tok * S;
    const ggml_tensor * acc    = conv;
    const ggml_tensor * dyn_3d = nullptr;
    int64_t n_heads = 0;

    for (int lag = 0; lag < nc; ++lag) {
        const ggml_tensor * cont = nodes[store_idx + 2 + 3 * lag];
        const ggml_tensor * mul  = nodes[store_idx + 3 + 3 * lag];
        const ggml_tensor * add  = nodes[store_idx + 4 + 3 * lag];

        if (!cont->src[0] || cont->src[0]->op != GGML_OP_TRANSPOSE || !cont->src[0]->src[0] ||
            cont->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont)) {
            return false;
        }
        const ggml_tensor * win_t = cont->src[0];
        const ggml_tensor * win_v = win_t->src[0];
        if (win_v->op != GGML_OP_VIEW || win_v->view_src != cat ||
            win_v->view_offs != (size_t) (nc - 1 - lag) * sizeof(float) ||
            win_v->ne[0] != n_tok || win_v->ne[1] != C || win_v->ne[2] != S || win_v->ne[3] != 1 ||
            win_v->nb[0] != sizeof(float) || win_v->nb[1] != cat->nb[1] || win_v->nb[2] != cat->nb[2] ||
            win_t->ne[0] != C || win_t->ne[1] != n_tok || win_t->ne[2] != S) {
            return false;
        }

        auto is_from_cont = [cont](const ggml_tensor * t) {
            return t == cont || (t && t->op == GGML_OP_RESHAPE && t->view_src == cont && t->view_offs == 0 &&
                                 ggml_nelements(t) == ggml_nelements(cont));
        };
        const bool m0 = is_from_cont(mul->src[0]);
        const bool m1 = is_from_cont(mul->src[1]);
        if (m0 == m1 || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul)) {
            return false;
        }
        const ggml_tensor * win_r = m0 ? mul->src[0] : mul->src[1];
        const ggml_tensor * tap_v = m0 ? mul->src[1] : mul->src[0];
        if (!tap_v || tap_v->op != GGML_OP_VIEW || !tap_v->src[0] ||
            tap_v->type != GGML_TYPE_F32 || tap_v->ne[0] != 1 || tap_v->ne[2] != TS || tap_v->ne[3] != 1) {
            return false;
        }
        const ggml_tensor * d3 = tap_v->src[0];
        if (tap_v->view_offs != d3->view_offs + (size_t) lag * sizeof(float)) {
            return false;
        }
        if (lag == 0) {
            dyn_3d  = d3;
            n_heads = tap_v->ne[1];
            if (n_heads <= 0 || C % n_heads != 0 || dyn_3d->type != GGML_TYPE_F32 ||
                dyn_3d->ne[0] != nc || dyn_3d->ne[1] != n_heads || dyn_3d->ne[2] != TS || dyn_3d->ne[3] != 1 ||
                dyn_3d->nb[0] != sizeof(float)) {
                return false;
            }
        } else if (d3 != dyn_3d || tap_v->ne[1] != n_heads) {
            return false;
        }
        if (tap_v->nb[1] != dyn_3d->nb[1] || tap_v->nb[2] != dyn_3d->nb[2] ||
            win_r->ne[0] != C / n_heads || win_r->ne[1] != n_heads || win_r->ne[2] != TS || win_r->ne[3] != 1) {
            return false;
        }

        auto is_from = [](const ggml_tensor * t, const ggml_tensor * base) {
            return t == base || (t && t->op == GGML_OP_RESHAPE && t->view_src == base && t->view_offs == 0 &&
                                 ggml_nelements(t) == ggml_nelements(base));
        };
        const bool a0_acc = is_from(add->src[0], acc);
        const bool a1_acc = is_from(add->src[1], acc);
        if (a0_acc == a1_acc || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
            add->ne[0] != C || ggml_nelements(add) != C * TS) {
            return false;
        }
        const ggml_tensor * acc_v  = a0_acc ? add->src[0] : add->src[1];
        const ggml_tensor * term_v = a0_acc ? add->src[1] : add->src[0];
        if (!is_from(term_v, mul)) {
            return false;
        }

        if (acc_v != acc)   { internal.push_back(acc_v); }
        internal.push_back(win_v);
        internal.push_back(win_t);
        internal.push_back(cont);
        if (win_r != cont)  { internal.push_back(win_r); }
        internal.push_back(mul);
        if (term_v != mul)  { internal.push_back(term_v); }
        internal.push_back(add);

        acc = add;
    }

    const ggml_tensor * add_res = nodes[store_idx + 14];
    const ggml_tensor * sc      = nodes[store_idx + 15];
    if ((add_res->src[0] == acc) == (add_res->src[1] == acc) || add_res->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(add_res) || !ggml_are_same_shape(add_res, acc)) {
        return false;
    }
    const ggml_tensor * r1 = add_res->src[0] == acc ? add_res->src[1] : add_res->src[0];
    if (!r1 || r1->type != GGML_TYPE_F32 || !ggml_is_contiguous(r1) || !ggml_are_same_shape(r1, add_res)) {
        return false;
    }
    if (sc->src[0] != add_res || sc->src[1] != nullptr || sc->type != GGML_TYPE_F32 ||
        ggml_get_op_params_f32(sc, 1) != 0.0f || !ggml_is_contiguous(sc)) {
        return false;
    }
    internal.push_back(add_res);
    internal.push_back(sc);

    int raw_idxs[GGML_METAL_FUSION_MAX];
    ggml_op raw_ops[GGML_METAL_FUSION_MAX];
    int n_raw = 0;
    for (int k = raw_start; k <= raw_end; ++k) {
        const ggml_tensor * t = gf->nodes[k];
        bool match = false;
        for (const ggml_tensor * it : internal) {
            if (it == t) { match = true; break; }
        }
        if (match) {
            if (n_raw >= GGML_METAL_FUSION_MAX) {
                return false;
            }
            raw_idxs[n_raw] = k;
            raw_ops[n_raw]  = t->op;
            n_raw++;
        }
    }
    // every listed internal tensor must have been found in [raw_start, raw_end]
    for (const ggml_tensor * it : internal) {
        bool found = false;
        for (int j = 0; j < n_raw; ++j) {
            if (gf->nodes[raw_idxs[j]] == it) { found = true; break; }
        }
        if (!found) {
            return false;
        }
    }

    const int outputs[2] = { node_idxs[idx + store.store_idx], raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_tensor * cell = store.state_dst;
        const bool safe_past_alias = ggml_metal_fusion_conv_safe_past_alias(store, past, nc, C, S);
        const bool safe_cur_alias  =
            sc->data == cur_v->data &&
            cur_v->nb[1] == sizeof(float) &&
            (n_tok == 1 || cur_v->nb[0] == (size_t) C * sizeof(float)) &&
            (S == 1 || cur_v->nb[2] == (size_t) n_tok * C * sizeof(float));
        if (ggml_metal_fusion_overlap(sc, past) || ggml_metal_fusion_overlap(sc, conv->src[1]) ||
            ggml_metal_fusion_overlap(sc, dyn_3d) || ggml_metal_fusion_overlap(sc, cell) ||
            (!safe_cur_alias && ggml_metal_fusion_overlap(sc, cur_v)) ||
            (sc->data != r1->data && ggml_metal_fusion_overlap(sc, r1)) ||
            (!safe_past_alias && ggml_metal_fusion_overlap(cell, past)) ||
            ggml_metal_fusion_overlap(cell, conv->src[1]) || ggml_metal_fusion_overlap(cell, dyn_3d) ||
            ggml_metal_fusion_overlap(cell, r1) || ggml_metal_fusion_overlap(cell, cur_v)) {
            return false;
        }
    }

    return true;
}

// [RMS_NORM +] CONCAT(prev, cur, dim=1) + [REPEAT(q) +] MUL_MAT + SOFT_MAX + CONT(TRANSPOSE) + MUL_MAT
static bool ggml_metal_fusion_check_attn_res_mix(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int  n_ops   = (int) fusion->ops.size();
    const bool has_rms = fusion->ops[0] == GGML_OP_RMS_NORM;
    int pos = 0;

    const ggml_tensor * rms = has_rms ? nodes[pos++] : nullptr;
    const ggml_tensor * cat = nodes[pos++];
    const bool has_rep = fusion->ops[pos] == GGML_OP_REPEAT;
    const ggml_tensor * rep = has_rep ? nodes[pos++] : nullptr;
    const ggml_tensor * mm1 = nodes[pos++];
    const ggml_tensor * sm  = nodes[pos++];
    const ggml_tensor * cnt = nodes[pos++];
    const ggml_tensor * mm2 = nodes[pos++];
    GGML_ASSERT(pos == n_ops);

    if (ggml_get_op_params_i32(cat, 0) != 1 || cat->type != GGML_TYPE_F32 || cat->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * prev = cat->src[0];
    const ggml_tensor * cur_n = cat->src[1];
    if (!prev || !cur_n || prev->type != GGML_TYPE_F32 || cur_n->type != GGML_TYPE_F32 ||
        prev->ne[1] < 1 || prev->ne[1] > 31 || cur_n->ne[1] != 1 ||
        prev->ne[0] != cat->ne[0] || cur_n->ne[0] != cat->ne[0] ||
        prev->ne[2] != cat->ne[2] || cur_n->ne[2] != cat->ne[2] ||
        prev->ne[3] != 1 || cur_n->ne[3] != 1 ||
        prev->nb[0] != sizeof(float) || cur_n->nb[0] != sizeof(float)) {
        return false;
    }

    const ggml_tensor * cur = cur_n;
    if (has_rms) {
        if (cur_n != rms || !rms->src[0] || rms->src[0]->type != GGML_TYPE_F32 ||
            rms->src[0]->nb[0] != sizeof(float) || !ggml_are_same_shape(rms->src[0], rms)) {
            return false;
        }
        cur = rms->src[0];
    }

    const int64_t D = cat->ne[0];
    const int64_t N = cat->ne[1]; // M + 1
    const int64_t T = cat->ne[2];

    const ggml_tensor * queries = mm1->src[1];
    if (mm1->src[0] != cat || !queries || mm1->type != GGML_TYPE_F32 ||
        ggml_get_src_scale(mm1, 0) != nullptr || ggml_get_src_scale(mm1, 1) != nullptr) {
        return false;
    }
    const ggml_tensor * qry = queries;
    if (has_rep) {
        if (queries != rep || !rep->src[0]) {
            return false;
        }
        qry = rep->src[0];
        if (qry->ne[2] != 1 || qry->ne[3] != 1 || rep->ne[0] != D || rep->ne[2] != T || rep->ne[3] != 1 ||
            qry->ne[0] != D || qry->ne[1] != rep->ne[1]) {
            return false;
        }
    }
    if (qry->type != GGML_TYPE_F32 || qry->nb[0] != sizeof(float) ||
        qry->ne[0] != D || qry->ne[1] < 1 || qry->ne[1] > 4 ||
        (qry->ne[2] != 1 && qry->ne[2] != T) || qry->ne[3] != 1) {
        return false;
    }
    const int64_t Q = qry->ne[1];
    if (mm1->ne[0] != N || mm1->ne[1] != Q || mm1->ne[2] != T || mm1->ne[3] != 1) {
        return false;
    }

    if (sm->src[0] != mm1 || sm->src[1] != nullptr || sm->src[2] != nullptr ||
        sm->type != GGML_TYPE_F32 || ggml_get_op_params_f32(sm, 1) != 0.0f) {
        return false;
    }

    if (cnt->type != GGML_TYPE_F32 || !ggml_is_contiguous(cnt) ||
        !cnt->src[0] || cnt->src[0]->op != GGML_OP_TRANSPOSE || cnt->src[0]->src[0] != cat) {
        return false;
    }
    const ggml_tensor * tr = cnt->src[0];
    if (tr->nb[0] != cat->nb[1] || tr->nb[1] != cat->nb[0] || tr->nb[2] != cat->nb[2] ||
        cnt->ne[0] != N || cnt->ne[1] != D || cnt->ne[2] != T || cnt->ne[3] != 1) {
        return false;
    }

    if (mm2->src[0] != cnt || mm2->src[1] != sm || mm2->type != GGML_TYPE_F32 ||
        ggml_get_src_scale(mm2, 0) != nullptr || ggml_get_src_scale(mm2, 1) != nullptr ||
        mm2->nb[0] != sizeof(float) || mm2->ne[0] != D || mm2->ne[1] != Q || mm2->ne[2] != T || mm2->ne[3] != 1) {
        return false;
    }

    // include `tr` (between sm and cnt) in raw_idxs
    int raw_idxs[16];
    ggml_op raw_ops[16];
    int n_raw = 0;
    const int idx_sm  = n_ops - 3;
    const int idx_cnt = n_ops - 2;
    int tr_idx = -1;
    for (int k = node_idxs[idx + idx_sm] + 1; k < node_idxs[idx + idx_cnt]; ++k) {
        if (gf->nodes[k] == tr) { tr_idx = k; break; }
    }
    if (tr_idx < 0) {
        return false;
    }
    for (int j = 0; j < n_ops; ++j) {
        if (j == idx_cnt) {
            raw_idxs[n_raw] = tr_idx;
            raw_ops[n_raw]  = tr->op;
            n_raw++;
        }
        raw_idxs[n_raw] = node_idxs[idx + j];
        raw_ops[n_raw]  = fusion->ops[j];
        n_raw++;
    }

    const int out_idx = node_idxs[idx + n_ops - 1];
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(mm2, prev) || ggml_metal_fusion_overlap(mm2, cur) ||
            ggml_metal_fusion_overlap(mm2, qry)) {
            return false;
        }
    }

    return true;
}

// SiTU activation: SCALE(1/beta) + TANH + SCALE(beta) + SIGMOID + MUL [+ SCALE(1/lb) + TANH + SCALE(lb)] + MUL
static bool ggml_metal_fusion_check_situ(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int  n_ops  = (int) fusion->ops.size();
    const bool has_lb = n_ops == 9;

    const ggml_tensor * s1 = nodes[0];
    const ggml_tensor * t1 = nodes[1];
    const ggml_tensor * s2 = nodes[2];
    const ggml_tensor * sg = nodes[3];
    const ggml_tensor * m1 = nodes[4];

    if (ggml_get_op_params_f32(s1, 1) != 0.0f || ggml_get_op_params_f32(s2, 1) != 0.0f ||
        ggml_get_unary_op(t1) != GGML_UNARY_OP_TANH || ggml_get_unary_op(sg) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    const ggml_tensor * gate = s1->src[0];
    if (!gate || t1->src[0] != s1 || s2->src[0] != t1 || sg->src[0] != gate) {
        return false;
    }
    if (!((m1->src[0] == s2 && m1->src[1] == sg) || (m1->src[0] == sg && m1->src[1] == s2))) {
        return false;
    }

    const ggml_tensor * up = nullptr;
    const ggml_tensor * m2 = nullptr;
    if (has_lb) {
        const ggml_tensor * s3 = nodes[5];
        const ggml_tensor * t2 = nodes[6];
        const ggml_tensor * s4 = nodes[7];
        m2 = nodes[8];
        if (ggml_get_op_params_f32(s3, 1) != 0.0f || ggml_get_op_params_f32(s4, 1) != 0.0f ||
            ggml_get_unary_op(t2) != GGML_UNARY_OP_TANH) {
            return false;
        }
        up = s3->src[0];
        if (!up || t2->src[0] != s3 || s4->src[0] != t2 ||
            !((m2->src[0] == m1 && m2->src[1] == s4) || (m2->src[0] == s4 && m2->src[1] == m1))) {
            return false;
        }
    } else {
        m2 = nodes[5];
        if ((m2->src[0] == m1) == (m2->src[1] == m1)) {
            return false;
        }
        up = m2->src[0] == m1 ? m2->src[1] : m2->src[0];
        if (!up) {
            return false;
        }
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || m2->type != GGML_TYPE_F32 ||
        gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) || m2->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, m2) || !ggml_are_same_shape(up, m2) || m2->ne[3] != 1) {
        return false;
    }

    const int out_idx = node_idxs[idx + n_ops - 1];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }
    for (int j = 0; j < n_ops - 1; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const bool same_g = m2->data == gate->data && m2->nb[1] == gate->nb[1] && m2->nb[2] == gate->nb[2];
        const bool same_u = m2->data == up->data   && m2->nb[1] == up->nb[1]   && m2->nb[2] == up->nb[2];
        if ((!same_g && ggml_metal_fusion_overlap(m2, gate)) ||
            (!same_u && ggml_metal_fusion_overlap(m2, up))) {
            return false;
        }
    }

    return true;
}

// [CONT +] UNARY(SIGMOID|SILU) + MUL for same-shape 4D F32 tensors
static bool ggml_metal_fusion_check_unary_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int  n_ops    = (int) fusion->ops.size();
    const bool has_cont = n_ops == 3;
    const ggml_tensor * c = has_cont ? nodes[0] : nullptr;
    const ggml_tensor * u = nodes[has_cont ? 1 : 0];
    const ggml_tensor * m = nodes[has_cont ? 2 : 1];

    const ggml_unary_op uop = ggml_get_unary_op(u);
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) {
        return false;
    }
    const ggml_tensor * g_in = has_cont ? c->src[0] : u->src[0];
    if (has_cont && u->src[0] != c) {
        return false;
    }
    if (!g_in || (m->src[0] == u) == (m->src[1] == u)) {
        return false;
    }
    const ggml_tensor * x = m->src[0] == u ? m->src[1] : m->src[0];
    const bool same_shape_g = ggml_are_same_shape(g_in, m);
    const bool bcast0_g     = (g_in->ne[0] == 1 && m->ne[0] > 1 &&
                               g_in->ne[1] == m->ne[1] && g_in->ne[2] == m->ne[2] && g_in->ne[3] == m->ne[3]);
    if (!x || g_in->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32 ||
        g_in->nb[0] != sizeof(float) || x->nb[0] != sizeof(float) || m->nb[0] != sizeof(float) ||
        (!same_shape_g && !bcast0_g) || !ggml_are_same_shape(x, m)) {
        return false;
    }

    const int out_idx = node_idxs[idx + n_ops - 1];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }
    for (int j = 0; j < n_ops - 1; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const bool same_g = same_shape_g && m->data == g_in->data && m->nb[1] == g_in->nb[1] && m->nb[2] == g_in->nb[2] && m->nb[3] == g_in->nb[3];
        const bool same_x = m->data == x->data    && m->nb[1] == x->nb[1]    && m->nb[2] == x->nb[2]    && m->nb[3] == x->nb[3];
        if ((!same_g && ggml_metal_fusion_overlap(m, g_in)) ||
            (!same_x && ggml_metal_fusion_overlap(m, x))) {
            return false;
        }
    }

    return true;
}

// RMS_NORM(x) + MUL(w) + ROPE (single SIMD-group, D <= 256)
static bool ggml_metal_fusion_check_rms_norm_mul_rope(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    static const bool disabled = getenv("TOSH_NORM_ROPE_FUSION_DISABLE") != nullptr;
    if (disabled) {
        return false;
    }

    const ggml_tensor * rn = nodes[0];
    const ggml_tensor * mw = nodes[1];
    const ggml_tensor * rp = nodes[2];

    if (rn->op != GGML_OP_RMS_NORM || mw->op != GGML_OP_MUL || rp->op != GGML_OP_ROPE) {
        return false;
    }
    if ((mw->src[0] == rn) == (mw->src[1] == rn) || rp->src[0] != mw || !rp->src[1]) {
        return false;
    }

    const ggml_tensor * x = rn->src[0];
    const ggml_tensor * w = mw->src[0] == rn ? mw->src[1] : mw->src[0];
    if (!x || !w ||
        x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        rn->type != GGML_TYPE_F32 || mw->type != GGML_TYPE_F32 || rp->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(w) || !ggml_is_contiguous_rows(rp) ||
        !ggml_are_same_shape(x, rn) || !ggml_are_same_shape(x, mw) || !ggml_are_same_shape(x, rp) ||
        w->ne[0] != x->ne[0] || w->ne[1] <= 0 || w->ne[2] <= 0 || w->ne[3] <= 0 ||
        x->ne[1] % w->ne[1] != 0 || x->ne[2] % w->ne[2] != 0 || x->ne[3] % w->ne[3] != 0) {
        return false;
    }

    if (x->ne[0] <= 0 || x->ne[0] > 256 || (x->ne[0] % 2) != 0) {
        return false;
    }

    const int32_t * params = (const int32_t *) rp->op_params;
    const int n_dims = params[1];
    const int rmode  = params[2];
    const int n_offs = params[15];

    if (rmode == GGML_ROPE_TYPE_VISION) {
        return false;
    }
    if (n_dims <= 0 || (n_dims % 2) != 0 || n_offs < 0 || (n_offs % 2) != 0 || n_offs + n_dims > x->ne[0]) {
        return false;
    }

    const bool is_neox   = (rmode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (rmode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = rmode == GGML_ROPE_TYPE_IMROPE;
    if (rp->src[1]->type != GGML_TYPE_I32 || !ggml_is_contiguous(rp->src[1])) {
        return false;
    }
    if (!is_neox && (is_mrope || is_imrope)) {
        const int sect_dims = params[11] + params[12] + params[13] + params[14];
        if (sect_dims <= 0 || rp->src[1]->ne[0] < 4 * x->ne[2]) {
            return false;
        }
    }
    if (x->ne[2] <= 0 || rp->src[1]->ne[0] < x->ne[2] || (rp->src[1]->ne[0] % x->ne[2]) != 0) {
        return false;
    }
    if (rp->src[2] && (rp->src[2]->type != GGML_TYPE_F32 || !ggml_is_contiguous(rp->src[2]) || rp->src[2]->ne[0] < n_dims / 2)) {
        return false;
    }

    const int out_idx = node_idxs[idx + 2];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }
    for (int j = 0; j < 2; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const bool same_x = rp->data == x->data && rp->nb[1] == x->nb[1] && rp->nb[2] == x->nb[2] && rp->nb[3] == x->nb[3];
        if ((!same_x && ggml_metal_fusion_overlap(rp, x)) ||
            ggml_metal_fusion_overlap(rp, w) ||
            ggml_metal_fusion_overlap(rp, rp->src[1]) ||
            (rp->src[2] && ggml_metal_fusion_overlap(rp, rp->src[2]))) {
            return false;
        }
    }

    return true;
}

// [SCALE +] UNARY(SIGMOID) + SCALE + DSV4_HC_POST(nocomb)
static bool ggml_metal_fusion_check_sig_scale_hc_post(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int  n       = (int) fusion->ops.size();
    const bool has_pre = (n == 4);

    const ggml_tensor * pre = has_pre ? nodes[0] : nullptr;
    const ggml_tensor * u   = nodes[has_pre ? 1 : 0];
    const ggml_tensor * sc  = nodes[has_pre ? 2 : 1];
    const ggml_tensor * hc  = nodes[has_pre ? 3 : 2];

    if (has_pre) {
        if (!pre->src[0] || pre->src[1] != nullptr || ggml_get_op_params_f32(pre, 1) != 0.0f ||
            u->src[0] != pre) {
            return false;
        }
    }
    if (ggml_get_unary_op(u) != GGML_UNARY_OP_SIGMOID || !u->src[0] ||
        sc->src[0] != u || sc->src[1] != nullptr || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return false;
    }
    if (hc->src[2] != sc || hc->src[3] != nullptr || !hc->src[0] || !hc->src[1]) {
        return false;
    }
    const ggml_tensor * raw = has_pre ? pre->src[0] : u->src[0];
    const ggml_tensor * x   = hc->src[0];
    const ggml_tensor * res = hc->src[1];
    if (raw->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || hc->type != GGML_TYPE_F32 ||
        res->ne[1] != 4 || raw->ne[0] != 4 || raw->ne[1] != x->ne[1] || raw->ne[2] != 1 || raw->ne[3] != 1) {
        return false;
    }

    const int out_idx = node_idxs[idx + n - 1];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }
    for (int j = 0; j < n - 1; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const bool same_res = hc->data == res->data && hc->nb[0] == res->nb[0] &&
                              hc->nb[1] == res->nb[1] && hc->nb[2] == res->nb[2];
        if (ggml_metal_fusion_overlap(hc, x) || ggml_metal_fusion_overlap(hc, raw) ||
            (!same_res && ggml_metal_fusion_overlap(hc, res))) {
            return false;
        }
    }

    return true;
}

// [SCALE +] UNARY(SIGMOID) + SCALE + DSV4_HC_POST(nocomb) + RMS_NORM + MUL(w_norm)
static bool ggml_metal_fusion_check_hc_post_norm_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    static const bool disabled = getenv("TOSH_QWEN4_HC_FUSION_DISABLE") != nullptr;
    if (disabled) {
        return false;
    }

    const int  n       = (int) fusion->ops.size();
    const bool has_pre = (n == 6);
    const int  hc_pos  = has_pre ? 3 : 2;

    const ggml_tensor * pre = has_pre ? nodes[0] : nullptr;
    const ggml_tensor * u   = nodes[has_pre ? 1 : 0];
    const ggml_tensor * sc  = nodes[has_pre ? 2 : 1];
    const ggml_tensor * hc  = nodes[hc_pos];
    const ggml_tensor * rn  = nodes[hc_pos + 1];
    const ggml_tensor * mw  = nodes[hc_pos + 2];

    if (has_pre) {
        if (!pre->src[0] || pre->src[1] != nullptr || ggml_get_op_params_f32(pre, 1) != 0.0f ||
            u->src[0] != pre) {
            return false;
        }
    }
    if (ggml_get_unary_op(u) != GGML_UNARY_OP_SIGMOID || !u->src[0] ||
        sc->src[0] != u || sc->src[1] != nullptr || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return false;
    }
    if (hc->src[2] != sc || hc->src[3] != nullptr || !hc->src[0] || !hc->src[1]) {
        return false;
    }
    if (rn->src[0] != hc || (mw->src[0] == rn) == (mw->src[1] == rn)) {
        return false;
    }

    const ggml_tensor * raw = has_pre ? pre->src[0] : u->src[0];
    const ggml_tensor * x   = hc->src[0];
    const ggml_tensor * res = hc->src[1];
    const ggml_tensor * w   = mw->src[0] == rn ? mw->src[1] : mw->src[0];

    if (!w || raw->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 ||
        hc->type != GGML_TYPE_F32 || rn->type != GGML_TYPE_F32 || mw->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        x->ne[2] != 1 || x->ne[3] != 1 ||
        res->ne[0] != x->ne[0] || res->ne[1] != 4 || res->ne[2] != x->ne[1] || res->ne[3] != 1 ||
        raw->ne[0] != 4 || raw->ne[1] != x->ne[1] || raw->ne[2] != 1 || raw->ne[3] != 1 ||
        (raw->nb[0] % sizeof(float)) != 0 || (raw->ne[1] > 1 && (raw->nb[1] % sizeof(float)) != 0) ||
        !ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(res) || !ggml_is_contiguous_rows(hc) ||
        !ggml_is_contiguous_rows(mw) || !ggml_is_contiguous_rows(w) ||
        !ggml_are_same_shape(hc, rn) || !ggml_are_same_shape(hc, mw) ||
        w->ne[0] != x->ne[0] || w->ne[1] <= 0 || w->ne[2] <= 0 ||
        4 % w->ne[1] != 0 || x->ne[1] % w->ne[2] != 0 || w->ne[3] != 1) {
        return false;
    }

    const int out_idxs[2] = { node_idxs[idx + hc_pos], node_idxs[idx + n - 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n, fusion->ops.data(), out_idxs, 2)) {
        return false;
    }
    for (int j = 0; j < n - 1; ++j) {
        if (j != hc_pos && ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_metal_buffer_id bid_raw = ggml_metal_fusion_buffer_id(raw);
        if (!bid_raw.metal || (bid_raw.offs % sizeof(float)) != 0) {
            return false;
        }
        const bool same_res = hc->data == res->data && hc->nb[0] == res->nb[0] &&
                              hc->nb[1] == res->nb[1] && hc->nb[2] == res->nb[2];
        if (ggml_metal_fusion_overlap(hc, x) || ggml_metal_fusion_overlap(hc, raw) ||
            ggml_metal_fusion_overlap(hc, w) || ggml_metal_fusion_overlap(hc, mw) ||
            (!same_res && ggml_metal_fusion_overlap(hc, res))) {
            return false;
        }
        if (ggml_metal_fusion_overlap(mw, x) || ggml_metal_fusion_overlap(mw, res) ||
            ggml_metal_fusion_overlap(mw, raw) || ggml_metal_fusion_overlap(mw, w)) {
            return false;
        }
    }

    return true;
}

// SCALE + SILU + MUL_MAT(w_up, lo) + [RESHAPE] + DSV4_HC_PRE_GATED(xn, gate, pre_scale)
static bool ggml_metal_fusion_check_hc_up_pre_gated(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    static const bool disabled = getenv("TOSH_QWEN4_HC_FUSION_DISABLE") != nullptr;
    if (disabled) {
        return false;
    }

    const ggml_tensor * sc  = nodes[0];
    const ggml_tensor * u   = nodes[1];
    const ggml_tensor * mm  = nodes[2];
    const ggml_tensor * pre = nodes[3];

    if (!sc->src[0] || sc->src[1] != nullptr || ggml_get_op_params_f32(sc, 1) != 0.0f ||
        ggml_get_unary_op(u) != GGML_UNARY_OP_SILU || u->src[0] != sc ||
        mm->src[1] != u || !mm->src[0] ||
        ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr ||
        ggml_get_op_params_i32(pre, 1) == 0 || !pre->src[0] || !pre->src[1]) {
        return false;
    }

    const ggml_tensor * lo   = sc->src[0];
    const ggml_tensor * w_up = mm->src[0];
    const ggml_tensor * xn   = pre->src[0];
    const ggml_tensor * g_in = pre->src[1];

    const bool has_rsh = (g_in != mm);
    if (has_rsh) {
        if (g_in->op != GGML_OP_RESHAPE || g_in->view_src != mm || g_in->view_offs != 0 ||
            !ggml_is_contiguous(g_in)) {
            return false;
        }
    }

    const int64_t lr = w_up->ne[0];
    const int64_t n_embd = xn->ne[0];
    const int64_t nt = lo->ne[1];

    int64_t k_mult = 0;
    size_t  w_align = 0;
    switch (w_up->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: k_mult = 256; w_align = 16; break;
        case GGML_TYPE_Q6_K: k_mult = 256; w_align = 2;  break;
        case GGML_TYPE_Q8_0: k_mult = 32;  w_align = 2;  break;
        case GGML_TYPE_F32:  k_mult = 4;   w_align = 16; break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16: k_mult = 4;   w_align = 8;  break;
        default: return false;
    }

    if (lr <= 0 || lr > 1024 || (lr % k_mult) != 0 || nt <= 0 || nt > 8 ||
        n_embd <= 0 || xn->ne[1] != 4 || xn->ne[2] != nt || xn->ne[3] != 1 ||
        w_up->ne[1] != 4 * n_embd || w_up->ne[2] != 1 || w_up->ne[3] != 1 ||
        w_up->nb[0] != ggml_type_size(w_up->type) || (w_up->nb[1] % w_align) != 0 ||
        ggml_is_transposed(w_up) ||
        lo->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(lo) ||
        lo->ne[0] != lr || lo->ne[2] != 1 || lo->ne[3] != 1 ||
        xn->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(xn) ||
        mm->type != GGML_TYPE_F32 || pre->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(pre)) {
        return false;
    }

    int     raw_idxs[6];
    ggml_op raw_ops[6];
    int     n_raw = 0;
    for (int j = 0; j < 3; ++j) {
        raw_idxs[n_raw] = node_idxs[idx + j];
        raw_ops[n_raw]  = fusion->ops[j];
        n_raw++;
    }
    if (has_rsh) {
        int r_idx = -1;
        for (int k = node_idxs[idx + 2] + 1; k < node_idxs[idx + 3]; ++k) {
            if (gf->nodes[k] == g_in) {
                r_idx = k;
                break;
            }
        }
        if (r_idx < 0) {
            return false;
        }
        raw_idxs[n_raw] = r_idx;
        raw_ops[n_raw]  = GGML_OP_RESHAPE;
        n_raw++;
    }
    raw_idxs[n_raw] = node_idxs[idx + 3];
    raw_ops[n_raw]  = GGML_OP_DSV4_HC_PRE;
    n_raw++;

    const int out_idx = node_idxs[idx + 3];
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_metal_buffer_id bid_w = ggml_metal_fusion_buffer_id(w_up);
        if (!bid_w.metal || (bid_w.offs % w_align) != 0) {
            return false;
        }
        if (ggml_metal_fusion_overlap(pre, w_up) || ggml_metal_fusion_overlap(pre, lo) ||
            ggml_metal_fusion_overlap(pre, xn)) {
            return false;
        }
    }

    return true;
}

// ATTN_RES_MIX + trailing 1Q or 3Q (RMS_NORM + MUL(w_q))
static bool ggml_metal_fusion_check_attn_res_mix_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    static const bool disabled = getenv("TOSH_ATTN_RES_NORM_DISABLE") != nullptr;
    if (disabled) {
        return false;
    }

    const int  n_ops   = (int) fusion->ops.size();
    const bool has_rms = fusion->ops[0] == GGML_OP_RMS_NORM;
    int pos = 0;

    const ggml_tensor * rms = has_rms ? nodes[pos++] : nullptr;
    const ggml_tensor * cat = nodes[pos++];
    const bool has_rep = fusion->ops[pos] == GGML_OP_REPEAT;
    const ggml_tensor * rep = has_rep ? nodes[pos++] : nullptr;
    const ggml_tensor * mm1 = nodes[pos++];
    const ggml_tensor * sm  = nodes[pos++];
    const ggml_tensor * cnt = nodes[pos++];
    const ggml_tensor * mm2 = nodes[pos++];
    const int base_n = pos;
    const int tail_n = n_ops - base_n;
    if (tail_n != 2 && tail_n != 6) {
        return false;
    }
    const int Q_exp = tail_n / 2; // 1 or 3

    if (ggml_get_op_params_i32(cat, 0) != 1 || cat->type != GGML_TYPE_F32 || cat->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * prev  = cat->src[0];
    const ggml_tensor * cur_n = cat->src[1];
    if (!prev || !cur_n || prev->type != GGML_TYPE_F32 || cur_n->type != GGML_TYPE_F32 ||
        prev->ne[1] < 1 || prev->ne[1] > 31 || cur_n->ne[1] != 1 ||
        prev->ne[0] != cat->ne[0] || cur_n->ne[0] != cat->ne[0] ||
        prev->ne[2] != cat->ne[2] || cur_n->ne[2] != cat->ne[2] ||
        prev->ne[3] != 1 || cur_n->ne[3] != 1 ||
        prev->nb[0] != sizeof(float) || cur_n->nb[0] != sizeof(float)) {
        return false;
    }

    const ggml_tensor * cur = cur_n;
    if (has_rms) {
        if (cur_n != rms || !rms->src[0] || rms->src[0]->type != GGML_TYPE_F32 ||
            rms->src[0]->nb[0] != sizeof(float) || !ggml_are_same_shape(rms->src[0], rms)) {
            return false;
        }
        cur = rms->src[0];
    }

    const int64_t D = cat->ne[0];
    const int64_t N = cat->ne[1];
    const int64_t T = cat->ne[2];

    const ggml_tensor * queries = mm1->src[1];
    if (mm1->src[0] != cat || !queries || mm1->type != GGML_TYPE_F32 ||
        ggml_get_src_scale(mm1, 0) != nullptr || ggml_get_src_scale(mm1, 1) != nullptr) {
        return false;
    }
    const ggml_tensor * qry = queries;
    if (has_rep) {
        if (queries != rep || !rep->src[0]) {
            return false;
        }
        qry = rep->src[0];
        if (qry->ne[2] != 1 || qry->ne[3] != 1 || rep->ne[0] != D || rep->ne[2] != T || rep->ne[3] != 1 ||
            qry->ne[0] != D || qry->ne[1] != rep->ne[1]) {
            return false;
        }
    }
    if (qry->type != GGML_TYPE_F32 || qry->nb[0] != sizeof(float) ||
        qry->ne[0] != D || qry->ne[1] != Q_exp ||
        (qry->ne[2] != 1 && qry->ne[2] != T) || qry->ne[3] != 1) {
        return false;
    }
    if (mm1->ne[0] != N || mm1->ne[1] != Q_exp || mm1->ne[2] != T || mm1->ne[3] != 1) {
        return false;
    }
    if (sm->src[0] != mm1 || sm->src[1] != nullptr || sm->src[2] != nullptr ||
        sm->type != GGML_TYPE_F32 || ggml_get_op_params_f32(sm, 1) != 0.0f) {
        return false;
    }
    if (cnt->type != GGML_TYPE_F32 || !ggml_is_contiguous(cnt) ||
        !cnt->src[0] || cnt->src[0]->op != GGML_OP_TRANSPOSE || cnt->src[0]->src[0] != cat) {
        return false;
    }
    const ggml_tensor * tr = cnt->src[0];
    if (tr->nb[0] != cat->nb[1] || tr->nb[1] != cat->nb[0] || tr->nb[2] != cat->nb[2] ||
        cnt->ne[0] != N || cnt->ne[1] != D || cnt->ne[2] != T || cnt->ne[3] != 1) {
        return false;
    }
    if (mm2->src[0] != cnt || mm2->src[1] != sm || mm2->type != GGML_TYPE_F32 ||
        ggml_get_src_scale(mm2, 0) != nullptr || ggml_get_src_scale(mm2, 1) != nullptr ||
        mm2->nb[0] != sizeof(float) || mm2->ne[0] != D || mm2->ne[1] != Q_exp || mm2->ne[2] != T || mm2->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * rn_arr[3] = { nullptr, nullptr, nullptr };
    const ggml_tensor * mw_arr[3] = { nullptr, nullptr, nullptr };
    const ggml_tensor * w_arr[3]  = { nullptr, nullptr, nullptr };
    const ggml_tensor * v_arr[3]  = { nullptr, nullptr, nullptr };
    float out_eps = 0.0f;

    for (int q = 0; q < Q_exp; ++q) {
        const ggml_tensor * rnq = nodes[base_n + 2 * q];
        const ggml_tensor * mwq = nodes[base_n + 2 * q + 1];
        if (!rnq->src[0] || (mwq->src[0] == rnq) == (mwq->src[1] == rnq)) {
            return false;
        }
        const ggml_tensor * wq = mwq->src[0] == rnq ? mwq->src[1] : mwq->src[0];
        if (!wq || rnq->type != GGML_TYPE_F32 || mwq->type != GGML_TYPE_F32 || wq->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(wq) || wq->ne[0] != D || wq->ne[1] != 1 || wq->ne[2] != 1 || wq->ne[3] != 1 ||
            !ggml_is_contiguous_rows(mwq) || mwq->ne[0] != D || mwq->ne[1] != T || mwq->ne[2] != 1 || mwq->ne[3] != 1) {
            return false;
        }
        const float eps_q = ggml_get_op_params_f32(rnq, 0);
        if (q == 0) {
            out_eps = eps_q;
        } else if (eps_q != out_eps) {
            return false;
        }

        const ggml_tensor * xq = rnq->src[0];
        if (Q_exp == 1) {
            if (xq != mm2) {
                if ((xq->op != GGML_OP_RESHAPE && xq->op != GGML_OP_VIEW) ||
                    xq->view_src != mm2 || xq->view_offs != 0 ||
                    xq->ne[0] != D || xq->ne[1] != T || xq->ne[2] != 1 || xq->ne[3] != 1 ||
                    xq->nb[0] != sizeof(float) || (T > 1 && xq->nb[1] != mm2->nb[2])) {
                    return false;
                }
                v_arr[q] = xq;
            }
        } else {
            if (xq->op != GGML_OP_VIEW || xq->view_src != mm2 ||
                xq->view_offs != (size_t) q * mm2->nb[1] ||
                xq->ne[0] != D || xq->ne[1] != T || xq->ne[2] != 1 || xq->ne[3] != 1 ||
                xq->nb[0] != sizeof(float) || (T > 1 && xq->nb[1] != mm2->nb[2])) {
                return false;
            }
            v_arr[q] = xq;
        }

        rn_arr[q] = rnq;
        mw_arr[q] = mwq;
        w_arr[q]  = wq;
        if (ggml_node_get_use_count(gf, node_idxs[idx + base_n + 2 * q]) != 1) {
            return false;
        }
    }

    // Collect raw subgraph nodes (including `tr` and all `RESHAPE`/`VIEW` between mm2 and rnq).
    int     raw_idxs[32];
    ggml_op raw_ops[32];
    int     n_raw = 0;

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + n_ops - 1];
    if (raw_end - raw_start + 1 > GGML_METAL_FUSION_MAX) {
        return false;
    }

    int tr_idx = -1;
    for (int k = node_idxs[idx + base_n - 3] + 1; k < node_idxs[idx + base_n - 2]; ++k) {
        if (gf->nodes[k] == tr) { tr_idx = k; break; }
    }
    if (tr_idx < 0) {
        return false;
    }

    int v_idxs[3] = { -1, -1, -1 };
    for (int q = 0; q < Q_exp; ++q) {
        if (v_arr[q]) {
            for (int k = node_idxs[idx + base_n - 1] + 1; k < node_idxs[idx + base_n + 2 * q]; ++k) {
                if (gf->nodes[k] == v_arr[q]) { v_idxs[q] = k; break; }
            }
            if (v_idxs[q] < 0) {
                return false;
            }
        }
    }

    // Build sorted raw node list from raw_start..raw_end matching our subgraph members.
    for (int k = raw_start; k <= raw_end; ++k) {
        bool hit = (k == tr_idx);
        for (int q = 0; q < Q_exp && !hit; ++q) {
            if (k == v_idxs[q]) { hit = true; }
        }
        for (int j = 0; j < n_ops && !hit; ++j) {
            if (k == node_idxs[idx + j]) { hit = true; }
        }
        if (hit) {
            if (n_raw >= 32) {
                return false;
            }
            raw_idxs[n_raw] = k;
            raw_ops[n_raw]  = gf->nodes[k]->op;
            n_raw++;
        }
    }

    int out_idxs[3];
    for (int q = 0; q < Q_exp; ++q) {
        out_idxs[q] = node_idxs[idx + base_n + 2 * q + 1];
    }
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, out_idxs, Q_exp)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        for (int q = 0; q < Q_exp; ++q) {
            if (ggml_metal_fusion_overlap(mw_arr[q], prev) ||
                ggml_metal_fusion_overlap(mw_arr[q], cur)  ||
                ggml_metal_fusion_overlap(mw_arr[q], qry)) {
                return false;
            }
            for (int q2 = 0; q2 < Q_exp; ++q2) {
                if (ggml_metal_fusion_overlap(mw_arr[q], w_arr[q2])) {
                    return false;
                }
                if (q2 > q && ggml_metal_fusion_overlap(mw_arr[q], mw_arr[q2])) {
                    return false;
                }
            }
        }
    }

    return true;
}

// (L2_NORM + SCALE | RMS_NORM) + [VIEW/RESHAPE] + SET_ROWS (F16 / F32 / Q8_0 KV cache store)
static bool ggml_metal_fusion_check_kv_norm_store(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    static const bool disabled = getenv("TOSH_KV_NORM_STORE_DISABLE") != nullptr;
    if (disabled) {
        return false;
    }

    const int  n_ops = (int) fusion->ops.size();
    const bool is_l2 = (fusion->ops[0] == GGML_OP_L2_NORM);
    const ggml_tensor * nrm      = nodes[0];
    const ggml_tensor * sc       = is_l2 ? nodes[1] : nullptr;
    const ggml_tensor * sr       = nodes[n_ops - 1];
    const ggml_tensor * norm_out = is_l2 ? sc : nrm;

    if (is_l2) {
        if (!sc || sc->src[0] != nrm || sc->src[1] != nullptr || ggml_get_op_params_f32(sc, 1) != 0.0f) {
            return false;
        }
    }

    const ggml_tensor * x = nrm->src[0];
    if (!x || x->type != GGML_TYPE_F32 || norm_out->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous_rows(x) || x->ne[3] != 1) {
        return false;
    }

    const int64_t D = x->ne[0];
    const int64_t H = x->ne[1];
    const int64_t T = x->ne[2];
    if (D <= 0 || D > 128 || (D % 4) != 0 || H <= 0 || T <= 0) {
        return false;
    }

    if (sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_F32 && sr->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (sr->type == GGML_TYPE_Q8_0 && (D % 32) != 0) {
        return false;
    }

    const ggml_tensor * sr_in = sr->src[0];
    const ggml_tensor * idxs  = sr->src[1];
    if (!sr_in || !idxs || sr->ne[0] != D * H || sr->ne[2] != 1 || sr->ne[3] != 1 ||
        sr->nb[0] != ggml_type_size(sr->type) ||
        (idxs->type != GGML_TYPE_I64 && idxs->type != GGML_TYPE_I32) ||
        idxs->ne[0] != T || idxs->ne[1] != 1 || idxs->ne[2] != 1 || idxs->ne[3] != 1) {
        return false;
    }

    const bool has_view = (sr_in != norm_out);
    if (has_view) {
        if ((sr_in->op != GGML_OP_VIEW && sr_in->op != GGML_OP_RESHAPE) ||
            sr_in->view_src != norm_out || sr_in->view_offs != 0 ||
            sr_in->ne[0] != D * H || sr_in->ne[1] != T || sr_in->ne[2] != 1 || sr_in->ne[3] != 1 ||
            sr_in->nb[0] != sizeof(float) ||
            (H > 1 && norm_out->nb[1] != (size_t) D * sizeof(float)) ||
            (T > 1 && sr_in->nb[1] != norm_out->nb[2])) {
            return false;
        }
    } else if (H != 1 || norm_out->ne[1] != T) {
        return false;
    }

    int     raw_idxs[6];
    ggml_op raw_ops[6];
    int     n_raw = 0;
    for (int j = 0; j < n_ops - 1; ++j) {
        raw_idxs[n_raw] = node_idxs[idx + j];
        raw_ops[n_raw]  = fusion->ops[j];
        n_raw++;
    }
    if (has_view) {
        int v_idx = -1;
        for (int k = node_idxs[idx + n_ops - 2] + 1; k < node_idxs[idx + n_ops - 1]; ++k) {
            if (gf->nodes[k] == sr_in) { v_idx = k; break; }
        }
        if (v_idx < 0) {
            return false;
        }
        raw_idxs[n_raw] = v_idx;
        raw_ops[n_raw]  = sr_in->op;
        n_raw++;
    }
    raw_idxs[n_raw] = node_idxs[idx + n_ops - 1];
    raw_ops[n_raw]  = GGML_OP_SET_ROWS;
    n_raw++;

    const int out_idx = node_idxs[idx + n_ops - 1];
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_metal_buffer_id bid_x    = ggml_metal_fusion_buffer_id(x);
        const ggml_metal_buffer_id bid_sr   = ggml_metal_fusion_buffer_id(sr);
        const ggml_metal_buffer_id bid_idxs = ggml_metal_fusion_buffer_id(idxs);
        const size_t dst_align = sr->type == GGML_TYPE_F32 ? 16 : (sr->type == GGML_TYPE_F16 ? 8 : 2);
        const size_t idx_align = idxs->type == GGML_TYPE_I32 ? sizeof(int32_t) : sizeof(int64_t);
        if (!bid_x.metal || (bid_x.offs % 16) != 0 || (H > 1 && (x->nb[1] % 16) != 0) || (T > 1 && (x->nb[2] % 16) != 0)) {
            return false;
        }
        if (!bid_sr.metal || (bid_sr.offs % dst_align) != 0 || (sr->ne[1] > 1 && (sr->nb[1] % dst_align) != 0)) {
            return false;
        }
        if (!bid_idxs.metal || (bid_idxs.offs % idx_align) != 0 || (T > 1 && (idxs->nb[0] % idx_align) != 0)) {
            return false;
        }
        if (ggml_metal_fusion_overlap(sr, x) || ggml_metal_fusion_overlap(sr, idxs)) {
            return false;
        }
    }

    return true;
}

// MiniMax MSA block scorer: GET_ROWS(ik_s, psl_s) + MUL_MAT(ikp, iq_p) + ADD(sc, pm_s) + POOL_2D(MAX) + ADD(bs, bias_s)
static bool ggml_metal_fusion_check_msa_block_score(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const char * dis = getenv("TOSH_MSA_BLOCK_SCORE_DISABLE");
    if (dis != nullptr && dis[0] != '\0' && strcmp(dis, "0") != 0) {
        return false;
    }

    static const int max_t = []() {
        const char * s = getenv("TOSH_MSA_BLOCK_SCORE_MAX_T");
        return s ? atoi(s) : 16;
    }();

    const ggml_tensor * gr   = nodes[0];
    const ggml_tensor * mm   = nodes[1];
    const ggml_tensor * add0 = nodes[2];
    const ggml_tensor * pool = nodes[3];
    const ggml_tensor * add1 = nodes[4];

    const ggml_tensor * ik_s  = gr->src[0];
    const ggml_tensor * psl_s = gr->src[1];
    if (!ik_s || !psl_s || gr->type != GGML_TYPE_F32) {
        return false;
    }
    if (ik_s->type != GGML_TYPE_Q8_0 && ik_s->type != GGML_TYPE_F16 && ik_s->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t D    = ik_s->ne[0];
    const int64_t n_kv = ik_s->ne[1];
    if (D <= 0 || D > 256 || n_kv <= 0 || ik_s->ne[2] != 1 || ik_s->ne[3] != 1 ||
        ik_s->nb[0] != ggml_type_size(ik_s->type)) {
        return false;
    }
    if (ik_s->type == GGML_TYPE_Q8_0 ? (D % 32 != 0) : (D % 4 != 0)) {
        return false;
    }
    if (psl_s->type != GGML_TYPE_I32 || !ggml_is_contiguous(psl_s) ||
        psl_s->ne[0] <= 0 || psl_s->ne[1] != 1 || psl_s->ne[2] != 1 || psl_s->ne[3] != 1) {
        return false;
    }
    const int64_t n_ps = psl_s->ne[0];

    if (mm->src[0] != gr || mm->type != GGML_TYPE_F32 ||
        ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }
    const ggml_tensor * iq_p = mm->src[1];
    if (!iq_p || iq_p->type != GGML_TYPE_F32 || iq_p->nb[0] != sizeof(float) ||
        iq_p->ne[0] != D || iq_p->ne[1] <= 0 || iq_p->ne[1] > max_t ||
        iq_p->ne[2] <= 0 || iq_p->ne[3] != 1) {
        return false;
    }
    const int64_t T  = iq_p->ne[1];
    const int64_t Hd = iq_p->ne[2];

    if (add0->src[0] != mm || add0->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * pm_s = add0->src[1];
    if (!pm_s || pm_s->type != GGML_TYPE_F32 || pm_s->nb[0] != sizeof(float) ||
        pm_s->ne[0] != n_ps || (pm_s->ne[1] != T && pm_s->ne[1] != 1) ||
        pm_s->ne[2] != 1 || pm_s->ne[3] != 1) {
        return false;
    }

    if (pool->src[0] != add0 || pool->type != GGML_TYPE_F32) {
        return false;
    }
    const int32_t pool_op = ggml_get_op_params_i32(pool, 0);
    const int32_t k0      = ggml_get_op_params_i32(pool, 1);
    const int32_t k1      = ggml_get_op_params_i32(pool, 2);
    const int32_t s0      = ggml_get_op_params_i32(pool, 3);
    const int32_t s1      = ggml_get_op_params_i32(pool, 4);
    const int32_t p0      = ggml_get_op_params_i32(pool, 5);
    const int32_t p1      = ggml_get_op_params_i32(pool, 6);
    if (pool_op != GGML_OP_POOL_MAX || k0 <= 0 || k1 != 1 || s0 != k0 || s1 != 1 || p0 != 0 || p1 != 0) {
        return false;
    }
    if (pool->ne[0] <= 0 || pool->ne[0] * k0 != n_ps || pool->ne[1] != T || pool->ne[2] != Hd || pool->ne[3] != 1) {
        return false;
    }
    const int64_t nblk = pool->ne[0];

    if (add1->src[0] != pool || add1->type != GGML_TYPE_F32 || add1->nb[0] != sizeof(float) ||
        add1->ne[0] != nblk || add1->ne[1] != T || add1->ne[2] != Hd || add1->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * bias_s = add1->src[1];
    if (!bias_s || bias_s->type != GGML_TYPE_F32 || bias_s->nb[0] != sizeof(float) ||
        bias_s->ne[0] != nblk || (bias_s->ne[1] != T && bias_s->ne[1] != 1) ||
        bias_s->ne[2] != 1 || bias_s->ne[3] != 1) {
        return false;
    }

    const int out_idx = node_idxs[idx + 4];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 5, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_metal_buffer_id bid_ik = ggml_metal_fusion_buffer_id(ik_s);
        const size_t align_req = ik_s->type == GGML_TYPE_F32 ? 16 : (ik_s->type == GGML_TYPE_F16 ? 8 : 2);
        if (!bid_ik.metal || (bid_ik.offs % align_req) != 0 || (n_kv > 1 && (ik_s->nb[1] % align_req) != 0)) {
            return false;
        }
        if (ggml_metal_fusion_overlap(add1, ik_s)  || ggml_metal_fusion_overlap(add1, psl_s) ||
            ggml_metal_fusion_overlap(add1, iq_p)  || ggml_metal_fusion_overlap(add1, pm_s)  ||
            ggml_metal_fusion_overlap(add1, bias_s)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_norm_mul_gated(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n_ops = (int) fusion->ops.size();
    const ggml_tensor * rn  = nodes[0];
    const ggml_tensor * mw  = nodes[1];
    const ggml_tensor * out = nodes[n_ops - 1];

    if ((mw->src[0] == rn) == (mw->src[1] == rn)) {
        return false;
    }

    const ggml_tensor * z = nullptr;
    if (n_ops == 4) {
        const ggml_tensor * ug = nodes[2];
        const ggml_unary_op uop = ggml_get_unary_op(ug);
        if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) {
            return false;
        }
        if ((out->src[0] == mw) == (out->src[1] == mw)) {
            return false;
        }
        const ggml_tensor * ug_in = out->src[0] == mw ? out->src[1] : out->src[0];
        if (ug_in != ug) {
            return false;
        }
        z = ug->src[0];
    } else if (n_ops == 3) {
        const bool swiglu_disabled = getenv("TOSH_NORM_MUL_SWIGLU_DISABLE") != nullptr;
        if (swiglu_disabled || ggml_get_glu_op(out) != GGML_GLU_OP_SWIGLU ||
            ggml_get_op_params_i32(out, 1) != 0 || !out->src[0] || !out->src[1]) {
            return false;
        }
        if (out->src[1] != mw || out->src[0] == mw) {
            return false;
        }
        z = out->src[0];
    } else {
        return false;
    }

    const ggml_tensor * x = rn->src[0];
    const ggml_tensor * w = mw->src[0] == rn ? mw->src[1] : mw->src[0];
    if (!x || !w || !z ||
        x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || z->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
        x->nb[0] != sizeof(float) || w->nb[0] != sizeof(float) || z->nb[0] != sizeof(float) || out->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(x, out) || !ggml_are_same_shape(z, out) ||
        w->ne[0] != x->ne[0] || w->ne[1] <= 0 || w->ne[2] <= 0 || w->ne[3] <= 0 ||
        x->ne[1] % w->ne[1] != 0 || x->ne[2] % w->ne[2] != 0 || x->ne[3] % w->ne[3] != 0) {
        return false;
    }

    const int out_idx = node_idxs[idx + n_ops - 1];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }
    for (int j = 0; j < n_ops - 1; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const bool same_x = out->data == x->data && out->nb[1] == x->nb[1] && out->nb[2] == x->nb[2] && out->nb[3] == x->nb[3];
        if ((!same_x && ggml_metal_fusion_overlap(out, x)) ||
            ggml_metal_fusion_overlap(out, w) || ggml_metal_fusion_overlap(out, z)) {
            return false;
        }
    }

    return true;
}

// PAD(0, 0, 0, 1, ...) + MUL_MAT(short, K % 4 == 0, K < 32) + SUB(sinks)
static bool ggml_metal_fusion_check_pad_mm_sub(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * pad = nodes[0];
    const ggml_tensor * mm  = nodes[1];
    const ggml_tensor * sub = nodes[2];

    if (pad->type != GGML_TYPE_F32 || !pad->src[0] || pad->src[0]->type != GGML_TYPE_F32 ||
        ggml_get_op_params_i32(pad, 0) != 0 || ggml_get_op_params_i32(pad, 1) != 0 ||
        ggml_get_op_params_i32(pad, 2) != 0 || ggml_get_op_params_i32(pad, 3) != 1 ||
        ggml_get_op_params_i32(pad, 4) != 0 || ggml_get_op_params_i32(pad, 5) != 0 ||
        ggml_get_op_params_i32(pad, 6) != 0 || ggml_get_op_params_i32(pad, 7) != 0 ||
        ggml_get_op_params_i32(pad, 8) != 0) {
        return false;
    }

    const ggml_tensor * w = pad->src[0];
    if (w->ne[0] <= 0 || w->ne[0] >= 32 || w->ne[0] % 4 != 0 ||
        w->nb[0] != sizeof(float) || w->nb[1] % 16 != 0 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }

    if (mm->src[0] != pad || !mm->src[1] || mm->src[1]->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr ||
        mm->src[1]->nb[0] != sizeof(float) || mm->src[1]->nb[1] % 16 != 0 ||
        (mm->src[1]->ne[2] > 1 && mm->src[1]->nb[2] % 16 != 0) ||
        mm->src[1]->ne[3] != 1 || mm->ne[3] != 1) {
        return false;
    }

    if (sub->src[0] != mm || !sub->src[1] || sub->src[1]->type != GGML_TYPE_F32 || sub->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(sub)) {
        return false;
    }
    const ggml_tensor * sinks = sub->src[1];
    if (sinks->ne[0] != 1 || sinks->ne[1] != mm->ne[1] || sinks->ne[2] != mm->ne[2] || sinks->ne[3] != 1 ||
        !ggml_is_contiguous(sinks)) {
        return false;
    }

    const int out_idx = node_idxs[idx + 2];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }
    for (int j = 0; j < 2; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_metal_buffer_id bid_w = ggml_metal_fusion_buffer_id(w);
        const ggml_metal_buffer_id bid_y = ggml_metal_fusion_buffer_id(mm->src[1]);
        if (!bid_w.metal || !bid_y.metal || bid_w.offs % 16 != 0 || bid_y.offs % 16 != 0) {
            return false;
        }
        if (ggml_metal_fusion_overlap(sub, w) || ggml_metal_fusion_overlap(sub, mm->src[1]) ||
            ggml_metal_fusion_overlap(sub, sinks)) {
            return false;
        }
    }

    return true;
}

// CONCAT(a, b, dim=1) + RMS_NORM + [RESHAPE] + MUL_MAT(w)
static bool ggml_metal_fusion_check_concat_rms_mm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * cat = nodes[0];
    const ggml_tensor * rms = nodes[1];
    const ggml_tensor * mm  = nodes[2];

    if (rms->src[0] != cat || ggml_get_op_params_i32(cat, 0) != 1 ||
        cat->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || !ggml_is_contiguous(rms) ||
        cat->ne[1] != 2 || cat->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * a = cat->src[0];
    const ggml_tensor * b = cat->src[1];
    const int64_t       D = cat->ne[0];
    const int64_t       T = cat->ne[2];
    if (!a || !b || D < 4 || D % 4 != 0 || T <= 0 || T > 8 ||
        a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous_rows(a) || !ggml_is_contiguous_rows(b) ||
        a->ne[0] != D || b->ne[0] != D ||
        a->ne[1] != 1 || b->ne[1] != 1 ||
        a->ne[2] != T || b->ne[2] != T ||
        a->ne[3] != 1 || b->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * w     = mm->src[0];
    const ggml_tensor * mm_in = mm->src[1];
    if (!w || !mm_in || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
        ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }

    const bool has_rsh = (mm_in != rms);
    if (has_rsh) {
        if (mm_in->op != GGML_OP_RESHAPE || mm_in->view_src != rms || mm_in->view_offs != 0 ||
            !ggml_is_contiguous(mm_in)) {
            return false;
        }
    }
    if (mm_in->ne[0] != 2 * D || mm_in->ne[1] != T || mm_in->ne[2] != 1 || mm_in->ne[3] != 1) {
        return false;
    }

    const ggml_type wt = w->type;
    if (wt != GGML_TYPE_F32 && wt != GGML_TYPE_F16 && wt != GGML_TYPE_BF16 && wt != GGML_TYPE_Q8_0) {
        return false;
    }
    // per-row kernel recomputes RMS per output row, so only fuse low-rank projections (e.g. ctrl_down)
    if (w->ne[0] != 2 * D || w->ne[1] <= 0 || w->ne[1] > 512 || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->nb[0] != ggml_type_size(wt)) {
        return false;
    }
    if (wt == GGML_TYPE_Q8_0) {
        if (D % 32 != 0) {
            return false;
        }
    } else if (w->nb[1] % (4 * ggml_type_size(wt)) != 0) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 2];
    if (raw_end - raw_start + 1 > GGML_METAL_FUSION_MAX) {
        return false;
    }

    int     raw_idxs[4];
    ggml_op raw_ops[4];
    int     n_raw = 0;
    for (int k = raw_start; k <= raw_end; ++k) {
        const ggml_tensor * t = gf->nodes[k];
        if (t == cat || t == rms || (has_rsh && t == mm_in) || t == mm) {
            raw_idxs[n_raw] = k;
            raw_ops[n_raw]  = t->op;
            n_raw++;
        }
    }
    if (n_raw != (has_rsh ? 4 : 3)) {
        return false;
    }

    const int out_idx = raw_end;
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (wt != GGML_TYPE_Q8_0) {
            const ggml_metal_buffer_id bid_w = ggml_metal_fusion_buffer_id(w);
            if (!bid_w.metal || bid_w.offs % (4 * ggml_type_size(wt)) != 0) {
                return false;
            }
        }
        if (ggml_metal_fusion_overlap(mm, a) || ggml_metal_fusion_overlap(mm, b) ||
            ggml_metal_fusion_overlap(mm, w)) {
            return false;
        }
    }

    return true;
}

// CONT(PERMUTE(bias)) + GET_ROWS(idxs) + [RESHAPE] + PERMUTE + CPY(F16) + ADD(mask)
static bool ggml_metal_fusion_check_rel_pos_mask(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * cont  = nodes[0];
    const ggml_tensor * grows = nodes[1];
    const ggml_tensor * cpy   = nodes[2];
    const ggml_tensor * add   = nodes[3];

    const ggml_tensor * perm0 = cont->src[0];
    if (!perm0 || perm0->op != GGML_OP_PERMUTE || !perm0->src[0] || perm0->view_offs != 0 ||
        cont->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont)) {
        return false;
    }
    const ggml_tensor * bias  = perm0->src[0];
    const int64_t       E     = bias->ne[0];
    const int64_t       H     = bias->ne[1];
    const int64_t       T_tot = bias->ne[2];
    if (bias->type != GGML_TYPE_F32 || bias->nb[0] != sizeof(float) || bias->ne[3] != 1 ||
        E <= 0 || H <= 0 || T_tot <= 0 ||
        perm0->ne[0] != H || perm0->ne[1] != E || perm0->ne[2] != T_tot || perm0->ne[3] != 1 ||
        perm0->nb[0] != bias->nb[1] || perm0->nb[1] != bias->nb[0] || perm0->nb[2] != bias->nb[2]) {
        return false;
    }

    const ggml_tensor * idxs = grows->src[1];
    if (grows->src[0] != cont || !idxs || grows->type != GGML_TYPE_F32 || !ggml_is_contiguous(grows) ||
        idxs->type != GGML_TYPE_I32 || idxs->nb[0] != sizeof(int32_t) ||
        idxs->ne[0] <= 0 || idxs->ne[1] != T_tot || idxs->ne[2] != 1 || idxs->ne[3] != 1) {
        return false;
    }
    const int64_t n_kv = idxs->ne[0];
    if (grows->ne[0] != H || grows->ne[1] != n_kv || grows->ne[2] != T_tot || grows->ne[3] != 1) {
        return false;
    }

    if (cpy->src[1] != cpy || cpy->type != GGML_TYPE_F16 || !ggml_is_contiguous(cpy)) {
        return false;
    }
    const ggml_tensor * perm1 = cpy->src[0];
    if (!perm1 || perm1->op != GGML_OP_PERMUTE || !perm1->src[0] || perm1->view_offs != 0) {
        return false;
    }
    const ggml_tensor * rsh     = perm1->src[0];
    const bool          has_rsh = (rsh != grows);
    if (has_rsh) {
        if (rsh->op != GGML_OP_RESHAPE || rsh->src[0] != grows || rsh->view_offs != 0 ||
            !ggml_is_contiguous(rsh)) {
            return false;
        }
    }
    const int64_t n_tq     = rsh->ne[2];
    const int64_t n_stream = rsh->ne[3];
    if (rsh->ne[0] != H || rsh->ne[1] != n_kv || n_tq <= 0 || n_stream <= 0 || n_tq * n_stream != T_tot ||
        perm1->ne[0] != n_kv || perm1->ne[1] != n_tq || perm1->ne[2] != H || perm1->ne[3] != n_stream ||
        perm1->nb[0] != rsh->nb[1] || perm1->nb[1] != rsh->nb[2] ||
        perm1->nb[2] != rsh->nb[0] || perm1->nb[3] != rsh->nb[3]) {
        return false;
    }

    if ((add->src[0] == cpy) == (add->src[1] == cpy) ||
        add->type != GGML_TYPE_F16 || !ggml_is_contiguous(add) || !ggml_are_same_shape(add, cpy)) {
        return false;
    }
    const ggml_tensor * mask = add->src[0] == cpy ? add->src[1] : add->src[0];
    if (!mask || mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(ggml_fp16_t) ||
        mask->ne[0] <= 0 || n_kv % mask->ne[0] != 0 ||
        mask->ne[1] <= 0 || n_tq % mask->ne[1] != 0 ||
        mask->ne[2] <= 0 || H % mask->ne[2] != 0 ||
        mask->ne[3] <= 0 || n_stream % mask->ne[3] != 0) {
        return false;
    }

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 3];
    if (raw_end - raw_start + 1 > GGML_METAL_FUSION_MAX) {
        return false;
    }

    int     raw_idxs[6];
    ggml_op raw_ops[6];
    int     n_raw = 0;
    for (int k = raw_start; k <= raw_end; ++k) {
        const ggml_tensor * t = gf->nodes[k];
        if (t == cont || t == grows || (has_rsh && t == rsh) || t == perm1 || t == cpy || t == add) {
            raw_idxs[n_raw] = k;
            raw_ops[n_raw]  = t->op;
            n_raw++;
        }
    }
    if (n_raw != (has_rsh ? 6 : 5)) {
        return false;
    }

    const int out_idx = raw_end;
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if ((n_kv + 63) / 64 > 65535 || H > 65535 || T_tot > 65535) {
            return false;
        }
        if (ggml_metal_fusion_overlap(add, bias) || ggml_metal_fusion_overlap(add, idxs) ||
            ggml_metal_fusion_overlap(add, mask)) {
            return false;
        }
    }

    return true;
}

// CONCAT(a, b, dim=1) + RMS_NORM
static bool ggml_metal_fusion_check_concat_rms(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * cat = nodes[0];
    const ggml_tensor * rms = nodes[1];

    if (rms->src[0] != cat || ggml_get_op_params_i32(cat, 0) != 1 ||
        cat->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || cat->ne[3] != 1) {
        return false;
    }

    const ggml_tensor * a = cat->src[0];
    const ggml_tensor * b = cat->src[1];
    if (!a || !b || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous_rows(a) || !ggml_is_contiguous_rows(b) || !ggml_is_contiguous_rows(rms) ||
        a->ne[0] != cat->ne[0] || b->ne[0] != cat->ne[0] ||
        a->ne[2] != cat->ne[2] || b->ne[2] != cat->ne[2] ||
        a->ne[3] != 1 || b->ne[3] != 1) {
        return false;
    }

    const int out_idx = node_idxs[idx + 1];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 2, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(rms, a) || ggml_metal_fusion_overlap(rms, b)) {
            return false;
        }
    }

    return true;
}

// 2..4 adjacent decode MUL_MAT sharing src1 and weight type (Q8_0/F32/F16/BF16)
static bool ggml_metal_fusion_check_mul_mat_multi(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const int n_ops = (int) fusion->ops.size();
    if (n_ops < 2 || n_ops > 4) {
        return false;
    }

    const ggml_tensor * first = nodes[0];
    const ggml_tensor * x     = first->src[1];
    if (!first->src[0] || !x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) {
        return false;
    }

    const ggml_type wt = first->src[0]->type;
    if (wt != GGML_TYPE_Q8_0 && wt != GGML_TYPE_F32 && wt != GGML_TYPE_F16 && wt != GGML_TYPE_BF16) {
        return false;
    }

    const int64_t ne00 = first->src[0]->ne[0];
    if (wt == GGML_TYPE_Q8_0) {
        if (ne00 < 32 || ne00 % 32 != 0) {
            return false;
        }
    } else {
        if (ne00 < 256 || ne00 % 4 != 0) {
            return false;
        }
    }

    for (int j = 0; j < n_ops; ++j) {
        const ggml_tensor * mm = nodes[j];
        const ggml_tensor * w  = mm->src[0];
        if (!w || mm->src[1] != x || mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
            ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr ||
            w->type != wt || w->ne[0] != ne00 || w->ne[1] <= 0 || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[0] != ggml_type_size(wt)) {
            return false;
        }
        if (wt != GGML_TYPE_Q8_0 && (w->nb[1] % (4 * ggml_type_size(wt)) != 0)) {
            return false;
        }
        for (int k = 0; k < j; ++k) {
            if (w == nodes[k] || w->view_src == nodes[k]) {
                return false;
            }
        }
    }

    // do not preempt dense gate+up+GLU fusion when a Q8_0 2-op pair feeds GLU
    if (n_ops == 2 && wt == GGML_TYPE_Q8_0) {
        const int next_raw = node_idxs[idx + 1] + 1;
        for (int r = next_raw; r < gf->n_nodes; ++r) {
            const ggml_tensor * nxt = gf->nodes[r];
            if (ggml_op_is_empty(nxt->op)) {
                continue;
            }
            if (nxt->op == GGML_OP_GLU &&
                (ggml_get_glu_op(nxt) == GGML_GLU_OP_SWIGLU ||
                 ggml_get_glu_op(nxt) == GGML_GLU_OP_SWIGLU_OAI ||
                 ggml_get_glu_op(nxt) == GGML_GLU_OP_SWIGLU_CLAMP) &&
                ((nxt->src[0] == nodes[0] && nxt->src[1] == nodes[1]) ||
                 (nxt->src[0] == nodes[1] && nxt->src[1] == nodes[0]))) {
                return false;
            }
            break;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float)) {
            return false;
        }
        if (wt != GGML_TYPE_Q8_0 && ggml_metal_fusion_buffer_id(x).offs % 16 != 0) {
            return false;
        }
        for (int j = 0; j < n_ops; ++j) {
            if (wt != GGML_TYPE_Q8_0) {
                const ggml_metal_buffer_id bid_w = ggml_metal_fusion_buffer_id(nodes[j]->src[0]);
                if (!bid_w.metal || bid_w.offs % (4 * ggml_type_size(wt)) != 0) {
                    return false;
                }
            }
            if (ggml_metal_fusion_overlap(nodes[j], x)) {
                return false;
            }
            for (int k = 0; k < n_ops; ++k) {
                if (ggml_metal_fusion_overlap(nodes[j], nodes[k]->src[0])) {
                    return false;
                }
                if (k < j && ggml_metal_fusion_overlap(nodes[j], nodes[k])) {
                    return false;
                }
            }
        }
    }

    return true;
}

static bool ggml_metal_dense_gu_type_info(enum ggml_type wt, int64_t & k_mult, size_t & w_align) {
    switch (wt) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
            k_mult = 32; w_align = 2; return true;
        case GGML_TYPE_NVFP4:
            k_mult = 64; w_align = 4; return true;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            k_mult = 256; w_align = 16; return true;
        case GGML_TYPE_Q6_K:
            k_mult = 256; w_align = 2; return true;
        default:
            return false;
    }
}

// Dense / shared-expert decode gate + up + GLU (SWIGLU/SWIGLU_OAI/SWIGLU_CLAMP, M=1)
static bool ggml_metal_fusion_check_dense_gu_act(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    static const bool disabled =
        getenv("TOSH_SWIGLU_FUSION_DISABLE") != nullptr ||
        getenv("TOSH_DENSE_SWIGLU_FUSION_DISABLE") != nullptr;
    if (disabled) {
        return false;
    }

    const ggml_tensor * m0  = nodes[0];
    const ggml_tensor * m1  = nodes[1];
    const ggml_tensor * glu = nodes[2];

    const enum ggml_glu_op gop = ggml_get_glu_op(glu);
    if ((gop != GGML_GLU_OP_SWIGLU && gop != GGML_GLU_OP_SWIGLU_OAI && gop != GGML_GLU_OP_SWIGLU_CLAMP) ||
        ggml_get_op_params_i32(glu, 1) != 0 || !glu->src[1]) {
        return false;
    }
    if (!((glu->src[0] == m0 && glu->src[1] == m1) || (glu->src[0] == m1 && glu->src[1] == m0))) {
        return false;
    }

    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    const ggml_tensor * w_g  = gate->src[0];
    const ggml_tensor * w_u  = up->src[0];
    const ggml_tensor * x    = gate->src[1];
    if (!w_g || !w_u || !x || up->src[1] != x) {
        return false;
    }
    if (ggml_get_op_params_i32(gate, 1) != 0 || ggml_get_op_params_i32(up, 1) != 0) {
        return false;
    }

    const ggml_tensor * sc_g = ggml_get_src_scale(gate, 0);
    const ggml_tensor * sc_u = ggml_get_src_scale(up, 0);
    if (ggml_get_src_scale(gate, 1) != nullptr || ggml_get_src_scale(up, 1) != nullptr || sc_g != sc_u) {
        return false;
    }
    if (sc_g != nullptr && (sc_g->type != GGML_TYPE_F32 || sc_g->nb[0] != sizeof(float) || ggml_nelements(sc_g) != 1)) {
        return false;
    }

    int64_t k_mult  = 0;
    size_t  w_align = 0;
    if (w_g->type != w_u->type || !ggml_metal_dense_gu_type_info(w_g->type, k_mult, w_align)) {
        return false;
    }
    if (!ggml_are_same_shape(w_g, w_u) || w_g->ne[2] != 1 || w_g->ne[3] != 1 ||
        w_g->ne[0] < k_mult || (w_g->ne[0] % k_mult) != 0 ||
        w_g->nb[0] != ggml_type_size(w_g->type) || w_u->nb[0] != ggml_type_size(w_u->type) ||
        (w_g->nb[1] % w_align) != 0 || (w_u->nb[1] % w_align) != 0 ||
        ggml_is_transposed(w_g) || ggml_is_transposed(w_u)) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(glu) || ggml_nelements(glu) != w_g->ne[1]) {
        return false;
    }

    const int out_idx = node_idxs[idx + 2];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), &out_idx, 1)) {
        return false;
    }
    for (int j = 0; j < 2; ++j) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_metal_buffer_id bid_wg = ggml_metal_fusion_buffer_id(w_g);
        const ggml_metal_buffer_id bid_wu = ggml_metal_fusion_buffer_id(w_u);
        const ggml_metal_buffer_id bid_x  = ggml_metal_fusion_buffer_id(x);
        if (!bid_wg.metal || !bid_wu.metal || !bid_x.metal ||
            (bid_wg.offs % w_align) != 0 || (bid_wu.offs % w_align) != 0 || (bid_x.offs % 16) != 0) {
            return false;
        }
        if (ggml_metal_fusion_overlap(glu, x) || ggml_metal_fusion_overlap(glu, w_g) ||
            ggml_metal_fusion_overlap(glu, w_u) || (sc_g && ggml_metal_fusion_overlap(glu, sc_g))) {
            return false;
        }
    }

    return true;
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu      = { GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_ssm_conv_bias_silu = { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_ssm_conv_res       = { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_ssm_conv_res2      = { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_ADD };
static const std::vector<ggml_op> ops_convolve_dec      = { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_convolve_dec2     = { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_ADD };
static const std::vector<ggml_op> ops_convolve_dec_rb   = {
    GGML_OP_CONCAT, GGML_OP_ARANGE, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_SET_ROWS,
    GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_SCALE,
};
static const std::vector<ggml_op> ops_convolve_dec_rb2  = {
    GGML_OP_CONCAT, GGML_OP_ARANGE, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_SET_ROWS,
    GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_ADD,
};
static const std::vector<ggml_op> ops_convolve_silu_dec           = { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_convolve_silu_dec_b         = { GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_convolve_silu_dec_gr        = { GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_convolve_silu_dec_gr_b      = { GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_convolve_silu_dec_rb        = {
    GGML_OP_CONCAT, GGML_OP_ARANGE, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_SET_ROWS,
    GGML_OP_SSM_CONV, GGML_OP_UNARY,
};
static const std::vector<ggml_op> ops_convolve_silu_dec_rb_b      = {
    GGML_OP_CONCAT, GGML_OP_ARANGE, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_SET_ROWS,
    GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY,
};
static const std::vector<ggml_op> ops_convolve_silu_dec_gr_rb     = {
    GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_ARANGE, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_SET_ROWS,
    GGML_OP_SSM_CONV, GGML_OP_UNARY,
};
static const std::vector<ggml_op> ops_convolve_silu_dec_gr_rb_b   = {
    GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_ARANGE, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_SET_ROWS,
    GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY,
};
static const std::vector<ggml_op> ops_convolve_silu_replay = {
    GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY
};
static const std::vector<ggml_op> ops_convolve_dyn_dec  = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE,
};
static const std::vector<ggml_op> ops_convolve_dyn_dec_rb = {
    GGML_OP_CONCAT, GGML_OP_ARANGE, GGML_OP_SCALE, GGML_OP_CPY, GGML_OP_SET_ROWS, GGML_OP_SSM_CONV,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD,
    GGML_OP_ADD, GGML_OP_SCALE,
};

static const std::vector<ggml_op> ops_attn_res_mix_rms_rep = { GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_attn_res_mix_rms     = { GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_attn_res_mix_rep     = { GGML_OP_CONCAT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_attn_res_mix         = { GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT };

static const std::vector<ggml_op> ops_attn_res_mix_rms_rep_norm1 = { GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_attn_res_mix_rms_norm1     = { GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_attn_res_mix_rep_norm1     = { GGML_OP_CONCAT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_attn_res_mix_norm1         = { GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL };

static const std::vector<ggml_op> ops_attn_res_mix_rms_rep_norm3 = {
    GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT,
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL,
};
static const std::vector<ggml_op> ops_attn_res_mix_rms_norm3 = {
    GGML_OP_RMS_NORM, GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT,
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL,
};
static const std::vector<ggml_op> ops_attn_res_mix_rep_norm3 = {
    GGML_OP_CONCAT, GGML_OP_REPEAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT,
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL,
};
static const std::vector<ggml_op> ops_attn_res_mix_norm3 = {
    GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL_MAT,
    GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL,
};

static const std::vector<ggml_op> ops_situ_lb = {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
};
static const std::vector<ggml_op> ops_situ = {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_MUL,
};

static const std::vector<ggml_op> ops_cont_unary_mul   = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_unary_mul        = { GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_scale_sig_scale_hcpost = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
static const std::vector<ggml_op> ops_sig_scale_hcpost       = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
static const std::vector<ggml_op> ops_hc_post_norm_mul_pre   = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_hc_post_norm_mul       = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_hc_up_pre_gated        = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
static const std::vector<ggml_op> ops_norm_mul_gated   = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_swiglu  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_GLU };

static const std::vector<ggml_op> ops_l2_norm_scale         = { GGML_OP_L2_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_mul_l2_norm_scale     = { GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_l2_norm_scale_mul     = { GGML_OP_L2_NORM, GGML_OP_SCALE, GGML_OP_MUL };
static const std::vector<ggml_op> ops_mul_l2_norm_scale_mul = { GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE, GGML_OP_MUL };
static const std::vector<ggml_op> ops_l2_scale_set_rows     = { GGML_OP_L2_NORM, GGML_OP_SCALE, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_rms_set_rows          = { GGML_OP_RMS_NORM, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_msa_block_score       = { GGML_OP_GET_ROWS, GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_POOL_2D, GGML_OP_ADD };

static const std::vector<ggml_op> ops_control = {
    GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
    GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
};

static const std::vector<ggml_op> ops_cont_mm_short = { GGML_OP_CONT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_rel_pos_mask  = { GGML_OP_CONT, GGML_OP_GET_ROWS, GGML_OP_CPY, GGML_OP_ADD };
static const std::vector<ggml_op> ops_pad_mm_sub    = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
static const std::vector<ggml_op> ops_concat_rms_mm = { GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_concat_rms    = { GGML_OP_CONCAT, GGML_OP_RMS_NORM };

static const std::vector<ggml_op> ops_scale_unary       = { GGML_OP_SCALE, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_scale_unary_scale = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_conv1d_dw_silu    = { GGML_OP_IM2COL, GGML_OP_MUL_MAT, GGML_OP_CONT, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_kpool_update_2    = {
    GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_ADD,
    GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_SET_ROWS,
};
static const std::vector<ggml_op> ops_kpool_update_4    = {
    GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD,
    GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_SET_ROWS,
};
static const std::vector<ggml_op> ops_kpool_update_8    = {
    GGML_OP_GET_ROWS, GGML_OP_CONT,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD,
    GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_SET_ROWS,
};

static const std::vector<ggml_op> ops_dense_gu_glu = {
    GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU,
};

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_9 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_10 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_11 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_12 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_13 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_14 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_15 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_16 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_rms_norm_mul_rope = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };

static const std::vector<ggml_op> ops_mul_mat_add     = { GGML_OP_MUL_MAT, GGML_OP_ADD };
static const std::vector<ggml_op> ops_mul_mat_multi_4 = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_mul_mat_multi_3 = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_mul_mat_multi_2 = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_relu_clamp_sqr   = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SQR };
static const std::vector<ggml_op> ops_hc3_write        = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_ADD };
static const std::vector<ggml_op> ops_hc3_read_norm    = { GGML_OP_MUL_MAT, GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_add_rms_norm_mul = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };

// Plain residual ADD + RMS_NORM + MUL (n_peers == 0): emits both the residual sum (add) and
// the weighted RMS norm output (mul), eliding single-use rms_norm.
static bool ggml_metal_fusion_check_add_rms_norm_mul(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);

    const char * dis = getenv("TOSH_ADD_RMS_MUL_DISABLE");
    if (dis != nullptr && dis[0] != '\0' && dis[0] != '0') {
        return false;
    }

    const ggml_tensor * add  = nodes[0];
    const ggml_tensor * rms  = nodes[1];
    const ggml_tensor * mul  = nodes[2];
    const ggml_tensor * src0 = add->src[0];
    const ggml_tensor * src1 = add->src[1];

    if (!src0 || !src1) {
        return false;
    }

    if (add->type  != GGML_TYPE_F32 || !ggml_is_contiguous(add)  ||
        src0->type != GGML_TYPE_F32 || !ggml_is_contiguous(src0) ||
        src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) ||
        !ggml_are_same_shape(src0, add) || !ggml_are_same_shape(src1, add)) {
        return false;
    }

    if (rms->src[0] != add || rms->view_src != nullptr ||
        rms->type != GGML_TYPE_F32 || !ggml_is_contiguous(rms) ||
        ggml_node_get_use_count(gf, node_idxs[idx + 1]) != 1) {
        return false;
    }

    const ggml_tensor * w = mul->src[0] == rms ? mul->src[1]
                          : (mul->src[1] == rms ? mul->src[0] : nullptr);
    if (!w || w == rms ||
        mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
        w->type   != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0]  != add->ne[0]    || ggml_nrows(w) != 1 ||
        !ggml_are_same_shape(mul, add)) {
        return false;
    }

    const int64_t ne00  = add->ne[0];
    const int64_t nrows = ggml_nrows(add);
    if (ne00 <= 0 || ne00 % 4 != 0 || ne00 > UINT32_MAX || nrows <= 0 || nrows > INT32_MAX) {
        return false;
    }

    // Above 8192 elements (2 x float4 per thread at ntg=1024), the fallback re-reads x from
    // global memory, so cap rows at 64 to avoid an extra HBM pass on large prefill.
    int64_t max_rows = ne00 > 8192 ? 64 : 0;
    if (const char * env_rows = getenv("TOSH_ADD_RMS_MUL_MAX_ROWS")) {
        const int64_t v = std::atoll(env_rows);
        if (v > 0) {
            max_rows = max_rows > 0 ? std::min(max_rows, v) : v;
        }
    }
    if (max_rows > 0 && nrows > max_rows) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        const ggml_metal_buffer_id bid_src0 = ggml_metal_fusion_buffer_id(src0);
        const ggml_metal_buffer_id bid_src1 = ggml_metal_fusion_buffer_id(src1);
        const ggml_metal_buffer_id bid_add  = ggml_metal_fusion_buffer_id(add);
        const ggml_metal_buffer_id bid_w    = ggml_metal_fusion_buffer_id(w);
        const ggml_metal_buffer_id bid_mul  = ggml_metal_fusion_buffer_id(mul);

        if (!bid_src0.metal || !bid_src1.metal || !bid_add.metal || !bid_w.metal || !bid_mul.metal ||
            bid_src0.offs % 16 != 0 || bid_src1.offs % 16 != 0 ||
            bid_add.offs  % 16 != 0 || bid_w.offs    % 16 != 0 || bid_mul.offs % 16 != 0) {
            return false;
        }

        if ((ggml_metal_fusion_overlap(add, src0) && add->data != src0->data) ||
            (ggml_metal_fusion_overlap(add, src1) && add->data != src1->data) ||
            (ggml_metal_fusion_overlap(mul, src0) && mul->data != src0->data) ||
            (ggml_metal_fusion_overlap(mul, src1) && mul->data != src1->data) ||
            ggml_metal_fusion_overlap(mul, add) ||
            ggml_metal_fusion_overlap(w,   add) ||
            ggml_metal_fusion_overlap(w,   mul)) {
            return false;
        }
    }

    return true;
}

// SCALE(1/limit) + TANH + SCALE(limit) + RELU + SQR
static bool ggml_metal_fusion_check_relu_clamp_sqr(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    if (getenv("TOSH_RELU_CLAMP_SQR_DISABLE") != nullptr) {
        return false;
    }

    for (int j = 0; j < 5; ++j) {
        const ggml_tensor * t = nodes[j];
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->src[1] != nullptr ||
            (j > 0 && t->src[0] != nodes[j - 1])) {
            return false;
        }
        if (t->op == GGML_OP_SCALE && ggml_get_op_params_f32(t, 1) != 0.0f) {
            return false;
        }
    }
    if (ggml_get_unary_op(nodes[1]) != GGML_UNARY_OP_TANH ||
        ggml_get_unary_op(nodes[3]) != GGML_UNARY_OP_RELU) {
        return false;
    }
    const ggml_tensor * src0 = nodes[0]->src[0];
    if (!src0 || src0->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(src0)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL && ggml_metal_fusion_overlap(nodes[4], src0) &&
        (!ggml_is_contiguous(src0) || nodes[4]->data != src0->data)) {
        return false;
    }
    return true;
}

// HC=3 stream write: ADD(MUL_MAT(mix[3,3], streams[3,N]), MUL_MAT(w[1,3], u[1,N])) (in either operand order)
static bool ggml_metal_fusion_check_hc3_write(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);

    if (getenv("TOSH_HC3_FUSE_DISABLE") != nullptr) {
        return false;
    }

    const ggml_tensor * m0  = nodes[0];
    const ggml_tensor * m1  = nodes[1];
    const ggml_tensor * add = nodes[2];

    if (m0->op != GGML_OP_MUL_MAT || m1->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD) {
        return false;
    }
    if (!((add->src[0] == m0 && add->src[1] == m1) || (add->src[0] == m1 && add->src[1] == m0))) {
        return false;
    }
    if (!m0->src[0] || !m0->src[1] || !m1->src[0] || !m1->src[1] ||
        ggml_get_src_scale(m0, 0) != nullptr || ggml_get_src_scale(m0, 1) != nullptr ||
        ggml_get_src_scale(m1, 0) != nullptr || ggml_get_src_scale(m1, 1) != nullptr) {
        return false;
    }

    auto is_mix_mm = [](const ggml_tensor * mm) {
        return mm->src[0]->ne[0] == 3 && mm->src[0]->ne[1] == 3 && mm->src[0]->ne[2] == 1 && mm->src[0]->ne[3] == 1 &&
               mm->src[1]->ne[0] == 3 && mm->src[1]->ne[2] == 1 && mm->src[1]->ne[3] == 1;
    };
    auto is_u_mm = [](const ggml_tensor * mm) {
        return mm->src[0]->ne[0] == 1 && mm->src[0]->ne[1] == 3 && mm->src[0]->ne[2] == 1 && mm->src[0]->ne[3] == 1 &&
               mm->src[1]->ne[0] == 1 && mm->src[1]->ne[2] == 1 && mm->src[1]->ne[3] == 1;
    };

    const ggml_tensor * m_mix = nullptr;
    const ggml_tensor * m_u   = nullptr;
    if (is_mix_mm(m0) && is_u_mm(m1)) {
        m_mix = m0; m_u = m1;
    } else if (is_u_mm(m0) && is_mix_mm(m1)) {
        m_u = m0; m_mix = m1;
    } else {
        return false;
    }

    const ggml_tensor * mix     = m_mix->src[0];
    const ggml_tensor * streams = m_mix->src[1];
    const ggml_tensor * w       = m_u->src[0];
    const ggml_tensor * u       = m_u->src[1];

    const int64_t N = streams->ne[1];
    if (N <= 0 || u->ne[1] != N ||
        m0->type != GGML_TYPE_F32 || m1->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
        mix->type != GGML_TYPE_F32 || streams->type != GGML_TYPE_F32 ||
        w->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(m0) || !ggml_is_contiguous(m1) || !ggml_is_contiguous(add) ||
        !ggml_is_contiguous(mix) || !ggml_is_contiguous(streams) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(u)) {
        return false;
    }
    if (!ggml_are_same_shape(m0, add) || !ggml_are_same_shape(m1, add) ||
        add->ne[0] != 3 || add->ne[1] != N || add->ne[2] != 1 || add->ne[3] != 1) {
        return false;
    }

    auto uses_node = [](const ggml_tensor * t, const ggml_tensor * target) {
        for (const ggml_tensor * v = t; v != nullptr; v = v->view_src) {
            if (v == target) {
                return true;
            }
        }
        return false;
    };
    if (uses_node(mix, m0) || uses_node(streams, m0) || uses_node(w, m0) || uses_node(u, m0) ||
        uses_node(mix, m1) || uses_node(streams, m1) || uses_node(w, m1) || uses_node(u, m1)) {
        return false;
    }

    const int out_idx = node_idxs[idx + 2];
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, ops_hc3_write.data(), &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(add, mix) || ggml_metal_fusion_overlap(add, w) ||
            ggml_metal_fusion_overlap(add, u) ||
            (ggml_metal_fusion_overlap(add, streams) && add->data != streams->data)) {
            return false;
        }
    }

    return true;
}

// HC=3 stream read + RMS norm + mul: MUL(RMS_NORM([RESHAPE](MUL_MAT(w[3,1], streams[3,ne0*T]))), norm)
static bool ggml_metal_fusion_check_hc3_read_norm(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);

    if (getenv("TOSH_HC3_FUSE_DISABLE") != nullptr) {
        return false;
    }

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * rms = nodes[1];
    const ggml_tensor * mul = nodes[2];

    if (mm->op != GGML_OP_MUL_MAT || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL) {
        return false;
    }
    if (!mm->src[0] || !mm->src[1] || !rms->src[0] || !mul->src[0] || !mul->src[1] ||
        ggml_get_src_scale(mm, 0) != nullptr || ggml_get_src_scale(mm, 1) != nullptr) {
        return false;
    }

    const ggml_tensor * weights = mm->src[0];
    const ggml_tensor * streams = mm->src[1];
    if (weights->type != GGML_TYPE_F32 || streams->type != GGML_TYPE_F32 ||
        mm->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(weights) || !ggml_is_contiguous(streams) ||
        !ggml_is_contiguous(mm) || !ggml_is_contiguous(rms) || !ggml_is_contiguous(mul)) {
        return false;
    }
    if (weights->ne[0] != 3 || weights->ne[1] != 1 || weights->ne[2] != 1 || weights->ne[3] != 1 ||
        streams->ne[0] != 3 || streams->ne[1] <= 0 || streams->ne[2] != 1 || streams->ne[3] != 1 ||
        mm->ne[0] != 1 || mm->ne[1] != streams->ne[1] || mm->ne[2] != 1 || mm->ne[3] != 1) {
        return false;
    }
    if (rms->ne[0] <= 0 || rms->ne[1] <= 0 || rms->ne[2] != 1 || rms->ne[3] != 1 ||
        rms->ne[0] * rms->ne[1] != streams->ne[1] || !ggml_are_same_shape(mul, rms)) {
        return false;
    }

    const ggml_tensor * sum_v = rms->src[0];
    if (sum_v != mm && !(sum_v->op == GGML_OP_RESHAPE && sum_v->view_src == mm &&
            sum_v->view_offs == 0 && ggml_nelements(sum_v) == ggml_nelements(mm))) {
        return false;
    }

    const ggml_tensor * norm = nullptr;
    if (mul->src[0] == rms && mul->src[1] != rms) {
        norm = mul->src[1];
    } else if (mul->src[1] == rms && mul->src[0] != rms) {
        norm = mul->src[0];
    } else {
        return false;
    }
    auto uses_node = [](const ggml_tensor * t, const ggml_tensor * target) {
        for (const ggml_tensor * v = t; v != nullptr; v = v->view_src) {
            if (v == target) {
                return true;
            }
        }
        return false;
    };
    if (uses_node(norm, mm) || uses_node(norm, sum_v) || uses_node(norm, rms)) {
        return false;
    }
    if (norm->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(norm) ||
        norm->ne[0] != rms->ne[0] || (norm->ne[1] != 1 && norm->ne[1] != rms->ne[1]) ||
        norm->ne[2] != 1 || norm->ne[3] != 1) {
        return false;
    }

    int raw_idxs[4];
    ggml_op raw_ops[4];
    int n_raw = 0;
    raw_idxs[n_raw] = node_idxs[idx + 0]; raw_ops[n_raw++] = GGML_OP_MUL_MAT;
    if (sum_v != mm) {
        int r_idx = -1;
        for (int k = node_idxs[idx + 0] + 1; k < node_idxs[idx + 1]; ++k) {
            if (gf->nodes[k] == sum_v) { r_idx = k; break; }
        }
        if (r_idx < 0) {
            return false;
        }
        raw_idxs[n_raw] = r_idx; raw_ops[n_raw++] = GGML_OP_RESHAPE;
    }
    raw_idxs[n_raw] = node_idxs[idx + 1]; raw_ops[n_raw++] = GGML_OP_RMS_NORM;
    raw_idxs[n_raw] = node_idxs[idx + 2]; raw_ops[n_raw++] = GGML_OP_MUL;

    const int out_idx = node_idxs[idx + 2];
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, &out_idx, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(mul, weights) || ggml_metal_fusion_overlap(mul, streams) ||
            ggml_metal_fusion_overlap(mul, norm)) {
            return false;
        }
    }

    return true;
}

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8,  {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_9,  {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_10, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_11, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_12, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_13, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_14, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_15, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_16, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_SSM_CONV_BIAS_SILU, ops_ssm_conv_bias_silu, {}, true, ggml_metal_fusion_check_ssm_conv_bias_silu },
    { GGML_METAL_FUSION_SSM_CONV_SILU,      ops_ssm_conv_silu,      {}, true, ggml_metal_fusion_check_ssm_conv_silu      },
    { GGML_METAL_FUSION_SSM_CONV_RES,       ops_ssm_conv_res2,      {}, true, ggml_metal_fusion_check_ssm_conv_res       },
    { GGML_METAL_FUSION_SSM_CONV_RES,       ops_ssm_conv_res,       {}, true, ggml_metal_fusion_check_ssm_conv_res       },
    { GGML_METAL_FUSION_CONVOLVE_DEC,      ops_convolve_dec_rb2,     {4}, true, ggml_metal_fusion_check_convolve_dec      },
    { GGML_METAL_FUSION_CONVOLVE_DEC,      ops_convolve_dec_rb,      {4}, true, ggml_metal_fusion_check_convolve_dec      },
    { GGML_METAL_FUSION_CONVOLVE_DEC,      ops_convolve_dec2,        {1}, true, ggml_metal_fusion_check_convolve_dec      },
    { GGML_METAL_FUSION_CONVOLVE_DEC,      ops_convolve_dec,         {1}, true, ggml_metal_fusion_check_convolve_dec      },
    { GGML_METAL_FUSION_CONVOLVE_DYN_DEC,  ops_convolve_dyn_dec_rb,  {4}, true, ggml_metal_fusion_check_convolve_dyn_dec  },
    { GGML_METAL_FUSION_CONVOLVE_DYN_DEC,  ops_convolve_dyn_dec,     {1}, true, ggml_metal_fusion_check_convolve_dyn_dec  },
    { GGML_METAL_FUSION_CONVOLVE_SILU_DEC, ops_convolve_silu_dec_gr_rb_b, {5}, true, ggml_metal_fusion_check_convolve_silu_dec },
    { GGML_METAL_FUSION_CONVOLVE_SILU_DEC, ops_convolve_silu_dec_gr_rb,   {5}, true, ggml_metal_fusion_check_convolve_silu_dec },
    { GGML_METAL_FUSION_CONVOLVE_SILU_DEC, ops_convolve_silu_dec_rb_b,    {4}, true, ggml_metal_fusion_check_convolve_silu_dec },
    { GGML_METAL_FUSION_CONVOLVE_SILU_DEC, ops_convolve_silu_dec_rb,      {4}, true, ggml_metal_fusion_check_convolve_silu_dec },
    { GGML_METAL_FUSION_CONVOLVE_SILU_DEC, ops_convolve_silu_dec_gr_b,    {2}, true, ggml_metal_fusion_check_convolve_silu_dec },
    { GGML_METAL_FUSION_CONVOLVE_SILU_DEC, ops_convolve_silu_dec_gr,      {2}, true, ggml_metal_fusion_check_convolve_silu_dec },
    { GGML_METAL_FUSION_CONVOLVE_SILU_DEC, ops_convolve_silu_dec_b,       {1}, true, ggml_metal_fusion_check_convolve_silu_dec },
    { GGML_METAL_FUSION_CONVOLVE_SILU_DEC, ops_convolve_silu_dec,         {1}, true, ggml_metal_fusion_check_convolve_silu_dec },
    { GGML_METAL_FUSION_CONVOLVE_SILU_REPLAY, ops_convolve_silu_replay, {2}, true, ggml_metal_fusion_check_convolve_silu_replay },
    { GGML_METAL_FUSION_ATTN_RES_MIX_NORM, ops_attn_res_mix_rms_rep_norm3, {8, 10}, true, ggml_metal_fusion_check_attn_res_mix_norm },
    { GGML_METAL_FUSION_ATTN_RES_MIX_NORM, ops_attn_res_mix_rms_norm3,     {7,  9}, true, ggml_metal_fusion_check_attn_res_mix_norm },
    { GGML_METAL_FUSION_ATTN_RES_MIX_NORM, ops_attn_res_mix_rep_norm3,     {7,  9}, true, ggml_metal_fusion_check_attn_res_mix_norm },
    { GGML_METAL_FUSION_ATTN_RES_MIX_NORM, ops_attn_res_mix_norm3,         {6,  8}, true, ggml_metal_fusion_check_attn_res_mix_norm },
    { GGML_METAL_FUSION_ATTN_RES_MIX_NORM, ops_attn_res_mix_rms_rep_norm1, {},      true, ggml_metal_fusion_check_attn_res_mix_norm },
    { GGML_METAL_FUSION_ATTN_RES_MIX_NORM, ops_attn_res_mix_rms_norm1,     {},      true, ggml_metal_fusion_check_attn_res_mix_norm },
    { GGML_METAL_FUSION_ATTN_RES_MIX_NORM, ops_attn_res_mix_rep_norm1,     {},      true, ggml_metal_fusion_check_attn_res_mix_norm },
    { GGML_METAL_FUSION_ATTN_RES_MIX_NORM, ops_attn_res_mix_norm1,         {},      true, ggml_metal_fusion_check_attn_res_mix_norm },
    { GGML_METAL_FUSION_ATTN_RES_MIX,      ops_attn_res_mix_rms_rep, {},  true, ggml_metal_fusion_check_attn_res_mix      },
    { GGML_METAL_FUSION_ATTN_RES_MIX,      ops_attn_res_mix_rms,     {},  true, ggml_metal_fusion_check_attn_res_mix      },
    { GGML_METAL_FUSION_ATTN_RES_MIX,      ops_attn_res_mix_rep,     {},  true, ggml_metal_fusion_check_attn_res_mix      },
    { GGML_METAL_FUSION_ATTN_RES_MIX,      ops_attn_res_mix,         {},  true, ggml_metal_fusion_check_attn_res_mix      },
    { GGML_METAL_FUSION_SITU,              ops_situ_lb,              {},  true, ggml_metal_fusion_check_situ              },
    { GGML_METAL_FUSION_SITU,              ops_situ,                 {},  true, ggml_metal_fusion_check_situ              },
    { GGML_METAL_FUSION_UNARY_MUL,         ops_cont_unary_mul,       {},  true, ggml_metal_fusion_check_unary_mul         },
    { GGML_METAL_FUSION_UNARY_MUL,         ops_unary_mul,            {},  true, ggml_metal_fusion_check_unary_mul         },
    { GGML_METAL_FUSION_HC_POST_NORM_MUL,  ops_hc_post_norm_mul_pre, {3}, true, ggml_metal_fusion_check_hc_post_norm_mul  },
    { GGML_METAL_FUSION_HC_POST_NORM_MUL,  ops_hc_post_norm_mul,     {2}, true, ggml_metal_fusion_check_hc_post_norm_mul  },
    { GGML_METAL_FUSION_SIG_SCALE_HC_POST, ops_scale_sig_scale_hcpost, {}, true, ggml_metal_fusion_check_sig_scale_hc_post },
    { GGML_METAL_FUSION_SIG_SCALE_HC_POST, ops_sig_scale_hcpost,       {}, true, ggml_metal_fusion_check_sig_scale_hc_post },
    { GGML_METAL_FUSION_HC_UP_PRE_GATED,   ops_hc_up_pre_gated,      {},  true, ggml_metal_fusion_check_hc_up_pre_gated   },
    { GGML_METAL_FUSION_NORM_MUL_GATED,    ops_norm_mul_gated,       {},  true, ggml_metal_fusion_check_norm_mul_gated    },
    { GGML_METAL_FUSION_NORM_MUL_GATED,    ops_norm_mul_swiglu,      {},  true, ggml_metal_fusion_check_norm_mul_gated    },

    { GGML_METAL_FUSION_KV_NORM_STORE, ops_l2_scale_set_rows, {}, true,  ggml_metal_fusion_check_kv_norm_store },
    { GGML_METAL_FUSION_KV_NORM_STORE, ops_rms_set_rows,      {}, true,  ggml_metal_fusion_check_kv_norm_store },
    { GGML_METAL_FUSION_L2_NORM_SCALE, ops_mul_l2_norm_scale_mul, {}, false, ggml_metal_fusion_check_l2_norm_scale },
    { GGML_METAL_FUSION_L2_NORM_SCALE, ops_l2_norm_scale_mul,     {}, false, ggml_metal_fusion_check_l2_norm_scale },
    { GGML_METAL_FUSION_L2_NORM_SCALE, ops_mul_l2_norm_scale,     {}, false, ggml_metal_fusion_check_l2_norm_scale },
    { GGML_METAL_FUSION_L2_NORM_SCALE, ops_l2_norm_scale,         {}, false, ggml_metal_fusion_check_l2_norm_scale },

    { GGML_METAL_FUSION_CONTROL, ops_control, {}, true, ggml_metal_fusion_check_control },

    { GGML_METAL_FUSION_CONT_MM_SHORT, ops_cont_mm_short, {}, true, ggml_metal_fusion_check_cont_mm_short },
    { GGML_METAL_FUSION_REL_POS_MASK,  ops_rel_pos_mask,  {}, true, ggml_metal_fusion_check_rel_pos_mask  },
    { GGML_METAL_FUSION_PAD_MM_SUB,    ops_pad_mm_sub,    {}, true, ggml_metal_fusion_check_pad_mm_sub    },
    { GGML_METAL_FUSION_CONCAT_RMS_MM, ops_concat_rms_mm, {}, true, ggml_metal_fusion_check_concat_rms_mm },
    { GGML_METAL_FUSION_CONCAT_RMS,    ops_concat_rms,    {}, true, ggml_metal_fusion_check_concat_rms    },

    { GGML_METAL_FUSION_MUL_MAT_ADD,   ops_mul_mat_add,     {},        false, ggml_metal_fusion_check_mul_mat_add   },
    { GGML_METAL_FUSION_MUL_MAT_MULTI, ops_mul_mat_multi_4, {0, 1, 2}, true,  ggml_metal_fusion_check_mul_mat_multi },
    { GGML_METAL_FUSION_MUL_MAT_MULTI, ops_mul_mat_multi_3, {0, 1},    true,  ggml_metal_fusion_check_mul_mat_multi },
    { GGML_METAL_FUSION_MUL_MAT_MULTI, ops_mul_mat_multi_2, {0},       true,  ggml_metal_fusion_check_mul_mat_multi },

    { GGML_METAL_FUSION_SCALE_UNARY, ops_scale_unary_scale, {}, false, ggml_metal_fusion_check_scale_unary },
    { GGML_METAL_FUSION_SCALE_UNARY, ops_scale_unary,       {}, false, ggml_metal_fusion_check_scale_unary },

    { GGML_METAL_FUSION_CONV1D_DW_SILU, ops_conv1d_dw_silu, {}, true, ggml_metal_fusion_check_conv1d_dw_silu },
    { GGML_METAL_FUSION_KPOOL_UPDATE,   ops_kpool_update_8, {}, true, ggml_metal_fusion_check_kpool_update   },
    { GGML_METAL_FUSION_KPOOL_UPDATE,   ops_kpool_update_4, {}, true, ggml_metal_fusion_check_kpool_update   },
    { GGML_METAL_FUSION_KPOOL_UPDATE,    ops_kpool_update_2,  {}, true, ggml_metal_fusion_check_kpool_update    },
    { GGML_METAL_FUSION_MSA_BLOCK_SCORE, ops_msa_block_score, {}, true, ggml_metal_fusion_check_msa_block_score },

    { GGML_METAL_FUSION_DENSE_GATE_UP_ACT, ops_dense_gu_glu,      {}, true, ggml_metal_fusion_check_dense_gu_act },
    { GGML_METAL_FUSION_RMS_NORM_MUL_ROPE, ops_rms_norm_mul_rope, {}, true, ggml_metal_fusion_check_rms_norm_mul_rope },
    { GGML_METAL_FUSION_RELU_CLAMP_SQR,    ops_relu_clamp_sqr,    {},  false, ggml_metal_fusion_check_relu_clamp_sqr },
    { GGML_METAL_FUSION_HC3_WRITE,         ops_hc3_write,         {},  true,  ggml_metal_fusion_check_hc3_write },
    { GGML_METAL_FUSION_HC3_READ_NORM,     ops_hc3_read_norm,     {},  true,  ggml_metal_fusion_check_hc3_read_norm },
    { GGML_METAL_FUSION_ADD_RMS_NORM_MUL,  ops_add_rms_norm_mul,  {0}, false, ggml_metal_fusion_check_add_rms_norm_mul },
};

// ---- gated_delta_net unified analysis ------------------------------------

static const ggml_tensor * gdn_root_tensor(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

static int32_t gdn_use_count(const ggml_cgraph * gf, const ggml_tensor * t) {
    if (!gf || !t || gf->visited_hash_set.size == 0) {
        return 0;
    }
    const size_t pos = ggml_hash_find(&gf->visited_hash_set, t);
    if (!ggml_bitset_get(gf->visited_hash_set.used, pos)) {
        return 0;
    }
    return gf->use_counts[pos];
}

// unwrap single-use reshapes; the outermost tensor may have `outer_uses` uses (e.g. gdn + store_pend)
static const ggml_tensor * gdn_unwrap_reshape(const ggml_cgraph * gf, const ggml_tensor * t, int outer_uses, int & next_uses) {
    next_uses = outer_uses;
    while (t && t->op == GGML_OP_RESHAPE) {
        if (gdn_use_count(gf, t) != next_uses || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return nullptr;
        }
        t = t->src[0];
        next_uses = 1;
    }
    return t;
}

static int gdn_find_node(const ggml_cgraph * gf, const ggml_tensor * t, int lo, int hi) {
    if (!t) {
        return -1;
    }
    lo = std::max(0, lo);
    hi = std::min(gf->n_nodes, hi);
    for (int i = lo; i < hi; ++i) {
        if (gf->nodes[i] == t) {
            return i;
        }
    }
    return -1;
}

// unwrap pk/pv/pgb through reshape + 0-offset contiguous view to a GET_ROWS whose only non-empty user is that chain
static const ggml_tensor * gdn_match_pend_get_rows(
        const ggml_cgraph * gf, const ggml_tensor * t, int gidx, int64_t n_seqs, bool check_uses, int & gr_idx) {
    gr_idx = -1;
    if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        return nullptr;
    }
    const int64_t row_elems = t->ne[0] * t->ne[1] * t->ne[2];
    const ggml_tensor * cur = t;
    const ggml_tensor * child = nullptr;
    while (cur && (cur->op == GGML_OP_RESHAPE || cur->op == GGML_OP_VIEW)) {
        if (check_uses && (gdn_use_count(gf, cur) != 1 || (cur->flags & GGML_TENSOR_FLAG_OUTPUT))) {
            return nullptr;
        }
        if (cur->op == GGML_OP_VIEW) {
            if (cur->view_offs != 0 || !ggml_is_contiguous(cur) || ggml_nelements(cur) != row_elems * n_seqs) {
                return nullptr;
            }
        }
        child = cur;
        cur = cur->src[0];
    }
    if (!cur || cur->op != GGML_OP_GET_ROWS || (cur->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        cur->type != GGML_TYPE_F32 || !cur->src[0] || !cur->src[1] ||
        cur->src[0]->type != GGML_TYPE_F32 || cur->src[0]->nb[0] != sizeof(float) ||
        cur->src[0]->ne[0] != row_elems || cur->src[0]->ne[2] != 1 || cur->src[0]->ne[3] != 1 ||
        cur->src[1]->type != GGML_TYPE_I32 || cur->src[1]->nb[0] != sizeof(int32_t) ||
        cur->src[1]->ne[0] < n_seqs || cur->src[1]->ne[1] != 1 || cur->src[1]->ne[2] != 1 || cur->src[1]->ne[3] != 1) {
        return nullptr;
    }
    if (check_uses) {
        const int idx = gdn_find_node(gf, cur, gidx - 128, gidx);
        if (idx < 0) {
            return nullptr;
        }
        const int32_t uses = gdn_use_count(gf, cur);
        if (uses < 1) {
            return nullptr;
        }
        const ggml_tensor * gdn_node = gf->nodes[gidx];
        if (uses > 1) {
            // build_rs attaches an empty states_extra VIEW when n_rs == n_seqs; verify every other user is empty
            int non_empty = 0;
            int found = 0;
            const ggml_tensor * exp_user = child ? child : gdn_node;
            for (int k = idx + 1; k < gf->n_nodes && found < uses; ++k) {
                const ggml_tensor * u = gf->nodes[k];
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (u->src[s] == cur) {
                        found++;
                        if (u == exp_user) {
                            non_empty++;
                        } else if (!ggml_is_empty(u) || (u->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                            return nullptr;
                        }
                    }
                }
            }
            if (found != uses || non_empty != 1) {
                return nullptr;
            }
        }
        gr_idx = idx;
    }
    return cur;
}

static bool gdn_match_gb_shape(const ggml_tensor * t, int64_t H, int64_t T, int64_t B) {
    if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
        return false;
    }
    return (t->ne[0] == 1 && t->ne[1] == H && t->ne[2] == T && t->ne[3] == B) ||
           (t->ne[0] == H && t->ne[1] == T && t->ne[2] == B && t->ne[3] == 1);
}

static bool gdn_is_1d_h(const ggml_tensor * t, int64_t H) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
           t->ne[0] == H && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
}

static bool gdn_is_kda_head_a(const ggml_tensor * t, int64_t H) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
           t->ne[0] == 1 && t->ne[1] == H && t->ne[2] == 1 && t->ne[3] == 1;
}

static bool gdn_match_kda_raw_shape(const ggml_tensor * t, int64_t S_v, int64_t H, int64_t T, int64_t B) {
    if (!t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || !ggml_is_contiguous(t)) {
        return false;
    }
    return (t->ne[0] == S_v && t->ne[1] == H && t->ne[2] == T && t->ne[3] == B) ||
           (t->ne[0] == S_v && t->ne[1] == H && t->ne[2] == T * B && t->ne[3] == 1) ||
           (t->ne[0] == S_v * H && t->ne[1] == T * B && t->ne[2] == 1 && t->ne[3] == 1);
}

// dt broadcast dimensions must match alpha's layout so ggml_add broadcasts over tokens/seqs, never heads/channels
static bool gdn_match_kda_alpha_dt(const ggml_tensor * alpha, const ggml_tensor * dt, int64_t S_v, int64_t H, int64_t T, int64_t B) {
    if (!gdn_match_kda_raw_shape(alpha, S_v, H, T, B) ||
        !dt || dt->type != GGML_TYPE_F32 || !ggml_is_contiguous(dt) ||
        dt->ne[2] != 1 || dt->ne[3] != 1) {
        return false;
    }
    if (alpha->ne[0] == S_v * H && alpha->ne[1] == T * B && alpha->ne[2] == 1 && alpha->ne[3] == 1) {
        return dt->ne[0] == S_v * H && dt->ne[1] == 1;
    }
    return dt->ne[0] == S_v && dt->ne[1] == H;
}

static bool gdn_match_l2(
        const ggml_cgraph * gf, const ggml_tensor * t, int gidx, int outer_uses, bool check_mem,
        const ggml_tensor * & out_norm, const ggml_tensor * & out_scale, const ggml_tensor * & out_x,
        float & out_eps, int & norm_idx, int & scale_idx) {
    out_norm = out_scale = out_x = nullptr;
    out_eps = 0.0f;
    norm_idx = scale_idx = -1;
    if (!t || t->ne[2] < 1 || (check_mem && t->ne[2] > 8)) {
        return false;
    }
    int s_uses = 0;
    const ggml_tensor * scale = gdn_unwrap_reshape(gf, t, outer_uses, s_uses);
    if (!scale || scale->op != GGML_OP_SCALE || gdn_use_count(gf, scale) != s_uses ||
        (scale->flags & GGML_TENSOR_FLAG_OUTPUT) || scale->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(scale) || scale->src[1] != nullptr || ggml_get_op_params_f32(scale, 1) != 0.0f) {
        return false;
    }
    const ggml_tensor * norm = scale->src[0];
    if (!norm || norm->op != GGML_OP_RMS_NORM || gdn_use_count(gf, norm) != 1 ||
        (norm->flags & GGML_TENSOR_FLAG_OUTPUT) || norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm)) {
        return false;
    }
    const ggml_tensor * x = norm->src[0];
    if (!x || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
        ((x->nb[1] | x->nb[2] | x->nb[3]) & 3) != 0 || !ggml_are_same_shape(x, t)) {
        return false;
    }
    const float n = (float) x->ne[0];
    if (fabsf(ggml_get_op_params_f32(scale, 0) - 1.0f / sqrtf(n)) > 1e-7f) {
        return false;
    }
    const int n_idx = gdn_find_node(gf, norm,  gidx - 128, gidx);
    const int c_idx = gdn_find_node(gf, scale, gidx - 128, gidx);
    if (n_idx < 0 || c_idx < 0) {
        return false;
    }
    out_norm  = norm;
    out_scale = scale;
    out_x     = x;
    out_eps   = ggml_get_op_params_f32(norm, 0) * n;
    norm_idx  = n_idx;
    scale_idx = c_idx;
    return true;
}

struct ggml_metal_gdn_plan ggml_metal_gdn_analyze(const struct ggml_cgraph * gf, int gidx, bool check_mem) {
    ggml_metal_gdn_plan p = {};
    p.last_idx = gidx;
    if (!gf || gidx < 0 || gidx >= gf->n_nodes) {
        return p;
    }

    const ggml_tensor * gdn = gf->nodes[gidx];
    if (!gdn || gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32) {
        return p;
    }

    const ggml_tensor * v  = gdn->src[2];
    const ggml_tensor * st = gdn->src[5];
    if (!v || !st) {
        return p;
    }

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    const int64_t T   = v->ne[2];
    const int64_t B   = v->ne[3];
    const int32_t K   = ggml_get_op_params_i32(gdn, 0);

    // 1. rows_src: single-sequence direct state read from cache (supports build_rs VIEW + empty extra copy)
    int rows_idx = -1;
    if (B == 1 && K == 1) {
        const ggml_tensor * gr = gdn_match_pend_get_rows(gf, st, gidx, 1, true, rows_idx);
        if (gr && gr->src[0]->ne[0] == ggml_nelements(st)) {
            bool safe = true;
            const ggml_tensor * root_st   = gdn_root_tensor(gr->src[0]);
            const ggml_tensor * root_sidx = gdn_root_tensor(gr->src[1]);
            for (int k = rows_idx + 1; k < gidx && safe; ++k) {
                const ggml_tensor * u = gf->nodes[k];
                if (ggml_op_is_empty(u->op) || ggml_is_empty(u)) {
                    continue;
                }
                const ggml_tensor * ru = gdn_root_tensor(u);
                if (ru == root_st   || (check_mem && ggml_metal_fusion_overlap(u, gr->src[0]))) { safe = false; }
                if (ru == root_sidx || (check_mem && ggml_metal_fusion_overlap(u, gr->src[1]))) { safe = false; }
            }
            if (safe) {
                p.rows_src = gr;
            } else {
                rows_idx = -1;
            }
        }
    }

    // 2. fold_dst: write K == 1 final (or post-replay) state straight into recurrent cache
    int fold_idx = -1;
    if (K == 1 && !(gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        const size_t  attn_size = (size_t) ggml_nelements(v) * sizeof(float);
        const int64_t n_state   = ggml_nelements(st);
        const int64_t n_per_seq = S_v * S_v * H;
        for (int i = gidx + 1; i < std::min(gf->n_nodes, gidx + 32); ++i) {
            const ggml_tensor * c = gf->nodes[i];
            if (ggml_op_is_empty(c->op) || ggml_is_empty(c)) {
                continue;
            }
            if (c->op != GGML_OP_CPY) {
                break; // must be the first non-empty consumer after gdn to avoid WAR/WAW hazards
            }
            const ggml_tensor * a = c->src[0];
            if (a && a->view_src == gdn && a->view_offs == attn_size && a->type == GGML_TYPE_F32 &&
                ggml_nelements(a) == n_state && ggml_is_contiguous(a) &&
                c->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(c) &&
                c->ne[0] == n_per_seq && c->ne[1] == B && c->ne[2] == 1 && c->ne[3] == 1 &&
                gdn_use_count(gf, a) == 1 && !(a->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                bool alias_ok = true;
                if (check_mem) {
                    if (B > 1) {
                        if (p.rows_src != nullptr) {
                            alias_ok = false;
                        } else if (ggml_metal_fusion_overlap(c, st)) {
                            alias_ok = c->data == st->data && c->nb[1] == st->nb[3] &&
                                       st->nb[3] >= (size_t) n_per_seq * sizeof(float);
                        }
                    } else if (p.rows_src && ggml_metal_fusion_overlap(c, p.rows_src->src[0])) {
                        const ggml_tensor * st_tbl = p.rows_src->src[0];
                        const uintptr_t p_c   = (uintptr_t) c->data;
                        const uintptr_t p_tbl = (uintptr_t) st_tbl->data;
                        alias_ok = st_tbl->nb[1] >= (size_t) n_per_seq * sizeof(float) &&
                                   p_c >= p_tbl && ((p_c - p_tbl) % st_tbl->nb[1]) == 0;
                    } else if (!p.rows_src && ggml_metal_fusion_overlap(c, st) && c->data != st->data) {
                        alias_ok = false;
                    }
                    if (alias_ok && ggml_metal_fusion_overlap(c, gdn)) {
                        alias_ok = false;
                    }
                    for (int s = 0; s < GGML_MAX_SRC && alias_ok; ++s) {
                        if (s == 5 || !gdn->src[s]) {
                            continue;
                        }
                        if (ggml_metal_fusion_overlap(c, gdn->src[s])) {
                            alias_ok = false;
                        }
                    }
                } else if (B > 1 && p.rows_src != nullptr) {
                    alias_ok = false;
                }
                if (alias_ok) {
                    p.fold_dst = c;
                    fold_idx = i;
                    p.last_idx = std::max(p.last_idx, i);
                }
            }
            break;
        }
    }

    // 3. replay pending gather elision (use_prows) and post-GDN store_inputs fusion (has_store_pend)
    const ggml_tensor * pk  = gdn->src[6];
    const ggml_tensor * pv  = pk ? gdn->src[7] : nullptr;
    const ggml_tensor * pgb = pk ? gdn->src[8] : nullptr;
    const ggml_tensor * rep = pk ? gdn->src[9] : nullptr;

    int pk_gr_idx = -1, pv_gr_idx = -1, pgb_gr_idx = -1;
    const ggml_tensor * root_spk  = nullptr;
    const ggml_tensor * root_spv  = nullptr;
    const ggml_tensor * root_spgb = nullptr;

    int max_cpy_idx = -1;
    if (pk && pv && pgb && rep) {
        int dummy = -1;
        const ggml_tensor * rk = gdn_match_pend_get_rows(gf, pk,  gidx, B, false, dummy);
        const ggml_tensor * rv = gdn_match_pend_get_rows(gf, pv,  gidx, B, false, dummy);
        const ggml_tensor * rg = gdn_match_pend_get_rows(gf, pgb, gidx, B, false, dummy);
        if (rk && rv && rg) {
            root_spk  = gdn_root_tensor(rk->src[0]);
            root_spv  = gdn_root_tensor(rv->src[0]);
            root_spgb = gdn_root_tensor(rg->src[0]);
        }

        const ggml_tensor * gr_k = gdn_match_pend_get_rows(gf, pk,  gidx, B, true, pk_gr_idx);
        const ggml_tensor * gr_v = gdn_match_pend_get_rows(gf, pv,  gidx, B, true, pv_gr_idx);
        const ggml_tensor * gr_g = gdn_match_pend_get_rows(gf, pgb, gidx, B, true, pgb_gr_idx);
        if (gr_k && gr_v && gr_g &&
            gr_k->src[1] == gr_v->src[1] && gr_v->src[1] == gr_g->src[1]) {
            bool safe = true;
            // verify no intervening non-empty node mutates spk/spv/spgb or prows before gdn reads them
            const ggml_tensor * prows = gr_k->src[1];
            const int min_idx = std::min({ pk_gr_idx, pv_gr_idx, pgb_gr_idx });
            for (int k = min_idx + 1; k < gidx && safe; ++k) {
                const ggml_tensor * u = gf->nodes[k];
                if (ggml_op_is_empty(u->op) || ggml_is_empty(u) ||
                    u == gr_k || u == gr_v || u == gr_g || u == p.rows_src) {
                    continue;
                }
                const ggml_tensor * ru = gdn_root_tensor(u);
                if (k > pk_gr_idx  && (ru == root_spk  || (check_mem && ggml_metal_fusion_overlap(u, gr_k->src[0])))) { safe = false; }
                if (k > pv_gr_idx  && (ru == root_spv  || (check_mem && ggml_metal_fusion_overlap(u, gr_v->src[0])))) { safe = false; }
                if (k > pgb_gr_idx && (ru == root_spgb || (check_mem && ggml_metal_fusion_overlap(u, gr_g->src[0])))) { safe = false; }
                if (ru == gdn_root_tensor(prows) || (check_mem && ggml_metal_fusion_overlap(u, prows))) { safe = false; }
            }
            if (safe) {
                p.pk_gr     = gr_k;
                p.pv_gr     = gr_v;
                p.pgb_gr    = gr_g;
                p.prows     = prows;
                p.use_prows = true;
            }
        }

        // match the 4 store_inputs() CPYs immediately following gdn (+ optional fold_dst)
        const int64_t n_pend = ggml_get_op_params_i32(gdn, 1);
        const int64_t n_st   = std::min<int64_t>(T, n_pend);
        if (n_pend > 0 && n_st > 0 && root_spk && root_spv && root_spgb) {
            auto match_store = [&](const ggml_tensor * c, const ggml_tensor * x, const ggml_tensor * exp_root) {
                if (!c || c->op != GGML_OP_CPY || c->type != GGML_TYPE_F32 || gdn_use_count(gf, c) != 0) {
                    return false;
                }
                const ggml_tensor * src = c->src[0];
                const ggml_tensor * dst = c->src[1];
                size_t rel_offs = 0;
                if (src && src->op == GGML_OP_VIEW) {
                    memcpy(&rel_offs, src->op_params, sizeof(rel_offs));
                }
                if (!src || !dst || src->op != GGML_OP_VIEW || src->src[0] != x ||
                    rel_offs != 0 || src->view_offs != x->view_offs ||
                    gdn_use_count(gf, src) != 1 || (src->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    src->ne[0] != x->ne[0] || src->ne[1] != x->ne[1] || src->ne[2] != n_st || src->ne[3] != B ||
                    src->nb[0] != sizeof(float) || src->nb[1] != x->nb[1] || src->nb[2] != x->nb[2] || src->nb[3] != x->nb[3] ||
                    dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
                    dst->ne[0] != x->ne[0] || dst->ne[1] != x->ne[1] || dst->ne[2] != n_st || dst->ne[3] != B ||
                    gdn_root_tensor(dst) != exp_root) {
                    return false;
                }
                return true;
            };

            const ggml_tensor * ck = nullptr;
            const ggml_tensor * cv = nullptr;
            const ggml_tensor * cg = nullptr;
            const ggml_tensor * cb = nullptr;
            bool ok = true;
            for (int i = gidx + 1; i < std::min(gf->n_nodes, gidx + 32) && (!ck || !cv || !cg || !cb); ++i) {
                const ggml_tensor * u = gf->nodes[i];
                if (ggml_op_is_empty(u->op) || ggml_is_empty(u) || u == p.fold_dst) {
                    continue;
                }
                if (!ck && match_store(u, gdn->src[1], root_spk)) {
                    ck = u;
                    max_cpy_idx = i;
                } else if (!cv && match_store(u, gdn->src[2], root_spv)) {
                    cv = u;
                    max_cpy_idx = i;
                } else if (!cg && match_store(u, gdn->src[3], root_spgb)) {
                    cg = u;
                    max_cpy_idx = i;
                } else if (!cb && match_store(u, gdn->src[4], root_spgb)) {
                    cb = u;
                    max_cpy_idx = i;
                } else {
                    ok = false;
                    break;
                }
            }
            bool gb_disjoint = false;
            if (ok && ck && cv && cg && cb) {
                const ggml_tensor * dg = cg->src[1];
                const ggml_tensor * db = cb->src[1];
                const size_t dg_span = (size_t) (n_st - 1) * dg->nb[2] + (size_t) (H - 1) * dg->nb[1] + (size_t) dg->ne[0] * sizeof(float);
                const size_t db_span = (size_t) (n_st - 1) * db->nb[2] + (size_t) (H - 1) * db->nb[1] + sizeof(float);
                if (B == 1) {
                    gb_disjoint = (dg->view_offs + dg_span <= db->view_offs) ||
                                  (db->view_offs + db_span <= dg->view_offs);
                } else if (dg->nb[3] == db->nb[3]) {
                    gb_disjoint = (dg->view_offs + dg_span <= db->view_offs && db->view_offs + db_span <= dg->view_offs + dg->nb[3]) ||
                                  (db->view_offs + db_span <= dg->view_offs && dg->view_offs + dg_span <= db->view_offs + db->nb[3]);
                }
            }
            if (gb_disjoint &&
                v->nb[0] == sizeof(float) && gdn->src[1]->nb[0] == sizeof(float) &&
                gdn->src[3]->nb[0] == sizeof(float) && gdn->src[4]->nb[0] == sizeof(float)) {
                p.cpy_k = ck;
                p.cpy_v = cv;
                p.cpy_g = cg;
                p.cpy_b = cb;
                p.has_store_pend = true;
                p.last_idx = std::max(p.last_idx, max_cpy_idx);
            }
        }
    }

    // 4. l2q and l2k fusion for small T (1..8)
    int l2q_nidx = -1, l2q_sidx = -1;
    int l2k_nidx = -1, l2k_sidx = -1;
    p.use_l2q = gdn_match_l2(gf, gdn->src[0], gidx, 1, check_mem,
            p.l2q_norm, p.l2q_scale, p.l2q_x, p.eps_q, l2q_nidx, l2q_sidx);
    p.use_l2k = gdn_match_l2(gf, gdn->src[1], gidx, p.has_store_pend ? 2 : 1, check_mem,
            p.l2k_norm, p.l2k_scale, p.l2k_x, p.eps_k, l2k_nidx, l2k_sidx);

    // 5. raw gate/beta fusion:
    //    - scalar GDN (g->ne[0] == 1):  gate = mul(softplus(add(alpha, dt)), a), beta = sigmoid(beta_raw)
    //    - vector KDA (g->ne[0] == S_v):
    //        mode 1 (lower_bound): gate = scale(sigmoid(scale(mul(reshape(add(alpha, dt)), a), -1)), lb)
    //        mode 0 (softplus):    gate = mul(reshape(softplus(add(alpha, dt))), a)
    int sig_idx = -1, add_idx = -1, sp_idx = -1, mul_idx = -1;
    const bool kda_raw_disabled = getenv("TOSH_KDA_RAW_GATE_DISABLE") != nullptr;
    int64_t kda_raw_max_t = 16;
    if (const char * v = getenv("TOSH_KDA_RAW_GATE_MAX_T")) {
        kda_raw_max_t = std::max<int64_t>(0, std::strtoll(v, nullptr, 10));
    }
    if (ggml_get_op_params_i32(gdn, 3) == 0 && gdn->src[3]->ne[0] == 1) {
        const int outer_uses = p.has_store_pend ? 2 : 1;
        int mul_uses = 0;
        const ggml_tensor * mul = gdn_unwrap_reshape(gf, gdn->src[3], outer_uses, mul_uses);
        int sig_uses = 0;
        const ggml_tensor * sig = gdn_unwrap_reshape(gf, gdn->src[4], outer_uses, sig_uses);

        if (mul && mul->op == GGML_OP_MUL && gdn_use_count(gf, mul) == mul_uses &&
            !(mul->flags & GGML_TENSOR_FLAG_OUTPUT) && mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) &&
            sig && sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
            !sig->src[1] && gdn_use_count(gf, sig) == sig_uses &&
            !(sig->flags & GGML_TENSOR_FLAG_OUTPUT) && sig->type == GGML_TYPE_F32 && ggml_is_contiguous(sig) &&
            gdn_match_gb_shape(sig->src[0], H, T, B)) {
            const ggml_tensor * sp = nullptr;
            const ggml_tensor * a  = nullptr;
            if (mul->src[0] && mul->src[1]) {
                if (mul->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(mul->src[0]) == GGML_UNARY_OP_SOFTPLUS && gdn_is_1d_h(mul->src[1], H)) {
                    sp = mul->src[0];
                    a  = mul->src[1];
                } else if (mul->src[1]->op == GGML_OP_UNARY && ggml_get_unary_op(mul->src[1]) == GGML_UNARY_OP_SOFTPLUS && gdn_is_1d_h(mul->src[0], H)) {
                    sp = mul->src[1];
                    a  = mul->src[0];
                }
            }
            if (sp && !sp->src[1] && gdn_use_count(gf, sp) == 1 && !(sp->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                sp->type == GGML_TYPE_F32 && ggml_is_contiguous(sp) && ggml_are_same_shape(sp, mul)) {
                const ggml_tensor * add = sp->src[0];
                if (add && add->op == GGML_OP_ADD && gdn_use_count(gf, add) == 1 &&
                    !(add->flags & GGML_TENSOR_FLAG_OUTPUT) && add->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(add) && ggml_are_same_shape(add, sp) &&
                    add->src[0] && add->src[1]) {
                    const ggml_tensor * alpha = nullptr;
                    const ggml_tensor * dt    = nullptr;
                    if (gdn_is_1d_h(add->src[1], H) && gdn_match_gb_shape(add->src[0], H, T, B)) {
                        alpha = add->src[0];
                        dt    = add->src[1];
                    } else if (gdn_is_1d_h(add->src[0], H) && gdn_match_gb_shape(add->src[1], H, T, B)) {
                        alpha = add->src[1];
                        dt    = add->src[0];
                    }
                    if (alpha && dt) {
                        sig_idx = gdn_find_node(gf, sig, gidx - 128, gidx);
                        add_idx = gdn_find_node(gf, add, gidx - 128, gidx);
                        sp_idx  = gdn_find_node(gf, sp,  gidx - 128, gidx);
                        mul_idx = gdn_find_node(gf, mul, gidx - 128, gidx);
                        if (sig_idx >= 0 && add_idx >= 0 && sp_idx >= 0 && mul_idx >= 0) {
                            p.raw_sig      = sig;
                            p.raw_add      = add;
                            p.raw_sp       = sp;
                            p.raw_mul      = mul;
                            p.raw_alpha    = alpha;
                            p.raw_beta     = sig->src[0];
                            p.raw_dt       = dt;
                            p.raw_a        = a;
                            p.raw_lb       = 0.0f;
                            p.raw_mode     = 0;
                            p.use_raw_fuse = true;
                        }
                    }
                }
            }
        }
    } else if (!kda_raw_disabled && T <= kda_raw_max_t && ggml_get_op_params_i32(gdn, 3) == 0 && gdn->src[3]->ne[0] == S_v && S_v > 1) {
        const int outer_uses = p.has_store_pend ? 2 : 1;
        int top_uses = 0;
        const ggml_tensor * g_top = gdn_unwrap_reshape(gf, gdn->src[3], outer_uses, top_uses);
        int sig_uses = 0;
        const ggml_tensor * sig = gdn_unwrap_reshape(gf, gdn->src[4], outer_uses, sig_uses);

        if (g_top && sig && sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
            !sig->src[1] && gdn_use_count(gf, sig) == sig_uses &&
            !(sig->flags & GGML_TENSOR_FLAG_OUTPUT) && sig->type == GGML_TYPE_F32 && ggml_is_contiguous(sig) &&
            gdn_match_gb_shape(sig->src[0], H, T, B)) {
            if (g_top->op == GGML_OP_SCALE && gdn_use_count(gf, g_top) == top_uses &&
                !(g_top->flags & GGML_TENSOR_FLAG_OUTPUT) && g_top->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(g_top) && !g_top->src[1] && ggml_get_op_params_f32(g_top, 1) == 0.0f) {
                // Mode 1: lower_bound -> scale(sigmoid(scale(mul(reshape(add(alpha, dt)), a), -1)), lb)
                const ggml_tensor * sc2  = g_top;
                const ggml_tensor * gsig = sc2->src[0];
                const ggml_tensor * sc1  = (gsig && gsig->op == GGML_OP_UNARY && ggml_get_unary_op(gsig) == GGML_UNARY_OP_SIGMOID &&
                    !gsig->src[1] && gdn_use_count(gf, gsig) == 1 && !(gsig->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    gsig->type == GGML_TYPE_F32 && ggml_is_contiguous(gsig)) ? gsig->src[0] : nullptr;
                const ggml_tensor * mul  = (sc1 && sc1->op == GGML_OP_SCALE && !sc1->src[1] &&
                    gdn_use_count(gf, sc1) == 1 && !(sc1->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    sc1->type == GGML_TYPE_F32 && ggml_is_contiguous(sc1) &&
                    ggml_get_op_params_f32(sc1, 0) == -1.0f && ggml_get_op_params_f32(sc1, 1) == 0.0f) ? sc1->src[0] : nullptr;
                if (mul && mul->op == GGML_OP_MUL && gdn_use_count(gf, mul) == 1 &&
                    !(mul->flags & GGML_TENSOR_FLAG_OUTPUT) && mul->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(mul) && mul->ne[0] == S_v && mul->ne[1] == H &&
                    mul->ne[2] * mul->ne[3] == T * B && mul->src[0] && mul->src[1]) {
                    const ggml_tensor * a = nullptr;
                    const ggml_tensor * mul_in = nullptr;
                    if (gdn_is_kda_head_a(mul->src[1], H)) {
                        mul_in = mul->src[0];
                        a      = mul->src[1];
                    } else if (gdn_is_kda_head_a(mul->src[0], H)) {
                        mul_in = mul->src[1];
                        a      = mul->src[0];
                    }
                    int add_uses = 0;
                    const ggml_tensor * add = mul_in ? gdn_unwrap_reshape(gf, mul_in, 1, add_uses) : nullptr;
                    if (add && add->op == GGML_OP_ADD && gdn_use_count(gf, add) == add_uses &&
                        !(add->flags & GGML_TENSOR_FLAG_OUTPUT) && add->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(add) && add->src[0] && add->src[1]) {
                        const ggml_tensor * alpha = nullptr;
                        const ggml_tensor * dt    = nullptr;
                        if (gdn_match_kda_alpha_dt(add->src[0], add->src[1], S_v, H, T, B)) {
                            alpha = add->src[0];
                            dt    = add->src[1];
                        } else if (gdn_match_kda_alpha_dt(add->src[1], add->src[0], S_v, H, T, B)) {
                            alpha = add->src[1];
                            dt    = add->src[0];
                        }
                        if (alpha && dt) {
                            sig_idx = gdn_find_node(gf, sig,  gidx - 128, gidx);
                            add_idx = gdn_find_node(gf, add,  gidx - 128, gidx);
                            mul_idx = gdn_find_node(gf, mul,  gidx - 128, gidx);
                            const int sc1_idx  = gdn_find_node(gf, sc1,  gidx - 128, gidx);
                            const int gsig_idx = gdn_find_node(gf, gsig, gidx - 128, gidx);
                            const int sc2_idx  = gdn_find_node(gf, sc2,  gidx - 128, gidx);
                            if (sig_idx >= 0 && add_idx >= 0 && mul_idx >= 0 &&
                                sc1_idx >= 0 && gsig_idx >= 0 && sc2_idx >= 0) {
                                p.raw_sig      = sig;
                                p.raw_add      = add;
                                p.raw_mul      = mul;
                                p.raw_sc1      = sc1;
                                p.raw_gsig     = gsig;
                                p.raw_sc2      = sc2;
                                p.raw_alpha    = alpha;
                                p.raw_beta     = sig->src[0];
                                p.raw_dt       = dt;
                                p.raw_a        = a;
                                p.raw_lb       = ggml_get_op_params_f32(sc2, 0);
                                p.raw_mode     = 1;
                                p.use_raw_fuse = true;
                            }
                        }
                    }
                }
            } else if (g_top->op == GGML_OP_MUL && gdn_use_count(gf, g_top) == top_uses &&
                       !(g_top->flags & GGML_TENSOR_FLAG_OUTPUT) && g_top->type == GGML_TYPE_F32 &&
                       ggml_is_contiguous(g_top) && g_top->ne[0] == S_v && g_top->ne[1] == H &&
                       g_top->ne[2] * g_top->ne[3] == T * B && g_top->src[0] && g_top->src[1]) {
                // Mode 0: softplus -> mul(reshape(softplus(add(alpha, dt))), a)
                const ggml_tensor * mul = g_top;
                const ggml_tensor * a = nullptr;
                const ggml_tensor * mul_in = nullptr;
                if (gdn_is_kda_head_a(mul->src[1], H)) {
                    mul_in = mul->src[0];
                    a      = mul->src[1];
                } else if (gdn_is_kda_head_a(mul->src[0], H)) {
                    mul_in = mul->src[1];
                    a      = mul->src[0];
                }
                int sp_uses = 0;
                const ggml_tensor * sp = mul_in ? gdn_unwrap_reshape(gf, mul_in, 1, sp_uses) : nullptr;
                if (sp && sp->op == GGML_OP_UNARY && ggml_get_unary_op(sp) == GGML_UNARY_OP_SOFTPLUS &&
                    !sp->src[1] && gdn_use_count(gf, sp) == sp_uses &&
                    !(sp->flags & GGML_TENSOR_FLAG_OUTPUT) && sp->type == GGML_TYPE_F32 && ggml_is_contiguous(sp)) {
                    const ggml_tensor * add = sp->src[0];
                    if (add && add->op == GGML_OP_ADD && gdn_use_count(gf, add) == 1 &&
                        !(add->flags & GGML_TENSOR_FLAG_OUTPUT) && add->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(add) && ggml_are_same_shape(add, sp) && add->src[0] && add->src[1]) {
                        const ggml_tensor * alpha = nullptr;
                        const ggml_tensor * dt    = nullptr;
                        if (gdn_match_kda_alpha_dt(add->src[0], add->src[1], S_v, H, T, B)) {
                            alpha = add->src[0];
                            dt    = add->src[1];
                        } else if (gdn_match_kda_alpha_dt(add->src[1], add->src[0], S_v, H, T, B)) {
                            alpha = add->src[1];
                            dt    = add->src[0];
                        }
                        if (alpha && dt) {
                            sig_idx = gdn_find_node(gf, sig, gidx - 128, gidx);
                            add_idx = gdn_find_node(gf, add, gidx - 128, gidx);
                            sp_idx  = gdn_find_node(gf, sp,  gidx - 128, gidx);
                            mul_idx = gdn_find_node(gf, mul, gidx - 128, gidx);
                            if (sig_idx >= 0 && add_idx >= 0 && sp_idx >= 0 && mul_idx >= 0) {
                                p.raw_sig      = sig;
                                p.raw_add      = add;
                                p.raw_sp       = sp;
                                p.raw_mul      = mul;
                                p.raw_alpha    = alpha;
                                p.raw_beta     = sig->src[0];
                                p.raw_dt       = dt;
                                p.raw_a        = a;
                                p.raw_lb       = 0.0f;
                                p.raw_mode     = 0;
                                p.use_raw_fuse = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // 6. runtime anti-clobber check: verify skipped producers' inputs stay intact until gdn (and store_pend if active)
    if (check_mem) {
        auto is_skipped_pre = [&](const ggml_tensor * u) {
            return (p.rows_src && u == p.rows_src) ||
                   (p.use_prows && (u == p.pk_gr || u == p.pv_gr || u == p.pgb_gr)) ||
                   (p.use_l2q && (u == p.l2q_norm || u == p.l2q_scale)) ||
                   (p.use_l2k && (u == p.l2k_norm || u == p.l2k_scale)) ||
                   (p.use_raw_fuse && (u == p.raw_sig || u == p.raw_add || u == p.raw_sp || u == p.raw_mul ||
                                       u == p.raw_sc1 || u == p.raw_gsig || u == p.raw_sc2));
        };

        auto clobbered_before_gdn = [&](int start_idx, const ggml_tensor * x) {
            for (int k = start_idx; k < gidx; ++k) {
                const ggml_tensor * u = gf->nodes[k];
                if (ggml_op_is_empty(u->op) || ggml_is_empty(u) || is_skipped_pre(u)) {
                    continue;
                }
                if (ggml_metal_fusion_overlap(u, x)) {
                    return true;
                }
            }
            return false;
        };

        auto clobbered_by_gdn = [&](const ggml_tensor * x) {
            return ggml_metal_fusion_overlap(gdn, x);
        };

        auto clobbered_by_fold = [&](const ggml_tensor * x) {
            return p.fold_dst != nullptr && ggml_metal_fusion_overlap(p.fold_dst, x);
        };

        auto clobbered_by_post = [&](const ggml_tensor * x) {
            if (!p.has_store_pend) {
                return false;
            }
            return ggml_metal_fusion_overlap(gdn, x) ||
                   (p.fold_dst && ggml_metal_fusion_overlap(p.fold_dst, x)) ||
                   ggml_metal_fusion_overlap(p.cpy_k->src[1], x) ||
                   ggml_metal_fusion_overlap(p.cpy_v->src[1], x) ||
                   ggml_metal_fusion_overlap(p.cpy_g->src[1], x) ||
                   ggml_metal_fusion_overlap(p.cpy_b->src[1], x);
        };

        if (p.rows_src && (clobbered_by_gdn(p.rows_src->src[0]) || clobbered_by_gdn(p.rows_src->src[1]))) {
            p.rows_src = nullptr;
            if (p.fold_dst && B == 1 && ggml_metal_fusion_overlap(p.fold_dst, st) && p.fold_dst->data != st->data) {
                p.fold_dst = nullptr;
            }
        }
        if (p.use_prows && (clobbered_by_gdn(p.prows) ||
                            clobbered_by_gdn(p.pk_gr->src[0]) ||
                            clobbered_by_gdn(p.pv_gr->src[0]) ||
                            clobbered_by_gdn(p.pgb_gr->src[0]))) {
            p.use_prows = false;
            p.pk_gr = p.pv_gr = p.pgb_gr = p.prows = nullptr;
        }
        if (p.rows_src && clobbered_by_fold(p.rows_src->src[1])) {
            p.fold_dst = nullptr;
        }
        if (p.use_prows && (clobbered_by_fold(p.prows) ||
                            clobbered_by_fold(p.pk_gr->src[0]) ||
                            clobbered_by_fold(p.pv_gr->src[0]) ||
                            clobbered_by_fold(p.pgb_gr->src[0]))) {
            p.fold_dst = nullptr;
        }

        // fixpoint: disabling one feature makes its nodes non-skipped, which may clobber another feature's inputs
        bool changed = true;
        while (changed) {
            changed = false;
            if (p.use_l2q && (clobbered_before_gdn(l2q_nidx + 1, p.l2q_x) || clobbered_by_gdn(p.l2q_x) || clobbered_by_fold(p.l2q_x))) {
                p.use_l2q = false;
                p.l2q_norm = p.l2q_scale = p.l2q_x = nullptr;
                changed = true;
            }
            if (p.use_l2k && (clobbered_before_gdn(l2k_nidx + 1, p.l2k_x) || clobbered_by_gdn(p.l2k_x) || clobbered_by_fold(p.l2k_x) || clobbered_by_post(p.l2k_x))) {
                p.use_l2k = false;
                p.l2k_norm = p.l2k_scale = p.l2k_x = nullptr;
                changed = true;
            }
            if (p.use_raw_fuse) {
                if (clobbered_before_gdn(add_idx + 1, p.raw_alpha) ||
                    clobbered_before_gdn(sig_idx + 1, p.raw_beta)  ||
                    clobbered_before_gdn(add_idx + 1, p.raw_dt)    ||
                    clobbered_before_gdn(mul_idx + 1, p.raw_a)     ||
                    clobbered_by_gdn(p.raw_alpha)                  ||
                    clobbered_by_gdn(p.raw_beta)                   ||
                    clobbered_by_gdn(p.raw_dt)                     ||
                    clobbered_by_gdn(p.raw_a)                      ||
                    clobbered_by_fold(p.raw_alpha)                 ||
                    clobbered_by_fold(p.raw_beta)                  ||
                    clobbered_by_fold(p.raw_dt)                    ||
                    clobbered_by_fold(p.raw_a)                     ||
                    clobbered_by_post(p.raw_alpha)                 ||
                    clobbered_by_post(p.raw_beta)                  ||
                    clobbered_by_post(p.raw_dt)                    ||
                    clobbered_by_post(p.raw_a)) {
                    p.use_raw_fuse = false;
                    p.raw_sig = p.raw_add = p.raw_sp = p.raw_mul = nullptr;
                    p.raw_sc1 = p.raw_gsig = p.raw_sc2 = nullptr;
                    p.raw_alpha = p.raw_beta = p.raw_dt = p.raw_a = nullptr;
                    p.raw_lb = 0.0f;
                    p.raw_mode = 0;
                    changed = true;
                }
            }
            if (p.has_store_pend) {
                const ggml_tensor * tk = p.use_l2k ? p.l2k_x : gdn->src[1];
                const ggml_tensor * tg = p.use_raw_fuse ? p.raw_alpha : gdn->src[3];
                const ggml_tensor * tb = p.use_raw_fuse ? p.raw_beta  : gdn->src[4];
                if (clobbered_by_post(tk) || clobbered_by_post(v) || clobbered_by_post(tg) || clobbered_by_post(tb)) {
                    p.has_store_pend = false;
                    p.cpy_k = p.cpy_v = p.cpy_g = p.cpy_b = nullptr;
                    // l2k and raw_fuse depended on outer_uses == 2 when store_pend was present
                    if (p.use_l2k && gdn_use_count(gf, gdn->src[1]) > 1) {
                        p.use_l2k = false;
                        p.l2k_norm = p.l2k_scale = p.l2k_x = nullptr;
                    }
                    if (p.use_raw_fuse && (gdn_use_count(gf, gdn->src[3]) > 1 || gdn_use_count(gf, gdn->src[4]) > 1)) {
                        p.use_raw_fuse = false;
                        p.raw_sig = p.raw_add = p.raw_sp = p.raw_mul = nullptr;
                        p.raw_sc1 = p.raw_gsig = p.raw_sc2 = nullptr;
                        p.raw_alpha = p.raw_beta = p.raw_dt = p.raw_a = nullptr;
                        p.raw_lb = 0.0f;
                        p.raw_mode = 0;
                    }
                    changed = true;
                }
            }
        }

        p.last_idx = gidx;
        if (p.fold_dst && fold_idx > p.last_idx) {
            p.last_idx = fold_idx;
        }
        if (p.has_store_pend && max_cpy_idx > p.last_idx) {
            p.last_idx = max_cpy_idx;
        }
    }

    (void) rows_idx;
    (void) fold_idx;
    (void) l2q_sidx;
    (void) l2k_sidx;
    (void) sp_idx;
    (void) mul_idx;

    return p;
}

// ---- ssm_scan unified analysis -------------------------------------------

struct ggml_metal_ssm_scan_plan ggml_metal_ssm_scan_analyze(const struct ggml_cgraph * gf, int gidx, bool check_mem) {
    ggml_metal_ssm_scan_plan p = {};
    p.last_idx = gidx;
    if (!gf || gidx < 0 || gidx >= gf->n_nodes || getenv("TOSH_SSM_FUSION_DISABLE") != nullptr) {
        return p;
    }

    const ggml_tensor * scan = gf->nodes[gidx];
    if (!scan || scan->op != GGML_OP_SSM_SCAN || scan->type != GGML_TYPE_F32) {
        return p;
    }

    const ggml_tensor * s0  = scan->src[0];
    const ggml_tensor * x   = scan->src[1];
    const ggml_tensor * dt  = scan->src[2];
    const ggml_tensor * A   = scan->src[3];
    const ggml_tensor * B   = scan->src[4];
    const ggml_tensor * C   = scan->src[5];
    const ggml_tensor * ids = scan->src[6];
    if (!s0 || !x || !dt || !A || !B || !C || !ids ||
        s0->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || dt->type != GGML_TYPE_F32 ||
        A->type  != GGML_TYPE_F32 || B->type != GGML_TYPE_F32 || C->type  != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32) {
        return p;
    }

    const int64_t d_state = s0->ne[0];
    const int64_t d_inner = s0->ne[1];
    const int64_t n_head  = s0->ne[2];
    const int64_t n_t     = x->ne[2];
    const int64_t n_s     = x->ne[3];
    const int64_t K       = ggml_get_op_params_i32(scan, 0);

    // match the exact geometry supported by kernel_ssm_scan_w64_f32 / kernel_ssm_scan_ssd_w64_f32
    if (d_state != 128 || A->ne[0] != 1 || d_inner <= 0 || (d_inner % 8) != 0 ||
        n_head <= 0 || n_t <= 0 || n_s <= 0 || K < 1 ||
        s0->nb[0] != sizeof(float) || s0->nb[1] != (size_t) d_state * sizeof(float) ||
        s0->nb[2] != (size_t) d_state * (size_t) d_inner * sizeof(float) ||
        x->nb[0]  != sizeof(float) || B->nb[0]  != sizeof(float) || C->nb[0] != sizeof(float) ||
        ((s0->nb[2] | s0->nb[3] | B->nb[1] | B->nb[2] | B->nb[3] | C->nb[1] | C->nb[2] | C->nb[3]) & 15) != 0) {
        return p;
    }

    if (check_mem) {
        const size_t o_s0   = ggml_metal_fusion_buffer_id(s0).offs;
        const size_t o_B    = ggml_metal_fusion_buffer_id(B).offs;
        const size_t o_C    = ggml_metal_fusion_buffer_id(C).offs;
        const size_t o_scan = ggml_metal_fusion_buffer_id(scan).offs;
        if (((o_s0 | o_B | o_C | o_scan) & 15) != 0) {
            return p;
        }
    }

    // 1. Pre-op dt fusion: [CONT(dt_raw) +] ADD(dt_in, dt_b)
    int dt_cont_idx = -1;
    int dt_add_idx  = -1;
    if (dt->op == GGML_OP_ADD && gdn_use_count(gf, dt) == 1 && !(dt->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        dt->type == GGML_TYPE_F32 && ggml_is_contiguous(dt) &&
        dt->ne[0] == n_head && dt->ne[1] == n_t && dt->ne[2] == n_s && dt->ne[3] == 1 &&
        dt->src[0] && dt->src[1]) {
        const ggml_tensor * dt_in = nullptr;
        const ggml_tensor * dt_b  = nullptr;
        if (gdn_is_1d_h(dt->src[1], n_head) && ggml_are_same_shape(dt->src[0], dt)) {
            dt_in = dt->src[0];
            dt_b  = dt->src[1];
        } else if (gdn_is_1d_h(dt->src[0], n_head) && ggml_are_same_shape(dt->src[1], dt)) {
            dt_in = dt->src[1];
            dt_b  = dt->src[0];
        }
        if (dt_in && dt_b) {
            const ggml_tensor * dt_cont = nullptr;
            const ggml_tensor * dt_raw  = dt_in;
            if (dt_in->op == GGML_OP_CONT && gdn_use_count(gf, dt_in) == 1 &&
                !(dt_in->flags & GGML_TENSOR_FLAG_OUTPUT) && dt_in->src[0] &&
                dt_in->src[0]->type == GGML_TYPE_F32 && dt_in->src[0]->nb[0] == sizeof(float) &&
                ggml_are_same_shape(dt_in->src[0], dt_in)) {
                dt_cont = dt_in;
                dt_raw  = dt_in->src[0];
            }
            if (dt_raw->type == GGML_TYPE_F32 && dt_raw->nb[0] == sizeof(float)) {
                dt_add_idx = gdn_find_node(gf, dt, gidx - 64, gidx);
                if (dt_cont) {
                    dt_cont_idx = gdn_find_node(gf, dt_cont, gidx - 64, dt_add_idx);
                }
                if (dt_add_idx >= 0 && (!dt_cont || dt_cont_idx >= 0)) {
                    p.dt_cont     = dt_cont;
                    p.dt_add      = dt;
                    p.dt_raw      = dt_raw;
                    p.dt_b        = dt_b;
                    p.use_dt_fuse = true;
                }
            }
        }
    }

    // 2. Post-op state store folding: CPY(view_state(y_ssm), view_cache(ssm_states_all)) for K >= 1
    const int64_t D            = d_state * d_inner * n_head;
    const int64_t n_written    = std::min<int64_t>(n_t, K);
    const size_t  state_offset = (size_t) ggml_nelements(x) * sizeof(float);
    const size_t  y_row_size   = (size_t) D * sizeof(float);
    int fold_idx = -1;
    int next_post_start = gidx + 1;
    if (!(scan->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        for (int i = gidx + 1; i < std::min(gf->n_nodes, gidx + 32); ++i) {
            const ggml_tensor * c = gf->nodes[i];
            if (ggml_op_is_empty(c->op) || ggml_is_empty(c)) {
                continue;
            }
            if (c->op != GGML_OP_CPY) {
                break;
            }
            const ggml_tensor * a = c->src[0];
            const ggml_tensor * d = c->src[1];
            if (a && d && a->op == GGML_OP_VIEW && a->view_src == scan && a->view_offs == state_offset &&
                a->type == GGML_TYPE_F32 && d->type == GGML_TYPE_F32 &&
                a->ne[0] == D && a->ne[1] == n_s && a->ne[2] == n_written && a->ne[3] == 1 &&
                a->nb[0] == sizeof(float) &&
                (n_s == 1 || a->nb[1] == y_row_size) &&
                (n_written == 1 || a->nb[2] == y_row_size * (size_t) n_s) &&
                d->ne[0] == D && d->ne[1] == n_s && d->ne[2] == n_written && d->ne[3] == 1 &&
                d->nb[0] == sizeof(float) &&
                (n_s == 1 || (d->nb[1] >= y_row_size && (d->nb[1] & 15) == 0)) &&
                (n_written == 1 || (d->nb[2] >= (size_t) n_s * d->nb[1] && (d->nb[2] & 15) == 0)) &&
                gdn_use_count(gf, a) == 1 && !(a->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                gdn_use_count(gf, c) == 0) {
                bool alias_ok = true;
                if (check_mem) {
                    if ((ggml_metal_fusion_buffer_id(d).offs & 15) != 0) {
                        alias_ok = false;
                    } else if (ggml_metal_fusion_overlap(d, s0)) {
                        if (n_s > 1) {
                            alias_ok = false;
                        } else {
                            const uintptr_t p_d  = (uintptr_t) d->data;
                            const uintptr_t p_s0 = (uintptr_t) s0->data;
                            alias_ok = p_d >= p_s0 && ((p_d - p_s0) % s0->nb[3]) == 0 &&
                                       (n_written == 1 || (d->nb[2] % s0->nb[3]) == 0);
                        }
                    }
                    if (alias_ok && ggml_metal_fusion_overlap(d, scan)) {
                        alias_ok = false;
                    }
                    for (int s = 1; s < 7 && alias_ok; ++s) {
                        if (ggml_metal_fusion_overlap(d, scan->src[s])) {
                            alias_ok = false;
                        }
                    }
                }
                if (alias_ok) {
                    p.fold_cpy      = c;
                    p.fold_dst      = d;
                    fold_idx        = i;
                    next_post_start = i + 1;
                    p.last_idx      = std::max(p.last_idx, i);
                }
            }
            break;
        }
    }

    // 3. Post-op y + x*D + swiglu_split([CONT(z)], y): must be contiguous immediately after scan [+ fold_cpy]
    // Collect the next 3 or 4 non-empty nodes within GGML_METAL_FUSION_MAX of scan so CB packing and skip always match
    int post_idxs[4];
    int n_post = 0;
    for (int i = next_post_start; i < std::min(gf->n_nodes, gidx + GGML_METAL_FUSION_MAX) && n_post < 4; ++i) {
        const ggml_tensor * u = gf->nodes[i];
        if (ggml_op_is_empty(u->op) || ggml_is_empty(u)) {
            continue;
        }
        post_idxs[n_post++] = i;
        if (u->op == GGML_OP_GLU) {
            break;
        }
    }

    int glu_idx = -1;
    if (!(scan->flags & GGML_TENSOR_FLAG_OUTPUT) && (n_post == 3 || n_post == 4) &&
        gf->nodes[post_idxs[n_post - 1]]->op == GGML_OP_GLU) {
        const ggml_tensor * glu = gf->nodes[post_idxs[n_post - 1]];
        const int32_t glu_op    = ggml_get_op_params_i32(glu, 0);
        const int32_t swapped   = ggml_get_op_params_i32(glu, 1);

        if (glu_op == GGML_GLU_OP_SWIGLU && swapped == 0 &&
            glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) &&
            glu->ne[0] == d_inner && glu->ne[1] == n_head && glu->ne[2] == n_t && glu->ne[3] == n_s &&
            glu->src[0] && glu->src[1]) {
            const ggml_tensor * add_yd = glu->src[1];
            const ggml_tensor * z_in   = glu->src[0];
            const ggml_tensor * z_cont = nullptr;
            const ggml_tensor * z_raw  = z_in;
            if (n_post == 4 && z_in->op == GGML_OP_CONT && z_in->src[0]) {
                z_cont = z_in;
                z_raw  = z_in->src[0];
            }

            const ggml_tensor * mul_xd = nullptr;
            const ggml_tensor * y_view = nullptr;
            if (add_yd->op == GGML_OP_ADD && add_yd->src[0] && add_yd->src[1]) {
                if (add_yd->src[0]->op == GGML_OP_VIEW && add_yd->src[0]->view_src == scan &&
                    add_yd->src[1]->op == GGML_OP_MUL) {
                    y_view = add_yd->src[0];
                    mul_xd = add_yd->src[1];
                } else if (add_yd->src[1]->op == GGML_OP_VIEW && add_yd->src[1]->view_src == scan &&
                           add_yd->src[0]->op == GGML_OP_MUL) {
                    y_view = add_yd->src[1];
                    mul_xd = add_yd->src[0];
                }
            }

            // verify all nodes in post_idxs[0..n_post-2] are exactly {mul_xd, add_yd, [z_cont]}
            bool exact_set = (mul_xd != nullptr && y_view != nullptr);
            if (exact_set) {
                bool seen_mul = false, seen_add = false, seen_zc = (z_cont == nullptr);
                for (int k = 0; k < n_post - 1; ++k) {
                    const ggml_tensor * u = gf->nodes[post_idxs[k]];
                    if (u == mul_xd)      { seen_mul = true; }
                    else if (u == add_yd) { seen_add = true; }
                    else if (z_cont && u == z_cont) { seen_zc = true; }
                    else { exact_set = false; break; }
                }
                exact_set = exact_set && seen_mul && seen_add && seen_zc;
            }

            const ggml_tensor * d_vec = nullptr;
            if (exact_set && mul_xd->src[0] && mul_xd->src[1]) {
                if (mul_xd->src[0] == x)      { d_vec = mul_xd->src[1]; }
                else if (mul_xd->src[1] == x) { d_vec = mul_xd->src[0]; }
            }

            const int exp_scan_uses = p.fold_cpy ? 2 : 1;
            const bool y_view_ok = exact_set && d_vec != nullptr &&
                y_view->view_offs == 0 && y_view->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(y_view) && ggml_are_same_shape(y_view, glu) &&
                gdn_use_count(gf, y_view) == 1 && !(y_view->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                gdn_use_count(gf, scan) == exp_scan_uses;

            const bool tensors_ok = y_view_ok &&
                d_vec->type == GGML_TYPE_F32 && ggml_is_contiguous(d_vec) &&
                d_vec->ne[0] == 1 && d_vec->ne[1] == n_head && d_vec->ne[2] == 1 && d_vec->ne[3] == 1 &&
                mul_xd->type == GGML_TYPE_F32 && ggml_are_same_shape(mul_xd, glu) &&
                gdn_use_count(gf, mul_xd) == 1 && !(mul_xd->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                add_yd->type == GGML_TYPE_F32 && ggml_is_contiguous(add_yd) && ggml_are_same_shape(add_yd, glu) &&
                gdn_use_count(gf, add_yd) == 1 && !(add_yd->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                (!z_cont || (z_cont->type == GGML_TYPE_F32 && ggml_is_contiguous(z_cont) &&
                             gdn_use_count(gf, z_cont) == 1 && !(z_cont->flags & GGML_TENSOR_FLAG_OUTPUT))) &&
                z_raw->type == GGML_TYPE_F32 && z_raw->nb[0] == sizeof(float) &&
                z_raw->ne[0] == d_inner && z_raw->ne[1] == n_head && z_raw->ne[2] == n_t && z_raw->ne[3] == n_s;

            if (tensors_ok) {
                p.post_mul      = mul_xd;
                p.post_add      = add_yd;
                p.post_z_cont   = z_cont;
                p.post_glu      = glu;
                p.post_d        = d_vec;
                p.post_z_raw    = z_raw;
                p.use_post_fuse = true;
                glu_idx         = post_idxs[n_post - 1];
                p.last_idx      = std::max(p.last_idx, glu_idx);
            }
        }
    }

    // 4. Runtime anti-clobber check
    if (check_mem) {
        auto is_skipped_pre = [&](const ggml_tensor * u) {
            return p.use_dt_fuse && (u == p.dt_cont || u == p.dt_add);
        };
        auto clobbered_before_scan = [&](int start_idx, const ggml_tensor * t) {
            for (int k = start_idx; k < gidx; ++k) {
                const ggml_tensor * u = gf->nodes[k];
                if (ggml_op_is_empty(u->op) || ggml_is_empty(u) || is_skipped_pre(u)) {
                    continue;
                }
                if (ggml_metal_fusion_overlap(u, t)) {
                    return true;
                }
            }
            return false;
        };

        if (p.use_dt_fuse) {
            const int start_raw = dt_cont_idx >= 0 ? dt_cont_idx + 1 : dt_add_idx + 1;
            if (clobbered_before_scan(start_raw, p.dt_raw) ||
                clobbered_before_scan(dt_add_idx + 1, p.dt_b) ||
                ggml_metal_fusion_overlap(scan, p.dt_raw) ||
                ggml_metal_fusion_overlap(scan, p.dt_b) ||
                (p.fold_dst && (ggml_metal_fusion_overlap(p.fold_dst, p.dt_raw) ||
                                ggml_metal_fusion_overlap(p.fold_dst, p.dt_b)))) {
                p.use_dt_fuse = false;
                p.dt_cont = p.dt_add = p.dt_raw = p.dt_b = nullptr;
            }
        }

        if (p.use_post_fuse) {
            bool post_ok = true;
            const ggml_tensor * glu = p.post_glu;
            if (ggml_metal_fusion_overlap(glu, s0) || ggml_metal_fusion_overlap(glu, x) ||
                ggml_metal_fusion_overlap(glu, p.use_dt_fuse ? p.dt_raw : dt) ||
                (p.use_dt_fuse && ggml_metal_fusion_overlap(glu, p.dt_b)) ||
                ggml_metal_fusion_overlap(glu, A) || ggml_metal_fusion_overlap(glu, B) ||
                ggml_metal_fusion_overlap(glu, C) || ggml_metal_fusion_overlap(glu, ids) ||
                ggml_metal_fusion_overlap(glu, p.post_d) || ggml_metal_fusion_overlap(glu, p.post_z_raw) ||
                ggml_metal_fusion_overlap(glu, scan) ||
                (p.fold_dst && ggml_metal_fusion_overlap(glu, p.fold_dst)) ||
                (p.fold_dst && (ggml_metal_fusion_overlap(p.fold_dst, p.post_d) ||
                                ggml_metal_fusion_overlap(p.fold_dst, p.post_z_raw)))) {
                post_ok = false;
            }
            if (!post_ok) {
                p.use_post_fuse = false;
                p.post_mul = p.post_add = p.post_z_cont = p.post_glu = p.post_d = p.post_z_raw = nullptr;
            }
        }

        p.last_idx = gidx;
        if (p.fold_cpy && fold_idx > p.last_idx) {
            p.last_idx = fold_idx;
        }
        if (p.use_post_fuse && glu_idx > p.last_idx) {
            p.last_idx = glu_idx;
        }
    }

    return p;
}

// ---- alloc deps -----------------------------------------------------------

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    // match on the same filtered non-empty node sequence that fusion uses so patterns with
    // intermediate VIEW/RESHAPE nodes still keep their external inputs alive until the output
    std::vector<int> idxs;
    idxs.reserve(gf->n_nodes);
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs.push_back(i);
        }
    }

    const int n_idxs = (int) idxs.size();
    for (int i = 0; i < n_idxs; ++i) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(
                gf, idxs.data(), n_idxs, i, GGML_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion) {
            continue;
        }

        const int raw_start = idxs[i];
        const int raw_end   = idxs[i + len - 1];
        ggml_tensor * until = gf->nodes[raw_end];

        std::set<ggml_tensor *> seen;
        for (int k = raw_start; k <= raw_end; ++k) {
            ggml_tensor * node = gf->nodes[k];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (node->op == GGML_OP_IM2COL && s == 0) {
                    continue; // shape-only kernel tensor has no storage
                }
                for (ggml_tensor * v = node->src[s]; v != nullptr; v = v->view_src) {
                    if (seen.insert(v).second) {
                        add_alloc_dep(user_data, v, until);
                    }
                }
            }
            seen.insert(node);
        }

        if (fusion->id == GGML_METAL_FUSION_ADD_RMS_NORM_MUL) {
            ggml_tensor * add_t = gf->nodes[idxs[i]];
            for (ggml_tensor * v = add_t; v != nullptr; v = v->view_src) {
                add_alloc_dep(user_data, v, until);
            }
        }

        // On non-MMA GPUs, MUL_MAT_ADD does not fire and the following ADD+RMS_NORM+MUL does;
        // keep ADD's inputs and sum alive until MUL so the allocator cannot shift-alias them.
        if (fusion->id == GGML_METAL_FUSION_MUL_MAT_ADD && i + 1 < n_idxs) {
            int len2 = 1;
            const ggml_metal_fusion * f2 = ggml_metal_fusion_next(
                    gf, idxs.data(), n_idxs, i + 1, GGML_METAL_FUSION_STRUCTURAL, &len2);
            if (f2 && ggml_metal_fusion_get_id(f2) == GGML_METAL_FUSION_ADD_RMS_NORM_MUL) {
                ggml_tensor * add_t  = gf->nodes[idxs[i + 1]];
                ggml_tensor * rms_t  = gf->nodes[idxs[i + 2]];
                ggml_tensor * until2 = gf->nodes[idxs[i + len2]];
                ggml_tensor * w_t    = until2->src[0] == rms_t ? until2->src[1] : until2->src[0];
                auto keep_until2 = [&](ggml_tensor * t) {
                    for (ggml_tensor * v = t; v != nullptr; v = v->view_src) {
                        add_alloc_dep(user_data, v, until2);
                    }
                };
                keep_until2(add_t->src[0]);
                keep_until2(add_t->src[1]);
                keep_until2(add_t);
                keep_until2(w_t);
            }
        }

        i += len - 1;
    }

    // keep deferred inputs of GDN l2/raw/store_pend fusions alive until the last fused op completes
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        const ggml_metal_gdn_plan plan = ggml_metal_gdn_analyze(gf, i, false);
        ggml_tensor * gdn_node = gf->nodes[i];
        ggml_tensor * until    = gf->nodes[plan.last_idx];
        auto dep = [&](const ggml_tensor * t, ggml_tensor * dst_until) {
            for (ggml_tensor * v = const_cast<ggml_tensor *>(t); v != nullptr; v = v->view_src) {
                add_alloc_dep(user_data, v, dst_until);
            }
        };
        if (plan.use_l2q) {
            dep(plan.l2q_x, gdn_node);
        }
        if (plan.use_l2k) {
            dep(plan.l2k_x, until);
        }
        if (plan.use_raw_fuse) {
            dep(plan.raw_alpha, until);
            dep(plan.raw_beta,  until);
            dep(plan.raw_dt,    until);
            dep(plan.raw_a,     until);
        }
        if (plan.use_prows) {
            dep(plan.prows, gdn_node);
            dep(plan.pk_gr->src[0],  gdn_node);
            dep(plan.pv_gr->src[0],  gdn_node);
            dep(plan.pgb_gr->src[0], gdn_node);
        }
        if (plan.rows_src) {
            dep(plan.rows_src->src[0], gdn_node);
            dep(plan.rows_src->src[1], gdn_node);
        }
    }

    // keep deferred inputs of SSM_SCAN dt/fold/post fusions alive until the last fused op completes
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op != GGML_OP_SSM_SCAN) {
            continue;
        }
        const ggml_metal_ssm_scan_plan plan = ggml_metal_ssm_scan_analyze(gf, i, false);
        ggml_tensor * scan_node = gf->nodes[i];
        ggml_tensor * until     = gf->nodes[plan.last_idx];
        auto dep = [&](const ggml_tensor * t, ggml_tensor * dst_until) {
            for (ggml_tensor * v = const_cast<ggml_tensor *>(t); v != nullptr; v = v->view_src) {
                add_alloc_dep(user_data, v, dst_until);
            }
        };
        if (plan.use_dt_fuse) {
            dep(plan.dt_raw, until);
            dep(plan.dt_b,   until);
        }
        if (plan.use_post_fuse) {
            dep(plan.post_d,     until);
            dep(plan.post_z_raw, until);
            if (plan.fold_dst) {
                dep(plan.fold_dst, until);
            }
            for (int s = 0; s < 7; ++s) {
                if (scan_node->src[s]) {
                    dep(scan_node->src[s], until);
                }
            }
            dep(scan_node, until);
        } else if (plan.fold_dst) {
            for (int s = 0; s < 7; ++s) {
                if (scan_node->src[s]) {
                    dep(scan_node->src[s], until);
                }
            }
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }
                if (fusion->id == GGML_METAL_FUSION_KPOOL_UPDATE && j == 0 && s == 0) {
                    continue; // column-disjoint raw/pooled views verified in check_kpool_update
                }
                if (fusion->id == GGML_METAL_FUSION_CONVOLVE_SILU_DEC && j == 0 && s == 0 && nodes[0]->op == GGML_OP_GET_ROWS) {
                    continue; // channel-disjoint past/cell alias verified in check_convolve_silu_dec
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion || total + len > GGML_METAL_FUSION_MAX) {
            break;
        }

        total += len;
        i_f += len;
    }

    int span = i_f > 0 ? std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1) : 1;

    // pack GDN with its trailing fold_dst and store_inputs CPYs so graph reorder and CB splits keep them contiguous
    if (gf->nodes[idx]->op == GGML_OP_GATED_DELTA_NET) {
        const ggml_metal_gdn_plan plan = ggml_metal_gdn_analyze(gf, idx, false);
        if (plan.last_idx > idx) {
            span = std::max(span, std::min(GGML_METAL_FUSION_MAX, plan.last_idx - idx + 1));
        }
    }

    // pack SSM_SCAN with its trailing state CPY and post x*D + swiglu_split ops
    if (gf->nodes[idx]->op == GGML_OP_SSM_SCAN) {
        const ggml_metal_ssm_scan_plan plan = ggml_metal_ssm_scan_analyze(gf, idx, false);
        if (plan.last_idx > idx) {
            span = std::max(span, std::min(GGML_METAL_FUSION_MAX, plan.last_idx - idx + 1));
        }
    }

    return span;
}
